"""The engine process: the online enhancement server's HTTP API (the backend's app/api/*), answered
on 127.0.0.1 by this PC's GPU.

Started by core/local_gpu.py as ``Boostimise.exe --engine --port N --parent-pid P`` (from source:
``pythonw app.py --engine ...``). The access token comes in the environment
(BOOSTIMISE_ENGINE_TOKEN) and starts every path (``http://127.0.0.1:N/<token>/api/...``), so web
pages and other users of the PC cannot use the engine. It ends when the app ends.

Endpoints, with the backend's JSON: GET /api/health, /api/gpu, /api/jobs?ids=, /api/job/<id>,
/api/job/<id>/preview, /api/job/<id>/download?format=png|jpg, /api/download-zip;
POST /api/enhance, /api/analyze, /api/download-zip; DELETE /api/job/<id>.
"""
from __future__ import annotations

import argparse
import ctypes
import hmac
import json
import logging
import os
import re
import shutil
import socket
import sys
import threading
import time
import urllib.parse
import uuid
import zipfile
from email.parser import HeaderParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import ENGINE_VERSION

log = logging.getLogger("engine")

MAX_UPLOAD_MB = 50
MAX_INPUT_MP = 40.0
MAX_OUTPUT_MP = 100.0
MAX_BODY = (MAX_UPLOAD_MB << 20) + (1 << 20)        # the photo plus the form fields
MAX_IDS, MAX_ZIP_IDS = 100, 2000
MODES = {"auto", "face", "restore", "upscale"}
FACE_MODELS = {"auto", "codeformer", "gfpgan", "compare"}
EXT_FOR = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
EXIT_PORT_IN_USE = 3
EXIT_BAD_ARGS = 2


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


# ------------------------------------------------------------------------------------- engine
class Engine:
    """The GPU, the models and the jobs. Starts in the background: /api/health says when it is ready
    (status "ok"), or why it cannot run on this PC (status "unavailable" + reason)."""

    def __init__(self, root: Path):
        self.root = root
        self.state = "starting"
        self.reason: str | None = None
        self.adapter = None
        self.runtime = None
        self.pipeline = None
        self.manifest: dict | None = None
        self.jobs = None
        self.retry = False          # unavailable, but another backend (adapter / the processor) is left to try
        self.started = time.time()

    def start(self) -> None:
        threading.Thread(target=self._init, daemon=True, name="engine-init").start()

    def _unavailable(self, reason: str) -> None:
        self.state, self.reason = "unavailable", reason
        log.warning("Engine unavailable: %s", reason)

    def _init(self) -> None:
        try:
            from engine import gpu, models

            self.adapter = gpu.best_adapter()
            ad = self.adapter
            log.info("Backend: %s (driver %s, %d MB own memory, %d MB shared, budget %d MB)", ad.name,
                     ad.driver or "-", ad.dedicated_mb, ad.shared_mb, ad.memory_budget_mb)
            if not models.installed():
                return self._unavailable("The necessary files are not downloaded yet.")
            self.manifest = models.read_manifest()

            from engine.jobs import JobManager
            from engine.pipeline import EnhancementPipeline
            from engine.runtime import Runtime
            from engine.verify import SelfTest

            self.runtime = Runtime(ad, checker=SelfTest(models.MODELS_DIR, self.manifest),
                                   checks_file=models.ENGINE_DIR / "gpu_checks.json",
                                   pack_id=(models.PACK_SHA256 or self.manifest.get("created", ""))[:12],
                                   prepare_cmd=self_command() + ["--engine-prepare"],
                                   prepared_file=models.ENGINE_DIR / "gpu_prepared.json")
            self.pipeline = EnhancementPipeline(self.runtime, models.MODELS_DIR, self.manifest)
            self.jobs = JobManager(self.root, lambda: self.pipeline, "cpu" if ad.cpu else f"gpu:{ad.index}")
            self.jobs.on_idle = self._idle
            self.jobs.start()
            warm = ["retinaface", "realesrgan-x2plus"]     # the models most photos need, loaded ahead
            rest = [k for k in ("realesrgan-x4plus", "parsenet", "codeformer", "gfpgan", "realesrgan-anime")
                    if k in self.manifest["models"]]
            # Before this process touches the GPU: the driver compiles every model's code in helper
            # processes (engine/runtime.py). A process sees only the compiled code that was in the
            # driver's cache when it first used the GPU, so this must come first.
            self._prepare_all(["realesr-general-x4v3"] + warm + rest)
            # proves the backend runs here (and computes right): the small general model + its denoise blend
            t0 = time.perf_counter()
            self._load("realesr-general-x4v3")
            self._check_lost()
            # first start on this adapter / driver: every model is tested once. That happens now, before
            # any photo is taken, so a backend that cannot run them is given up here (and the next one
            # tried) instead of in front of the user's photos. The processor loads each model when it
            # is needed: testing all of them would take minutes.
            first_time = [] if ad.cpu else self.runtime.unchecked(warm + rest)
            if first_time:
                tests = warm + [k for k in rest if k in first_time]
                for n, key in enumerate(tests, 1):
                    self.reason = f"Testing the enhancer on this PC ({n} of {len(tests)}), only the first time"
                    try:
                        self._load(key)
                    except Exception as e:  # noqa: BLE001 - a face model may fall back; a lost device may not
                        # a model that does not fit in this GPU's memory is left for the jobs to deal with; a lost
                        # device, or a model that computes wrongly, ends this backend
                        if self.runtime.lost or e.__class__.__name__ in ("GpuLost", "GpuUnreliable"):
                            raise
                        log.warning("Preparing %s failed: %s", key, e)
                    self._check_lost()
                self.reason = None
            self.state = "ready"
            log.info("Engine ready in %.1fs (%s)", time.time() - self.started,
                     "on the processor" if ad.cpu else f"DirectML on {ad.name}")
            if not first_time and not ad.cpu:
                for key in warm:
                    if self.state != "ready":
                        break
                    try:
                        self._load(key)
                    except Exception as e:  # noqa: BLE001
                        log.warning("Preparing %s failed: %s", key, e)
            log.info("Warm-up done in %.1fs%s", time.perf_counter() - t0,
                     f" (first start on this adapter: tested {', '.join(first_time)})" if first_time else "")
        except Exception as e:  # noqa: BLE001
            log.exception("Engine start failed")
            self._backend_failed(f"{type(e).__name__}: {e}", technical=not self._hardware_error(e),
                                 exhausted=bool(getattr(e, "levels_exhausted", False)))

    @staticmethod
    def _hardware_error(e: BaseException) -> bool:
        """An error of the adapter / driver (worth trying another backend), not of the files or the disk."""
        return (e.__class__.__name__ in ("GpuLost", "GpuUnreliable", "GpuOutOfMemory")
                or (isinstance(e, RuntimeError) and not isinstance(e, (FileNotFoundError, MemoryError))))

    def _check_lost(self) -> None:
        lost = self.runtime and self.runtime.lost
        if lost:
            from engine.runtime import GpuLost

            raise GpuLost(lost)

    def _backend_failed(self, why: str, technical: bool = False, exhausted: bool = False) -> None:
        """This backend can't run the models. When the GPU device was lost, the app starts the engine again one
        level safer (``Runtime.step_down``: the driver's own kernels lose it on some drivers); else - or when the
        safest level lost it too (``exhausted``) - the adapter is remembered as bad (``gpu.mark_bad``) and the app
        starts the engine again (``retry``): it then runs on another adapter, finally on the processor."""
        from engine import gpu

        ad = self.adapter
        self.state = "unavailable"
        self.retry = bool(ad is not None and not ad.cpu and not technical)
        outcome = "no backend left"
        if self.retry:
            self.reason = "The enhancer stopped working on this PC's hardware. It will start again in a safer mode."
            if not exhausted and gpu.device_lost(why) and self.runtime is not None and self.runtime.step_down():
                outcome = "the same backend is tried again at a safer level"
            else:
                gpu.mark_bad(ad, gpu.describe_failure(why))
                outcome = "another backend will be tried"
        else:
            self.reason = f"The enhancer could not start on this PC ({why})."
        log.warning("Backend %s failed: %s (%s)", ad.name if ad else "?", why, outcome)

    def _prepare_all(self, keys: list[str]) -> None:
        """The helper-process compile of every model not prepared yet for this program + GPU + driver
        (the first start, and after an update of the app or the driver); /api/health says how far."""
        from engine import models

        files = {k: models.MODELS_DIR / self.manifest["models"][k]["file"] for k in keys if k in self.manifest["models"]}
        todo = [k for k, p in files.items() if not self.runtime.is_prepared(p, self.runtime.level_of(k))]
        if not todo:
            return
        t0 = time.perf_counter()
        for n, key in enumerate(todo, 1):
            self.reason = f"Preparing the necessary files for this tool ({n} of {len(todo)}), only the first time"
            self.runtime.prepare(files[key], self.runtime.level_of(key))
        self.reason = None
        log.info("Prepared %d model(s) in %.1fs", len(todo), time.perf_counter() - t0)

    def _idle(self) -> None:
        if self.runtime and self.runtime.loaded():
            log.info("Idle: unloading the models (%s)", ", ".join(self.runtime.loaded()))
            self.runtime.unload_all()

    def _load(self, key: str) -> None:
        from engine import models

        self.runtime.session(key, models.MODELS_DIR / self.manifest["models"][key]["file"])

    @property
    def status(self) -> str:
        if self.state == "ready":
            lost = (self.runtime and self.runtime.lost) or (self.jobs and self.jobs.gpu_lost)
            if lost:
                self._backend_failed(str(lost))
        return {"ready": "ok"}.get(self.state, self.state)

    def require_ready(self) -> None:
        st = self.status
        if st == "starting":
            raise ApiError(503, "engine_starting", "The local engine is starting.")
        if st != "ok":
            raise ApiError(503, "gpu_unavailable", self.reason or "The local engine cannot run on this PC.")


# -------------------------------------------------------------------------------- form parsing
def _params(ctype: str) -> tuple[str, dict[str, str]]:
    msg = HeaderParser().parsestr(f"Content-Type: {ctype}\r\n\r\n")
    return msg.get_content_type(), {k.lower(): v for k, v in msg.get_params(header="content-type")[1:]}


def parse_multipart(body: bytes, ctype: str) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """multipart/form-data -> (text fields, {field: (file name, bytes)})."""
    _, params = _params(ctype)
    boundary = params.get("boundary")
    if not boundary:
        raise ApiError(400, "invalid_request", "The upload has no multipart boundary.")
    delim = b"--" + boundary.encode("latin-1")
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    pos = body.find(delim)
    while pos >= 0:
        start = pos + len(delim)
        if body[start:start + 2] == b"--":                  # closing delimiter
            break
        if body[start:start + 2] == b"\r\n":
            start += 2
        end = body.find(b"\r\n" + delim, start)
        if end < 0:
            raise ApiError(400, "invalid_request", "The upload is incomplete.")
        head_end = body.find(b"\r\n\r\n", start, end)
        if head_end < 0:
            raise ApiError(400, "invalid_request", "A part of the upload has no headers.")
        head = HeaderParser().parsestr(body[start:head_end].decode("utf-8", "replace"))
        name = head.get_param("name", header="content-disposition")
        filename = head.get_filename()
        data = body[head_end + 4:end]
        if name:
            if filename is not None:
                files[name] = (filename, data)
            else:
                fields[name] = data.decode("utf-8", "replace")
        pos = end + 2
    return fields, files


def _bool(v: str, name: str) -> bool:
    s = v.strip().lower()
    if s in ("true", "1", "yes", "on", "t", "y"):
        return True
    if s in ("false", "0", "no", "off", "f", "n"):
        return False
    raise ApiError(422, "invalid_parameters", f"{name}: Input should be a valid boolean")


def _num(v: str | None, name: str, kind=float, default=None):
    if v is None or v.strip() == "":
        return default
    try:
        return kind(v.strip())
    except ValueError:
        raise ApiError(422, "invalid_parameters", f"{name}: Input should be a valid "
                                                  f"{'integer' if kind is int else 'number'}") from None


def enhance_params(f: dict[str, str]) -> dict:
    """The /api/enhance form, checked like the backend's validate_params."""
    from engine.sr import VARIANTS

    p = {
        "mode": f.get("mode", "auto"),
        "scale": _num(f.get("scale"), "scale", int, 2),
        "face_enhance": _bool(f["face_enhance"], "face_enhance") if "face_enhance" in f else True,
        "face_model": f.get("face_model", "auto"),
        "fidelity": _num(f.get("fidelity"), "fidelity"),
        "strength": _num(f.get("strength"), "strength", float, 0.8),
        "denoise": _num(f.get("denoise"), "denoise"),
        "sharpen": _num(f.get("sharpen"), "sharpen"),
        "color_enhance": _bool(f["color_enhance"], "color_enhance") if "color_enhance" in f else True,
        "quality": _num(f.get("quality"), "quality", int, 95),
        "sr_model": f.get("sr_model", "auto"),
    }
    errors = []
    if p["mode"] not in MODES:
        errors.append(f"mode must be one of {sorted(MODES)}")
    if p["scale"] not in (1, 2, 4):
        errors.append("scale must be 1, 2 or 4")
    if p["face_model"] not in FACE_MODELS:
        errors.append(f"face_model must be one of {sorted(FACE_MODELS)}")
    if p["sr_model"] != "auto" and p["sr_model"] not in VARIANTS:
        errors.append(f"sr_model must be 'auto' or one of {sorted(VARIANTS)}")
    for name in ("strength", "fidelity", "denoise", "sharpen"):
        v = p[name]
        if v is not None and not (0.0 <= v <= 1.0):
            errors.append(f"{name} must be between 0 and 1")
    if not (1 <= p["quality"] <= 100):
        errors.append("quality must be between 1 and 100")
    if errors:
        raise ApiError(422, "invalid_parameters", "; ".join(errors))
    return p


def safe_display_name(name: str | None) -> str:
    """Client filename is only used for the download name - never for paths."""
    stem = Path(name or "image").stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:64]
    return stem or "image"


# ------------------------------------------------------------------------------------ handler
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"BoostimiseEngine/{ENGINE_VERSION}"
    timeout = 600                  # an idle keep-alive connection is closed after this
    engine: Engine
    token: str
    port: int

    def log_message(self, fmt, *args):  # noqa: D401 - quiet: the app polls every 600 ms
        log.debug("%s %s", self.address_string(), fmt % args)

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    # ---------------------------------------------------------------------------- plumbing
    def _dispatch(self, method: str) -> None:
        self._body_read = False
        try:
            path, _, query = self.path.partition("?")
            prefix = f"/{self.token}/"
            host = (self.headers.get("Host") or "").lower()
            if (not hmac.compare_digest(path[:len(prefix)].encode(), prefix.encode())
                    or host not in (f"127.0.0.1:{self.port}", f"localhost:{self.port}")):
                raise ApiError(404, "not_found", "Not found")
            route = path[len(prefix) - 1:]
            q = {k: v[-1] for k, v in urllib.parse.parse_qs(query).items()}
            self._route(method, route, q)
        except ApiError as e:
            self._json(e.status, {"error": {"code": e.code, "message": e.message}})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception:  # noqa: BLE001
            log.exception("Unhandled error on %s %s", method, self.path.split("?")[0][len(self.token) + 1:])
            try:
                self._json(500, {"error": {"code": "internal_error", "message": "Internal server error"}})
            except OSError:
                self.close_connection = True

    def _body(self, limit: int = MAX_BODY) -> bytes:
        self._body_read = True
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            if n < (1 << 31):                               # read it away, so the answer arrives
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    left -= len(chunk)
            else:
                self.close_connection = True
            raise ApiError(413, "file_too_large", f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
        data = self.rfile.read(n) if n else b""
        if len(data) < n:
            self.close_connection = True
            raise ApiError(400, "invalid_request", "The upload is incomplete.")
        return data

    def _finish_body(self) -> None:
        """An answer must not leave a request body unread on a kept-alive connection."""
        if not self._body_read and int(self.headers.get("Content-Length") or 0) > 0:
            try:
                self._body(1 << 31)
            except ApiError:
                pass

    def _json(self, status: int, obj) -> None:
        from engine.jobs import to_jsonable

        self._finish_body()
        data = json.dumps(to_jsonable(obj)).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path, ctype: str, filename: str | None = None, extra: dict | None = None,
              delete_after: bool = False) -> None:
        self._finish_body()
        try:
            size = path.stat().st_size
            f = open(path, "rb")
        except OSError:
            raise ApiError(404, "not_found", "Result file not available") from None
        try:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            shutil.copyfileobj(f, self.wfile, 1 << 20)
        finally:
            f.close()
            if delete_after:
                path.unlink(missing_ok=True)

    # ------------------------------------------------------------------------------ routes
    def _route(self, method: str, route: str, q: dict[str, str]) -> None:
        if method == "GET" and route == "/api/health":
            return self._json(200, self._health())
        if method == "GET" and route == "/api/gpu":
            return self._json(200, self._gpu())
        if method == "POST" and route == "/api/enhance":
            return self._enhance()
        if method == "POST" and route == "/api/analyze":
            return self._analyze()
        if method == "GET" and route == "/api/jobs":
            jobs = self._jobs()
            found, missing = [], []
            for jid in self._ids(q.get("ids", ""), MAX_IDS):
                job = jobs.get(jid)
                if job is None:
                    missing.append(jid)
                else:
                    found.append(job.public(jobs.queue_position(jid)))
            return self._json(200, {"jobs": found, "missing": missing})
        if route == "/api/download-zip" and method in ("GET", "POST"):
            if method == "POST":
                form = {k: v[-1] for k, v in urllib.parse.parse_qs(self._body(1 << 20).decode("utf-8", "replace")).items()}
                ids, fmt = self._ids(form.get("ids", ""), MAX_ZIP_IDS), form.get("format", "jpg")
            else:
                ids, fmt = self._ids(q.get("ids", ""), MAX_IDS), q.get("format", "jpg")
            return self._zip(ids, fmt)
        m = re.fullmatch(r"/api/job/([^/]+)(/preview|/download)?", route)
        if m:
            jid, sub = m.group(1), m.group(2)
            jobs = self._jobs()
            if method == "GET" and sub is None:
                job = jobs.get(jid)
                if job is None:
                    raise ApiError(404, "not_found", "Job not found (it may have expired)")
                return self._json(200, job.public(jobs.queue_position(jid)))
            if method == "GET" and sub == "/preview":
                _, path = self._result(jid, "preview")
                return self._file(path, "image/jpeg", extra={"Cache-Control": "private, max-age=3600"})
            if method == "GET" and sub == "/download":
                fmt = q.get("format", "png")
                if fmt not in ("png", "jpg", "jpeg"):
                    raise ApiError(422, "invalid_parameters", "format: String should match pattern '^(png|jpg|jpeg)$'")
                kind = "png" if fmt == "png" else "jpg"
                job = jobs.get(jid)
                if kind == "png" and job is not None and job.status.value == "completed" and not job.png_ready.is_set():
                    job.png_ready.wait(180)
                job, path = self._result(jid, kind)
                name = f"{job.original_name}_enhanced_{job.params.get('scale', 2)}x.{kind}"
                return self._file(path, "image/png" if kind == "png" else "image/jpeg", filename=name)
            if method == "DELETE" and sub is None:
                job = jobs.get(jid)
                if job is None:
                    raise ApiError(404, "not_found", "Job not found")
                jobs.cancel(jid)
                if job.status.value in ("completed", "failed", "cancelled"):
                    jobs.delete(jid)
                    return self._json(200, {"job_id": jid, "deleted": True})
                return self._json(200, {"job_id": jid, "cancelling": True})
        raise ApiError(404, "not_found", "Not found")

    def _jobs(self):
        jobs = self.engine.jobs
        if jobs is None:
            self.engine.require_ready()
            raise ApiError(503, "engine_starting", "The local engine is starting.")
        return jobs

    def _ids(self, ids: str, limit: int) -> list[str]:
        jobs = self._jobs()
        out = [i for i in dict.fromkeys(x.strip() for x in ids.split(",")) if i]
        if not out:
            raise ApiError(422, "invalid_parameters", "ids must list at least one job id")
        if len(out) > limit:
            raise ApiError(413, "too_many_ids", f"At most {limit} job ids per request")
        if any(not jobs.valid_id(i) for i in out):
            raise ApiError(422, "invalid_parameters", "invalid job id")
        return out

    def _result(self, job_id: str, kind: str):
        jobs = self._jobs()
        job = jobs.get(job_id)
        if job is None:
            raise ApiError(404, "not_found", "Job not found (it may have expired)")
        if job.status.value != "completed":
            raise ApiError(409, "not_ready", f"Job is {job.status.value}")
        name = job.files.get(kind)
        if not name:
            raise ApiError(404, "not_found", "Result file not available")
        path = (job.output_dir / name).resolve()
        if jobs.output_dir.resolve() not in path.parents or not path.is_file():
            raise ApiError(404, "not_found", "Result file not available")
        return job, path

    def _upload(self) -> tuple[dict[str, str], tuple[str, bytes] | None]:
        ctype = self.headers.get("Content-Type", "")
        if _params(ctype)[0] != "multipart/form-data":
            self._body()
            raise ApiError(422, "invalid_parameters", "image: Field required")
        fields, files = parse_multipart(self._body(), ctype)
        return fields, files.get("image")

    def _enhance(self) -> None:
        from engine.image_utils import ImageValidationError, probe_image
        from engine.jobs import Job, QueueFull

        fields, image = self._upload()
        self.engine.require_ready()
        if image is None:
            raise ApiError(422, "invalid_parameters", "image: Field required")
        params = enhance_params(fields)
        jobs = self._jobs()
        filename, data = image
        if len(data) > MAX_UPLOAD_MB << 20:
            raise ApiError(413, "file_too_large", f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
        if not data:
            raise ApiError(400, "empty_file", "The uploaded file is empty.")
        free_mb = shutil.disk_usage(jobs.output_dir).free // (1 << 20)
        if free_mb < 1024:
            raise ApiError(507, "insufficient_disk_space", f"This PC is low on disk space ({free_mb} MB free).")
        job_id = jobs.new_id()
        tmp = jobs.upload_dir / f"{job_id}.upload"
        tmp.write_bytes(data)
        del data
        try:
            fmt, w, h = probe_image(tmp, int(MAX_INPUT_MP * 1e6))
        except ImageValidationError as e:
            tmp.unlink(missing_ok=True)
            raise ApiError(e.status, e.code, str(e)) from None
        scale = params["scale"]
        out_mp = w * h * scale * scale / 1e6
        if out_mp > MAX_OUTPUT_MP:
            tmp.unlink(missing_ok=True)
            smaller = [k for k in (4, 2, 1) if w * h * k * k / 1e6 <= MAX_OUTPUT_MP]
            hint = f" Use {smaller[0]}x instead." if smaller else ""
            raise ApiError(413, "output_too_large", f"{scale}x output would be {w * scale}x{h * scale} "
                                                    f"({out_mp:.0f} MP); the limit is {MAX_OUTPUT_MP:.0f} MP.{hint}")
        final = jobs.upload_dir / f"{job_id}.{EXT_FOR[fmt]}"
        tmp.replace(final)
        size = final.stat().st_size
        job = Job(id=job_id, params=params, input_path=final, output_dir=jobs.output_dir / job_id,
                  original_name=safe_display_name(filename),
                  input_info={"width": w, "height": h, "format": fmt, "bytes": size,
                              "output_width": w * scale, "output_height": h * scale})
        try:
            jobs.submit(job)
        except QueueFull as e:
            final.unlink(missing_ok=True)
            raise ApiError(503, "queue_full", str(e)) from None
        self._json(202, {"job_id": job.id, "status": job.status.value, "status_url": f"/api/job/{job.id}",
                         "input": job.input_info})

    def _analyze(self) -> None:
        from engine.image_utils import ImageValidationError, decode_image

        fields, image = self._upload()
        self.engine.require_ready()
        if image is None:
            raise ApiError(422, "invalid_parameters", "image: Field required")
        scale = _num(fields.get("scale"), "scale", int, 2)
        if scale not in (1, 2, 4):
            raise ApiError(422, "invalid_parameters", "scale must be 1, 2 or 4")
        data = image[1]
        if not data:
            raise ApiError(400, "empty_file", "The uploaded file is empty.")
        try:
            img = decode_image(data, int(MAX_INPUT_MP * 1e6))
        except ImageValidationError as e:
            raise ApiError(e.status, e.code, str(e)) from None
        del data, image
        self.engine.jobs.touch()
        res = self.engine.pipeline.quick_analysis(img.rgb, img.format, img.jpeg_quality, img.was_grayscale, scale)
        w, h = img.width, img.height
        res["input"] = {"width": w, "height": h, "format": img.format,
                        "max_scale": max([k for k in (1, 2, 4) if w * h * k * k / 1e6 <= MAX_OUTPUT_MP], default=1)}
        self._json(200, res)

    def _zip(self, job_ids: list[str], fmt: str) -> None:
        if fmt not in ("png", "jpg", "jpeg"):
            raise ApiError(422, "invalid_parameters", "format: String should match pattern '^(png|jpg|jpeg)$'")
        kind = "png" if fmt == "png" else "jpg"
        jobs = self._jobs()
        entries: list[tuple[Path, str]] = []
        used: set[str] = set()
        for jid in job_ids:
            job = jobs.get(jid)
            if job is None or job.status.value != "completed":
                continue
            if kind == "png" and not job.png_ready.is_set():
                job.png_ready.wait(180)
            try:
                _, path = self._result(jid, kind)
            except ApiError:
                continue
            base = f"{job.original_name}_enhanced_{job.params.get('scale', 2)}x"
            name, n = f"{base}.{kind}", 2
            while name.lower() in used:
                name, n = f"{base}_{n}.{kind}", n + 1
            used.add(name.lower())
            entries.append((path, name))
        if not entries:
            raise ApiError(404, "not_found", "None of the requested results are available")
        zpath = jobs.output_dir / f"zip-{uuid.uuid4().hex}.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for path, name in entries:
                zf.write(path, arcname=name)
        self._file(zpath, "application/zip", filename=f"enhanced_photos_{len(entries)}_{kind}.zip", delete_after=True)

    def _health(self) -> dict:
        e = self.engine
        jobs = e.jobs
        st = e.status
        try:
            free_mb = shutil.disk_usage(e.root).free // (1 << 20)
        except OSError:
            free_mb = None
        ad = e.adapter
        return {
            "status": st,
            "reason": e.reason if st != "ok" else None,
            "version": ENGINE_VERSION,
            "local": True,
            "pid": os.getpid(),
            "gpu": ad.name if ad else None,
            "device": ("cpu" if ad.cpu else "gpu") if ad else None,
            "retry": bool(e.retry and st == "unavailable"),
            "devices": ([("cpu" if ad.cpu else f"gpu:{ad.index}")] if ad else []),
            "cuda": False,
            "workers_alive": bool(jobs and jobs._worker.is_alive()),
            "queue": {"waiting": jobs.waiting() if jobs else 0, **(jobs.counts() if jobs else {})},
            "processed": jobs.processed if jobs else 0,
            "missing_weights": [] if e.manifest or st == "starting" else ["model pack"],
            "setup_hint": None,
            "disk_free_mb": free_mb,
            "uptime_seconds": round(time.time() - e.started, 1),
            "limits": {"max_upload_mb": MAX_UPLOAD_MB, "max_input_megapixels": MAX_INPUT_MP,
                       "max_output_megapixels": MAX_OUTPUT_MP, "formats": ["jpg", "jpeg", "png", "webp"]},
        }

    def _gpu(self) -> dict:
        import onnxruntime as ort

        from engine import gpu

        e = self.engine
        rt = e.runtime
        return {
            "engine": ENGINE_VERSION,
            "onnxruntime": ort.__version__,
            "providers": ort.get_available_providers(),
            "adapters": [dict(a.as_dict(), budget_mb=a.memory_budget_mb) for a in gpu.list_adapters()],
            "adapter": dict(e.adapter.as_dict(), budget_mb=e.adapter.memory_budget_mb) if e.adapter else None,
            "models_loaded": rt.loaded() if rt else [],
            "model_levels": dict(rt.levels) if rt else {},
            "self_test": dict(rt.check_log) if rt else {},
            "gpu_seconds": round(rt.gpu_seconds, 2) if rt else 0.0,
            "current_job": e.jobs.current if e.jobs else None,
            "state": e.state,
            "reason": e.reason,
        }


class EngineServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False         # on Windows that would let two servers share a port
    request_queue_size = 64

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        # HTTPServer.server_bind would look up the host name (seconds on some PCs): not needed
        self.socket.bind(self.server_address)
        self.server_address = self.socket.getsockname()
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


# ------------------------------------------------------------------------------------ process
def _pid_alive(pid: int) -> bool:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k32.OpenProcess(0x1000, False, pid)              # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = ctypes.c_uint32()
        return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
    finally:
        k32.CloseHandle(h)


def watch_parent(pid: int) -> None:
    """Ends this process when the app (``pid``) ends, however it ends."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    h = k32.OpenProcess(0x00100000, False, pid)          # SYNCHRONIZE
    if h:
        k32.WaitForSingleObject(h, 0xFFFFFFFF)
    log.info("The app has closed (pid %d): the engine stops", pid)
    logging.shutdown()
    os._exit(0)


def setup_logging(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    log_file = folder / "engine.log"
    try:
        if log_file.stat().st_size > 2_000_000:
            log_file.replace(log_file.with_suffix(".old.log"))
    except OSError:
        pass
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    if sys.stderr is None or sys.stdout is None:          # pythonw / windowed exe: no console
        stream = open(log_file, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream


def self_command() -> list[str]:
    """How this program is started: Boostimise.exe, or Python with app.py when run from source."""
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, str(Path(__file__).resolve().parent.parent / "app.py")]


def jobs_root(engine_dir: Path) -> Path:
    """This process's job folder; folders of engine processes that are gone are removed."""
    base = engine_dir / "jobs"
    base.mkdir(parents=True, exist_ok=True)
    for d in base.iterdir():
        if d.is_dir() and d.name.isdigit() and int(d.name) != os.getpid() and not _pid_alive(int(d.name)):
            shutil.rmtree(d, ignore_errors=True)
    return base / str(os.getpid())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="Boostimise --engine", description="Boostimise local enhancement engine")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--parent-pid", type=int, default=0)
    ap.add_argument("--token", default="", help="for tests; the app passes it in BOOSTIMISE_ENGINE_TOKEN")
    a = ap.parse_args(argv)
    token = os.environ.pop("BOOSTIMISE_ENGINE_TOKEN", "") or a.token
    if len(token) < 16 or not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        print("the engine needs an access token of 16+ letters / digits", file=sys.stderr)
        return EXIT_BAD_ARGS

    from engine.models import ENGINE_DIR

    setup_logging(ENGINE_DIR)
    try:  # a native crash (a graphics driver, ONNX Runtime) leaves its stack here
        import faulthandler
        faulthandler.enable(open(ENGINE_DIR / "engine-crash.log", "a", encoding="utf-8"))
    except (OSError, RuntimeError):
        pass
    log.info("Boostimise engine %s (pid %d) starting on 127.0.0.1:%d for pid %s", ENGINE_VERSION, os.getpid(),
             a.port, a.parent_pid or "-")
    if a.parent_pid:
        threading.Thread(target=watch_parent, args=(a.parent_pid,), daemon=True, name="parent-watch").start()
    try:
        server = EngineServer(("127.0.0.1", a.port), Handler)
    except OSError as e:
        log.error("Port %d is not free: %s", a.port, e)
        return EXIT_PORT_IN_USE
    engine = Engine(jobs_root(ENGINE_DIR))
    Handler.engine, Handler.token, Handler.port = engine, token, server.server_address[1]
    engine.start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if engine.jobs:
            engine.jobs.stop()
        log.info("Engine stopped")
    return 0
