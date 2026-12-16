"""Client for the AI enhancement engine on this PC's own GPU (core/local_gpu.py, engine/) - the API
of the website's lib/api.ts. Blocking calls: run them with core.net.run_bg().

Photos are enhanced only on this PC: there is no online server. While the GPU is getting ready
(models downloading, engine starting) a new photo waits (503 engine_starting, ``must_wait``); when
it can't be used at all the photo fails with the reason (503 gpu_unavailable). A photo the GPU
could not finish for a reason of its own (``retry_on_gpu``) is tried once more by the queue.
"""
from __future__ import annotations

import os
import shutil
import threading
import urllib.parse
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from core import local_gpu, net

MODES = ("auto", "face", "restore", "upscale")
FACE_MODELS = ("auto", "codeformer", "gfpgan", "compare")
ACCEPTED_EXT = (".jpg", ".jpeg", ".png", ".webp")
CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
LOCAL_PREFIX = "local-"
# a photo that failed on this PC's GPU for one of these reasons is tried once more
RETRY_ON_GPU = frozenset({"gpu_unavailable", "gpu_out_of_memory", "out_of_memory", "missing_weights",
                          "processing_failed", "insufficient_disk_space", "io_error", "timeout"})


@dataclass(frozen=True)
class EnhanceSettings:
    mode: str = "auto"
    scale: int = 2                     # 2 | 4
    strength: float = 0.8              # 0..1
    face_enhance: bool = True
    face_model: str = "auto"
    fidelity: float | None = None      # None = adaptive
    denoise: float | None = None       # None = automatic
    sharpen: float | None = None       # None = automatic
    color_enhance: bool = True
    quality: int = 95


DEFAULT_SETTINGS = EnhanceSettings()


def preset_for(mode: str, s: EnhanceSettings) -> EnhanceSettings:
    """Settings each mode starts from (the user can still change everything)."""
    if mode == "upscale":
        return replace(s, mode=mode, face_enhance=False, color_enhance=False, strength=1.0, sharpen=None, denoise=None)
    if mode == "face":
        return replace(s, mode=mode, face_enhance=True, color_enhance=False, strength=0.8)
    if mode == "restore":
        return replace(s, mode=mode, face_enhance=True, color_enhance=True, strength=0.9)
    return replace(s, mode=mode, face_enhance=True, color_enhance=True, strength=0.8)


def _js_bool(v: bool) -> str:
    return "true" if v else "false"


# ---- this PC's GPU --------------------------------------------------------------------------
def is_local(job_id: str | None) -> bool:
    """A job of this PC's GPU (every job is: there is no online server)."""
    return bool(job_id) and str(job_id).startswith(LOCAL_PREFIX)


def _engine_down(e: BaseException) -> bool:
    """This PC's engine can't take photos at all now: it stopped, or lost its graphics card."""
    return isinstance(e, net.HttpError) and (
        e.status == 0 or (e.status == 503 and e.code in ("gpu_unavailable", "engine_starting")))


def must_wait(e: BaseException) -> bool:
    """A photo that could not start for a reason that passes by itself (the engine's queue is full,
    or this PC's GPU is still getting ready): it waits and tries again."""
    return isinstance(e, net.HttpError) and e.status == 503 and e.code in ("queue_full", "engine_starting")


def _base() -> str:
    """This PC's engine for a new photo. Raises 503 engine_starting while it is getting ready (the
    photo waits), 503 gpu_unavailable when it can't enhance photos at all."""
    base = local_gpu.base()
    if base:
        return base
    problem = local_gpu.problem()
    if problem:
        raise net.HttpError(503, "gpu_unavailable", problem)
    raise net.HttpError(503, "engine_starting", "Waiting for the enhancer to get ready.")


def _base_for(job_id: str) -> str:
    base = local_gpu.address()
    if base is None:
        raise net.HttpError(0, "engine_stopped", "This PC's enhancement engine has stopped - enhance the photo again.")
    return base


def _report(e: BaseException) -> None:
    if _engine_down(e):
        local_gpu.report_down(f"{e.status} {e.code}: {e.message}")


def retry_on_gpu(job: dict) -> bool:
    """A job that failed for a reason of this PC's GPU, not of the photo (the engine lost the
    graphics card, ran out of memory ...): worth one more try once the engine is back."""
    code = (job.get("error") or {}).get("code")
    if code == "gpu_unavailable":
        local_gpu.report_down("a job lost the enhancer's hardware")
    return code in RETRY_ON_GPU


def wait_for_gpu(cancel: threading.Event, on_wait: Callable[[str], None] | None = None) -> None:
    """Blocks until this PC's GPU takes photos (raises net.Cancelled when ``cancel`` is set, the
    503 gpu_unavailable error when it can't). For worker threads, e.g. Fetch & Enhance."""
    told = False
    while not local_gpu.base():
        if cancel.is_set():
            raise net.Cancelled()
        problem = local_gpu.problem()
        if problem:
            raise net.HttpError(503, "gpu_unavailable", problem)
        if not told and on_wait is not None:
            told = True
            on_wait("Waiting for the enhancer to get ready")
        cancel.wait(1.0)


# ---- calls -----------------------------------------------------------------------------------
def get_health() -> dict:
    """Health of this PC's engine (raises while it is not ready)."""
    try:
        h = net.get_json(f"{_base()}/api/health", timeout=10)
    except net.HttpError as e:
        _report(e)
        raise
    if h.get("status") != "ok":
        local_gpu.report_down(h.get("reason") or str(h.get("status")))
    return h


def get_gpu() -> dict:
    return net.get_json(f"{_base()}/api/gpu", timeout=10)


def analyze_image(path: Path, name: str, scale: int) -> dict:
    """AI analysis + recommended settings for one photo (synchronous on the engine)."""
    body = net.Multipart([("scale", str(scale))], "image", name, path, content_type(path))
    try:
        return net.post_multipart(f"{_base()}/api/analyze", body, timeout=120).json()
    except net.HttpError as e:
        _report(e)
        raise


def get_jobs(ids: list[str]) -> dict:
    """Status of many jobs in one request: {"jobs": [...], "missing": [...]}. Jobs of an engine that
    is no longer running are missing."""
    base = local_gpu.address()
    if base is None or not ids:
        return {"jobs": [], "missing": list(ids)}   # the engine stopped: its jobs went with it
    q = urllib.parse.quote(",".join(ids), safe="")
    try:
        res = net.get_json(f"{base}/api/jobs?ids={q}", timeout=15)
    except net.HttpError as e:
        _report(e)
        raise
    return {"jobs": res.get("jobs") or [], "missing": res.get("missing") or []}


def cancel_job(job_id: str):
    """Cancels a running job, or deletes a finished one's results (best effort, in the background)."""
    base = local_gpu.address()
    if base is None:
        return
    net.run_bg(lambda: net.request("DELETE", f"{base}/api/job/{job_id}", timeout=15), None, lambda e: None)


def result_url(job: dict, kind: str) -> str:
    return f"{_base_for(job.get('job_id') or '')}{(job.get('urls') or {}).get(kind, '')}"


def content_type(path: Path) -> str:
    return CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")


def submit_enhance(path: Path, name: str, s: EnhanceSettings, on_upload: Callable[[float], None] | None,
                   cancel: threading.Event) -> str:
    """Hands the photo with its settings to this PC's GPU; returns the job id (raises net.Cancelled
    when aborted, the 503 errors of ``_base`` when the GPU is not ready)."""
    fields = [("mode", s.mode), ("scale", str(s.scale)), ("strength", f"{s.strength:.2f}"),
              ("face_enhance", _js_bool(s.face_enhance)), ("face_model", s.face_model),
              ("color_enhance", _js_bool(s.color_enhance)), ("quality", str(s.quality))]
    # omitted fields = "automatic" on the engine
    if s.fidelity is not None:
        fields.append(("fidelity", f"{s.fidelity:.2f}"))
    if s.denoise is not None:
        fields.append(("denoise", f"{s.denoise:.2f}"))
    if s.sharpen is not None:
        fields.append(("sharpen", f"{s.sharpen:.2f}"))
    base = _base()
    body = net.Multipart(fields, "image", name, path, content_type(path), on_upload, cancel)
    try:
        resp = net.post_multipart(f"{base}/api/enhance", body, timeout=120)
    except net.HttpError as e:
        _report(e)
        if e.status == 0:   # the engine stopped while taking it: wait for it to be back
            raise net.HttpError(503, "engine_starting", "This PC's enhancement engine is starting again.") from e
        raise
    data = resp.json() or {}
    if resp.status != 202 or not data.get("job_id"):
        raise net.HttpError(resp.status, "http_error", f"Upload failed ({resp.status})", data)
    return data["job_id"]


def fetch_bytes(url: str, timeout: float = 180) -> bytes:
    return net.request("GET", url, timeout=timeout).data


def download_result(job: dict, kind: str, folder: Path, on_progress=None) -> Path:
    """Saves the PNG / JPG under the server's name (e.g. photo_enhanced_4x.png) in ``folder``."""
    return net.download(result_url(job, kind), folder, f"{job.get('original_name') or 'photo'}_enhanced.{kind}",
                        on_progress=on_progress, timeout=240)


def download_zip(job_ids: list[str], fmt: str, folder: Path, on_progress=None) -> Path:
    """One ZIP with all finished results (ids in a form body, so batches of hundreds fit)."""
    name = f"enhanced_photos_{len(job_ids)}_{fmt}.zip"
    return _zip_from(_base_for(job_ids[0] if job_ids else ""), job_ids, fmt, folder, name, on_progress)


def _zip_from(base: str, job_ids: list[str], fmt: str, folder: Path, name: str, on_progress) -> Path:
    body = net.form_body([("ids", ",".join(job_ids)), ("format", fmt)])
    return net.download(f"{base}/api/download-zip", folder, name, method="POST", body=body,
                        headers={"Content-Type": "application/x-www-form-urlencoded"},
                        on_progress=on_progress, timeout=600)


def merge_zips(parts: list[Path], target: Path) -> Path:
    """The photos of several ZIPs in one (stored as they are; a name used twice gets _2, _3 ...)."""
    used: set[str] = set()
    tmp = target.with_name(target.name + ".part")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as out:
            for part in parts:
                with zipfile.ZipFile(part) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        stem, ext = os.path.splitext(Path(info.filename).name)
                        entry, n = f"{stem}{ext}", 2
                        while entry.lower() in used:
                            entry, n = f"{stem}_{n}{ext}", n + 1
                        used.add(entry.lower())
                        zi = zipfile.ZipInfo(entry, date_time=info.date_time)
                        zi.compress_type, zi.file_size = zipfile.ZIP_STORED, info.file_size
                        with zf.open(info) as src, out.open(zi, "w") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
        if target.exists():  # appeared meanwhile
            target = net.free_path(target.parent, target.name)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def format_bytes(n: int | float) -> str:
    if n < 1024:
        return f"{int(n)} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.0f} KB"
    return f"{n / 1024 ** 2:.1f} MB"


def validate_file(path: Path, max_upload_mb: float) -> str | None:
    if path.suffix.lower() not in ACCEPTED_EXT:
        return "Unsupported file type. Please use JPG, JPEG, PNG or WEBP."
    try:
        size = path.stat().st_size
    except OSError:
        return "The file can't be read."
    if size > max_upload_mb * 1024 * 1024:
        return f"File is too large (max {max_upload_mb:g} MB)."
    if size == 0:
        return "The file is empty."
    return None
