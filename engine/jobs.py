"""Jobs and the GPU worker (the backend's app/workers/job_manager.py + enhancement_worker.py, for one PC).

One worker thread runs the jobs one after another on this PC's GPU (a desktop GPU is not shared
with other users, so the backend's fair queue, RAM admission and GPU time slicing are not needed).
A job's JSON (``Job.public``) is the backend's, so the app reads local and online jobs alike.
Local job ids start with ``local-``: that is how the app knows which server a job belongs to.
"""
from __future__ import annotations

import collections
import logging
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from engine.image_utils import ImageValidationError, decode_image, downscale_max_side, save_jpeg, save_png
from engine.pipeline import EnhanceParams, EnhancementPipeline
from engine.runtime import GpuLost, GpuOutOfMemory
from engine.tiling import JobCancelled

log = logging.getLogger(__name__)

ID_PREFIX = "local-"
JOB_ID_RE = re.compile(r"^local-[a-f0-9]{32}$")

MAX_QUEUE = 500                 # waiting jobs (the app sends at most two at a time anyway)
JOB_TIMEOUT_S = 1800
RESULT_TTL_S = 60 * 60          # results are deleted after an hour, as on the server
CLEANUP_EVERY_S = 120
MIN_FREE_DISK_MB = 512
PREVIEW_MAX_SIDE = 8192
PNG_COMPRESSION = 1
IDLE_UNLOAD_S = 300             # models leave the GPU (on an integrated GPU: the RAM) after 5 idle minutes


def to_jsonable(obj: Any) -> Any:
    """numpy scalars / arrays and tuples -> plain JSON types (as the backend does)."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


class JobStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


TERMINAL = {JobStatus.completed, JobStatus.failed, JobStatus.cancelled}


class QueueFull(RuntimeError):
    pass


@dataclass
class Job:
    id: str
    params: dict
    input_path: Path
    output_dir: Path
    original_name: str
    input_info: dict
    status: JobStatus = JobStatus.queued
    stage: str = "queued"
    stage_label: str = "Waiting in queue..."
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    device: str | None = None
    result: dict | None = None
    error: dict | None = None
    files: dict[str, str] = field(default_factory=dict)   # kind -> file name in output_dir
    cancel_event: threading.Event = field(default_factory=threading.Event)
    png_ready: threading.Event = field(default_factory=threading.Event)

    def public(self, queue_position: int | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {
            "job_id": self.id,
            "batch_id": None,
            "status": self.status.value,
            "stage": self.stage,
            "stage_label": self.stage_label,
            "progress": round(self.progress * 100, 1),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "device": self.device,
            "params": self.params,
            "input": self.input_info,
            "original_name": self.original_name,
        }
        if queue_position is not None and self.status == JobStatus.queued:
            d["queue_position"] = queue_position
        if self.result is not None:
            d["result"] = self.result
        if self.error is not None:
            d["error"] = self.error
        if self.status == JobStatus.completed:
            d["png_ready"] = self.png_ready.is_set()
            base = f"/api/job/{self.id}"
            d["urls"] = {"preview": f"{base}/preview", "png": f"{base}/download?format=png",
                         "jpg": f"{base}/download?format=jpg"}
        return d


def _fail(code: str, message: str) -> dict:
    return {"code": code, "message": message}


class JobManager:
    """The job registry, the queue and the one GPU worker."""

    def __init__(self, root: Path, pipeline_factory, device_label: str):
        self.root = root
        self.upload_dir = root / "uploads"
        self.output_dir = root / "outputs"
        for d in (self.upload_dir, self.output_dir):
            shutil.rmtree(d, ignore_errors=True)   # leftovers of an earlier run
            d.mkdir(parents=True, exist_ok=True)
        self._pipeline_factory = pipeline_factory
        self._pipeline: EnhancementPipeline | None = None
        self.device_label = device_label
        self._jobs: dict[str, Job] = {}
        self._queue: collections.deque[str] = collections.deque()
        self._cond = threading.Condition(threading.RLock())
        self._stop = threading.Event()
        self.current: str | None = None
        self.processed = 0
        self.gpu_lost: str | None = None          # set when the GPU stopped working: the app falls back
        self.on_idle = None                        # called once after IDLE_UNLOAD_S without work
        self.last_activity = time.time()
        self._idle_done = False
        self._worker = threading.Thread(target=self._run, daemon=True, name="gpu-worker")
        self._janitor = threading.Thread(target=self._clean, daemon=True, name="janitor")

    # ---------------------------------------------------------------------------- registry
    @staticmethod
    def new_id() -> str:
        return ID_PREFIX + uuid.uuid4().hex

    @staticmethod
    def valid_id(job_id: str) -> bool:
        return bool(JOB_ID_RE.match(job_id or ""))

    def start(self) -> None:
        self._worker.start()
        self._janitor.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    @property
    def pipeline(self) -> EnhancementPipeline:
        with self._cond:
            if self._pipeline is None:
                self._pipeline = self._pipeline_factory()
            return self._pipeline

    def get(self, job_id: str) -> Job | None:
        if not self.valid_id(job_id):
            return None
        with self._cond:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **kw) -> None:
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for k, v in kw.items():
                if k in ("result", "error") and v is not None:
                    v = to_jsonable(v)
                setattr(job, k, v)

    def queue_position(self, job_id: str) -> int | None:
        with self._cond:
            try:
                return self._queue.index(job_id) + 1
            except ValueError:
                return None

    def waiting(self) -> int:
        with self._cond:
            return len(self._queue)

    def counts(self) -> dict[str, int]:
        with self._cond:
            out = {s.value: 0 for s in JobStatus}
            for j in self._jobs.values():
                out[j.status.value] += 1
            return out

    def submit(self, job: Job) -> None:
        with self._cond:
            if len(self._queue) >= MAX_QUEUE:
                raise QueueFull("The processing queue is full, please retry shortly.")
            self._jobs[job.id] = job
            self._queue.append(job.id)
            self._cond.notify_all()

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None:
            return False
        job.cancel_event.set()
        with self._cond:
            if job.status == JobStatus.queued and job_id in self._queue:
                self._queue.remove(job_id)
                self.update(job_id, status=JobStatus.cancelled, stage="cancelled", stage_label="Cancelled",
                            finished_at=time.time())
                job.input_path.unlink(missing_ok=True)
        return True

    def delete(self, job_id: str) -> None:
        with self._cond:
            job = self._jobs.pop(job_id, None)
            if job_id in self._queue:
                self._queue.remove(job_id)
        if job:
            job.input_path.unlink(missing_ok=True)
            shutil.rmtree(job.output_dir, ignore_errors=True)

    def touch(self) -> None:
        """Something used the GPU: the models stay loaded a while longer."""
        self.last_activity, self._idle_done = time.time(), False

    def _clean(self) -> None:
        while not self._stop.wait(CLEANUP_EVERY_S):
            now = time.time()
            with self._cond:
                idle = self.current is None and not self._queue
            if idle and self.on_idle and not self._idle_done and now - self.last_activity > IDLE_UNLOAD_S:
                self._idle_done = True
                try:
                    self.on_idle()
                except Exception:  # noqa: BLE001
                    log.exception("Unloading idle models failed")
            with self._cond:
                expired = [j for j in self._jobs.values()
                           if j.status in TERMINAL and j.finished_at and now - j.finished_at > RESULT_TTL_S]
            for j in expired:
                self.delete(j.id)
            for p in self.output_dir.glob("zip-*.zip"):   # ZIPs whose download was interrupted
                try:
                    if now - p.stat().st_mtime > 600:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass
            if expired:
                log.info("Cleanup: removed %d expired job(s)", len(expired))

    # ------------------------------------------------------------------------------ worker
    def _next(self) -> Job | None:
        with self._cond:
            while not self._queue and not self._stop.is_set():
                self._cond.wait(1.0)
            if self._stop.is_set():
                return None
            job = self._jobs.get(self._queue.popleft())
            self.current = job.id if job else None
            return job

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self._next()
            if job is None:
                continue
            try:
                if job.status != JobStatus.queued:
                    continue
                if job.cancel_event.is_set():
                    self.update(job.id, status=JobStatus.cancelled, stage="cancelled", stage_label="Cancelled",
                                finished_at=time.time())
                    continue
                self._process(job)
            except Exception:  # noqa: BLE001 - last line of defence, the worker must keep running
                log.exception("Unhandled worker error for job %s", job.id)
            finally:
                job.input_path.unlink(missing_ok=True)   # uploads never outlive their job
                with self._cond:
                    self.current = None

    def _process(self, job: Job) -> None:
        self.touch()
        started = time.time()
        deadline = started + JOB_TIMEOUT_S
        self.update(job.id, status=JobStatus.processing, started_at=started, device=self.device_label,
                    stage="analyzing", stage_label="Analyzing image...", progress=0.0)
        png_started = False

        def progress(stage: str, frac: float, label: str) -> None:
            self.update(job.id, stage=stage, stage_label=label, progress=float(frac))

        def cancelled() -> bool:
            return job.cancel_event.is_set() or time.time() > deadline

        try:
            img = decode_image(job.input_path, int(40e6))
            params = EnhanceParams(**job.params)
            res = self.pipeline.run(img, params, progress=progress, cancelled=cancelled)

            self.update(job.id, stage="saving", stage_label="Saving...", progress=0.97)
            out_h, out_w = res.rgb.shape[:2]
            need = out_w * out_h * 3 * 1.2 + 64 * 1024 * 1024
            if shutil.disk_usage(self.output_dir).free - need < MIN_FREE_DISK_MB * 1024 * 1024:
                raise OSError(28, "Not enough free disk space for the result")

            job.output_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            save_jpeg(job.output_dir / "result.jpg", res.rgb, res.alpha, params.quality, img.exif_bytes,
                      img.icc_profile)
            files = {"jpg": "result.jpg", "preview": "result.jpg"}
            if max(out_w, out_h) > PREVIEW_MAX_SIDE:
                prev = downscale_max_side(res.rgb, PREVIEW_MAX_SIDE)
                a = downscale_max_side(res.alpha, PREVIEW_MAX_SIDE) if res.alpha is not None else None
                save_jpeg(job.output_dir / "preview.jpg", prev, a, 90)
                files["preview"] = "preview.jpg"
            save_s = time.perf_counter() - t0

            report = res.report
            report["benchmark"]["seconds"]["saving"] = round(save_s, 3)
            report["benchmark"]["total_seconds"] = round(time.time() - started, 3)
            report["benchmark"]["concurrent_jobs"] = 1
            report["preview_downscaled"] = files["preview"] != "result.jpg"
            report["file_sizes"] = {"jpg": (job.output_dir / "result.jpg").stat().st_size}
            job.files = files
            self.update(job.id, status=JobStatus.completed, stage="done", stage_label="Done", progress=1.0,
                        result=report, finished_at=time.time())
            self.processed += 1
            log.info("Job %s done: %s", job.id, {k: report["benchmark"][k] for k in
                                                ("input", "output", "model", "tiles", "total_seconds")})
            # the lossless PNG is written after the result is shown; a PNG download waits for it
            threading.Thread(target=self._write_png, args=(job, res.rgb, res.alpha), daemon=True,
                             name=f"png-{job.id[-8:]}").start()
            png_started = True
        except JobCancelled:
            timed_out = time.time() > deadline and not job.cancel_event.is_set()
            self.update(job.id, status=JobStatus.failed if timed_out else JobStatus.cancelled,
                        stage="cancelled", stage_label="Timed out" if timed_out else "Cancelled",
                        error=_fail("timeout", f"Processing exceeded {JOB_TIMEOUT_S}s") if timed_out else None,
                        finished_at=time.time())
        except ImageValidationError as e:
            self._failed(job, e.code, str(e))
        except FileNotFoundError as e:
            self._failed(job, "missing_weights", str(e))
        except GpuLost as e:
            # the app restarts the engine and tries this photo once more
            self.gpu_lost = str(e) or "The GPU stopped responding"
            log.error("Job %s: the GPU was lost: %s", job.id, e)
            self._failed(job, "gpu_unavailable",
                         "The enhancer stopped working on this PC's hardware. It will start again in a safer mode.")
        except GpuOutOfMemory as e:
            self._failed(job, "gpu_out_of_memory", f"{e}. Try a smaller scale.")
        except MemoryError:
            self._failed(job, "out_of_memory", "Not enough memory (RAM) for this image size.")
        except OSError as e:
            code = "insufficient_disk_space" if getattr(e, "errno", None) == 28 else "io_error"
            self._failed(job, code, str(e))
        except Exception as e:  # noqa: BLE001
            log.exception("Job %s failed", job.id)
            self._failed(job, "processing_failed", f"{type(e).__name__}: {e}")
        finally:
            if not png_started:
                job.png_ready.set()
            self.touch()

    def _write_png(self, job: Job, rgb: np.ndarray, alpha: np.ndarray | None) -> None:
        try:
            t0 = time.perf_counter()
            path = job.output_dir / "result.png"
            save_png(path, rgb, alpha, PNG_COMPRESSION)
            job.files["png"] = "result.png"
            if job.result is not None:
                job.result.setdefault("file_sizes", {})["png"] = path.stat().st_size
            log.info("PNG for %s written in %.1fs", job.id, time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001 - e.g. the job was deleted meanwhile
            log.warning("PNG write for %s failed: %s", job.id, e)
        finally:
            job.png_ready.set()

    def _failed(self, job: Job, code: str, message: str) -> None:
        log.warning("Job %s failed [%s]: %s", job.id, code, message)
        self.update(job.id, status=JobStatus.failed, stage="failed", stage_label="Failed",
                    error=_fail(code, message), finished_at=time.time())
        shutil.rmtree(job.output_dir, ignore_errors=True)
