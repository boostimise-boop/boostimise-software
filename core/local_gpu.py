"""This PC's GPU for the AI Photo Enhancer and Fetch & Enhance. The local enhancement engine (the
``engine`` package) runs as its own process, ``Boostimise.exe --engine``. This module downloads its
AI models, starts and watches it, and tells the enhancer whether it can take photos right now.

Photos are enhanced only here - there is no online enhancement server. tools/photo_enhancer/api.py
asks ``base()`` before each new photo: while the engine is ready the photo goes to it; while it is
getting ready (looking at the GPU, downloading the models, starting) photos wait; ``problem()``
says why none can be enhanced at all (no usable graphics card, the GPU failed, the download
failed). The daily quota is reserved and finished in Supabase as before.

States (``LocalGpu.state``):
  unknown       not looked at yet
  no_gpu        no graphics card that DirectX 12 can use
  needs_models  the AI models (one ZIP, ~550 MB) are not downloaded yet; use() - the first photo
                enhanced - starts the download
  downloading   downloading, then checking and unpacking them (``progress``, ``stage``)
  starting      the engine is starting (the first time on a GPU it tests every model on it)
  ready         photos are enhanced on this PC
  unavailable   this PC's GPU can't be used now (``reason``): photos can't be enhanced
  failed        the model download failed (``reason``); the next use() continues it

Every start gets a free port and a new random access token. The engine ends with the app (a
Windows job object; the engine also watches the app's process) and is started again if it stops
by itself (at most RESTARTS times within RESTART_WINDOW_S).
"""
from __future__ import annotations

import ctypes
import http.client
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from ctypes import wintypes
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QCoreApplication, QObject, QSettings, QTimer, Signal

from core import net
from core.paths import FROZEN, ROOT

log = logging.getLogger("allinone.local_gpu")

START_TIMEOUT_S = 120          # starting, and no answer for this long: it hangs
START_CAP_S = 1800             # the first start compiles and tests every model: minutes on a slow GPU
STARTING_POLL_MS = 500
WATCH_MS = 10_000              # while it runs: still there, still able to use the GPU?
WATCH_MISSES = 3               # health checks unanswered in a row while it does no work: it is stuck
# An engine that does not answer but uses the processor is working, not stuck: making an AI model's
# session holds Python's lock (engine/runtime.py), and nothing in the engine answers until it is made.
BUSY_CPU_S = 0.5               # processor time used since the previous check that counts as working
BUSY_LIMIT_S = 300             # no answer for this long is stuck all the same
PORT_TRIES = 4                 # the port was taken between choosing it and the engine opening it
RESTARTS = 3                   # started again after stopping by itself, at most this often ...
RESTART_WINDOW_S = 600         # ... within this long (seconds); more often, it is given up. The second stop
                               # within the window blames the graphics adapter it ran on: the next start uses another
MAX_FALLBACKS = 6              # the engine says its backend failed and another is left (engine/gpu.py): started again,
                               # at most this often (an adapter's two safer levels, the adapter, the next adapter's
                               # levels, the next adapter, the processor)
EXIT_PORT_IN_USE = 3           # engine/server.py
DOWNLOAD_TRIES = 4             # an interrupted download continues where it stopped
DOWNLOAD_PAUSE_S = (3, 10, 30)
RETRY_FAILED_AFTER_S = 60      # a failed download is tried again by use() after this long
UNPACKED_FACTOR = 1.1          # the unpacked models are about as big as the ZIP
DISK_MARGIN = 300 << 20


class _Interrupted(Exception):
    """The download stopped part way (network): it continues from there."""


# ---- the controller ------------------------------------------------------------------------
class LocalGpu(QObject):
    changed = Signal()   # state, reason or download progress changed (UI thread)

    def __init__(self):
        super().__init__()
        from engine import models  # no third-party imports

        self.models = models
        models.ENGINE_DIR.mkdir(parents=True, exist_ok=True)
        self.prefs = QSettings(str(models.ENGINE_DIR / "settings.ini"), QSettings.IniFormat)
        self.state = "unknown"
        self.reason = ""
        self.gpu_name = ""
        self.stage = "download"                     # while downloading: download | check
        self.progress = (0, models.PACK_SIZE)       # bytes downloaded, total
        self.eta_s: float | None = None
        self._has_gpu: bool | None = None
        self._installed = False
        self._probing = False
        self._wanted = False          # use() was called: download the models when they are missing
        self._proc: subprocess.Popen | None = None
        self._job = None              # Windows job object: its processes end when the app ends
        self._pending: str | None = None    # address of the engine being started
        self._address: str | None = None    # address of the running engine (also for its finished photos)
        self._ready = False
        self._started = 0.0
        self._port_tries = 0
        self._restarts: list[float] = []   # when it stopped by itself and was started again
        self._fallbacks = 0                # times it was started again on another backend
        self.on_cpu = False                # the engine runs on the processor (the last resort: slower)
        self.cpu_note = ""                 # why: "<adapter> stopped responding (error 887A0005)" (engine/gpu.py bad_info)
        self._misses = 0
        self._checking = False
        self._engine_pid: int | None = None   # the engine's own process (from its health answer)
        self._cpu_seen: float | None = None   # its processor time at the previous check
        self._answered_at = 0.0               # when it last answered
        self._cancel: threading.Event | None = None   # the running download
        self._failed_at = 0.0
        self._last_progress = 0.0
        self._speed_from: tuple[float, int] | None = None
        self._timer = QTimer(self, timeout=self._tick)
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.shutdown)

    # ---- settings --------------------------------------------------------------------------
    @property
    def supported(self) -> bool:
        return sys.platform == "win32"

    @property
    def enabled(self) -> bool:
        """Photos are enhanced only on this PC's GPU: there is no switch to turn it off."""
        return self.supported

    # ---- what the enhancer asks (any thread) -------------------------------------------------
    def base(self) -> str | None:
        """Where a new photo goes: the engine while it is ready, else None (photos wait)."""
        return self._address if self._ready else None

    def problem(self) -> str | None:
        """Why photos can't be enhanced now and won't be without the user doing something (None:
        the GPU is ready, or getting ready - starting, downloading its models - and photos wait)."""
        st = self.state
        if not self.supported:
            return "Photo enhancement needs Windows."
        if st == "no_gpu":
            return "The enhancer can't run on this PC."
        if st == "unavailable":
            return f"The enhancer can't run right now: {self.reason or 'it stopped'}"
        if st == "failed":
            return f"The necessary files could not be downloaded: {self.reason or 'the download stopped'}"
        if st == "needs_models" and not self._wanted:
            return "The necessary files are not downloaded."
        return None

    def address(self) -> str | None:
        """The running engine, for the photos it has already taken (None when it is not running)."""
        return self._address

    def report_down(self, why: str):
        """The engine did not answer, or said it can't use the GPU: no new photos go to it until
        it says it is fine again."""
        if self._ready:
            log.warning("This PC's GPU stops taking photos: %s", why)
        self._ready = False
        net.ui(self._check_now)

    # ---- the enhancer's hooks (UI thread) ------------------------------------------------------
    def warm(self):
        """The enhancer is open: start the engine if its models are here."""
        self._probe_then_advance()

    def use(self):
        """A photo is being enhanced: like warm(), and the first time also download the models."""
        self._wanted = True
        self._probe_then_advance()

    def download(self):
        """"Download now", or "Try again" after a failed download."""
        self._wanted, self._failed_at = True, 0.0
        if self.state == "failed":
            self._set("unknown")
        self._probe_then_advance()

    def retry(self):
        """"Try again" after the GPU was unavailable or the download failed."""
        self._restarts, self._failed_at, self._fallbacks = [], 0.0, 0
        try:
            from engine import gpu
            gpu.clear_bad()                # every adapter is tried again from the best one
        except Exception:  # noqa: BLE001
            pass
        if self.state == "unavailable":
            self._stop_process()
        if self.state in ("unavailable", "failed"):
            self._set("unknown")
        self._wanted = True
        self._has_gpu = None
        self._probe_then_advance()

    def try_faster(self):
        """"Try faster mode again" (shown while the engine runs on the processor): the adapters that failed are
        forgotten and the engine starts again on the best one. A photo in progress is enhanced again."""
        self._restarts, self._fallbacks = [], 0
        try:
            from engine import gpu
            gpu.clear_bad()
        except Exception:  # noqa: BLE001
            pass
        self._stop_process()
        self.on_cpu, self.cpu_note = False, ""
        self._set("unknown")
        self._wanted = True
        self._has_gpu = None
        self._probe_then_advance()

    def details_text(self) -> str:
        """A short report for the person at this PC and whoever helps: the hardware found, why the enhancer is not
        in its fastest mode, and the warnings of the engine's recent starts (the log, without its routine lines)."""
        import platform
        from datetime import datetime

        from core import theme
        from engine import gpu

        def plain(line: str) -> str:                     # the report speaks of "adapter", like the rest of the app
            return re.sub(r"\bGPUs?\b", "adapter", line.rstrip())[:240]

        lines = [f"{theme.APP_NAME} {theme.APP_VERSION} - {platform.platform()} - {datetime.now():%Y-%m-%d %H:%M}",
                 f"Now: {self.state}, running on {self.gpu_name or 'nothing yet'}"
                 + (" (the processor: compatibility mode)" if self.on_cpu else ""), ""]
        if self.reason:
            lines += [f"Message: {self.reason}", ""]
        adapters = gpu.list_adapters()
        lines.append("Graphics hardware found:" if adapters else "Graphics hardware found: none")
        lines += [f"  {a.index}: {a.name} - driver {a.driver or '?'} - {a.dedicated_mb} MB own memory, "
                  f"{a.shared_mb} MB shared" for a in adapters]
        bad = gpu.bad_info()
        if bad:
            lines += ["", "Left alone for now (the enhancer tried it and it failed):"]
            lines += [f"  {b['adapter']} {b['why'] or 'could not be used'}" for b in bad]
        lines += ["", "Recent warnings of the enhancer (engine.log):"]
        lines += [f"  {plain(x)}" for x in self._log_warnings()] or ["  none"]
        crash = self.models.ENGINE_DIR / "engine-crash.log"
        try:
            tail = crash.read_text(encoding="utf-8", errors="replace").splitlines()[-24:]
        except OSError:
            tail = []
        if any(x.strip() for x in tail):
            lines += ["", "Last crash (engine-crash.log):"] + [f"  {plain(x)}" for x in tail if x.strip()]
        return "\n".join(lines) + "\n"

    def _log_warnings(self, limit: int = 50) -> list[str]:
        """The warnings and errors of the engine's log (with the lines of a traceback), the start and the end of each
        start of the engine; the last ``limit`` lines."""
        try:
            with open(self.models.ENGINE_DIR / "engine.log", "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 600_000))
                text = f.read().decode("utf-8", errors="replace")
        except OSError:
            return []
        keep: list[str] = []
        trace = 0
        for line in text.splitlines():
            if re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ ", line):
                trace = 0
                level = line.split(" ", 3)[2]
                if (level in ("WARNING", "ERROR", "CRITICAL") or "Backend:" in line or "Engine ready" in line
                        or "starting on 127.0.0.1" in line):
                    keep.append(line[11:])            # without the date
                    trace = 12 if level in ("ERROR", "CRITICAL") else 0
            elif trace:
                keep.append(line)
                trace -= 1
        return keep[-limit:]

    def open_details(self) -> None:
        """"Details": writes the report next to the engine's log and opens it (Notepad)."""
        path = self.models.ENGINE_DIR / "details.txt"
        try:
            path.write_text(self.details_text(), encoding="utf-8")
            os.startfile(str(path))                      # noqa: S606 - the user's own text editor
        except (OSError, AttributeError) as e:
            log.warning("Could not show the details: %s", e)

    @staticmethod
    def _faster_mode_note() -> str:
        """Why the engine is on the processor although this PC has a graphics adapter (empty: it has none, or no
        adapter failed)."""
        try:
            from engine import gpu

            info = gpu.bad_info()
        except Exception:  # noqa: BLE001
            return ""
        if not info:
            return ""
        return f"{clean_name(info[0]['adapter'])} {info[0]['why'] or 'could not be used'}"

    def cancel_download(self):
        if self._cancel is not None:
            self._cancel.set()

    def shutdown(self):
        """The app is closing."""
        self.cancel_download()
        self._stop_process()

    # ---- state -------------------------------------------------------------------------------
    def _set(self, state: str, reason: str = ""):
        if (state, reason) != (self.state, self.reason):
            if state in ("unavailable", "failed", "no_gpu") and reason:
                log.info("This PC's GPU: %s (%s)", state, reason)
            self.state, self.reason = state, reason
        self.changed.emit()

    def _probe_then_advance(self):
        """Look for a graphics card and the models (once each, off the UI thread), then advance."""
        if self._probing:
            return
        if self._has_gpu is not None and (self._installed or self._cancel is not None):
            self._advance()
            return
        self._probing = True

        def probe():
            from engine.gpu import best_adapter
            try:
                adapter = best_adapter()
            except Exception as e:  # noqa: BLE001 - no DXGI: treated as no graphics card
                log.warning("Could not list the graphics cards: %s", e)
                from engine.gpu import cpu_adapter
                adapter = cpu_adapter()
            return adapter, self.models.installed()

        def done(res):
            self._probing = False
            adapter, installed = res
            self._has_gpu = adapter is not None
            if adapter is not None:
                self.gpu_name = clean_name(adapter.name)
            self._installed = installed
            self._advance()

        def failed(e):
            log.warning("Could not check this PC's GPU: %s", e)
            done((None, False))

        if not self.supported:
            self._has_gpu = False
            self._advance()
            return
        net.run_bg(probe, done, failed)

    def _advance(self):
        """The next step towards "ready"."""
        if not self.enabled:
            self._set("off")
            return
        if not self._has_gpu:
            self._set("no_gpu", "The enhancer can't run on this PC.")
            return
        if self._proc is not None:
            if self._ready or self.state == "starting":
                return
            if self.state != "unavailable":       # turned on again while it kept running
                self._check_now()
            return
        if self._cancel is not None or self.state == "unavailable":
            return
        if not self._installed:
            if self.state == "failed" and time.monotonic() - self._failed_at < RETRY_FAILED_AFTER_S:
                return                    # not again right away (and not on every page visit)
            if self._wanted:
                self._start_download()
            else:
                self._set("needs_models")
            return
        self._start_process()

    # ---- the engine process --------------------------------------------------------------------
    def _start_process(self):
        if self._proc is not None:
            return
        port = free_port()
        token = secrets.token_urlsafe(24)
        cmd = ([sys.executable] if FROZEN else [sys.executable, str(ROOT / "app.py")]) + [
            "--engine", "--port", str(port), "--parent-pid", str(os.getpid())]
        env = {**os.environ, "BOOSTIMISE_ENGINE_TOKEN": token}
        try:
            proc = subprocess.Popen(cmd, env=env, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as e:
            log.error("Could not start the engine: %s", e)
            self._set("unavailable", f"The enhancement engine could not start ({e}).")
            return
        if self._job is None:
            self._job = new_kill_job()
        tie_to_job(self._job, proc)
        self._proc, self._pending, self._address, self._ready = proc, f"http://127.0.0.1:{port}/{token}", None, False
        self._started, self._misses, self._checking = time.monotonic(), 0, False
        self._engine_pid, self._cpu_seen, self._answered_at = None, None, time.monotonic()
        log.info("Engine started (pid %d, port %d)", proc.pid, port)
        self._set("starting")
        self._timer.start(STARTING_POLL_MS)

    def _stop_process(self):
        proc, self._proc = self._proc, None
        self._timer.stop()
        self._pending = self._address = None
        self._ready = self._checking = False
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(3)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _tick(self):
        proc = self._proc
        if proc is None:
            self._timer.stop()
            return
        code = proc.poll()
        if code is not None:
            self._on_exit(code)
            return
        now = time.monotonic()
        if self.state == "starting" and ((now - self._answered_at > START_TIMEOUT_S and not self._busy())
                                         or now - self._started > START_CAP_S):
            log.warning("The engine did not get ready (%.0f s, last answer %.0f s ago)", now - self._started,
                        now - self._answered_at)
            self._stop_process()
            self._restart_or_give_up("The enhancer took too long to get ready.", blame_now=True)
            return
        self._check_now()

    def _check_now(self):
        """Ask the engine how it is (its answer comes to _on_health)."""
        proc = self._proc
        if proc is None or self._checking:
            return
        if proc.poll() is not None:
            self._on_exit(proc.returncode)
            return
        addr = self._pending or self._address
        self._checking = True
        net.run_bg(lambda: net.get_json(f"{addr}/api/health", timeout=5),
                   lambda h: self._on_health(addr, h), lambda e: self._on_health(addr, None))

    def _on_health(self, addr: str | None, h: dict | None):
        self._checking = False
        if self._proc is None or addr != (self._pending or self._address):
            return  # stopped (or started again) meanwhile
        if h is None:
            if self.state != "starting" and not self._busy():
                self._misses += 1
                if self._misses >= WATCH_MISSES:
                    log.warning("The engine stopped answering")
                    self._stop_process()
                    self._restart_or_give_up("This PC's enhancement engine stopped answering.", blame_now=True)
            return
        self._misses = 0
        self._answered_at = time.monotonic()
        if isinstance(h.get("pid"), int):
            self._engine_pid = h["pid"]
        self._cpu_seen = process_cpu_seconds(self._engine_pid)
        status = h.get("status")
        if status == "ok":
            first = self._address is None
            self._address, self._pending = addr, None
            self.gpu_name = clean_name(h.get("gpu") or "") or self.gpu_name
            self.on_cpu = h.get("device") == "cpu"
            self.cpu_note = self._faster_mode_note() if self.on_cpu else ""
            if first:
                self._port_tries = 0
                log.info("Engine ready on %s (%.1f s)", self.gpu_name, time.monotonic() - self._started)
                self._timer.start(WATCH_MS)
            if self.enabled and not self._ready:
                self._ready = True
                self._set("ready")
        elif status == "unavailable":
            self._ready = False
            reason = h.get("reason") or "The enhancer can't be used on this PC."
            if h.get("retry") and self.enabled and self._fallbacks < MAX_FALLBACKS:
                self._fallbacks += 1
                log.warning("The engine's backend failed (%s): starting it again in a safer mode (%d of %d)",
                            reason, self._fallbacks, MAX_FALLBACKS)
                self._stop_process()
                self._start_process()
                return
            if self._address is None:
                self._stop_process()          # it never took a photo: nothing to keep it for
            elif not self._timer.isActive():
                self._timer.start(WATCH_MS)   # still serves the photos it made
            if not self.enabled:
                return                        # "off" stays what the user sees
            if reason.startswith("The necessary files are not downloaded"):
                self._installed = False
                self._set("needs_models")
            else:
                self._set("unavailable", reason)
        elif status == "starting" and self.state == "starting" and (h.get("reason") or "") != self.reason:
            self.reason = h.get("reason") or ""   # e.g. preparing the AI models, the first time
            self.changed.emit()
        # "starting": asked again on the next tick

    def _busy(self) -> bool:
        """The engine did not answer but used the processor since the previous check: it is working
        (see BUSY_CPU_S), unless it has been silent for longer than BUSY_LIMIT_S."""
        silent = time.monotonic() - self._answered_at
        cpu = process_cpu_seconds(self._engine_pid)
        used = None if cpu is None or self._cpu_seen is None else cpu - self._cpu_seen
        if cpu is not None:
            self._cpu_seen = cpu
        if used is None or used < BUSY_CPU_S or silent > BUSY_LIMIT_S:
            return False
        log.info("The engine is busy: no answer for %.0f s, %.1f s of processor time since the last check",
                 silent, used)
        return True

    def _on_exit(self, code: int):
        self._timer.stop()
        self._proc = None
        self._pending = self._address = None
        self._ready = self._checking = False
        if code == EXIT_PORT_IN_USE and self._port_tries < PORT_TRIES:
            self._port_tries += 1
            log.info("The engine's port was taken: another port")
            self._start_process()
            return
        shown = f"{code & 0xFFFFFFFF:#x}" if code < 0 or code > 255 else str(code)
        log.warning("The engine stopped by itself (exit code %s)", shown)
        self._restart_or_give_up(f"This PC's enhancement engine stopped (exit code {shown}).")

    def _restart_or_give_up(self, reason: str, blame_now: bool = False):
        """The engine stopped by itself / hung. It is started again; when that is not the first time within
        RESTART_WINDOW_S (or it hung), the graphics adapter it ran on is not used for a while (``gpu.mark_bad``):
        a crash inside the driver or ONNX Runtime would only happen again, the next start takes another adapter,
        in the end the processor."""
        if not self.enabled:
            self._set("off")
            return
        now = time.monotonic()
        self._restarts = [t for t in self._restarts if now - t < RESTART_WINDOW_S]
        if blame_now or self._restarts:
            self._blame_backend(reason)
        if len(self._restarts) < RESTARTS:
            self._restarts.append(now)
            self._start_process()
        else:
            self._set("unavailable", reason)

    @staticmethod
    def _blame_backend(reason: str):
        try:
            from engine import gpu

            adapter = gpu.best_adapter()               # the one the engine chose: the same call, the same state
            if not adapter.cpu:
                log.warning("%s: %s is not used for a while", reason, adapter.name)
                gpu.mark_bad(adapter, gpu.describe_failure(reason))
        except Exception:  # noqa: BLE001 - never worse than not blaming it
            log.exception("Could not note which adapter failed")

    # ---- the models --------------------------------------------------------------------------
    def _start_download(self):
        if self._cancel is not None:
            return
        cancel = threading.Event()
        self._cancel = cancel
        self.stage, self.eta_s, self._speed_from = "download", None, None
        self.progress = (0, self.models.PACK_SIZE)
        self._set("downloading")
        net.run_bg(lambda: self._download(cancel), self._on_downloaded, self._on_download_failed)

    def _download(self, cancel: threading.Event):
        """Download, check and unpack the model pack (worker thread)."""
        from core import config

        m = self.models
        url = m.pack_url(config.engine_models_url())
        folder = m.ENGINE_DIR / "download"
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / (m.PACK_NAME + ".part")
        have = part.stat().st_size if part.is_file() else 0
        if have > m.PACK_SIZE:
            part.unlink()
            have = 0
        need = (m.PACK_SIZE - have) + int(m.PACK_SIZE * UNPACKED_FACTOR) + DISK_MARGIN
        free = shutil.disk_usage(folder).free
        if free < need:
            raise m.PackError(f"Not enough free disk space for the necessary files: {need / 1e9:.1f} GB is needed on "
                              f"{folder.anchor or folder}, {free / 1e9:.1f} GB is free.")
        log.info("Downloading the AI models from %s (%d of %d bytes here already)", url, have, m.PACK_SIZE)
        for attempt in range(DOWNLOAD_TRIES):
            try:
                fetch(url, part, m.PACK_SIZE, cancel, self._on_bytes)
                break
            except _Interrupted as e:
                if attempt == DOWNLOAD_TRIES - 1:
                    raise m.PackError(f"The AI model download keeps stopping ({e}). Check the internet "
                                      "connection; it continues where it stopped.") from None
                log.info("Download interrupted (%s): continuing", e)
                if cancel.wait(DOWNLOAD_PAUSE_S[min(attempt, len(DOWNLOAD_PAUSE_S) - 1)]):
                    raise net.Cancelled() from None
        if cancel.is_set():
            raise net.Cancelled()
        net.ui(lambda: self._on_stage("check"))
        try:
            m.install_zip(part)
        except m.PackError:
            part.unlink(missing_ok=True)   # damaged: the next try downloads it again
            raise
        part.unlink(missing_ok=True)
        log.info("AI models installed in %s", m.MODELS_DIR)

    def _on_bytes(self, done: int):
        """Download progress (worker thread): at most a few UI updates a second."""
        now = time.monotonic()
        if self._speed_from is None:
            self._speed_from = (now, done)
        total = self.models.PACK_SIZE
        if now - self._last_progress < 0.25 and done < total:
            return
        self._last_progress = now
        t0, b0 = self._speed_from
        eta = None
        if now - t0 >= 3 and done > b0:
            eta = (total - done) / ((done - b0) / (now - t0))
        net.ui(lambda: self._on_progress(done, eta))

    def _on_progress(self, done: int, eta: float | None):
        if self.state == "downloading":
            self.progress, self.eta_s = (done, self.models.PACK_SIZE), eta
            self.changed.emit()

    def _on_stage(self, stage: str):
        if self.state == "downloading":
            self.stage, self.eta_s = stage, None
            self.progress = (self.models.PACK_SIZE, self.models.PACK_SIZE)
            self.changed.emit()

    def _on_downloaded(self, _):
        self._cancel = None
        self._installed = self.models.installed()
        if not self._installed:
            self._on_download_failed(self.models.PackError("The necessary files could not be unpacked."))
            return
        self._set("unknown")
        self._advance()

    def _on_download_failed(self, e: BaseException):
        self._cancel = None
        if isinstance(e, net.Cancelled):
            log.info("Model download stopped")
            self._wanted = False          # stopped by the user: not started again by itself
            self._set("needs_models")
            return
        reason = getattr(e, "message", None) or str(e) or type(e).__name__
        log.warning("Model download failed: %s", reason)
        self._failed_at = time.monotonic()
        self._set("failed", reason)


# ---- downloading -------------------------------------------------------------------------------
def fetch(url: str, part: Path, size: int, cancel: threading.Event, on_bytes: Callable[[int], None]) -> None:
    """Download ``url`` into ``part``, continuing after what is there already (HTTP Range). Follows
    redirects (a GitHub release download is one), uses the system's proxy settings."""
    have = part.stat().st_size if part.is_file() else 0
    if have >= size:
        return
    headers = {"User-Agent": net.USER_AGENT, "Accept": "*/*"}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30,
                                    context=net.ssl_context())
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:
            return                      # nothing after what we have: the check decides
        if e.code in (404, 410):
            raise PackMissing(f"The necessary files are not available for download yet (HTTP {e.code}).") from None
        if e.code >= 500 or e.code in (408, 429):
            raise _Interrupted(f"HTTP {e.code}") from None
        raise PackMissing(f"The AI model download was refused (HTTP {e.code}).") from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        raise _Interrupted(str(getattr(e, "reason", None) or e) or type(e).__name__) from None
    with resp:
        status = getattr(resp, "status", None) or 200
        if have and status != 206:
            have = 0                    # the whole file came: start over
        done = have
        try:
            with open(part, "ab" if have else "wb") as f:
                while True:
                    if cancel.is_set():
                        raise net.Cancelled()
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if done > size:
                        raise PackMissing("The file at the download address is not the AI model pack "
                                          "this version of Boostimise needs.")
                    on_bytes(done)
        except (OSError, http.client.HTTPException) as e:
            if isinstance(e, OSError) and getattr(e, "errno", None) == 28:
                raise PackMissing("The disk is full: the necessary files could not be saved.") from None
            raise _Interrupted(str(e) or type(e).__name__) from None
    if done < size:
        raise _Interrupted(f"the connection closed after {done} of {size} bytes")


class PackMissing(RuntimeError):
    """The model pack can't be downloaded from there (not there, refused, no room)."""

    @property
    def message(self) -> str:
        return str(self)


# ---- Windows helpers -------------------------------------------------------------------------------
def clean_name(name: str) -> str:
    """"Intel(R) Arc(TM) Graphics" -> "Intel Arc Graphics"."""
    return re.sub(r"\s+", " ", re.sub(r"\((?:R|TM|C)\)|Â®|â„¢", "", name or "", flags=re.I)).strip()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                  "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


_KILL_ON_JOB_CLOSE = 0x2000
_EXTENDED_LIMIT_INFORMATION = 9
_QUERY_LIMITED_INFORMATION = 0x1000
_k32 = None


def _kernel32():
    global _k32
    if _k32 is None:
        k = ctypes.WinDLL("kernel32", use_last_error=True)   # its own copy: argtypes set here stay here
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.OpenProcess.restype = wintypes.HANDLE
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        _k32 = k
    return _k32


def new_kill_job():
    """A job object whose processes are ended when the app ends, however it ends (the job's only
    handle is the app's, and Windows closes it then)."""
    if sys.platform != "win32":
        return None
    k = _kernel32()
    job = k.CreateJobObjectW(None, None)
    if not job:
        log.warning("CreateJobObject failed (error %d)", ctypes.get_last_error())
        return None
    info = _ExtendedLimits()
    info.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
    if not k.SetInformationJobObject(job, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)):
        log.warning("SetInformationJobObject failed (error %d)", ctypes.get_last_error())
        k.CloseHandle(job)
        return None
    return job


def tie_to_job(job, proc: subprocess.Popen) -> None:
    if not job:
        return
    if not _kernel32().AssignProcessToJobObject(job, int(proc._handle)):
        # the engine still ends with the app: it watches the app's process itself
        log.warning("AssignProcessToJobObject failed (error %d)", ctypes.get_last_error())


def process_cpu_seconds(pid: int | None) -> float | None:
    """Processor time (user + kernel) process ``pid`` has used so far; None if it can't be read."""
    if not pid or sys.platform != "win32":
        return None
    k = _kernel32()
    h = k.OpenProcess(_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]   # creation, exit, kernel, user
        if not k.GetProcessTimes(h, *(ctypes.byref(t) for t in times)):
            return None
        return sum((t.dwHighDateTime << 32 | t.dwLowDateTime) for t in times[2:]) / 1e7
    finally:
        k.CloseHandle(h)


# ---- the app's one LocalGpu -------------------------------------------------------------------------
_gpu: LocalGpu | None = None


def get() -> LocalGpu:
    """The controller (made on first use, on the UI thread)."""
    global _gpu
    if _gpu is None:
        _gpu = LocalGpu()
    return _gpu


def base() -> str | None:
    """Where a new photo goes (None: not ready, the photo waits). Any thread; never makes the controller."""
    g = _gpu
    return g.base() if g is not None else None


def problem() -> str | None:
    """Why photos can't be enhanced at all now (None: ready or getting ready). Any thread."""
    g = _gpu
    return g.problem() if g is not None else None


def address() -> str | None:
    """The running engine, for photos it took. Any thread."""
    g = _gpu
    return g.address() if g is not None else None


def report_down(why: str) -> None:
    g = _gpu
    if g is not None:
        g.report_down(why)
