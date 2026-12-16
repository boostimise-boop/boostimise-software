"""The Boostimise enhancement server (boostimise-backend), where every photo is enhanced - the same
API the website uses. Nothing is enhanced on this PC and nothing extra is downloaded.

Its address is app_settings.api_base in Supabase (changed there, every app follows), else
DEFAULT_API_BASE; BOOSTIMISE_API_BASE overrides both (for testing). This object knows whether the
server answers: photos wait while that is being checked, and fail with the reason while it doesn't
(it keeps being checked, so the next try works once the server is back).

States: unknown / starting (checking) -> ready | unavailable.
"""
from __future__ import annotations

import logging
import os
import shutil
import threading

from PySide6.QtCore import QObject, QTimer, Signal

from core import net, supabase
from core.paths import DATA_DIR, FROZEN

log = logging.getLogger("allinone.server")

DEFAULT_API_BASE = "https://bmapi.boostimise.com"
RECHECK_MS = 15_000     # while it can't be reached
BUSY_RECHECK_MS = 3_000  # while the server itself is still getting ready
UNREACHABLE = "The enhancement server can't be reached. Check your internet connection and try again."
NOT_READY = "The enhancement server can't take photos right now. Please try again in a few minutes."


def api_base() -> str:
    """Where the server is. Blocking."""
    if os.environ.get("BOOSTIMISE_API_BASE"):
        return os.environ["BOOSTIMISE_API_BASE"].rstrip("/")
    try:
        rows = supabase.select("app_settings", "select=api_base&id=eq.1")
        url = ((rows[0].get("api_base") if rows else None) or "").strip().rstrip("/")
    except Exception:  # noqa: BLE001 - offline, or no such column: the built-in address
        url = ""
    # photos are only ever sent over an encrypted connection
    return url if url.startswith("https://") else DEFAULT_API_BASE


def _remove_old_downloads() -> None:
    """Versions before 1.2.0 enhanced on the PC and downloaded ~550 MB for it; an installed app removes
    that. Never when run from source: there the folder belongs to the server's own engine."""
    if FROZEN:
        shutil.rmtree(DATA_DIR / "engine", ignore_errors=True)


class Server(QObject):
    changed = Signal()   # state or reason changed (UI thread)

    def __init__(self):
        super().__init__()
        self.state = "unknown"
        self.reason = ""
        self.url = DEFAULT_API_BASE
        self._checking = False
        self._timer = QTimer(self, singleShot=True, timeout=self.check)
        threading.Thread(target=_remove_old_downloads, daemon=True, name="old-downloads").start()

    def base(self) -> str | None:
        """Where a new photo goes (None: not known to work, the photo waits). Any thread."""
        return self.url if self.state == "ready" else None

    def problem(self) -> str | None:
        """Why photos can't be enhanced now (None: ready or being checked). Any thread."""
        return self.reason if self.state == "unavailable" else None

    def address(self) -> str:
        """The server, for photos it already took. Any thread."""
        return self.url

    def use(self):
        """A photo is about to be enhanced: check now rather than at the next retry."""
        if self.state != "ready":
            self.check()

    def retry(self):
        self._set("starting")
        self.check()

    def report_down(self, why: str):
        """A request failed (any thread): find out again whether the server is there."""
        log.warning("Enhancement server: %s", why)
        net.ui(self.retry)

    def check(self):
        if self._checking:
            return
        self._checking = True
        self._timer.stop()
        if self.state == "unknown":
            self._set("starting")

        def work():
            url = api_base()
            return url, net.get_json(f"{url}/api/health", timeout=10)

        def done(res):
            self._checking = False
            self.url, health = res
            status = health.get("status") if isinstance(health, dict) else None
            if status == "ok":
                self._set("ready")
                return
            log.warning("Enhancement server says %s: %s", status, (health or {}).get("reason"))
            if status == "starting":
                self._set("starting")
                self._timer.start(BUSY_RECHECK_MS)
            else:
                self._set("unavailable", NOT_READY)
                self._timer.start(RECHECK_MS)

        def failed(e):
            self._checking = False
            log.warning("Enhancement server can't be reached: %s", e)
            self._set("unavailable", UNREACHABLE)
            self._timer.start(RECHECK_MS)

        net.run_bg(work, done, failed)

    def shutdown(self):
        self._timer.stop()

    def _set(self, state: str, reason: str = ""):
        if (state, reason) != (self.state, self.reason):
            self.state, self.reason = state, reason
            self.changed.emit()


_server: Server | None = None


def get() -> Server:
    """The connection (made on first use, on the UI thread)."""
    global _server
    if _server is None:
        _server = Server()
    return _server


def base() -> str | None:
    return _server.base() if _server is not None else None


def problem() -> str | None:
    return _server.problem() if _server is not None else None


def address() -> str:
    return _server.address() if _server is not None else DEFAULT_API_BASE


def report_down(why: str) -> None:
    if _server is not None:
        _server.report_down(why)
