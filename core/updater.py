"""One-click update: downloads the newer version's setup and runs it. The setup closes this program,
installs over it and starts it again.

The link comes from the admin panel (core/guard.py). Only a setup from Boostimise's own GitHub
releases or website is run; any other link opens in the browser instead.
"""
from __future__ import annotations

import logging
import os
import shutil
import urllib.parse
import urllib.request

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication

from core import net
from core import webui as W
from core.paths import DATA_DIR, FROZEN

log = logging.getLogger("allinone.updater")

FOLDER = DATA_DIR / "updates"


def trusted(url: str) -> bool:
    """A Windows setup from our own releases or website, over HTTPS."""
    p = urllib.parse.urlsplit(url or "")
    if p.scheme != "https" or not p.path.lower().endswith(".exe") or ".." in urllib.parse.unquote(p.path):
        return False
    if p.netloc == "github.com":
        return p.path.startswith("/boostimise-boop/")
    return p.netloc in ("boostimise.com", "www.boostimise.com")


def download(url: str, on_percent=None):
    """Saves the setup; returns its path. Blocking."""
    shutil.rmtree(FOLDER, ignore_errors=True)  # earlier updates
    FOLDER.mkdir(parents=True, exist_ok=True)
    target = FOLDER / "Boostimise-Setup.exe"
    part = target.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": net.USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as resp, open(part, "wb") as f:  # follows redirects
        total = int(resp.headers.get("Content-Length") or 0)
        done = shown = 0
        while chunk := resp.read(256 * 1024):
            f.write(chunk)
            done += len(chunk)
            percent = done * 100 // total if total else 0
            if on_percent and percent != shown:
                shown = percent
                on_percent(percent)
    if total and done != total:
        raise OSError("the download was cut off")
    os.replace(part, target)
    return target


class Updater(QObject):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.busy = False
        self.percent = 0

    def label(self, idle: str) -> str:
        return f"Downloading update… {self.percent}%" if self.busy else idle

    def start(self, url: str):
        if self.busy or not url:
            return
        if not (FROZEN and trusted(url)):
            QDesktopServices.openUrl(QUrl(url))
            return
        self.busy, self.percent = True, 0
        self.changed.emit()

        def progress(percent):
            def show():
                self.percent = percent
                self.changed.emit()

            net.ui(show)

        def done(path):
            try:
                os.startfile(path, arguments="/SILENT /NORESTART")
            except OSError as e:  # Windows refused to start it
                failed(e)
                return
            QApplication.quit()

        def failed(e):
            log.warning("update failed: %s", e)
            self.busy = False
            self.changed.emit()
            W.toast.error("The update could not be installed. It opens in your browser instead.")
            QDesktopServices.openUrl(QUrl(url))

        net.run_bg(lambda: download(url, progress), done, failed)


_updater: Updater | None = None


def get() -> Updater:
    global _updater
    if _updater is None:
        _updater = Updater()
    return _updater
