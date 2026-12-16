"""One small card: whether the enhancement server is there, and why photos wait (core/server.py)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy

from core import server
from core import webui as W


class ServerStatus(W.Box):
    def __init__(self, parent=None):
        super().__init__(radius=14, bg=W.CARD, border=W.BORDER, padding=(14, 12, 14, 12), spacing=6, parent=parent)
        self.server = server.get()
        self.icon = W.Icon("cloud", W.PRIMARY, 16)
        self.spinner = W.Spinner(16)
        self.title = W.label("", 13, 600, wrap=True)
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.add(W.h_row(self.icon, self.spinner, self.title, spacing=8, stretch_at=2))
        self.detail = W.label("", 12, 400, W.MUTED_FG, wrap=True)
        self.detail.setTextFormat(Qt.RichText)
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.detail.linkActivated.connect(lambda _: self.server.retry())
        self.detail.setContentsMargins(24, 0, 0, 0)
        self.add(self.detail)
        self.server.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        s = self.server
        spin = s.state in ("unknown", "starting")
        if s.state == "ready":
            icon, color = "zap", W.EMERALD
            title = "Enhancer ready"
            detail = "Photos are uploaded to the Boostimise server to be enhanced."
        elif s.state == "unavailable":
            icon, color = "triangle-alert", W.AMBER_600
            title = "Photos can't be enhanced right now"
            detail = (f'{s.reason} <a href="retry" style="color:{W.PRIMARY}; text-decoration:none; '
                      'font-weight:600;">Try&nbsp;again</a>')
        else:
            icon, color = "cloud", W.PRIMARY
            title = "Connecting to the server…"
            detail = "Photos wait until it answers."
        self.icon.set(icon, color)
        self.icon.setVisible(not spin)
        self.spinner.setVisible(spin)
        self.title.setText(title)
        self.detail.setText(detail)
