"""This PC's GPU, where photos are enhanced (core/local_gpu.py): whether it is ready, why photos
wait or can't be enhanced, and the one-time download of the AI models."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from core import local_gpu
from core import webui as W


def _link(key: str, text: str) -> str:
    text = text.replace(" ", "&nbsp;")  # a link never breaks across two lines
    return f'<a href="{key}" style="color:{W.PRIMARY}; text-decoration:none; font-weight:600;">{text}</a>'


def _mb(n: float) -> str:
    return f"{n / 1e6:,.0f} MB"


def _eta(seconds: float | None) -> str:
    if seconds is None:
        return ""
    if seconds < 60:
        return " · less than a minute left"
    if seconds < 3600:
        return f" · about {round(seconds / 60)} min left"
    return f" · about {seconds / 3600:.1f} h left"


class GpuStatus(W.Box):
    """One small card: where the next photo is enhanced, and what this PC's GPU is doing."""

    def __init__(self, parent=None):
        super().__init__(radius=14, bg=W.CARD, border=W.BORDER, padding=(14, 12, 14, 12), spacing=6, parent=parent)
        self.gpu = local_gpu.get()
        self.icon = W.Icon("cpu", W.PRIMARY, 16)
        self.spinner = W.Spinner(16)
        self.title = W.label("", 13, 600, wrap=True)
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.add(W.h_row(self.icon, self.spinner, self.title, spacing=8, stretch_at=2))
        self.detail = W.label("", 12, 400, W.MUTED_FG, wrap=True)
        self.detail.setTextFormat(Qt.RichText)
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.detail.linkActivated.connect(self._on_link)
        self.detail.setContentsMargins(24, 0, 0, 0)
        self.add(self.detail)
        self.bar = W.Bar(4)
        bar_row = W.h_row(self.bar, spacing=0, margins=(24, 2, 0, 0), stretch_at=0)
        self.add(bar_row)
        self.gpu.changed.connect(self.refresh)
        self.refresh()

    def _on_link(self, key: str):
        g = self.gpu
        {"download": g.download, "cancel": g.cancel_download, "retry": g.retry,
         "faster": g.try_faster, "details": g.open_details}.get(key, lambda: None)()

    def refresh(self):
        g = self.gpu
        st = g.state
        name = html.escape(g.gpu_name or "")
        reason = html.escape((g.reason or "")[:1].upper() + (g.reason or "")[1:])
        icon, color, spin, bar = "cpu", W.PRIMARY, False, None
        if st == "ready":
            icon, color = "zap", W.EMERALD
            if g.on_cpu:
                title = "Enhancer ready (compatibility mode)"
                detail = "Photos take longer on this PC · they stay on this PC"
                if g.cpu_note:
                    detail += (f"<br>Faster mode is off: {html.escape(g.cpu_note)} · "
                               f"{_link('faster', 'Try faster mode again')} · {_link('details', 'Details')}")
            else:
                title = "Enhancer ready"
                detail = f"{name + ' · ' if name else ''}photos stay on this PC"
        elif st == "starting":
            spin = True
            title = "Starting the enhancer…"
            detail = (f"{reason} · photos wait until it is ready." if reason
                      else "Photos wait until it is ready.")
        elif st == "downloading" and g.stage == "check":
            spin = True
            title = "Checking the necessary files…"
            detail = "Almost ready."
        elif st == "downloading":
            icon = "download"
            done, total = g.progress
            pct = int(done * 100 / total) if total else 0
            title = "Downloading the necessary files"
            detail = (f"{pct}% · {_mb(done)} of {_mb(total)}{_eta(g.eta_s)} · photos wait until it is done · "
                      f"{_link('cancel', 'Cancel')}")
            bar = done / total if total else 0
        elif st == "needs_models":
            title = "Photos are enhanced on this PC"
            detail = (f"Photos are enhanced after a one-time {_mb(g.models.PACK_SIZE)} download of the necessary "
                      f"files. It starts by itself when you enhance a photo · {_link('download', 'Download now')}")
        elif st == "failed":
            icon, color = "triangle-alert", W.AMBER_600
            title = "The download of the necessary files stopped"
            detail = f"{reason} Photos can't be enhanced until it finishes · {_link('retry', 'Try again')}"
        elif st == "unavailable":
            icon, color = "triangle-alert", W.AMBER_600
            title = "The enhancer can't run right now"
            detail = f"{reason} · {_link('retry', 'Try again')} · {_link('details', 'Details')}"
        elif st == "no_gpu":
            icon, color = "triangle-alert", W.AMBER_600
            title = "The enhancer can't run on this PC"
            detail = ""
        else:  # unknown
            spin = True
            title = "Getting ready…"
            detail = ""
        self.setVisible(g.supported)
        self.icon.set(icon, color)
        self.icon.setVisible(not spin)
        self.spinner.setVisible(spin)
        self.title.setText(title)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        self.bar.setVisible(bar is not None)
        if bar is not None:
            self.bar.set(bar)


class SetupPage(QWidget):
    """First-run screen: the necessary files install first, then the enhancer opens. It stays up until
    this PC's GPU is ready; a failure shows the reason and a Try again button."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gpu = local_gpu.get()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 24, 24, 24)
        lay.addStretch(1)
        card = W.Box(radius=22, bg=W.CARD, border=W.BORDER, padding=(32, 28, 32, 28), spacing=12)
        card.setMaximumWidth(560)
        self.icon = W.Icon("download", W.PRIMARY, 34)
        self.spinner = W.Spinner(30)
        self.title = W.label("", 20, 700, align=Qt.AlignCenter, wrap=True)
        self.step = W.label("", 13, 400, W.MUTED_FG, align=Qt.AlignCenter, wrap=True)
        self.bar = W.Bar(8)
        self.note = W.label("", 12, 400, W.MUTED_FG, align=Qt.AlignCenter, wrap=True)
        self.button = W.Button("Try again", variant="default", size="lg")
        self.button.clicked.connect(self._retry)
        card.add(W.h_row(self.icon, self.spinner, spacing=0, stretch_at=None))
        card.add(self.title)
        card.add(self.step)
        card.add(self.bar)
        card.add(self.note)
        card.add(self.button)
        row = W.h_row(card, spacing=0)
        lay.addLayout(row)
        lay.addStretch(1)
        self.gpu.changed.connect(self.refresh)
        self.refresh()

    def _retry(self):
        g = self.gpu
        (g.retry if g.state in ("failed", "unavailable") else g.download)()

    def refresh(self):
        g = self.gpu
        st = g.state
        spin, bar, button = False, None, False
        note = "One-time setup. Your photos stay on this PC."
        if st == "downloading" and g.stage != "check":
            done, total = g.progress
            pct = int(done * 100 / total) if total else 0
            title = "Installing the necessary files"
            step = f"{pct}% · {_mb(done)} of {_mb(total)}{_eta(g.eta_s)}"
            bar = done / total if total else 0
            note += " Keep the internet on; it continues where it stopped if it is interrupted."
        elif st == "downloading":
            spin, title, step = True, "Checking the necessary files…", "Almost done."
        elif st == "failed":
            title = "The necessary files could not be installed"
            step = (g.reason or "The download stopped.") + " Check the internet connection."
            button = True
        elif st == "unavailable":
            title = "The enhancer could not start"
            step, button = g.reason or "", True
        elif st == "no_gpu":
            title = "This PC can't run the enhancer"
            step = g.reason or ""
            note = ""
        else:   # unknown, needs_models, starting
            spin = True
            title = "Getting the enhancer ready…"
            step = g.reason or "Setting up this tool."
        self.icon.set("triangle-alert" if button or st == "no_gpu" else "download",
                      W.AMBER_600 if button or st == "no_gpu" else W.PRIMARY)
        self.icon.setVisible(not spin)
        self.spinner.setVisible(spin)
        self.title.setText(title)
        self.step.setText(step)
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self.bar.setVisible(bar is not None)
        if bar is not None:
            self.bar.set(bar)
        self.button.setVisible(button)
