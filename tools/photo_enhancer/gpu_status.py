"""This PC's GPU, where photos are enhanced (core/local_gpu.py): whether it is ready, why photos
wait or can't be enhanced, and the one-time download of the AI models."""
from __future__ import annotations

import html

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy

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
        {"download": g.download, "cancel": g.cancel_download, "retry": g.retry}.get(key, lambda: None)()

    def refresh(self):
        g = self.gpu
        st = g.state
        name = html.escape(g.gpu_name or "")
        reason = html.escape((g.reason or "")[:1].upper() + (g.reason or "")[1:])
        icon, color, spin, bar = "cpu", W.PRIMARY, False, None
        if st == "ready":
            icon, color = "zap", W.EMERALD
            title = "Enhancing on this PC's GPU"
            detail = f"{name + ' · ' if name else ''}photos stay on this PC"
        elif st == "starting":
            spin = True
            title = "Starting this PC's GPU…"
            detail = (f"{reason} · photos wait until it is ready." if reason
                      else "Photos wait until it is ready.")
        elif st == "downloading" and g.stage == "check":
            spin = True
            title = "Checking the AI models…"
            detail = "Almost ready: this PC's GPU starts next."
        elif st == "downloading":
            icon = "download"
            done, total = g.progress
            pct = int(done * 100 / total) if total else 0
            title = "Downloading the AI models for this PC's GPU"
            detail = (f"{pct}% · {_mb(done)} of {_mb(total)}{_eta(g.eta_s)} · photos wait until it is done · "
                      f"{_link('cancel', 'Cancel')}")
            bar = done / total if total else 0
        elif st == "needs_models":
            title = "Photos are enhanced on this PC's GPU"
            detail = (f"{name or 'This PC’s graphics card'} enhances your photos after a one-time "
                      f"{_mb(g.models.PACK_SIZE)} download of the AI models. It starts by itself when you enhance "
                      f"a photo · {_link('download', 'Download now')}")
        elif st == "failed":
            icon, color = "triangle-alert", W.AMBER_600
            title = "The AI model download stopped"
            detail = f"{reason} Photos can't be enhanced until it finishes · {_link('retry', 'Try again')}"
        elif st == "unavailable":
            icon, color = "triangle-alert", W.AMBER_600
            title = "This PC's GPU can't enhance photos right now"
            detail = f"{reason} · {_link('retry', 'Try again')}"
        elif st == "no_gpu":
            icon, color = "triangle-alert", W.AMBER_600
            title = "Photo enhancement needs a graphics card"
            detail = "This PC has no graphics card that can run the AI models (DirectX 12 is needed)."
        else:  # unknown
            spin = True
            title = "Looking at this PC's GPU…"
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
