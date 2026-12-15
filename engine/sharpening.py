"""Controlled, halo-free sharpening (final polish after super-resolution).

* luminance-only unsharp mask (no colour fringing)
* noise gate: detail below ``threshold`` levels is not amplified
* overshoot clamp: the sharpened value may exceed the local 3x3 min/max of the
  original by at most ``halo_tolerance`` levels, which removes the bright/dark
  halos typical of plain unsharp masking
* optional weight map attenuates sharpening on restored faces
* processed in horizontal strips (bounded RAM for 100 MP outputs)
"""

from __future__ import annotations

import cv2
import numpy as np

from engine.image_utils import run_strips


def sharpen(
    rgb: np.ndarray,
    amount: float,
    radius: float = 1.2,
    threshold: float = 2.0,
    halo_tolerance: float = 3.0,
    protect: list[tuple[int, int, np.ndarray]] | None = None,
    protect_strength: float = 0.75,
) -> np.ndarray:
    """``amount`` 0..~1.5 (UI slider 0..1 is mapped by the pipeline)."""
    if amount <= 0.001:
        return rgb
    h, w = rgb.shape[:2]
    pad = int(np.ceil(radius * 3)) + 2
    kernel = np.ones((3, 3), np.uint8)

    def strip_attenuation(a: int, b: int) -> np.ndarray | None:
        """Per-strip weight map (never a full-size float array)."""
        if not protect:
            return None
        att = None
        for fx, fy, wm in protect:
            hh, ww = wm.shape
            ya, yb = max(a, fy), min(b, fy + hh)
            if yb <= ya:
                continue
            if att is None:
                att = np.ones((b - a, w), np.float32)
            sub = wm[ya - fy: yb - fy, : max(0, min(ww, w - fx))]
            region = att[ya - a: yb - a, fx: fx + sub.shape[1]]
            np.minimum(region, 1.0 - protect_strength * sub, out=region)
        return att

    def process(y0: int, y1: int) -> np.ndarray:
        a, b = max(0, y0 - pad), min(h, y1 + pad)      # filter support from neighbours
        ycc = cv2.cvtColor(rgb[a:b], cv2.COLOR_RGB2YCrCb)
        Y = ycc[:, :, 0].astype(np.float32)
        detail = Y - cv2.GaussianBlur(Y, (0, 0), radius)
        gate = np.clip((np.abs(detail) - threshold) / max(threshold, 1e-3), 0.0, 1.0)
        k = amount * gate
        att = strip_attenuation(a, b)
        if att is not None:
            k *= att
        Ys = Y + k * detail
        lo = cv2.erode(Y, kernel) - halo_tolerance
        hi = cv2.dilate(Y, kernel) + halo_tolerance
        Ys = np.clip(Ys, lo, hi)
        ycc[:, :, 0] = np.clip(Ys + 0.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)[y0 - a: y0 - a + (y1 - y0)]

    return run_strips(h, process, rgb)
