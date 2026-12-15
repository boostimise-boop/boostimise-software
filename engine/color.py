"""Conservative, analysis-driven colour and exposure correction.

Parameters are estimated on a downscaled copy of the *input* and applied to the
full-resolution output as:

1. per-channel LUT  - white balance (neutral-pixel grey world, partial) +
                      levels (black/white point) + mid-tone gamma
2. local contrast   - CLAHE computed at low resolution, applied as a smooth
                      luminance gain map (no halos, hue preserved)
3. vibrance         - chroma boost weighted towards low-saturation pixels,
                      skin tones protected

Before applying, the correction is simulated on the small image; if the mean
CIEDE76 colour difference exceeds ``max_delta_e`` the whole correction is scaled
back, so the original stays the visual reference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from engine.quality import ImageAnalysis
from engine.image_utils import downscale_max_side, run_strips


@dataclass
class ColorParams:
    gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    black: float = 0.0
    white: float = 255.0
    gamma: float = 1.0
    local_contrast: float = 0.0
    vibrance: float = 0.0
    amount: float = 1.0          # global scale after the delta-E check

    def summary(self) -> dict:
        d = asdict(self)
        d["gains"] = [round(g, 3) for g in self.gains]
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}

    def is_identity(self) -> bool:
        return (
            max(abs(g - 1) for g in self.gains) < 0.005 and self.black < 0.5 and self.white > 254.5
            and abs(self.gamma - 1) < 0.005 and self.local_contrast < 0.01 and self.vibrance < 0.01
        )


def _lut(p: ColorParams) -> np.ndarray:
    """(256, 3) uint8 LUT combining WB gains, levels and gamma, scaled by ``amount``."""
    x = np.arange(256, dtype=np.float32)
    luts = []
    for c in range(3):
        y = x * p.gains[c]
        y = (y - p.black) / max(p.white - p.black, 1.0)
        y = np.clip(y, 0, 1) ** p.gamma * 255.0
        y = x + (y - x) * p.amount
        luts.append(np.clip(y + 0.5, 0, 255).astype(np.uint8))
    return np.stack(luts, axis=1)


def estimate_params(rgb: np.ndarray, analysis: ImageAnalysis, strength: float = 1.0) -> ColorParams:
    small = downscale_max_side(rgb, 768)
    p = ColorParams()
    s = float(np.clip(strength, 0.0, 1.0))
    mono = analysis.grayscale

    # 1) white balance: only neutral-ish pixels, only if a real cast exists, partial
    if not mono and not analysis.sepia and analysis.color_cast > 5.0:
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
        L = lab[:, :, 0]
        sel = (chroma < 18) & (L > 40) & (L < 240)
        if sel.sum() > 500:
            mean = small[sel].reshape(-1, 3).astype(np.float32).mean(axis=0)
            target = mean.mean()
            frac = 0.5 * s                          # never fully neutralise (keeps mood)
            gains = 1.0 + frac * (target / np.maximum(mean, 1.0) - 1.0)
            p.gains = tuple(float(g) for g in np.clip(gains, 0.90, 1.10))

    # 2) levels: stretch only when the histogram does not reach the ends
    luma = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo, hi = np.percentile(luma, [0.3, 99.7])
    if lo > 4:
        p.black = float(min(lo * 0.8, 24.0) * s)
    if hi < 250:
        p.white = float(255.0 - min((255.0 - hi) * 0.8, 30.0) * s)
    # limit total contrast stretch to 1.25x (scale both adjustments back together)
    rng = p.white - p.black
    if rng < 255.0 / 1.25:
        k = (255.0 - 255.0 / 1.25) / max(255.0 - rng, 1e-6)
        p.black *= k
        p.white = 255.0 - (255.0 - p.white) * k

    # 3) mid-tone exposure - only for genuinely dim / washed-out images. A dark
    #    background with a well-exposed subject (bright highlights) is left alone.
    mean = float(luma.mean())
    p99 = float(np.percentile(luma, 99))
    if mean < 95 and p99 < 215:
        p.gamma = float(np.clip(np.log(110 / 255) / np.log(max(mean, 5) / 255), 0.72, 1.0))
    elif mean > 175 and float(np.percentile(luma, 1)) > 50:
        p.gamma = float(np.clip(np.log(160 / 255) / np.log(mean / 255), 1.0, 1.2))
    p.gamma = 1.0 + (p.gamma - 1.0) * s

    # 4) local contrast: more for flat/faded images, little for already punchy ones
    flatness = float(np.clip((150 - analysis.dynamic_range) / 100, 0, 1))
    p.local_contrast = float((0.15 + 0.35 * max(flatness, analysis.faded)) * s)

    # 5) vibrance: only for muted colour photos
    if not mono and not analysis.sepia and analysis.image_type == "photo":
        p.vibrance = float(np.clip((0.35 - analysis.saturation) / 0.35, 0, 1) * 0.18 * s)

    # delta-E budget check on the small image
    p.amount = 1.0
    for _ in range(4):
        de = _mean_delta_e(small, apply_color(small, p))
        if de <= 7.0:
            break
        p.amount *= 7.0 / de
        p.local_contrast *= 7.0 / de
        p.vibrance *= 7.0 / de
    return p


def _mean_delta_e(a: np.ndarray, b: np.ndarray) -> float:
    la = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    lb = cv2.cvtColor(b, cv2.COLOR_RGB2LAB).astype(np.float32)
    scale = np.array([100 / 255, 1, 1], np.float32)
    return float(np.sqrt((((la - lb) * scale) ** 2).sum(axis=2)).mean())


def _gain_map(rgb: np.ndarray, amount: float) -> np.ndarray:
    """Low-resolution luminance gain from CLAHE (smooth, clamped)."""
    small = downscale_max_side(rgb, 1024)
    L = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[:, :, 0]
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    Lc = clahe.apply(L)
    gain = (Lc.astype(np.float32) + 8.0) / (L.astype(np.float32) + 8.0)
    gain = cv2.GaussianBlur(gain, (0, 0), max(small.shape[:2]) / 96)
    gain = 1.0 + (np.clip(gain, 0.80, 1.25) - 1.0) * amount
    return gain.astype(np.float32)


_GAIN_LO, _GAIN_Q = 0.75, 400.0   # gain map stored as uint8: g = LO + v / Q  (step 0.0025)


def apply_color(rgb: np.ndarray, p: ColorParams) -> np.ndarray:
    if p.is_identity():
        return rgb
    h, w = rgb.shape[:2]
    lut = _lut(p).reshape(256, 1, 3)
    gain_u8 = None
    if p.local_contrast > 0.01:
        # smooth map -> uint8 fixed point, upsampled once (1 byte/px instead of per-strip float grids)
        g = _gain_map(rgb, p.local_contrast)
        g8 = np.clip((g - _GAIN_LO) * _GAIN_Q + 0.5, 0, 255).astype(np.uint8)
        gain_u8 = cv2.resize(g8, (w, h), interpolation=cv2.INTER_LINEAR)
    use_lab = gain_u8 is not None or p.vibrance > 0.005

    def process(y0: int, y1: int) -> np.ndarray:
        out = cv2.LUT(rgb[y0:y1], lut)
        if not use_lab:
            return out
        lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
        if gain_u8 is not None:
            # lightness-only gain: local contrast without changing hue/chroma
            gain = gain_u8[y0:y1].astype(np.float32) * (1.0 / _GAIN_Q) + _GAIN_LO
            L = lab[:, :, 0].astype(np.float32) * gain
            lab[:, :, 0] = np.clip(L + 0.5, 0, 255).astype(np.uint8)
        if p.vibrance > 0.005:
            a = lab[:, :, 1].astype(np.float32) - 128.0
            b = lab[:, :, 2].astype(np.float32) - 128.0
            chroma = cv2.magnitude(a, b)
            # skin hue 20-68 deg  <=>  a > 0 and 0.36a < b < 2.47a  (no arctan needed)
            skin = (a > 0) & (b > 0.36 * a) & (b < 2.47 * a) & (chroma > 8) & (chroma < 45)
            k = 1.0 + p.vibrance * np.clip(1.0 - chroma / 60.0, 0, 1) * np.where(skin, 0.3, 1.0)
            lab[:, :, 1] = np.clip(a * k + 128.5, 0, 255).astype(np.uint8)
            lab[:, :, 2] = np.clip(b * k + 128.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # pointwise ops + precomputed smooth map -> strips need no padding; run them in parallel
    return run_strips(h, process, rgb)


__all__ = ["ColorParams", "estimate_params", "apply_color"]
