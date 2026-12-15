"""No-reference image quality analysis and output validation.

All metrics are classical, explainable measurements (no extra models):

* blur     - Crete-Roffet "blur effect" (re-blur variation, 0 sharp .. 1 blurry)
* noise    - Immerkaer noise-sigma estimate restricted to flat regions
* JPEG     - quantisation-table quality + 8x8 block-boundary energy
* exposure / dynamic range / colour cast (neutral-pixel grey world) / fading
* type     - photo vs illustration vs document heuristics
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from engine.image_utils import downscale_max_side


@dataclass
class ImageAnalysis:
    width: int
    height: int
    megapixels: float
    format: str
    jpeg_quality: int | None
    grayscale: bool
    sepia: bool
    image_type: str                  # photo | illustration | document
    type_confidence: float
    blur: float                      # 0..1
    noise_sigma: float               # ~ std of additive noise in 8-bit units
    noise: float                     # 0..1
    jpeg_artifacts: float            # 0..1
    blockiness: float
    low_resolution: float            # 0..1
    mean_luma: float
    dynamic_range: float
    underexposed: bool
    overexposed: bool
    color_cast: float                # Lab chroma offset of neutral pixels
    saturation: float
    faded: float                     # 0..1
    degradation: float               # 0..1 combined severity
    quality_score: float             # 0..100 (higher = better input)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


def _smooth(x: float, lo: float, hi: float) -> float:
    t = float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))
    return t * t * (3 - 2 * t)


def blur_effect(gray: np.ndarray, h_size: int = 11) -> float:
    """Crete-Roffet et al. 2007 no-reference blur metric (0 = sharp, 1 = blurry)."""
    g = gray.astype(np.float32)
    k = np.ones(h_size, np.float32) / h_size
    vals = []
    for axis in (0, 1):
        blurred = cv2.sepFilter2D(g, -1, k if axis == 1 else np.array([1.0], np.float32),
                                  k if axis == 0 else np.array([1.0], np.float32))
        d_f = np.abs(np.diff(g, axis=axis))
        d_b = np.abs(np.diff(blurred, axis=axis))
        t = np.maximum(0.0, d_f - d_b)
        m1, m2 = float(d_f.sum()), float(t.sum())
        vals.append(abs(m1 - m2) / m1 if m1 > 0 else 1.0)
    return float(max(vals))


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast noise estimate, computed only on low-gradient pixels."""
    g = gray.astype(np.float32)
    kern = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = np.abs(cv2.filter2D(g, -1, kern))[1:-1, 1:-1]
    # select flat regions on a smoothed copy, otherwise the noisiest pixels are
    # discarded as "edges" and sigma is underestimated
    gs = cv2.GaussianBlur(g, (0, 0), 2.0)
    gx = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3)[1:-1, 1:-1]
    gy = cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)[1:-1, 1:-1]
    grad = np.abs(gx) + np.abs(gy)
    # exclude edges/texture and clipped pixels
    inner = g[1:-1, 1:-1]
    valid = (inner > 8) & (inner < 247)
    if valid.sum() < 1000:
        valid = np.ones_like(valid)
    thr = np.percentile(grad[valid], 40)
    sel = valid & (grad <= thr)
    if sel.sum() < 500:
        sel = valid
    return float(np.sqrt(np.pi / 2.0) / 6.0 * conv[sel].mean())


def blockiness(gray: np.ndarray) -> float:
    """Relative energy on the 8x8 JPEG grid vs. elsewhere (0 = none, >0.2 visible)."""
    g = gray.astype(np.float32)
    vals = []
    for axis in (0, 1):
        d = np.abs(np.diff(g, axis=axis))
        d = d.mean(axis=1 - axis)
        n = d.shape[0]
        if n < 32:
            return 0.0
        idx = np.arange(n)
        on = d[(idx % 8) == 7].mean()
        off = d[(idx % 8) != 7].mean()
        vals.append(max(0.0, on / (off + 1e-6) - 1.0))
    return float(np.mean(vals))


def _stretch(img: np.ndarray) -> np.ndarray:
    """Percentile contrast stretch so dark / low-contrast *photos* are judged by their
    structure, not by the fact that everything is compressed into a few dark levels."""
    lo, hi = np.percentile(img, [1, 99])
    if hi - lo < 1:
        return img
    return np.clip((img.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def classify_type(rgb_small: np.ndarray, noise_sigma: float) -> tuple[str, float]:
    lab = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.float32)
    # local flatness and palette size, measured on a contrast-normalised copy
    Ls = _stretch(lab[:, :, 0]).astype(np.float32)
    mean = cv2.blur(Ls, (5, 5))
    sq = cv2.blur(Ls * Ls, (5, 5))
    local_std = np.sqrt(np.maximum(sq - mean * mean, 0))
    flat = float((local_std < 1.2).mean())
    q = (_stretch(rgb_small) >> 3).astype(np.int32)
    codes = q[:, :, 0] * 1024 + q[:, :, 1] * 32 + q[:, :, 2]
    uniq = len(np.unique(codes)) / codes.size
    # document: mostly bright, unsaturated background + dark strokes
    chroma = np.hypot(lab[:, :, 1].astype(np.float32) - 128, lab[:, :, 2].astype(np.float32) - 128)
    white = float(((L > 215) & (chroma < 12)).mean())
    dark = float((L < 110).mean())
    if white > 0.55 and 0.01 < dark < 0.35 and flat > 0.45:
        return "document", float(np.clip(0.5 + (white - 0.55) * 2, 0.5, 0.95))
    if flat > 0.38 and noise_sigma < 2.5 and uniq < 0.25:
        conf = float(np.clip(0.5 + (flat - 0.38) * 1.5 + (0.25 - uniq), 0.5, 0.95))
        return "illustration", conf
    conf = float(np.clip(0.6 + (0.38 - flat) + min(noise_sigma, 5) / 20, 0.5, 0.97))
    return "photo", conf


def analyze_image(rgb: np.ndarray, fmt: str = "", jpeg_quality: int | None = None,
                  grayscale: bool = False) -> ImageAnalysis:
    h, w = rgb.shape[:2]
    mp = h * w / 1e6

    # native-resolution statistics on a centre crop (max 1536^2) for noise/JPEG grid
    ch, cw = min(h, 1536), min(w, 1536)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    crop = rgb[y0:y0 + ch, x0:x0 + cw]
    gray_crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    noise_sigma = estimate_noise_sigma(gray_crop)
    block = blockiness(gray_crop)

    # blur at a bounded working scale
    work = downscale_max_side(rgb, 2048)
    blur = blur_effect(cv2.cvtColor(work, cv2.COLOR_RGB2GRAY))

    small = downscale_max_side(rgb, 768)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0] * (100.0 / 255.0)
    a, b = lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0
    chroma = np.hypot(a, b)
    luma = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    p1, p50, p99 = np.percentile(luma, [1, 50, 99])
    mean_luma = float(luma.mean())
    dyn = float(p99 - p1)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    sat = float(hsv[:, :, 1].mean() / 255.0)

    neutral = (chroma < 18) & (L > 15) & (L < 95)
    cast = float(np.hypot(a[neutral].mean(), b[neutral].mean())) if neutral.sum() > 500 else 0.0

    hue = hsv[:, :, 0].astype(np.float32) * 2.0
    sep_mask = hsv[:, :, 1] > 15
    sepia = (not grayscale) and sat < 0.30 and sep_mask.mean() > 0.5 and \
        float(((hue[sep_mask] > 10) & (hue[sep_mask] < 50)).mean()) > 0.85

    img_type, type_conf = classify_type(small, noise_sigma)

    # --- normalised degradation components ---
    blur_n = _smooth(blur, 0.40, 0.65)
    noise_n = _smooth(noise_sigma, 2.5, 12.0)
    q_jpeg = 0.0 if jpeg_quality is None else _smooth(90 - jpeg_quality, 0, 50)
    jpeg_n = max(q_jpeg, _smooth(block, 0.08, 0.40))
    lowres_n = 1.0 - _smooth(mp, 0.15, 2.0)
    faded = float(np.clip(_smooth(40 - dyn / 5, 0, 20) * 0.5 + _smooth(p1, 15, 60) * 0.5, 0, 1))
    if sepia or (grayscale and dyn < 180):
        faded = max(faded, 0.5)
    under = bool(mean_luma < 70 and p99 < 200)   # bool(): numpy.bool_ is not JSON-serialisable
    over = bool(mean_luma > 190 and p1 > 60)

    comps = [blur_n * 0.9, noise_n * 0.8, jpeg_n * 0.7, lowres_n * 0.6, faded * 0.6]
    degradation = 1.0 - float(np.prod([1 - c for c in comps]))
    quality = 100.0 * (1.0 - degradation)

    notes: list[str] = []
    if lowres_n > 0.5:
        notes.append(f"Low resolution ({w}x{h})")
    if blur_n > 0.35:
        notes.append("Soft / blurry detail")
    if noise_n > 0.35:
        notes.append(f"Visible noise (sigma ~{noise_sigma:.1f})")
    if jpeg_n > 0.35:
        notes.append("JPEG compression artifacts" + (f" (quality ~{jpeg_quality})" if jpeg_quality else ""))
    if faded > 0.4:
        notes.append("Faded / low-contrast (old photo)")
    if sepia:
        notes.append("Sepia-toned photo")
    if grayscale:
        notes.append("Black & white image")
    if under:
        notes.append("Underexposed")
    if over:
        notes.append("Overexposed")
    if cast > 6 and not grayscale and not sepia:
        notes.append("Colour cast")
    if degradation < 0.2:
        notes.append("Already good quality - gentle processing")

    return ImageAnalysis(
        width=w, height=h, megapixels=mp, format=fmt, jpeg_quality=jpeg_quality,
        grayscale=grayscale, sepia=bool(sepia), image_type=img_type, type_confidence=type_conf,
        blur=blur, noise_sigma=noise_sigma, noise=noise_n, jpeg_artifacts=jpeg_n, blockiness=block,
        low_resolution=lowres_n, mean_luma=mean_luma, dynamic_range=dyn, underexposed=under,
        overexposed=over, color_cast=cast, saturation=sat, faded=faded,
        degradation=degradation, quality_score=quality, notes=notes,
    )


# ---------------------------------------------------------------------------
# output validation
# ---------------------------------------------------------------------------
def validate_output(inp: np.ndarray, out: np.ndarray, expected_hw: tuple[int, int],
                    color_enhanced: bool) -> dict:
    """Compare the result against the input (the visual reference)."""
    report: dict = {"passed": True, "warnings": []}
    if out.shape[:2] != expected_hw:
        report["passed"] = False
        report["warnings"].append(f"unexpected output size {out.shape[:2]} != {expected_hw}")
        return report

    a = downscale_max_side(inp, 768)
    b = cv2.resize(out, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    ya = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    yb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mse = float(np.mean((ya - yb) ** 2))
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-6))

    la = cv2.cvtColor(cv2.GaussianBlur(a, (0, 0), 3), cv2.COLOR_RGB2LAB).astype(np.float32)
    lb = cv2.cvtColor(cv2.GaussianBlur(b, (0, 0), 3), cv2.COLOR_RGB2LAB).astype(np.float32)
    scale = np.array([100 / 255, 1, 1], np.float32)
    de = np.sqrt((((la - lb) * scale) ** 2).sum(axis=2))
    mean_de = float(de.mean())

    sat_a = float(cv2.cvtColor(a, cv2.COLOR_RGB2HSV)[:, :, 1].mean())
    sat_b = float(cv2.cvtColor(b, cv2.COLOR_RGB2HSV)[:, :, 1].mean())
    clip_a = float(((ya <= 1) | (ya >= 254)).mean())
    clip_b = float(((yb <= 1) | (yb >= 254)).mean())

    report.update({
        "consistency_psnr_db": round(psnr, 2),
        "mean_delta_e": round(mean_de, 2),
        "saturation_change": round((sat_b - sat_a) / max(sat_a, 1.0), 3),
        "clipped_pixels_before": round(clip_a, 4),
        "clipped_pixels_after": round(clip_b, 4),
    })
    de_limit = 9.0 if color_enhanced else 4.0
    if mean_de > de_limit:
        report["warnings"].append(f"colour shift above target (dE {mean_de:.1f} > {de_limit})")
    if psnr < 20:
        report["warnings"].append("large structural deviation from the original")
    if clip_b - clip_a > 0.02:
        report["warnings"].append("increased clipping of highlights/shadows")
    if (sat_b - sat_a) / max(sat_a, 1.0) > 0.35:
        report["warnings"].append("saturation increased noticeably")
    return report
