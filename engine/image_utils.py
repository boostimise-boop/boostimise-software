"""Image decoding/validation/encoding helpers.

Internally images are ``numpy.uint8`` arrays in **RGB** order, shape (H, W, 3).
An optional alpha channel is carried separately as (H, W) uint8.
"""

from __future__ import annotations

import io
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}


class ImageValidationError(ValueError):
    """Raised for unsupported, corrupted or oversized images (HTTP 4xx)."""

    def __init__(self, message: str, code: str = "invalid_image", status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass
class DecodedImage:
    rgb: np.ndarray                      # (H, W, 3) uint8
    alpha: np.ndarray | None             # (H, W) uint8 or None
    format: str                          # JPEG | PNG | WEBP
    was_grayscale: bool
    bit_depth: int
    jpeg_quality: int | None = None      # estimated from quantisation tables
    exif_bytes: bytes | None = None
    icc_profile: bytes | None = None
    meta: dict = field(default_factory=dict)

    @property
    def height(self) -> int:
        return self.rgb.shape[0]

    @property
    def width(self) -> int:
        return self.rgb.shape[1]


def sniff_format(head: bytes) -> str | None:
    """Identify the container from magic bytes (never trust extension/MIME)."""
    if head[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WEBP"
    return None


def estimate_jpeg_quality(img: Image.Image) -> int | None:
    """Approximate libjpeg quality (1-100) from the luminance quantisation table."""
    q = getattr(img, "quantization", None)
    if not q or 0 not in q:
        return None
    # Standard libjpeg luminance table (quality 50)
    std = np.array([
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ], dtype=np.float64)
    table = np.array(list(q[0])[:64], dtype=np.float64)
    if table.size != 64:
        return None
    # ratio of sums is independent of zigzag vs natural coefficient order
    scale = float(table.sum() / std.sum()) * 100.0
    quality = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return int(np.clip(round(quality), 1, 100))


def probe_image(path: Path, max_pixels: int) -> tuple[str, int, int]:
    """Cheap header-level validation used by the API before queueing a job.

    Returns (format, width, height). Full decoding happens in the worker.
    """
    with open(path, "rb") as f:
        head = f.read(16)
    fmt = sniff_format(head)
    if fmt is None:
        raise ImageValidationError(
            "Unsupported file type. Allowed: JPG, JPEG, PNG, WEBP.", "unsupported_format", 415
        )
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as im:
                if im.format not in ALLOWED_FORMATS:
                    raise ImageValidationError(f"Unsupported image format {im.format}.",
                                               "unsupported_format", 415)
                w, h = im.size
                if im.getexif().get(0x0112) in (5, 6, 7, 8):  # rotated 90deg by EXIF
                    w, h = h, w
            if w * h > max_pixels:
                raise ImageValidationError(
                    f"Image is too large ({w}x{h} = {w * h / 1e6:.1f} MP). "
                    f"Maximum is {max_pixels / 1e6:.0f} MP.", "image_too_large", 413)
            if w < 8 or h < 8:
                raise ImageValidationError("Image is too small (minimum 8x8).", "image_too_small")
            with Image.open(path) as im:  # verify() must directly follow open()
                im.verify()
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageValidationError("Image dimensions exceed the allowed limit.", "image_too_large", 413)
    except Exception as e:  # noqa: BLE001 - any parser error means a corrupted upload
        raise ImageValidationError(f"Corrupted or unreadable image: {e}", "corrupted_image") from e
    return fmt, w, h


def decode_image(data: bytes | Path, max_pixels: int) -> DecodedImage:
    """Decode and validate an uploaded image.

    * format checked via magic bytes (JPEG/PNG/WEBP only)
    * pixel count checked *before* full decode (decompression-bomb safe)
    * EXIF orientation applied, alpha split off, 16-bit reduced to 8-bit
    """
    raw = Path(data).read_bytes() if isinstance(data, Path) else data
    fmt = sniff_format(raw[:16])
    if fmt is None:
        raise ImageValidationError(
            "Unsupported file type. Allowed: JPG, JPEG, PNG, WEBP.", "unsupported_format", 415
        )

    Image.MAX_IMAGE_PIXELS = max_pixels  # Pillow raises DecompressionBombError above 2x
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            probe = Image.open(io.BytesIO(raw))
            if probe.format not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format {probe.format}.", "unsupported_format", 415
                )
            w, h = probe.size
            if w * h > max_pixels:
                raise ImageValidationError(
                    f"Image is too large ({w}x{h} = {w * h / 1e6:.1f} MP). "
                    f"Maximum is {max_pixels / 1e6:.0f} MP.",
                    "image_too_large", 413,
                )
            if w < 8 or h < 8:
                raise ImageValidationError("Image is too small (minimum 8x8).", "image_too_small")
            probe.verify()  # structural check; object unusable afterwards

            img = Image.open(io.BytesIO(raw))
            fmt = img.format
            jpeg_q = estimate_jpeg_quality(img) if fmt == "JPEG" else None
            exif = img.info.get("exif")
            icc = img.info.get("icc_profile")
            if getattr(img, "n_frames", 1) > 1:
                img.seek(0)  # animated WEBP: first frame only
            img.load()
            img = ImageOps.exif_transpose(img)
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageValidationError("Image dimensions exceed the allowed limit.", "image_too_large", 413)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        raise ImageValidationError(f"Corrupted or unreadable image: {e}", "corrupted_image") from e

    mode = img.mode
    bit_depth = 16 if mode in ("I;16", "I;16B", "I;16L", "I") else 8
    was_gray = mode in ("L", "LA", "1", "I", "I;16", "I;16B", "I;16L")
    alpha = None

    if mode in ("I", "I;16", "I;16B", "I;16L"):
        arr = np.asarray(img, dtype=np.float64)
        arr = arr / (65535.0 if arr.max() > 255 else 255.0) * 255.0
        gray = np.clip(arr + 0.5, 0, 255).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        if mode == "P":
            img = img.convert("RGBA" if "transparency" in img.info else "RGB")
        elif mode in ("1", "L"):
            img = img.convert("RGB")
        elif mode == "LA":
            img = img.convert("RGBA")
        elif mode == "CMYK":
            img = img.convert("RGB")
        elif mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in mode else "RGB")
        arr = np.asarray(img)
        if arr.ndim == 3 and arr.shape[2] == 4:
            a = arr[:, :, 3]
            alpha = None if a.min() == 255 else np.ascontiguousarray(a)
            rgb = np.ascontiguousarray(arr[:, :, :3])
        else:
            rgb = np.ascontiguousarray(arr[:, :, :3])

    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if not was_gray:
        # 3-channel image that is actually grayscale (common for scans)
        was_gray = is_effectively_gray(rgb)

    return DecodedImage(
        rgb=rgb, alpha=alpha, format=fmt, was_grayscale=was_gray, bit_depth=bit_depth,
        jpeg_quality=jpeg_q, exif_bytes=exif, icc_profile=icc,
    )


def is_effectively_gray(rgb: np.ndarray, tol: float = 2.0) -> bool:
    small = downscale_max_side(rgb, 256)
    s = small.astype(np.int16)
    d = np.maximum(np.abs(s[..., 0] - s[..., 1]), np.abs(s[..., 1] - s[..., 2]))
    return float(np.mean(d)) < tol


def downscale_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    s = max_side / m
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    if (w, h) == (width, height):
        return img
    interp = cv2.INTER_AREA if width < w else cv2.INTER_LANCZOS4
    return cv2.resize(img, (width, height), interpolation=interp)


def to_gray3(rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def upscale_alpha(alpha: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.clip(cv2.resize(alpha, (width, height), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)


def save_png(path: Path, rgb: np.ndarray, alpha: np.ndarray | None, compression: int = 3) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if alpha is not None:
        bgr = np.dstack([bgr, alpha])
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    _atomic_write(path, buf.tobytes())


def save_jpeg(path: Path, rgb: np.ndarray, alpha: np.ndarray | None, quality: int = 95,
              exif: bytes | None = None, icc: bytes | None = None) -> None:
    if alpha is not None:  # JPEG has no alpha: composite on white
        a = alpha.astype(np.float32)[:, :, None] / 255.0
        rgb = (rgb.astype(np.float32) * a + 255.0 * (1.0 - a) + 0.5).astype(np.uint8)
    img = Image.fromarray(rgb, "RGB")
    buf = io.BytesIO()
    kwargs: dict = {"quality": int(quality), "optimize": False, "subsampling": 0 if quality >= 90 else 2}
    if icc:
        kwargs["icc_profile"] = icc
    if exif:
        kwargs["exif"] = _strip_orientation(exif)
    img.save(buf, "JPEG", **kwargs)
    _atomic_write(path, buf.getvalue())


def _strip_orientation(exif: bytes) -> bytes:
    """Pixels are already upright; drop the orientation tag so viewers don't rotate twice."""
    try:
        ex = Image.Exif()
        ex.load(exif)
        ex.pop(0x0112, None)
        return ex.tobytes()
    except Exception:
        return b""


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def run_strips(h: int, fn, like: np.ndarray, strip_h: int = 512) -> np.ndarray:
    """Run ``fn(y0, y1) -> rows[y0:y1]`` over horizontal strips on a thread pool.

    Bounds RAM for 100 MP images (only a few strips of temporaries alive at once) and
    uses all cores - OpenCV and numpy release the GIL. ``fn`` handles its own
    padding if it applies a neighbourhood filter.
    """
    if h <= strip_h:
        return fn(0, h)
    out = np.empty_like(like)
    bounds = [(y0, min(h, y0 + strip_h)) for y0 in range(0, h, strip_h)]

    def job(b: tuple[int, int]) -> None:
        out[b[0]:b[1]] = fn(*b)

    with ThreadPoolExecutor(max_workers=_STRIP_WORKERS) as ex:
        list(ex.map(job, bounds))
    return out


_STRIP_WORKERS = max(2, min(8, (os.cpu_count() or 4) // 2))
