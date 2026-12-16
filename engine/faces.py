"""Faces: detection (RetinaFace-R50), 5-point alignment, per-face quality, restoration (CodeFormer /
GFPGAN), ParseNet masks and seamless paste-back - the backend's app/processing/face_detection.py and
face_restoration.py with the networks on ONNX Runtime. Everything but the network calls is copied
unchanged; RetinaFace's anchor decoding and NMS are facexlib's, in numpy.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import product
from math import ceil
from pathlib import Path

import cv2
import numpy as np

from engine.runtime import Runtime

log = logging.getLogger(__name__)

FACE_SIZE = 512
# FFHQ 5-point template (512x512) - same as facexlib / CodeFormer / GFPGAN
FFHQ_TEMPLATE = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
     [201.26117, 371.41043], [313.08905, 371.15118]],
    dtype=np.float32,
)
BORDER_GRAY = (132, 133, 135)  # RGB fill outside the image, as in the reference implementations

# CelebAMask-HQ classes predicted by ParseNet -> blend weight (hair at reduced weight)
PARSE_WEIGHTS = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.55, 0, 1, 0, 0, 0], dtype=np.float32)


@dataclass
class FaceQuality:
    score: float                # 0 (very poor) .. 1 (excellent)
    sharpness: float            # gradient energy at canonical 256px scale
    native_size: float          # face crop size (px) in the input image
    noise: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class DetectedFace:
    index: int
    bbox: list[float]           # x1, y1, x2, y2 in input pixels
    score: float
    landmarks: np.ndarray       # (5, 2) input pixels
    affine: np.ndarray          # (2, 3) input -> 512 aligned
    quality: FaceQuality | None = None

    @property
    def native_size(self) -> float:
        a = self.affine[:, :2]
        s = float(np.sqrt(abs(np.linalg.det(a))))
        return FACE_SIZE / max(s, 1e-6)

    def summary(self) -> dict:
        d = {
            "index": self.index,
            "bbox": [round(v, 1) for v in self.bbox],
            "confidence": round(self.score, 3),
            "size_px": round(self.native_size, 1),
        }
        if self.quality:
            q = asdict(self.quality)
            d["quality"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()}
        return d


# ---------------------------------------------------------------------------------- detection
def _priors(h: int, w: int, min_sizes: list[list[int]], steps: list[int]) -> np.ndarray:
    """facexlib's PriorBox: (cx, cy, s_kx, s_ky) per anchor, rows then columns then sizes."""
    out = []
    for k, step in enumerate(steps):
        fh, fw = ceil(h / step), ceil(w / step)
        sizes = min_sizes[k]
        ii, jj = np.meshgrid(np.arange(fh, dtype=np.float32), np.arange(fw, dtype=np.float32), indexing="ij")
        cx = ((jj + 0.5) * step / w).reshape(-1)
        cy = ((ii + 0.5) * step / h).reshape(-1)
        anchors = np.empty((cx.shape[0], len(sizes), 4), np.float32)
        for si, m in enumerate(sizes):
            anchors[:, si, 0] = cx
            anchors[:, si, 1] = cy
            anchors[:, si, 2] = m / w
            anchors[:, si, 3] = m / h
        out.append(anchors.reshape(-1, 4))
    return np.concatenate(out, axis=0)


def _nms(dets: np.ndarray, thresh: float) -> list[int]:
    """Greedy NMS by IoU (torchvision.ops.nms, which facexlib uses)."""
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][iou <= thresh]
    return keep


class FaceDetector:
    def __init__(self, runtime: Runtime, models_dir: Path, manifest: dict, conf: float = 0.90, min_size: int = 24):
        self.rt = runtime
        self.meta = manifest["models"]["retinaface"]
        self.path = models_dir / self.meta["file"]
        self.conf = conf
        self.min_size = min_size

    def _raw(self, bgr: np.ndarray, conf: float, nms: float = 0.4) -> np.ndarray:
        """facexlib RetinaFace.detect_faces(use_origin_size=True): (n, 15) boxes, score, landmarks."""
        h, w = bgr.shape[:2]
        x = (bgr.astype(np.float32) - np.array(self.meta["mean_bgr"], np.float32)).transpose(2, 0, 1)[None]
        sess = self.rt.session("retinaface", self.path)
        # ~750 bytes of GPU working memory per pixel (measured on DirectML)
        t0 = time.perf_counter()
        loc, scores, landm = self.rt.run(sess, {"input": np.ascontiguousarray(x)}, need=750 * h * w)
        self.rt.note_call("retinaface", time.perf_counter() - t0, h * w)
        loc, scores, landm = loc[0], scores[0][:, 1], landm[0]
        pri = _priors(h, w, self.meta["min_sizes"], self.meta["steps"])
        v0, v1 = self.meta["variance"]
        boxes = np.concatenate([pri[:, :2] + loc[:, :2] * v0 * pri[:, 2:], pri[:, 2:] * np.exp(loc[:, 2:] * v1)], 1)
        boxes[:, :2] -= boxes[:, 2:] / 2
        boxes[:, 2:] += boxes[:, :2]
        boxes *= np.array([w, h, w, h], np.float32)
        lm = np.concatenate([pri[:, :2] + landm[:, 2 * k: 2 * k + 2] * v0 * pri[:, 2:] for k in range(5)], 1)
        lm *= np.array([w, h] * 5, np.float32)
        inds = np.where(scores > conf)[0]
        boxes, lm, scores = boxes[inds], lm[inds], scores[inds]
        order = scores.argsort()[::-1]
        boxes, lm, scores = boxes[order], lm[order], scores[order]
        dets = np.hstack((boxes, scores[:, None])).astype(np.float32, copy=False)
        keep = _nms(dets, nms)
        return np.concatenate((dets[keep], lm[keep]), axis=1)

    def detect(self, rgb: np.ndarray, conf: float | None = None, min_size: int | None = None) -> list[DetectedFace]:
        conf = self.conf if conf is None else conf
        min_size = self.min_size if min_size is None else min_size
        h, w = rgb.shape[:2]
        # RetinaFace works best around 640-1600px; scale big images down and tiny ones up
        longest = max(h, w)
        s = 1.0
        if longest > 1600:
            s = 1600 / longest
        elif longest < 640:
            s = min(640 / longest, 4.0)
        area = self.rt.detect_pixels()
        if h * w * s * s > area:
            s = (area / (h * w)) ** 0.5            # a small GPU / the processor gets a smaller picture
        img = rgb if s == 1.0 else cv2.resize(
            rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        dets = self._raw(np.ascontiguousarray(img[:, :, ::-1]), conf)
        if dets is None or len(dets) == 0:
            return []
        dets = np.asarray(dets, dtype=np.float32)
        dets[:, :4] /= s
        dets[:, 5:15] /= s

        faces: list[DetectedFace] = []
        for det in sorted(dets, key=lambda d: -(d[2] - d[0]) * (d[3] - d[1])):
            x1, y1, x2, y2, score = (float(v) for v in det[:5])
            if min(x2 - x1, y2 - y1) < min_size:
                continue
            lm = det[5:15].reshape(5, 2)
            M, _ = cv2.estimateAffinePartial2D(lm, FFHQ_TEMPLATE, method=cv2.LMEDS)
            if M is None:
                continue
            faces.append(DetectedFace(len(faces), [x1, y1, x2, y2], score, lm, M.astype(np.float64)))
        return faces


# --------------------------------------------------------------------------- alignment helpers
def align_face(rgb: np.ndarray, face: DetectedFace, size: int = FACE_SIZE) -> np.ndarray:
    """Warp the face to the FFHQ template at ``size`` x ``size``."""
    M = face.affine.copy()
    if size != FACE_SIZE:
        M *= size / FACE_SIZE
    interp = cv2.INTER_AREA if size < face.native_size else cv2.INTER_CUBIC
    if interp == cv2.INTER_AREA:
        # warpAffine has no true area filter: pre-blur to avoid aliasing on downscale
        k = face.native_size / size
        if k > 1.5:
            sigma = 0.5 * (k - 1)
            rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
        interp = cv2.INTER_LINEAR
    return cv2.warpAffine(rgb, M, (size, size), flags=interp,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=BORDER_GRAY)


def _inner_mask(size: int) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    c = (size // 2, int(size * 0.58))
    axes = (int(size * 0.30), int(size * 0.36))
    cv2.ellipse(m, c, axes, 0, 0, 360, 255, -1)
    return m > 0


def face_detail(rgb: np.ndarray, face: DetectedFace, display: int) -> float:
    """Fine-band / mid-band energy of the aligned face at its output display size."""
    crop = align_face(rgb, face, display)
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = _inner_mask(display)
    b1 = cv2.GaussianBlur(g, (0, 0), 1.2)
    b2 = cv2.GaussianBlur(g, (0, 0), 4.8)
    fine = float(np.abs(g - b1)[m].mean())
    mid = float(np.abs(b1 - b2)[m].mean())
    return fine / (mid + 1e-3)


def assess_face(rgb: np.ndarray, face: DetectedFace, image_noise_sigma: float,
                jpeg_artifacts: float = 0.0, out_scale: float = 1.0) -> FaceQuality:
    """Face quality 0..1 *for the requested output size* (resolution, focus, noise, JPEG)."""
    native = face.native_size
    upper = max(FACE_SIZE, min(int(round(native)), 1024))
    display = int(np.clip(round(native * max(out_scale, 1.0)), 128, upper))
    detail = face_detail(rgb, face, display)

    t = float(np.clip((detail - 0.18) / (0.42 - 0.18), 0, 1))
    s_detail = t * t * (3 - 2 * t)
    noise_n = float(np.clip((image_noise_sigma - 3.0) / 9.0, 0, 1))
    score = s_detail * (1 - 0.6 * noise_n) * (1 - 0.3 * float(np.clip(jpeg_artifacts, 0, 1)))

    reasons: list[str] = []
    if native * out_scale > native * 1.5 and s_detail < 0.8:
        reasons.append(f"face must be enlarged to ~{native * out_scale:.0f}px (has {native:.0f}px)")
    if s_detail < 0.4:
        reasons.append("little fine facial detail at output size")
    if noise_n > 0.3:
        reasons.append("noisy")
    if jpeg_artifacts > 0.4:
        reasons.append("compression artifacts")
    return FaceQuality(score=float(np.clip(score, 0, 1)), sharpness=detail, native_size=native,
                       noise=image_noise_sigma, reasons=reasons)


# ------------------------------------------------------------------------------- restoration
def faces_to_input(face: np.ndarray) -> np.ndarray:
    """(512, 512, 3) uint8 RGB -> (1, 3, 512, 512) float32 in [-1, 1] (CodeFormer / GFPGAN / ParseNet)."""
    return np.ascontiguousarray(face.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(127.5) - 1.0)


def output_to_face(y: np.ndarray) -> np.ndarray:
    y = (np.clip(y[0], -1.0, 1.0) + 1.0) * 127.5
    return np.rint(y).astype(np.uint8).transpose(1, 2, 0).copy()


@dataclass
class RestoredFace:
    face: DetectedFace
    image: np.ndarray                 # (512, 512, 3) uint8 RGB, colour-anchored
    mask: np.ndarray                  # (512, 512) float32 0..1
    alpha: float                      # blend strength 0..1
    model: str
    fidelity: float | None
    candidates: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "index": self.face.index,
            "model": self.model,
            "fidelity": None if self.fidelity is None else round(self.fidelity, 2),
            "blend": round(self.alpha, 2),
            "candidates": self.candidates,
        }


def _feather(mask: np.ndarray) -> np.ndarray:
    """Soften a 512 mask; clear the border so the square crop never shows."""
    m = mask.astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 11)
    m = cv2.GaussianBlur(m, (0, 0), 11)
    t = 12
    m[:t, :] = 0
    m[-t:, :] = 0
    m[:, :t] = 0
    m[:, -t:] = 0
    return cv2.GaussianBlur(m, (0, 0), 4)


def fallback_mask() -> np.ndarray:
    m = np.zeros((FACE_SIZE, FACE_SIZE), np.float32)
    cv2.ellipse(m, (256, 290), (170, 215), 0, 0, 360, 1.0, -1)
    return _feather(m)


def anchor_colors(restored: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Keep restored detail but take low-frequency colour/tone from the original face."""
    r = cv2.cvtColor(restored, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = r.copy()
    for c in (1, 2):
        out[:, :, c] += cv2.GaussianBlur(ref[:, :, c], (0, 0), 8) - cv2.GaussianBlur(r[:, :, c], (0, 0), 8)
    out[:, :, 0] += 0.7 * (cv2.GaussianBlur(ref[:, :, 0], (0, 0), 20) - cv2.GaussianBlur(r[:, :, 0], (0, 0), 20))
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)


def consistency_score(restored: np.ndarray, rgb_in: np.ndarray, face: DetectedFace, mask: np.ndarray) -> float:
    """PSNR (Y, masked) between the restored face degraded to input resolution and the input face."""
    n = int(np.clip(round(face.native_size), 32, FACE_SIZE))
    lr = align_face(rgb_in, face, n)
    down = cv2.resize(restored, (n, n), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (n, n), interpolation=cv2.INTER_AREA) > 0.5
    if m.sum() < 16:
        m = np.ones((n, n), bool)
    ya = cv2.GaussianBlur(cv2.cvtColor(lr, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 0.8)
    yb = cv2.GaussianBlur(cv2.cvtColor(down, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 0.8)
    mse = float(np.mean((ya[m] - yb[m]) ** 2))
    return 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-6))


class FaceEnhancer:
    def __init__(self, runtime: Runtime, models_dir: Path, manifest: dict):
        self.rt = runtime
        self.dir = models_dir
        self.models = manifest["models"]

    def _path(self, key: str) -> Path:
        return self.dir / self.models[key]["file"]

    def gfpgan_available(self) -> bool:
        return "gfpgan" in self.models and self._path("gfpgan").is_file()

    def codeformer(self, face: np.ndarray, fidelity: float = 0.7) -> np.ndarray:
        sess = self.rt.session("codeformer", self._path("codeformer"))
        w = np.array([float(np.clip(fidelity, 0.0, 1.0))], np.float32)
        return output_to_face(self.rt.run(sess, {"input": faces_to_input(face), "weight": w})[0])

    def gfpgan(self, face: np.ndarray) -> np.ndarray:
        sess = self.rt.session("gfpgan", self._path("gfpgan"))
        return output_to_face(self.rt.run(sess, {"input": faces_to_input(face)})[0])

    def masks(self, faces: list[np.ndarray]) -> list[np.ndarray]:
        sess = self.rt.session("parsenet", self._path("parsenet"))
        return [PARSE_WEIGHTS[self.rt.run(sess, {"input": faces_to_input(f)})[0][0]] for f in faces]

    def restore(self, rgb: np.ndarray, faces: list[DetectedFace], plan: list[dict], model: str = "codeformer",
                progress: Callable[[float], None] | None = None) -> list[RestoredFace]:
        """Restore the faces for which ``plan[i]['restore']`` is True (model: codeformer | gfpgan | compare)."""
        todo = [(f, p) for f, p in zip(faces, plan) if p.get("restore")]
        if not todo:
            return []
        if model in ("gfpgan", "compare") and not self.gfpgan_available():
            log.warning("GFPGAN model missing - using CodeFormer only")
            model = "codeformer"

        aligned = [align_face(rgb, f, FACE_SIZE) for f, _ in todo]
        results: dict[str, list[np.ndarray]] = {}
        if model in ("codeformer", "compare"):
            results["codeformer"] = [self.codeformer(a, p["fidelity"]) for a, (_, p) in zip(aligned, todo)]
            if progress:
                progress(0.4 if model == "compare" else 0.7)
        if model in ("gfpgan", "compare"):
            results["gfpgan"] = [self.gfpgan(a) for a in aligned]
            if progress:
                progress(0.8)

        # parse masks from the (first) restored candidate - cleaner than the LQ input
        base = results.get("codeformer") or results["gfpgan"]
        try:
            raw_masks = self.masks(base) if "parsenet" in self.models else []
        except Exception as e:  # noqa: BLE001 - never fail the job over a mask
            log.warning("Face parsing failed (%s) - using elliptical masks", e)
            raw_masks = []

        out: list[RestoredFace] = []
        for i, ((face, p), ref) in enumerate(zip(todo, aligned)):
            mask = _feather(raw_masks[i]) if raw_masks and raw_masks[i].mean() > 0.05 else fallback_mask()
            cands, anchored = {}, {}
            for name, imgs in results.items():
                anchored[name] = anchor_colors(imgs[i], ref)
                cands[name] = round(consistency_score(anchored[name], rgb, face, mask), 2)
            if model == "compare" and len(anchored) == 2:
                chosen = "gfpgan" if cands["gfpgan"] > cands["codeformer"] + 0.5 else "codeformer"
            else:
                chosen = next(iter(anchored))
            out.append(RestoredFace(
                face=face, image=anchored[chosen], mask=mask, alpha=float(p["alpha"]),
                model=chosen, fidelity=p["fidelity"] if chosen == "codeformer" else None,
                candidates={"consistency_psnr": cands} if model == "compare" else {},
            ))
        if progress:
            progress(1.0)
        return out


def paste_faces(canvas: np.ndarray, restored: list[RestoredFace], out_scale: float,
                face_upsampler: Callable[[np.ndarray, int], np.ndarray] | None = None
                ) -> list[tuple[int, int, np.ndarray]]:
    """Blend restored faces into ``canvas`` (the upscaled image) in place; returns the applied
    blend weights ``[(x0, y0, weight_roi)]`` (protects faces from extra sharpening)."""
    H, W = canvas.shape[:2]
    applied = []
    for rf in restored:
        if rf.alpha <= 0.01:
            continue
        M = rf.face.affine.copy()
        M[:, :2] /= out_scale
        inv = cv2.invertAffineTransform(M)
        out_size = rf.face.native_size * out_scale

        face_img, mask = rf.image, rf.mask
        if face_upsampler is not None and out_size > FACE_SIZE * 1.3:
            f = 4 if out_size > FACE_SIZE * 2.6 else 2
            try:
                face_img = face_upsampler(face_img, f)
            except Exception as e:  # noqa: BLE001
                log.warning("Face upsampling failed (%s) - pasting 512px face", e)
        target = max(8, int(round(out_size)))
        if abs(target - face_img.shape[0]) > 1:
            interp = cv2.INTER_AREA if target < face_img.shape[0] else cv2.INTER_CUBIC
            face_img = cv2.resize(face_img, (target, target), interpolation=interp)
        k = target / FACE_SIZE
        mask = cv2.resize(mask, (target, target), interpolation=cv2.INTER_LINEAR)
        inv_k = inv.copy()
        inv_k[:, :2] /= k

        corners = np.array([[0, 0, 1], [target, 0, 1], [0, target, 1], [target, target, 1]], np.float64)
        pts = corners @ inv_k.T
        x0 = int(max(0, np.floor(pts[:, 0].min())))
        y0 = int(max(0, np.floor(pts[:, 1].min())))
        x1 = int(min(W, np.ceil(pts[:, 0].max()) + 1))
        y1 = int(min(H, np.ceil(pts[:, 1].max()) + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        inv_roi = inv_k.copy()
        inv_roi[0, 2] -= x0
        inv_roi[1, 2] -= y0
        size = (x1 - x0, y1 - y0)
        warped = cv2.warpAffine(face_img, inv_roi, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        wmask = cv2.warpAffine(mask, inv_roi, size, flags=cv2.INTER_LINEAR, borderValue=0.0)
        wmask = np.clip(wmask * rf.alpha, 0, 1)[:, :, None]
        roi = canvas[y0:y1, x0:x1].astype(np.float32)
        canvas[y0:y1, x0:x1] = np.clip(roi * (1 - wmask) + warped.astype(np.float32) * wmask + 0.5,
                                       0, 255).astype(np.uint8)
        applied.append((x0, y0, wmask[:, :, 0]))
    return applied
