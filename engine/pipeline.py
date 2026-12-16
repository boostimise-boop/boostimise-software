"""Intelligent enhancement pipeline (the backend's app/processing/pipeline.py on the local GPU).

INPUT -> quality analysis (resolution, blur, noise, JPEG, exposure, colour, type)
      -> face detection + per-face quality
      -> plan (which models, how strong - with human-readable reasons)
      -> face restoration (only faces that need it)
      -> Real-ESRGAN tiled super-resolution / restoration
      -> blend restored faces into the upscaled image
      -> colour/exposure correction (bounded delta-E)
      -> subtle halo-free sharpening (faces protected)
      -> quality validation against the original
      -> output

The decisions (``make_plan``, ``face_plan``, ``reconcile_type``) are copied unchanged, so a photo
gets the same treatment here as on the online server.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from engine import color as color_mod
from engine.faces import DetectedFace, FaceDetector, FaceEnhancer, RestoredFace, assess_face, paste_faces
from engine.image_utils import DecodedImage, to_gray3, upscale_alpha
from engine.quality import ImageAnalysis, analyze_image, validate_output
from engine.runtime import Runtime
from engine.sharpening import sharpen
from engine.sr import VARIANTS, RealESRGANUpscaler, pick_variant
from engine.tiling import JobCancelled

log = logging.getLogger(__name__)

FACE_DEFAULT_FIDELITY = 0.7   # CodeFormer w (0 = quality, 1 = fidelity), the backend's default

# (stage key, UI label, start fraction, end fraction)
STAGES = {
    "analyzing": ("Analyzing image...", 0.00, 0.05),
    "detecting_faces": ("Detecting faces...", 0.05, 0.10),
    "restoring": ("Restoring faces...", 0.10, 0.22),
    "upscaling": ("Upscaling...", 0.22, 0.88),
    "finalizing": ("Finalizing...", 0.88, 0.97),
}

ProgressCb = Callable[[str, float, str], None]


@dataclass
class EnhanceParams:
    mode: str = "auto"                 # auto | face | restore | upscale
    scale: int = 2                     # 1 | 2 | 4
    face_enhance: bool = True
    face_model: str = "auto"           # auto | codeformer | gfpgan | compare
    fidelity: float | None = None      # CodeFormer w; None = adaptive
    strength: float = 0.8              # 0 = classic resize, 1 = full AI
    denoise: float | None = None       # None = automatic
    sharpen: float | None = None       # None = automatic
    color_enhance: bool = True
    quality: int = 95                  # JPEG quality of the JPG output
    sr_model: str = "auto"


@dataclass
class Plan:
    sr_model: str
    sr_label: str
    denoise: float | None
    ai_weight: float
    faces: bool
    face_model: str
    face_threshold: float
    color: bool
    color_strength: float
    sharpen: float
    keep_grayscale: bool
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


@dataclass
class PipelineResult:
    rgb: np.ndarray
    alpha: np.ndarray | None
    report: dict


def make_plan(a: ImageAnalysis, p: EnhanceParams, n_faces: int, gfpgan_ok: bool = True) -> Plan:
    """Pure decision logic (unchanged from the backend): choose models and strengths from the analysis."""
    reasons: list[str] = []
    mode = p.mode
    strength = float(np.clip(p.strength, 0.0, 1.0))
    deg = a.degradation
    photo = a.image_type == "photo"
    blur_n = float(np.clip((a.blur - 0.40) / 0.25, 0, 1))

    strong = (
        deg >= 0.55 and (blur_n > 0.5 or a.jpeg_artifacts > 0.5 or a.noise > 0.5 or a.faded > 0.45)
    ) or a.faded > 0.55
    if p.sr_model != "auto" and p.sr_model in VARIANTS:
        sr = p.sr_model
        reasons.append(f"SR model selected manually: {VARIANTS[sr].label}")
    elif a.image_type == "illustration":
        sr = "realesrgan-anime"
        reasons.append("Illustration / graphic detected -> anime-optimised Real-ESRGAN")
    elif mode == "restore" or strong:
        sr = "realesrgan-x4plus"
        reasons.append(
            "Photo restoration mode -> strongest Real-ESRGAN restoration model" if mode == "restore"
            else "Heavy degradation (blur/JPEG/noise/fading) -> Real-ESRGAN x4plus"
        )
    else:
        sr = "realesr-general-x4v3"
        reasons.append(
            "Good input quality -> gentle general model to preserve real texture" if deg < 0.3
            else "Moderate degradation -> Real-ESRGAN general v3 with adaptive denoise"
        )

    auto_dn = float(np.clip(0.15 + 0.9 * a.noise + 0.5 * a.jpeg_artifacts, 0.1, 1.0))
    if mode == "restore":
        auto_dn = max(auto_dn, 0.6)
    dn = auto_dn if p.denoise is None else float(np.clip(p.denoise, 0, 1))
    if p.denoise is not None and p.denoise < 0.3 and sr in ("realesrgan-x4plus", "realesrgan-anime") \
            and p.sr_model == "auto":
        sr = "realesr-general-x4v3"
        reasons.append("Low denoise requested -> general model (x4plus always denoises strongly)")
    if not VARIANTS[sr].dni:
        dn_eff: float | None = None
    else:
        dn_eff = dn
        if p.denoise is None:
            reasons.append(f"Denoise strength {dn:.2f} from measured noise sigma {a.noise_sigma:.1f}")

    if mode == "auto":
        ai_w = strength + (1 - strength) * deg
        if deg < 0.15:
            ai_w = min(ai_w, 0.85)
            reasons.append("High-quality input -> AI result blended with original detail")
    else:
        ai_w = strength

    thresholds = {"auto": 0.55, "face": 0.80, "restore": 0.70, "upscale": 0.55}
    faces_on = bool(p.face_enhance and n_faces > 0 and (photo or mode == "face"))
    if p.face_enhance and n_faces and not faces_on:
        reasons.append("Faces skipped for non-photographic image")
    fm = p.face_model
    if fm == "auto":
        fm = "codeformer"
    if fm in ("gfpgan", "compare") and not gfpgan_ok:
        fm = "codeformer"

    color_strength = {"auto": 0.8, "restore": 1.0, "face": 0.7, "upscale": 0.6}.get(mode, 0.8)
    color_strength *= 0.5 + 0.5 * strength

    if p.sharpen is not None:
        sh = float(np.clip(p.sharpen, 0, 1))
    else:
        base = {"auto": 0.25, "restore": 0.30, "face": 0.20, "upscale": 0.0}.get(mode, 0.2)
        sh = base + (0.1 * blur_n if mode != "upscale" else 0.0)
        if a.image_type != "photo":
            sh = min(sh, 0.1)

    keep_gray = a.grayscale
    if keep_gray:
        reasons.append("Black & white input -> output kept monochrome")

    return Plan(
        sr_model=sr, sr_label=VARIANTS[sr].label, denoise=dn_eff, ai_weight=float(np.clip(ai_w, 0, 1)),
        faces=faces_on, face_model=fm, face_threshold=thresholds.get(mode, 0.55),
        color=bool(p.color_enhance), color_strength=float(color_strength), sharpen=float(sh),
        keep_grayscale=keep_gray, reasons=reasons,
    )


def reconcile_type(analysis: ImageAnalysis, faces: list[DetectedFace]) -> None:
    """A confidently detected real face is strong evidence of a photograph."""
    if analysis.image_type != "photo" and any(f.score >= 0.97 and f.native_size >= 48 for f in faces):
        analysis.notes.append(f"Reclassified as photo ({analysis.image_type} guess overridden by a real face)")
        analysis.image_type = "photo"


def face_plan(face: DetectedFace, plan: Plan, p: EnhanceParams, default_fidelity: float) -> dict:
    q = face.quality.score if face.quality else 0.0
    thr = plan.face_threshold
    restore = plan.faces and q < thr
    alpha = float(np.clip(0.5 + (thr - q) / max(thr, 1e-3), 0.5, 1.0)) * (0.6 + 0.4 * float(p.strength))
    if p.fidelity is not None:
        fid = float(np.clip(p.fidelity, 0, 1))
    else:
        fid = float(np.clip(default_fidelity - 0.25 * (0.3 - q) / 0.3, 0.45, 0.85)) if q < 0.3 \
            else float(np.clip(default_fidelity + 0.2 * (q - 0.3), 0.5, 0.9))
    return {"restore": bool(restore), "alpha": alpha if restore else 0.0, "fidelity": fid, "quality": q}


class EnhancementPipeline:
    def __init__(self, runtime: Runtime, models_dir: Path, manifest: dict):
        self.rt = runtime
        self.detector = FaceDetector(runtime, models_dir, manifest)
        self.faces = FaceEnhancer(runtime, models_dir, manifest)
        self.sr = RealESRGANUpscaler(runtime, models_dir, manifest)

    def detect_faces(self, rgb: np.ndarray, analysis: ImageAnalysis, out_scale: float) -> list[DetectedFace]:
        faces = self.detector.detect(rgb)
        for f in faces:
            f.quality = assess_face(rgb, f, analysis.noise_sigma, analysis.jpeg_artifacts, out_scale)
        return faces

    # ------------------------------------------------------------------ quick analysis (/api/analyze)
    def quick_analysis(self, rgb: np.ndarray, fmt: str, jpeg_q: int | None, gray: bool, scale: int) -> dict:
        analysis = analyze_image(rgb, fmt, jpeg_q, gray)
        faces = []
        try:
            faces = self.detector.detect(rgb)
            for f in faces:
                f.quality = assess_face(rgb, f, analysis.noise_sigma, analysis.jpeg_artifacts, scale)
        except Exception as e:  # noqa: BLE001
            log.warning("quick analysis face detection failed: %s", e)
        reconcile_type(analysis, faces)
        params = EnhanceParams(scale=scale)
        plan = make_plan(analysis, params, len(faces), self.faces.gfpgan_available())
        if faces:
            n = sum(face_plan(f, plan, params, FACE_DEFAULT_FIDELITY)["restore"] for f in faces)
            plan.reasons.append(
                f"{len(faces)} face(s): {n} need restoration at {scale}x" if n
                else f"{len(faces)} face(s) already sharp enough at {scale}x - left untouched"
            )
        return {
            "analysis": analysis.as_dict(),
            "faces": [f.summary() for f in faces],
            "recommended": {
                "denoise": round(plan.denoise, 2) if plan.denoise is not None else 0.9,
                "sharpen": round(plan.sharpen, 2),
                "sr_model": plan.sr_model,
                "face_enhance": len(faces) > 0,
            },
            "plan": plan.summary(),
        }

    # ------------------------------------------------------------------------------------ run
    def run(self, img: DecodedImage, params: EnhanceParams, progress: ProgressCb | None = None,
            cancelled: Callable[[], bool] | None = None) -> PipelineResult:
        t_start = time.perf_counter()
        gpu_t0 = self.rt.gpu_seconds
        timings: dict[str, float] = {}
        rgb = img.rgb
        h, w = rgb.shape[:2]
        scale = int(params.scale)
        out_w, out_h = w * scale, h * scale

        def report_progress(stage: str, frac: float = 0.0) -> None:
            if progress:
                label, a, b = STAGES[stage]
                progress(stage, a + (b - a) * float(np.clip(frac, 0, 1)), label)

        def check_cancel() -> None:
            if cancelled and cancelled():
                raise JobCancelled()

        # 1. analysis
        report_progress("analyzing")
        t0 = time.perf_counter()
        analysis = analyze_image(img.rgb, img.format, img.jpeg_quality, img.was_grayscale)
        timings["analysis"] = time.perf_counter() - t0
        check_cancel()

        # 2. faces
        faces: list[DetectedFace] = []
        report_progress("detecting_faces")
        t0 = time.perf_counter()
        if params.face_enhance:
            try:
                faces = self.detect_faces(rgb, analysis, scale)
            except Exception as e:  # noqa: BLE001 - detection failure must not kill the job
                if e.__class__.__name__ == "GpuLost":
                    raise
                log.warning("Face detection failed: %s", e)
        timings["face_detection"] = time.perf_counter() - t0
        check_cancel()

        reconcile_type(analysis, faces)
        plan = make_plan(analysis, params, len(faces), self.faces.gfpgan_available())
        fplans = [face_plan(f, plan, params, FACE_DEFAULT_FIDELITY) for f in faces]
        n_restore = sum(fp["restore"] for fp in fplans)
        if faces:
            plan.reasons.append(
                f"{len(faces)} face(s) found, {n_restore} below quality threshold "
                f"{plan.face_threshold:.2f} -> {'restored with ' + plan.face_model if n_restore else 'left untouched'}"
            )

        # 3. face restoration
        restored: list[RestoredFace] = []
        t0 = time.perf_counter()
        if n_restore:
            report_progress("restoring")
            restored = self.faces.restore(rgb, faces, fplans, plan.face_model,
                                          progress=lambda f: report_progress("restoring", f))
        timings["face_restoration"] = time.perf_counter() - t0
        check_cancel()

        # 4. super-resolution
        report_progress("upscaling")
        t0 = time.perf_counter()
        variant = pick_variant(plan.sr_model, scale)
        if self.sr.rt.substitute(variant.key) != variant.key:
            # on the processor (or a GPU too slow for it) the RRDB models take many minutes a photo, or hang
            # the GPU: the compact model does the work
            variant = VARIANTS[self.sr.rt.substitute(variant.key)]
        sr_out, tstats, mm = self.sr.upscale(rgb, variant, scale, denoise=plan.denoise,
                                             progress=lambda f: report_progress("upscaling", f), cancelled=cancelled)
        timings["upscaling"] = time.perf_counter() - t0
        check_cancel()

        # 5. finalize
        report_progress("finalizing", 0.0)
        t0 = time.perf_counter()
        out = sr_out
        if plan.ai_weight < 0.995:
            classic = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4 if scale > 1 else cv2.INTER_AREA)
            out = cv2.addWeighted(out, plan.ai_weight, classic, 1.0 - plan.ai_weight, 0.0)
            del classic
        report_progress("finalizing", 0.15)

        applied_masks: list = []
        if restored:
            face_variant = variant if variant.key != "realesrgan-anime" else VARIANTS["realesr-general-x4v3"]

            def face_up(face_img: np.ndarray, f: int) -> np.ndarray:
                up, _, _ = self.sr.upscale(face_img, pick_variant(face_variant.key, f), f,
                                           denoise=0.3 if face_variant.dni else None)
                return up

            applied_masks = paste_faces(out, restored, scale, face_upsampler=face_up)
        report_progress("finalizing", 0.35)

        color_params = None
        if plan.color:
            color_params = color_mod.estimate_params(rgb, analysis, plan.color_strength)
            out = color_mod.apply_color(out, color_params)
        report_progress("finalizing", 0.65)

        if plan.sharpen > 0.005:
            out = sharpen(out, amount=plan.sharpen * 1.2, radius=0.7 + 0.25 * max(scale, 1),
                          threshold=2.0, protect=applied_masks)
        report_progress("finalizing", 0.85)

        if plan.keep_grayscale:
            out = to_gray3(out)

        alpha = upscale_alpha(img.alpha, out_w, out_h) if img.alpha is not None else None
        validation = validate_output(rgb, out, (out_h, out_w), plan.color)
        timings["finalizing"] = time.perf_counter() - t0
        report_progress("finalizing", 1.0)

        # 6. report / benchmark (same fields as the server, so the app shows it the same way)
        total = time.perf_counter() - t_start
        ad = self.rt.adapter
        bench = {
            "input": f"{w}x{h}",
            "output": f"{out_w}x{out_h}",
            "model": mm.key,
            "model_label": variant.label,
            "precision": "fp16" if mm.half else "fp32",
            "tile_size": tstats.tile_size,
            "tile_shape": f"{tstats.tile_w}x{tstats.tile_h}",
            "tiles": tstats.tiles,
            "oom_retries": tstats.oom_retries,
            "device": f"{tstats.device} (DirectML, this PC)",
            "gpu": ad.name,
            "vram_total_mb": ad.dedicated_mb if not ad.integrated else ad.shared_mb,
            "gpu_wait_seconds": 0.0,
            "gpu_seconds": round(self.rt.gpu_seconds - gpu_t0, 3),
            "faces_detected": len(faces),
            "faces_restored": len(restored),
            "face_model": plan.face_model if restored else None,
            "seconds": {k: round(v, 3) for k, v in timings.items()},
            "total_seconds": round(total, 3),
            "local": True,
        }
        report = {
            "analysis": analysis.as_dict(),
            "faces": [f.summary() for f in faces],
            "face_restoration": [r.summary() for r in restored],
            "plan": plan.summary(),
            "color": color_params.summary() if color_params else None,
            "validation": validation,
            "benchmark": bench,
            "width": out_w,
            "height": out_h,
        }
        return PipelineResult(rgb=out, alpha=alpha, report=report)
