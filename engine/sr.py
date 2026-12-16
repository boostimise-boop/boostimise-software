"""Real-ESRGAN super-resolution (2x / 4x) with tiled inference (the backend's app/models/realesrgan_model.py).

Variants
--------
realesrgan-x4plus     RRDBNet 23 blocks, x4 - strongest blind restoration (old/degraded photos)
realesrgan-x2plus     RRDBNet, native x2
realesr-general-x4v3  SRVGGNetCompact x4 - fast; denoise strength via DNI with the weak-denoise
                      twin (0 = keep noise, 1 = strong denoise), exactly as the official ``-dn``
realesrgan-anime      RRDBNet 6 blocks, x4 - illustrations / anime / line art
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine.runtime import Runtime
from engine.tiling import CancelFn, ProgressFn, TiledRunner, TileRunStats, TileSettings, bytes_per_pixel

log = logging.getLogger(__name__)
MB = 1024 * 1024
# How long one tile call should take (and may take at most) on the GPU. Windows resets a GPU that does not answer
# for ~2 s, which is about one *step* of a call (the biggest convolution), a small part of the call: a call of
# a few seconds is safe where the GPU is not very slow. On the processor a call may be longer; the limit keeps
# the progress bar moving.
def _env_seconds(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


# BOOSTIMISE_ENGINE_CALL_S: the call length the GPU tiles aim for (0 = size tiles by memory only)
GPU_CALL_S = _env_seconds("BOOSTIMISE_ENGINE_CALL_S", 3.0)
GPU_HARD_S, CPU_CALL_S = GPU_CALL_S * 1.7, 8.0


@dataclass(frozen=True)
class SRVariant:
    key: str
    scale: int
    label: str
    dni: bool = False


VARIANTS: dict[str, SRVariant] = {
    v.key: v
    for v in [
        SRVariant("realesrgan-x4plus", 4, "Real-ESRGAN x4plus"),
        SRVariant("realesrgan-x2plus", 2, "Real-ESRGAN x2plus"),
        SRVariant("realesr-general-x4v3", 4, "Real-ESRGAN general-x4v3", dni=True),
        SRVariant("realesrgan-anime", 4, "Real-ESRGAN x4plus-anime-6B"),
    ]
}


def pick_variant(name: str, out_scale: float) -> SRVariant:
    """x2plus is used for 2x output of the RRDB model (trunk runs at half res -> ~4x faster)."""
    if name == "realesrgan-x4plus" and out_scale <= 2:
        return VARIANTS["realesrgan-x2plus"]
    return VARIANTS[name]


def load_dni(models_dir: Path, meta: dict) -> dict[str, np.ndarray]:
    with np.load(models_dir / meta["file"]) as z:
        return {k: z[k] for k in z.files}


def blend_dni(arrays: dict[str, np.ndarray], meta: dict, dn: float) -> dict[str, np.ndarray]:
    """Official Real-ESRGAN DNI: dn * general + (1 - dn) * wdn, blended in fp32 like the backend."""
    out = {}
    for name, dtype in meta["dtypes"].items():
        mixed = dn * arrays[f"strong/{name}"] + (1.0 - dn) * arrays[f"weak/{name}"]
        out[name] = mixed.astype(np.float16 if dtype == "float16" else np.float32)
    return out


@dataclass
class LoadedModel:
    key: str
    session: object
    scale: int
    arch: str
    multiple_of: int
    half: bool


class RealESRGANUpscaler:
    def __init__(self, runtime: Runtime, models_dir: Path, manifest: dict):
        self.rt = runtime
        self.dir = models_dir
        self.models = manifest["models"]
        self._dni: dict[str, np.ndarray] | None = None
        self._dni_lock = threading.Lock()

    def _dni_weights(self, dn: float) -> dict[str, np.ndarray]:
        meta = self.models["realesr-general-dni"]
        with self._dni_lock:
            if self._dni is None:
                self._dni = load_dni(self.dir, meta)
        return blend_dni(self._dni, meta, dn)

    def load(self, variant: SRVariant, denoise: float | None = None) -> LoadedModel:
        meta = self.models[variant.key]
        path = self.dir / meta["file"]
        if variant.dni:
            dn = 0.5 if denoise is None else float(np.clip(denoise, 0.0, 1.0))
            dn = round(dn * 20) / 20  # quantised so blends can be cached
            key = f"{variant.key}@dn{dn:.2f}"
            inits = None if dn >= 1.0 else self._dni_weights(dn)
            sess = self.rt.session(key, path, initializers=inits)
        else:
            key = variant.key
            sess = self.rt.session(key, path)
        return LoadedModel(key, sess, int(meta["scale"]), meta["arch"], int(meta["multiple_of"]),
                           meta.get("precision") == "fp16")

    def upscale(self, rgb: np.ndarray, variant: SRVariant, out_scale: float, *, denoise: float | None = None,
                progress: ProgressFn | None = None, cancelled: CancelFn | None = None
                ) -> tuple[np.ndarray, TileRunStats, LoadedModel]:
        mm = self.load(variant, denoise)
        bpp = bytes_per_pixel(mm.arch, mm.scale)

        def forward(x: np.ndarray) -> np.ndarray:
            # other models are unloaded first when this tile's working memory would not fit
            return self.rt.run(mm.session, {"input": x}, need=int(bpp * x.shape[2] * x.shape[3]))[0]

        # half of what the engine may use now is for one tile's working memory (models take the rest)
        name = variant.key
        cpu = self.rt.cpu
        runner = TiledRunner(forward, model_scale=mm.scale, arch=mm.arch, budget_bytes=self.rt.limit() * 0.5,
                             settings=TileSettings(), multiple_of=mm.multiple_of,
                             device="cpu" if cpu else f"gpu:{self.rt.device_id}",
                             speed=lambda: self.rt.speed_fit(name),
                             note=lambda dt, px: self.rt.note_call(name, dt, px),
                             target_s=CPU_CALL_S if cpu else GPU_CALL_S, hard_s=0.0 if cpu else GPU_HARD_S)
        out, stats = runner.run(rgb, out_scale=out_scale, progress=progress, cancelled=cancelled)
        stats.half = mm.half
        log.info("SR %s %dx%d -> %dx%d tile=%dx%d tiles=%d oom_retries=%d %.2fs", mm.key, rgb.shape[1], rgb.shape[0],
                 out.shape[1], out.shape[0], stats.tile_w, stats.tile_h, stats.tiles, stats.oom_retries, stats.seconds)
        return out, stats, mm
