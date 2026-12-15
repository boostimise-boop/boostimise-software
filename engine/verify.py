"""The model pack's self-test: every model is run once on this PC's GPU, on a small input, and its
output compared with what PyTorch made of the same input (stored in the pack's selftest.npz by
packaging/engine_models.py). Graphics drivers do not all compute every network right - on an
Intel Arc, DirectML's fused Gemm garbled CodeFormer's codebook choices while the faces still
looked plausible - so a wrong result must be noticed by the engine, not by the customer.

Runtime (engine/runtime.py) calls the check when a model is first loaded and moves a failing model
to safer settings. The thresholds leave room for fp16 rounding on any GPU (the upscalers compute
in fp16, as on the server) and catch real errors (a wrong result is typically 15-40 dB lower).
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from engine.faces import faces_to_input
from engine.sr import blend_dni, load_dni

log = logging.getLogger(__name__)

SR_MIN_PSNR = 35.0          # dB, upscalers (fp16) vs PyTorch fp32; a right result is 45-60 dB
FACE_MIN_PSNR = 35.0        # dB, CodeFormer / GFPGAN output, range -1..1; right is 75-90 dB
CODES_MIN_SAME = 0.90       # CodeFormer codebook choices equal to PyTorch's (right: ~100 %)
PARSE_MIN_SAME = 0.98       # ParseNet pixels in the same class (right: ~100 %)
DETECT_MAX_DIFF = {"loc": 0.05, "conf": 0.02, "landmarks": 0.05}   # RetinaFace, max |difference|


def psnr(a: np.ndarray, b: np.ndarray, peak: float) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else float(10 * np.log10(peak * peak / mse))


class SelfTest:
    def __init__(self, models_dir: Path, manifest: dict):
        self.dir = models_dir
        self.manifest = manifest
        self.models = manifest["models"]
        self._data: dict[str, np.ndarray] | None = None
        self._lock = threading.Lock()

    def data(self) -> dict[str, np.ndarray]:
        with self._lock:
            if self._data is None:
                name = self.manifest.get("selftest")
                if not name or not (self.dir / name).is_file():
                    self._data = {}
                else:
                    with np.load(self.dir / name) as z:
                        self._data = {k: z[k] for k in z.files}
            return self._data

    def __call__(self, model: str, sess, make: Callable, run: Callable) -> str | None:
        """None if ``model`` computes right with ``sess``, else what is wrong."""
        d = self.data()
        if not d:
            return None                                  # a pack without a self-test
        kind = self.models.get(model, {}).get("kind")
        if kind == "sr":
            return self._sr(model, sess, make, run, d)
        if model == "retinaface":
            return self._retinaface(sess, run, d)
        if model == "parsenet":
            return self._parsenet(sess, run, d)
        if model == "codeformer":
            return self._codeformer(sess, run, d)
        if model == "gfpgan":
            return self._gfpgan(sess, run, d)
        return None

    # ------------------------------------------------------------------------------ checks
    @staticmethod
    def _sr_input(d: dict) -> np.ndarray:
        return np.ascontiguousarray(d["image/sr"].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)

    def _sr(self, model: str, sess, make: Callable, run: Callable, d: dict) -> str | None:
        want = d.get(f"expect/{model}/output")
        if want is None:
            return None
        x = self._sr_input(d)
        p = psnr(np.clip(run(sess, {"input": x})[0], 0, 1), want.astype(np.float32), 1.0)
        if p < SR_MIN_PSNR:
            return f"output {p:.1f} dB from the reference (needs {SR_MIN_PSNR:.0f})"
        dni = self.models.get("realesr-general-dni")
        want = d.get(f"expect/{model}@dn0.50/output")
        if dni and dni.get("base") == model and want is not None:
            blended = make(blend_dni(load_dni(self.dir, dni), dni, 0.5))
            p = psnr(np.clip(run(blended, {"input": x})[0], 0, 1), want.astype(np.float32), 1.0)
            if p < SR_MIN_PSNR:
                return f"denoise blend {p:.1f} dB from the reference (needs {SR_MIN_PSNR:.0f})"
        return None

    def _retinaface(self, sess, run: Callable, d: dict) -> str | None:
        if "image/retina" not in d:
            return None
        mean = np.array(self.models["retinaface"]["mean_bgr"], np.float32)
        x = np.ascontiguousarray((d["image/retina"].astype(np.float32) - mean).transpose(2, 0, 1)[None])
        got = dict(zip(("loc", "conf", "landmarks"), run(sess, {"input": x})))
        for name, limit in DETECT_MAX_DIFF.items():
            want = d.get(f"expect/retinaface/{name}")
            if want is None:
                continue
            diff = float(np.abs(got[name] - want).max())
            if not diff <= limit:                                     # NaN fails too
                return f"{name} differs by {diff:.3f} from the reference (at most {limit})"
        return None

    def _parsenet(self, sess, run: Callable, d: dict) -> str | None:
        want = d.get("expect/parsenet/classes")
        if want is None:
            return None
        got = run(sess, {"input": faces_to_input(d["image/face"])})[0]
        same = float(np.mean(got.astype(np.int64) == want.astype(np.int64)))
        if same < PARSE_MIN_SAME:
            return f"{same * 100:.1f} % of pixels in the reference's class (needs {PARSE_MIN_SAME * 100:.0f} %)"
        return None

    def _codeformer(self, sess, run: Callable, d: dict) -> str | None:
        want = d.get("expect/codeformer/output")
        if want is None:
            return None
        out = run(sess, {"input": faces_to_input(d["image/face"]), "weight": np.array([0.7], np.float32)})
        codes = d.get("expect/codeformer/codes")
        if codes is not None and len(out) > 1:
            same = float(np.mean(out[1].reshape(-1).astype(np.int64) == codes.reshape(-1).astype(np.int64)))
            if same < CODES_MIN_SAME:
                return (f"{same * 100:.0f} % of the codebook choices match the reference "
                        f"(needs {CODES_MIN_SAME * 100:.0f} %)")
        p = psnr(np.clip(out[0], -1, 1), want.astype(np.float32), 2.0)
        if p < FACE_MIN_PSNR:
            return f"face {p:.1f} dB from the reference (needs {FACE_MIN_PSNR:.0f})"
        return None

    def _gfpgan(self, sess, run: Callable, d: dict) -> str | None:
        want = d.get("expect/gfpgan/output")
        if want is None:
            return None
        out = run(sess, {"input": faces_to_input(d["image/face"])})[0]
        p = psnr(np.clip(out, -1, 1), want.astype(np.float32), 2.0)
        if p < FACE_MIN_PSNR:
            return f"face {p:.1f} dB from the reference (needs {FACE_MIN_PSNR:.0f})"
        return None
