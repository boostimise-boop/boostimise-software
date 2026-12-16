"""Tiled image->image inference with seam-free overlap blending (the backend's app/processing/tiling.py
on ONNX Runtime + numpy instead of torch tensors).

* The tile grid is planned per image: rectangular tiles, as few and as large as the GPU's memory
  budget allows (``plan_tiles``, unchanged from the backend). Tiles of one pass are uniform.
* Each tile carries ``context`` pixels of real image on every side, cropped from the output.
* Neighbouring tiles overlap; a separable linear ramp blends them (partition of unity), streamed
  row by row so a 96 MP output never needs a float canvas of the whole image.
* Out of GPU memory: the pass restarts with 40 % smaller tiles, down to the smallest size.
* One call must stay short: Windows resets a GPU that does not answer for ~2 s, which a slow laptop
  GPU may do with a big tile (the "device removed" error). The first time a model runs, two calls of
  different size measure how long a call takes on this GPU: a fixed part plus a part per pixel
  (``_probe``, fitted by ``Runtime.speed_fit``); tiles are then sized so a call takes about
  ``target_s``, and a pass whose call still takes over ``hard_s`` starts again with smaller tiles.
"""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from engine.runtime import GpuOutOfMemory

log = logging.getLogger(__name__)

ProgressFn = Callable[[float], None]
CancelFn = Callable[[], bool]


class JobCancelled(RuntimeError):
    pass


class _TooSlow(RuntimeError):
    """One tile call took longer than the GPU may be left alone: the pass starts again with smaller tiles."""

    def __init__(self, sec_per_px: float):
        super().__init__(f"a tile call took {sec_per_px:.2e} s per pixel")
        self.sec_per_px = sec_per_px


# Padded input side of the speed probe's first call: smaller inputs than the smallest tile (64 px + 2 x 24 of
# context) say nothing about real calls (they take a different path in some drivers). The second call is up to
# PROBE_GROWTH x as many pixels, as many as it fits the memory budget and a call is guessed to take under
# ``target_s``; fewer than PROBE_MIN_GROWTH x and there is no second call.
PROBE_SIDE = 128
PROBE_GROWTH, PROBE_MIN_GROWTH = 4.0, 1.5
MAX_EXTRAPOLATION = 6.0        # tiles are at most this many times larger than the largest call measured


@dataclass
class TileSettings:
    tile_pad: int = 16
    overlap: int = 24
    pre_pad: int = 8
    min_side: int = 64
    max_side: int = 1024          # longest tile side (bounds the time of one GPU call)

    @property
    def context(self) -> int:
        return self.tile_pad + self.pre_pad


@dataclass
class TileRunStats:
    tile_size: int = 0
    tile_h: int = 0
    tile_w: int = 0
    tiles: int = 0
    batch_size: int = 1
    oom_retries: int = 0
    seconds: float = 0.0
    device: str = ""
    half: bool = True
    tile_sizes_tried: list[int] = field(default_factory=list)


# GPU working memory per padded *input* pixel (fp16) that DirectML keeps for a tile, measured with
# DXGI on an Intel Arc (the backend's torch/CUDA figures were 8400 / 2150 / 640).
BYTES_PER_PX = {"ESRGAN@4": 12500.0, "ESRGAN@2": 5500.0, "Compact@4": 1000.0}
DEFAULT_BYTES_PER_PX = 12500.0


def bytes_per_pixel(arch: str, scale: int) -> float:
    return BYTES_PER_PX.get(f"{arch}@{scale}", DEFAULT_BYTES_PER_PX)


def _round_up(x: int, m: int) -> int:
    return int(math.ceil(x / m) * m)


def _starts(length: int, tile: int, overlap: int) -> list[int]:
    """Evenly spread start offsets of uniform tiles covering [0, length)."""
    if length <= tile:
        return [0]
    stride = max(1, tile - overlap)
    n = 1 + math.ceil((length - tile) / stride)
    if n == 1:
        return [0]
    step = (length - tile) / (n - 1)
    return [int(round(i * step)) for i in range(n)]


def _tile_len(length: int, n: int, overlap: int) -> int:
    """Shortest tile (multiple of 8) that covers ``length`` with ``n`` tiles."""
    if n <= 1:
        return length
    return min(length, _round_up(math.ceil((length + (n - 1) * overlap) / n), 8))


def plan_tiles(h: int, w: int, max_area: float, context: int, overlap: int,
               max_side: int = 1 << 30, min_side: int = 64) -> tuple[int, int]:
    """Tile shape (th, tw) minimising the padded pixels processed for an h x w image."""
    min_side = max(8, min(min_side, h, w))
    best: tuple[float, int, int, int] | None = None
    n_max = max(1, math.ceil(h / max(min_side - overlap, 8)))
    for ny in range(1, n_max + 1):
        th = _tile_len(h, ny, overlap)
        if th < min_side and ny > 1:
            break
        if th > max_side:
            continue
        tw_cap = min(max_side, int(max_area // (th + 2 * context)) - 2 * context, w)
        if tw_cap < min(min_side, w):
            continue
        nx = 1 if tw_cap >= w else math.ceil((w - overlap) / max(tw_cap - overlap, 1))
        tw = _tile_len(w, nx, overlap)
        while tw > tw_cap:
            nx += 1
            tw = _tile_len(w, nx, overlap)
        n = len(_starts(h, th, overlap)) * len(_starts(w, tw, overlap))
        cost = n * (th + 2 * context) * (tw + 2 * context)
        if best is None or (cost, n) < best[:2]:
            best = (cost, n, th, tw)
    if best is None:
        return min(min_side, h), min(min_side, w)
    return best[2], best[3]


def _ramp_weights(starts: list[int], tile: int, length: int, scale: int) -> list[np.ndarray]:
    out = []
    t_len = min(tile, length)
    for i, s0 in enumerate(starts):
        w = np.ones(t_len * scale, dtype=np.float32)
        if i > 0:
            ov = (starts[i - 1] + t_len - s0) * scale
            if ov > 0:
                w[:ov] = np.minimum(w[:ov], (np.arange(ov, dtype=np.float32) + 0.5) / ov)
        if i < len(starts) - 1:
            ov = (s0 + t_len - starts[i + 1]) * scale
            if ov > 0:
                w[-ov:] = np.minimum(w[-ov:], ((np.arange(ov, dtype=np.float32) + 0.5) / ov)[::-1])
        out.append(np.maximum(w, 1e-4))
    return out


def _weight_sum(starts: list[int], weights: list[np.ndarray], length: int, scale: int) -> np.ndarray:
    total = np.zeros(length * scale, dtype=np.float32)
    for s0, w in zip(starts, weights):
        total[s0 * scale: s0 * scale + len(w)] += w
    return total


class TiledRunner:
    """Runs an image->image network (``forward``: float32 NCHW 0..1 -> float32 NCHW) over any image."""

    def __init__(self, forward: Callable[[np.ndarray], np.ndarray], *, model_scale: int, arch: str,
                 budget_bytes: float, settings: TileSettings, multiple_of: int = 1, device: str = "gpu",
                 speed: Callable[[], tuple[float, float, int] | None] | None = None,
                 note: Callable[[float, int], None] | None = None, target_s: float = 0.0, hard_s: float = 0.0):
        """``speed()``: what was measured of this GPU so far, (fixed seconds, seconds per padded input pixel,
        largest call in pixels) or None; ``note(seconds, pixels)`` reports every tile call (it feeds
        ``speed``); ``target_s`` / ``hard_s``: the length one call should have / may not exceed (0: tiles
        are sized by memory only)."""
        self.forward = forward
        self.speed, self.note = speed, note
        self.target_s, self.hard_s = float(target_s), float(hard_s)
        self.model_scale = int(model_scale)
        self.arch = arch
        self.budget = float(budget_bytes)
        self.s = settings
        self.multiple_of = max(1, int(multiple_of))
        self.device = device

    def run(self, rgb: np.ndarray, out_scale: float | None = None, progress: ProgressFn | None = None,
            cancelled: CancelFn | None = None) -> tuple[np.ndarray, TileRunStats]:
        out_scale = float(out_scale or self.model_scale)
        stats = TileRunStats(device=self.device)
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        mem_area = self.budget / bytes_per_pixel(self.arch, self.model_scale)
        smaller: float | None = None            # a pass that was too slow / out of memory: tiles at most this large
        if self.target_s > 0 and self.speed and self.speed() is None:
            self._probe(mem_area)
        logged = False
        while True:
            area = mem_area
            limit = self._time_area()
            if limit is not None and limit < area:
                if not logged:
                    a, b, _ = self.speed()
                    log.info("A tile call takes %.2f s + %.1f us per pixel here: tiles of at most %d px (%.1f s a call)",
                             a, b * 1e6, limit, self.target_s)
                    logged = True
                area = limit
            if smaller is not None:
                area = min(area, smaller)
            th, tw = plan_tiles(h, w, area, self.s.context, self.s.overlap, self.s.max_side, self.s.min_side)
            try:
                out = self._run_once(rgb, th, tw, out_scale, progress, cancelled, stats)
                stats.seconds = time.perf_counter() - t0
                return out, stats
            except _TooSlow as e:
                small = max(th, tw) <= self.s.min_side
                log.warning("A tile call of %dx%d took too long (%.1f us per pixel)%s", tw, th, e.sec_per_px * 1e6,
                            ": the smallest tile, going on" if small else " -> retrying with smaller tiles")
                if small:
                    self.hard_s = 0.0
                else:
                    # (the call was reported to ``note``: the next ``_time_area`` knows it, too)
                    smaller = 0.6 * (th + 2 * self.s.context) * (tw + 2 * self.s.context)
                if progress:
                    progress(0.0)
            except GpuOutOfMemory:
                stats.oom_retries += 1
                if max(th, tw) <= self.s.min_side:
                    raise GpuOutOfMemory(f"GPU out of memory even at tile size {tw}x{th}px")
                smaller = 0.6 * (th + 2 * self.s.context) * (tw + 2 * self.s.context)
                log.warning("GPU out of memory at tile %dx%d -> retrying with smaller tiles", tw, th)
                if progress:
                    progress(0.0)

    # ------------------------------------------------------------------ private
    def _pad(self, rgb: np.ndarray) -> np.ndarray:
        pad = self.s.context
        if pad <= 0:
            return rgb
        border = cv2.BORDER_REFLECT_101 if min(rgb.shape[:2]) > pad else cv2.BORDER_REPLICATE
        return cv2.copyMakeBorder(rgb, pad, pad, pad, pad, border)

    def _time_area(self) -> float | None:
        """The largest padded tile (pixels) whose call takes about ``target_s`` here; None: not measured / no limit."""
        fit = self.speed() if (self.target_s > 0 and self.speed) else None
        if not fit:
            return None
        a, b, largest = fit
        smallest = (self.s.min_side + 2 * self.s.context) ** 2
        if b <= 0:
            return None
        return max(min((self.target_s - a) / b, MAX_EXTRAPOLATION * largest), smallest)

    def _probe(self, max_area: float) -> None:
        """Times a call or two of this GPU, each size twice (the first call sets the operators up, the second
        counts), and reports them to ``note``. The second, 4x larger call is made only when it fits ``max_area``
        and a call of that size is not guessed (in proportion to the first) to take over ``target_s``."""
        rng = np.random.default_rng(1)
        m = max(self.multiple_of, 8)
        sides = [_round_up(PROBE_SIDE, m)]
        px_prev = t_prev = None
        try:
            while sides:
                s = sides.pop()
                px = s * s
                if px > max_area:
                    break
                x = rng.random((1, 3, s, s), dtype=np.float32)
                self.forward(x)
                t0 = time.perf_counter()
                self.forward(x)
                dt = time.perf_counter() - t0
                if self.note:
                    self.note(dt, px)
                if t_prev is None:                  # the first call is done: how large may the second one be?
                    t_prev, px_prev = dt, px
                    grow = min(PROBE_GROWTH, self.target_s / max(dt, 1e-6), max_area / px)
                    if grow >= PROBE_MIN_GROWTH:
                        sides.append(_round_up(int(math.sqrt(px * grow)), m))
        except GpuOutOfMemory:
            log.info("The speed probe ran out of GPU memory: the tiles are sized by memory only")

    def _infer(self, crop: np.ndarray, ws: int) -> np.ndarray:
        """uint8 HWC crop (with context) -> float32 HWC 0..255 at working scale ``ws``."""
        x = crop.astype(np.float32).transpose(2, 0, 1)[None] * np.float32(1 / 255.0)
        hh, ww = crop.shape[:2]
        m = self.multiple_of
        ph, pw = (-hh) % m, (-ww) % m
        if ph or pw:
            mode = "reflect" if min(hh, ww) > max(ph, pw) else "edge"
            x = np.pad(x, ((0, 0), (0, 0), (0, ph), (0, pw)), mode=mode)
        t0 = time.perf_counter()
        y = self.forward(np.ascontiguousarray(x))[0]
        dt = time.perf_counter() - t0
        px = x.shape[2] * x.shape[3]
        if self.note:
            self.note(dt, px)
        if self.hard_s and dt > self.hard_s and px > 4096:
            raise _TooSlow(dt / px)
        if ph or pw:
            y = y[:, : hh * self.model_scale, : ww * self.model_scale]
        y = y.transpose(1, 2, 0)
        if ws != self.model_scale:
            interp = cv2.INTER_AREA if ws < self.model_scale else cv2.INTER_CUBIC
            y = cv2.resize(np.ascontiguousarray(y), (ww * ws, hh * ws), interpolation=interp)
        np.clip(y, 0.0, 1.0, out=y)
        y *= 255.0
        return y

    def _run_once(self, rgb: np.ndarray, th: int, tw: int, out_scale: float, progress: ProgressFn | None,
                  cancelled: CancelFn | None, stats: TileRunStats) -> np.ndarray:
        h, w = rgb.shape[:2]
        c2 = 2 * self.s.context
        ws = int(out_scale) if float(out_scale).is_integer() else self.model_scale
        out_h, out_w = h * ws, w * ws
        c = self.s.context * ws
        th, tw = min(th, h), min(tw, w)
        ys, xs = _starts(h, th, self.s.overlap), _starts(w, tw, self.s.overlap)
        stats.tile_h, stats.tile_w, stats.tile_size = th, tw, max(th, tw)
        stats.tile_sizes_tried.append(max(th, tw))
        stats.tiles = len(ys) * len(xs)
        padded = self._pad(rgb)
        out = np.empty((out_h, out_w, 3), dtype=np.uint8)

        if stats.tiles == 1:
            if cancelled and cancelled():
                raise JobCancelled()
            res = self._infer(padded[: th + c2, : tw + c2], ws)[c: c + out_h, c: c + out_w]
            res += 0.5
            np.clip(res, 0, 255, out=res)
            out[:] = res
            if progress:
                progress(1.0)
        else:
            self._blend_tiles(padded, out, ys, xs, th, tw, ws, progress, cancelled, stats)
        del padded

        if not float(out_scale).is_integer():
            tw_, th_ = int(round(w * out_scale)), int(round(h * out_scale))
            interp = cv2.INTER_AREA if out_scale < ws else cv2.INTER_LANCZOS4
            out = cv2.resize(out, (tw_, th_), interpolation=interp)
        return out

    def _blend_tiles(self, padded: np.ndarray, out: np.ndarray, ys: list[int], xs: list[int], th: int, tw: int,
                     ws: int, progress: ProgressFn | None, cancelled: CancelFn | None, stats: TileRunStats) -> None:
        ctx = self.s.context
        h, w = padded.shape[0] - 2 * ctx, padded.shape[1] - 2 * ctx
        out_w = out.shape[1]
        wy_list = _ramp_weights(ys, th, h, ws)
        wx_list = _ramp_weights(xs, tw, w, ws)
        inv_wy = 1.0 / _weight_sum(ys, wy_list, h, ws)
        inv_wx = (1.0 / _weight_sum(xs, wx_list, w, ws))[None, :, None]
        c = ctx * ws
        c2 = 2 * ctx
        row_h, tile_w = th * ws, tw * ws
        pending: np.ndarray | None = None
        done = 0
        for ri, y0 in enumerate(ys):
            num = np.zeros((row_h, out_w, 3), dtype=np.float32)
            for ci, x0 in enumerate(xs):
                if cancelled and cancelled():
                    raise JobCancelled()
                res = self._infer(padded[y0: y0 + th + c2, x0: x0 + tw + c2], ws)[c: c + row_h, c: c + tile_w]
                res *= wy_list[ri][:, None, None]
                res *= wx_list[ci][None, :, None]
                ox = x0 * ws
                num[:, ox: ox + tile_w] += res
                done += 1
                if progress:
                    progress(done / stats.tiles)
            if pending is not None:
                num[: pending.shape[0]] += pending
            oy = y0 * ws
            next_oy = ys[ri + 1] * ws if ri + 1 < len(ys) else oy + row_h
            final = next_oy - oy
            rows = num[:final]
            rows *= inv_wy[oy: oy + final, None, None]
            rows *= inv_wx
            rows += 0.5
            np.clip(rows, 0, 255, out=rows)
            out[oy: oy + final] = rows
            pending = num[final:].copy() if final < row_h else None
            del num, rows
