"""ONNX Runtime sessions on the GPU through DirectML (any DirectX 12 GPU: NVIDIA, AMD, Intel).

* One session per model (and per denoise strength of the general model), created on first use and
  kept while memory allows - the ``ModelManager`` of the backend.
* GPU memory is measured, not guessed (``gpu.MemoryMonitor``): DirectML keeps each session's working
  memory after a run (1-1.5 GB for a face model, ~12 KB per pixel of an upscaler tile). Before a
  model loads or a tile runs, the least recently used sessions are unloaded until it fits under
  the limit: the engine's own share of the GPU (``Adapter.memory_budget_mb``), and never more than
  85 % of what Windows currently allows this process - going past that, Windows suspends the GPU
  device of the whole process.
* DirectML executes one ``Run`` at a time: every GPU call goes through ``Runtime.run``, which
  serialises them (the backend's GPU slot).
* GPU drivers do not all compute every model right. When a model is first loaded it runs the
  pack's self-test (engine/verify.py); a model that fails moves down ``LEVELS`` (DirectML without
  the driver's own kernels, then without graph optimizations, then - face models only - the
  processor). The level that passed is remembered per GPU + driver in ``gpu_checks.json``. The helper
  processes below are also where a level that loses the GPU device (the driver's own kernels do on
  some drivers) is found out without harm to the engine: the next level is tried there first.
* A lost device (driver reset, GPU unplugged), or an upscaler no level computes right, makes this
  backend unusable: ``GpuLost`` is raised and the engine reports itself unavailable. The engine
  remembers the adapter (engine/gpu.py ``mark_bad``) and the app starts it again: it then runs on
  another adapter, or - the last resort - on the processor (``Adapter.cpu``: every model on ONNX
  Runtime's CPU provider, slower but independent of any driver).
* Every GPU call is timed (``speed``): the tiler (engine/tiling.py) keeps one call short enough that
  Windows does not take it for a hung GPU and reset it (a call over ~2 s on a slow GPU).
* Making a session holds Python's GIL until it is made, so the engine (its web server included)
  answers nothing meanwhile. With the GPU driver's shader cache filled that takes a second; with it
  empty - the first time this program runs a model on this GPU + driver, since the driver keeps
  one cache per program - the driver compiles the model's GPU code first: 30 s for CodeFormer on
  an Intel Arc, and another 30 s in the face detector's first run. So before the engine first
  uses the GPU (a process sees only the compiled code that was in the cache when it first used
  the GPU), helper processes of this same program (``--engine-prepare``, ``prepare_main``) make
  each model's session and run it once, filling the cache, while the engine waits for them without
  holding the GIL. Which models are prepared is remembered per program + GPU + driver in
  ``gpu_prepared.json``.
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from collections import OrderedDict
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import onnxruntime as ort

from engine.gpu import Adapter, MemoryMonitor

# Test hooks (never set in normal use): BOOSTIMISE_ENGINE_SIMULATE_LOSS=<adapter indexes or "all"> makes
# every GPU call on those adapters fail like a lost device; BOOSTIMISE_ENGINE_SIMULATE_SLOW=<factor> makes
# GPU calls take that many times longer and fails a call that would take over 2 s of simulated time, as
# Windows does with a GPU it takes for hung.
_SIM_LOSS = {x.strip() for x in os.environ.get("BOOSTIMISE_ENGINE_SIMULATE_LOSS", "").split(",") if x.strip()}
# BOOSTIMISE_ENGINE_SIMULATE_CRASH: same, but the engine process dies like a native crash (an access violation)
_SIM_CRASH = {x.strip() for x in os.environ.get("BOOSTIMISE_ENGINE_SIMULATE_CRASH", "").split(",") if x.strip()}
# BOOSTIMISE_ENGINE_SIMULATE_LEVEL_LOSS=<levels>: sessions at those levels (gpu, gpu-safe, ...) lose the device when
# they run, in the engine and in the helper processes alike; "gpu@engine": in the engine only
_SIM_LEVEL_LOSS = {x.strip() for x in os.environ.get("BOOSTIMISE_ENGINE_SIMULATE_LEVEL_LOSS", "").split(",")
                   if x.strip()}
_SIM_LOSS_TEXT = "[ONNXRuntimeError] : 1 : FAIL : simulated 887A0005 The GPU device instance has been suspended"
try:
    _SIM_SLOW = float(os.environ.get("BOOSTIMISE_ENGINE_SIMULATE_SLOW", "") or 1.0)
except ValueError:
    _SIM_SLOW = 1.0
try:
    _SIM_TDR_S = float(os.environ.get("BOOSTIMISE_ENGINE_SIMULATE_TDR_S", "") or 2.0)
except ValueError:
    _SIM_TDR_S = 2.0

log = logging.getLogger(__name__)
MB = 1024 * 1024

GENERAL_MODEL = "realesr-general-x4v3"      # the small, fast upscaler: what slower backends fall back to

# How a model's session is made, fastest first.
LEVELS = ("gpu", "gpu-safe", "gpu-plain", "cpu")
LEVEL_NOTES = {
    "gpu": "DirectML",
    "gpu-safe": "DirectML without the driver's metacommands",
    "gpu-plain": "DirectML without metacommands or graph optimizations",
    "cpu": "the processor",
}
# Models that may run on the processor: small fixed-size inputs (a 512 px face) take a second or
# two there. The upscalers would take minutes there: they need the GPU.
CPU_OK = {"retinaface", "parsenet", "codeformer", "gfpgan"}
# GPU memory a model takes once loaded and self-tested (weights + DirectML's working memory),
# measured on an Intel Arc; replaced by the measurement on this PC after the first load.
FOOTPRINT_MB = {"retinaface": 350, "parsenet": 1250, "codeformer": 1550, "gfpgan": 1000}
FOOTPRINT_SR_MB = 200
# ONNX Runtime fuses MatMul + Add into Gemm; with Intel Arc's driver (32.0.101.6127) DirectML's Gemm
# then computes CodeFormer's transformer wrongly. Unfused, every driver is right, at the same speed.
DISABLED_OPTIMIZERS = ["MatMulAddFusion"]
# DirectML's graph fusion compiles the whole network again for every new input size (4-9 s for the
# face detector on an Intel Arc - every photo has its own size) and runs no faster: off.
SESSION_CONFIG = {"ep.dml.disable_graph_fusion": "1"}
# part of the key under which self-test results are remembered: bump when the session setup changes
# (3: results of the first-run timing / testing of every model; older ones are not trusted;
#  4: the helper processes try the safer levels, and a lost device steps the level down: verdicts of 3 were made
#  without that)
SETUP_VERSION = 4
WINDOWS_SHARE = 0.85            # of the memory Windows allows this process on the GPU
PREPARE_TIMEOUT_S = 300         # a helper process compiling one model's GPU code (30-60 s is usual)
DETECT_CALL_S = 2.0             # the face detector's call on the GPU, at most (it is given smaller images when slower)
SLOW_SESSION_S = 8.0            # a session that took longer to make was compiled in the engine itself
# An upscaler's helper-process test call (a 64 px input, 4096 px) may take this long on the GPU: slower, and even
# the smallest tile (112 px with its context) would not stay under ~1.5 s, so the model is left to the processor /
# the small general model (``slow_models``).
SR_SAMPLE_MAX_S = 0.5
# A model with a fixed input size (a 512 px face) cannot be cut into smaller calls. If one call of it takes longer
# than this on the GPU (measured in the helper process), Windows may take the GPU for hung and reset it: the
# model runs on the processor instead.
try:
    FIXED_CALL_MAX_S = float(os.environ.get("BOOSTIMISE_ENGINE_FIXED_CALL_S", "") or 1.5)
except ValueError:
    FIXED_CALL_MAX_S = 1.5

# checker(model, session, make, run) -> None if the model computes right, else what is wrong.
# make(initializers) gives another session of that model at the same level (denoise blends).
Checker = Callable[[str, ort.InferenceSession, Callable, Callable], "str | None"]


class GpuOutOfMemory(RuntimeError):
    pass


class GpuLost(RuntimeError):
    levels_exhausted = False        # every level of the GPU's settings lost the device already (Runtime.prepare)


class GpuUnreliable(GpuLost):
    """A model computes wrongly on this GPU however it is set up."""


_OOM = ("out of memory", "outofmemory", "8007000e", "e_outofmemory", "failed to allocate", "bad allocation")
_LOST = ("887a0005", "887a0006", "887a0007", "887a0020", "device_removed", "device removed", "device hung",
         "device_hung", "device reset", "been suspended")


def classify(e: BaseException) -> BaseException:
    """ONNX Runtime raises plain RuntimeErrors: tell out-of-memory and a lost device apart."""
    msg = str(e).lower()
    if any(s in msg for s in _LOST):
        return GpuLost(f"The GPU stopped responding ({e})")
    if any(s in msg for s in _OOM):
        return GpuOutOfMemory(str(e))
    return e


def _options(level: str, initializers: dict[str, np.ndarray] | None = None) -> tuple[ort.SessionOptions, list]:
    """How a session of ``level`` is made (the engine's and the helper process's alike: the same
    options compile the same GPU code), and the OrtValues that must outlive it."""
    so = ort.SessionOptions()
    so.enable_mem_pattern = False                       # required by DirectML
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_DISABLE_ALL if level == "gpu-plain"
                                   else ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    so.log_severity_level = 3
    if level != "cpu":
        for k, v in SESSION_CONFIG.items():
            so.add_session_config_entry(k, v)
    keep = []
    for name, arr in (initializers or {}).items():
        v = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr))
        so.add_initializer(name, v)
        keep.append(v)
    return so, keep


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _pb(field: int, value: int | bytes | str) -> bytes:
    """One protobuf field: a varint for an int, else length-delimited."""
    if isinstance(value, int):
        return _pb_varint(field << 3) + _pb_varint(value)
    if isinstance(value, str):
        value = value.encode()
    return _pb_varint(field << 3 | 2) + _pb_varint(len(value)) + value


def _anchor_model() -> bytes:
    """The smallest ONNX model DirectML runs: y = relu(x), x a float[1] (written by hand: the app
    has no ``onnx`` package)."""
    def value(name):  # ValueInfoProto: name, TypeProto{tensor_type{elem_type float, shape [1]}}
        shape = _pb(2, _pb(1, _pb(1, 1)))
        return _pb(1, name) + _pb(2, _pb(1, _pb(1, 1) + shape))
    node = _pb(1, "x") + _pb(2, "y") + _pb(4, "Relu")
    graph = _pb(1, node) + _pb(2, "anchor") + _pb(11, value("x")) + _pb(12, value("y"))
    return _pb(1, 8) + _pb(8, _pb(1, "") + _pb(2, 13)) + _pb(7, graph)


ANCHOR_MODEL = _anchor_model()


def _providers(level: str, device_id: int) -> list:
    if level == "cpu":
        return ["CPUExecutionProvider"]
    opts = {"device_id": str(device_id)}
    if level != "gpu":
        opts["disable_metacommands"] = "true"
    return [("DmlExecutionProvider", opts), "CPUExecutionProvider"]


def program_identity() -> str:
    """The program file this process runs (for a venv's python.exe: the interpreter it starts), its
    size and time - what the GPU driver keeps a shader cache for."""
    path = sys.executable
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                   ctypes.POINTER(wintypes.DWORD)]
        buf = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buf))
        if k32.QueryFullProcessImageNameW(k32.GetCurrentProcess(), 0, buf, ctypes.byref(size)):
            path = buf.value
    except (AttributeError, OSError):
        pass
    try:
        st = os.stat(path)
        return f"{path} ({st.st_size} bytes, {int(st.st_mtime)})"
    except OSError:
        return path


def _sample_feeds(sess: ort.InferenceSession) -> dict[str, np.ndarray]:
    """Small inputs for one run: the sizes the model fixes, a batch of 1 and 64 px where it does not."""
    rng = np.random.default_rng(0)
    feeds = {}
    for i in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else (1 if n == 0 else 64) for n, d in enumerate(i.shape)]
        if "int64" in i.type:
            feeds[i.name] = np.ones(shape, np.int64)
        else:
            x = rng.random(shape, dtype=np.float32)
            feeds[i.name] = x.astype(np.float16) if "float16" in i.type else x
    return feeds


EXIT_PREPARE_LOST = 3           # the helper's GPU device was lost (the engine process is not harmed by it)


def prepare_main(argv: list[str]) -> int:
    """``--engine-prepare <model file> <level> <device id> [result file]``: makes the model's session as the
    engine does and runs it twice, so the GPU driver compiles the model's code into this program's shader
    cache (the engine then makes its own session in about a second) and the second, warm run tells how
    long one call takes on this GPU. The result goes to the result file as JSON: ``run_s``, or ``error``
    (+ ``lost`` when the GPU device was lost - which happens here, in a throw-away process, not in the
    engine). See ``Runtime.prepare``."""
    result: dict = {}
    code = 1
    try:
        path, level, device_id = Path(argv[0]), argv[1], int(argv[2])
        so, _keep = _options(level)
        sess = ort.InferenceSession(str(path), so, providers=_providers(level, device_id),
                                    disabled_optimizers=DISABLED_OPTIMIZERS)
        if level != "cpu" and sess.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectML did not start (ONNX Runtime fell back to the processor)")
        feeds = _sample_feeds(sess)
        if level in _SIM_LEVEL_LOSS:
            raise RuntimeError(_SIM_LOSS_TEXT)
        sess.run(None, feeds)
        t0 = time.perf_counter()
        sess.run(None, feeds)
        result["run_s"] = round(time.perf_counter() - t0, 3)
        code = 0
    except Exception as e:  # noqa: BLE001 - the engine logs it and makes the session itself
        err = classify(e)
        result["error"] = f"{type(e).__name__}: {e}"[:500]
        if isinstance(err, GpuLost):
            result["lost"] = True
            code = EXIT_PREPARE_LOST
        if sys.stderr is not None:
            print(result["error"], file=sys.stderr, flush=True)
    if len(argv) > 3:
        try:
            Path(argv[3]).write_text(json.dumps(result), encoding="utf-8")
        except OSError:
            pass
    return code


class Runtime:
    def __init__(self, adapter: Adapter, budget_mb: int | None = None, checker: Checker | None = None,
                 checks_file: Path | None = None, pack_id: str = "", prepare_cmd: list[str] | None = None,
                 prepared_file: Path | None = None):
        """``prepare_cmd``: how to start this program as a helper that compiles a model's GPU code
        (``... --engine-prepare``; None: never, the engine compiles in its own process)."""
        self.adapter = adapter
        self.device_id = adapter.index
        self.cpu = adapter.cpu                  # the processor is the backend: no DirectML at all
        self._calls: dict[str, dict[int, float]] = {}   # model -> {padded input pixels: seconds of a tile call}
        self._sim_seen: set[tuple] = set()      # test hook: (session, input shapes) that were run before
        self.slow_models: set[str] = set()      # upscalers too slow for this GPU (remembered, see _mark_slow)
        self.lock = threading.Lock()            # one GPU call at a time
        self._cache_lock = threading.RLock()
        self._prepare_lock = threading.Lock()   # one helper process at a time
        self.prepare_cmd = prepare_cmd
        self.prepared_file = prepared_file
        self.prepared_key = (f"{adapter.key} | {program_identity()} | onnxruntime {ort.__version__} "
                             f"| setup {SETUP_VERSION}")
        self._sessions: OrderedDict[str, ort.InferenceSession] = OrderedDict()
        self._key_of: dict[int, str] = {}       # id(session) -> its key
        self._held: dict[str, int] = {}         # key -> working memory its runs took (bytes)
        self._footprint: dict[str, int] = {}    # model -> memory measured after load + self-test
        self._anchor: ort.InferenceSession | None = None   # the newest DirectML session (see _new_anchor)
        self.mem = MemoryMonitor(adapter.index)
        self.cap = int((budget_mb or adapter.memory_budget_mb) * MB)
        self.gpu_seconds = 0.0
        self.lost: str | None = None
        self.checker = checker
        self.checks_file = checks_file
        self.checks_key = f"{adapter.key} | onnxruntime {ort.__version__} | pack {pack_id} | setup {SETUP_VERSION}"
        self.levels: dict[str, str] = {}        # model -> level it passed its self-test at
        self.check_log: dict[str, str] = {}     # model -> self-test outcome, for /api/gpu
        self.slow_models = set(self._remembered().get("~slow", []))
        # model -> the level its helper-process test ran at (a safer one when the device was lost at the faster ones)
        self.start_levels: dict[str, str] = {m: lv for m, lv in self._remembered().get("~level", {}).items()
                                             if lv in LEVELS}

    # -------------------------------------------------------------------- memory
    def memory(self) -> tuple[int, int] | None:
        """(bytes the engine uses on the GPU, bytes it may use now), or None when Windows cannot say."""
        u = self.mem.usage()
        if u is None:
            return None
        used, allowed = u
        return used, min(self.cap, int(allowed * WINDOWS_SHARE)) if allowed else self.cap

    def limit(self) -> int:
        m = self.memory()
        return m[1] if m else self.cap

    def make_room(self, need: int, keep: Iterable[str] = ()) -> bool:
        """Unloads the least recently used sessions (except ``keep``) until ``need`` more bytes fit.
        False if they do not fit even with everything else unloaded."""
        keep = set(keep)
        with self._cache_lock:
            while True:
                m = self.memory()
                if m is not None:
                    used, limit = m
                else:                                   # unmeasurable: count what we know
                    used = sum(self._footprint.get(k.split("@", 1)[0], 0) + self._held.get(k, 0)
                               for k in self._sessions)
                    limit = self.cap
                if used + need <= limit:
                    return True
                victim = next((k for k in self._sessions if k not in keep), None)
                if victim is None:
                    log.info("GPU memory: %d MB in use + %d MB needed > %d MB, nothing more to unload",
                             used // MB, need // MB, limit // MB)
                    return False
                self._evict(victim, f"{used // MB} MB in use, {need // MB} MB needed, limit {limit // MB} MB")

    def _evict(self, key: str, why: str = "") -> None:
        sess = self._sessions.pop(key, None)
        if sess is None:
            return
        self._key_of.pop(id(sess), None)
        self._held.pop(key, None)
        # Destroying a DirectML session while another one runs on the GPU (the analysis of one photo
        # while another is enhanced) suspends the whole GPU device: wait for the running call
        # (lock order everywhere: _cache_lock, then lock).
        with self.lock:
            del sess
            gc.collect()                                 # the session's GPU memory goes with it
        log.info("GPU memory: unloaded %s%s", key, f" ({why})" if why else "")

    def _need_to_load(self, model: str, path: Path) -> int:
        if model in self._footprint:
            return self._footprint[model]
        return int(FOOTPRINT_MB.get(model, FOOTPRINT_SR_MB) * MB)

    # ------------------------------------------------------------------ sessions
    def _create(self, path: Path, level: str, initializers: dict[str, np.ndarray] | None = None
                ) -> ort.InferenceSession:
        so, keep = _options(level, initializers)            # OrtValues in keep must outlive the session
        printed = io.StringIO()
        try:
            # when DirectML fails to start, onnxruntime prints why and quietly falls back to the CPU
            with self.lock, contextlib.redirect_stdout(printed):
                t0 = time.perf_counter()
                sess = ort.InferenceSession(str(path), so, providers=_providers(level, self.device_id),
                                            disabled_optimizers=DISABLED_OPTIMIZERS)
                took = time.perf_counter() - t0
                if level != "cpu":
                    self._new_anchor()
        except Exception as e:  # noqa: BLE001
            raise classify(e) from e
        if took > SLOW_SESSION_S:
            log.warning("Making the session of %s (%s) took %.1fs, the engine answered nothing meanwhile: "
                        "the GPU driver's shader cache was empty", path.stem, level, took)
        if level != "cpu" and sess.get_providers()[0] != "DmlExecutionProvider":
            why = " ".join(printed.getvalue().split())[:600]
            err = classify(RuntimeError(why))
            if isinstance(err, (GpuLost, GpuOutOfMemory)):
                raise err
            raise GpuOutOfMemory(f"DirectML could not create the session: {why or 'no reason given'}")
        sess._boostimise_keep = keep
        sess._boostimise_level = level
        return sess

    def _new_anchor(self) -> None:
        """ONNX Runtime 1.23's DirectML provider crashes (access violation) the next run of every
        other DirectML session once the most recently made one is destroyed - an upscaler unloaded
        to make room for the face detector took the whole engine down. So the newest session is
        always this tiny one, made after every model's session and never unloaded; destroying the
        previous one (no longer the newest) is safe. Called under ``self.lock``."""
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.enable_mem_pattern = False
        self._anchor = ort.InferenceSession(ANCHOR_MODEL, so, providers=_providers("gpu", self.device_id))

    def _create_fitting(self, key: str, path: Path, level: str, initializers=None) -> ort.InferenceSession:
        """_create; out of GPU memory, everything else is unloaded and it is tried once more."""
        try:
            return self._create(path, level, initializers)
        except GpuOutOfMemory as e:
            log.warning("Loading %s ran out of GPU memory (%s): unloading the other models", key, e)
            self.make_room(1 << 62, keep=())
            return self._create(path, level, initializers)

    def _store(self, key: str, sess: ort.InferenceSession) -> None:
        self._sessions[key] = sess
        self._key_of[id(sess)] = key

    def session(self, key: str, path: Path, initializers: dict[str, np.ndarray] | None = None
                ) -> ort.InferenceSession:
        """The session of ``key`` (created on first use). ``key`` is the model's name, optionally with
        ``@variant`` (e.g. a denoise strength); ``initializers`` replace weights of the model file
        by name for such variants. A face model that does not fit into the GPU's memory runs on
        the processor."""
        if self.lost:
            raise GpuLost(self.lost)
        model = key.split("@", 1)[0]
        with self._cache_lock:
            hit = self._sessions.get(key)
            if hit is not None:
                self._sessions.move_to_end(key)
                return hit
            on_cpu = self.cpu or self.levels.get(model) == "cpu" or self._remembered().get(model) == "cpu"
            need = 0 if on_cpu else self._need_to_load(model, path)
            if not on_cpu and not self.make_room(need) and model in CPU_OK and self.levels.get(model) != "cpu":
                log.info("%s needs %d MB of GPU memory, more than this GPU can give: it runs on the processor",
                         model, need // MB)
                self.levels[model] = "cpu"
                self.check_log[model] = "runs on the processor (too little GPU memory)"
            if model not in self.levels:
                m0 = self.memory()
                plain = self._choose_level(model, path)       # the self-test, on first use
                m1 = self.memory()
                if m0 and m1 and self.levels[model] != "cpu":
                    self._footprint[model] = max(m1[0] - m0[0], 16 * MB)
                self._store(model, plain)
                if key == model:
                    return plain
            for other in [k for k in self._sessions if k.startswith(model + "@")]:
                self._evict(other, "another variant is needed")  # one denoise blend at a time
            level = self.levels[model]
            t0 = time.perf_counter()
            sess = self._create_fitting(key, path, level, initializers)
            self._store(key, sess)
            log.info("Loaded %s on %s (%s) in %.2fs", key, self.adapter.name, level, time.perf_counter() - t0)
            return sess

    def _choose_level(self, model: str, path: Path) -> ort.InferenceSession:
        """Find the fastest level at which ``model`` passes its self-test; returns its session there."""
        remembered = self._remembered().get(model)
        levels = ("cpu",) if self.cpu else LEVELS[LEVELS.index(self._start_level(model)):]
        failures = []
        for level in levels:
            if level == "cpu" and model not in CPU_OK and not self.cpu:
                break
            t0 = time.perf_counter()
            try:
                sess = self._create_fitting(model, path, level)
                load_s = time.perf_counter() - t0
                problem = None
                if self.checker is not None:
                    problem = self.checker(model, sess,
                                           lambda inits, _l=level: self._create(path, _l, inits), self.run)
            except (GpuOutOfMemory, GpuLost):
                raise
            except Exception as e:  # noqa: BLE001 - a level that cannot even run the model fails its check
                problem, load_s = f"{type(e).__name__}: {e}", time.perf_counter() - t0
            if problem is None:
                self.levels[model] = level
                self.check_log[model] = f"passed on {LEVEL_NOTES[level]}"
                log.info("Loaded %s on %s (%s) in %.2fs; self-test passed in %.2fs", model, self.adapter.name,
                         level, load_s, time.perf_counter() - t0 - load_s)
                if level != remembered:
                    self._remember(model, level)
                return sess
            failures.append(f"{level}: {problem}")
            log.warning("%s fails its self-test on %s (%s): %s", model, self.adapter.name, level, problem)
        msg = f"{model} does not compute correctly on {self.adapter.name} ({'; '.join(failures)})"
        self.check_log[model] = "failed: " + "; ".join(failures)
        self.lost = msg
        raise GpuUnreliable(msg)

    def unchecked(self, models: list[str]) -> list[str]:
        """Those of ``models`` with no self-test result for this GPU + driver yet."""
        known = self._remembered()
        return [m for m in models if known.get(m) not in LEVELS
                or LEVELS.index(known[m]) < LEVELS.index(self._start_level(m))]

    def _remembered(self) -> dict:
        """What this GPU + driver + program has shown so far: model -> the level it passed its self-test at, and
        ``~slow`` (upscalers too slow for it), ``~level`` (model -> level of its helper-process test)."""
        try:
            return json.loads(self.checks_file.read_text(encoding="utf-8")).get(self.checks_key, {})
        except (AttributeError, OSError, ValueError):
            return {}

    def _save_checks(self, change: Callable[[dict], None]) -> None:
        """Applies ``change`` to this GPU's remembered results and writes them."""
        if self.checks_file is None:
            return
        try:
            data = json.loads(self.checks_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        change(data.setdefault(self.checks_key, {}))
        data = dict(list(data.items())[-8:])                # other GPUs / drivers: keep a few
        try:
            self.checks_file.parent.mkdir(parents=True, exist_ok=True)
            self.checks_file.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError as e:
            log.warning("Could not save the self-test results: %s", e)

    def _remember(self, model: str, level: str) -> None:
        self._save_checks(lambda d: d.__setitem__(model, level))

    def _start_level(self, model: str, at_least: str = LEVELS[0]) -> str:
        """The first level to try for ``model``: the slowest (safest) of ``at_least``, the level its self-test
        passed at on an earlier start, the level its helper-process test ran at, and the level the small general
        model needed there - a driver that loses the device with one model's kernels loses it with the others'."""
        known = [self._remembered().get(model), self.start_levels.get(model),
                 self.start_levels.get(GENERAL_MODEL), at_least]
        return max((lv for lv in known if lv in LEVELS), key=LEVELS.index)

    def step_down(self) -> bool:
        """The GPU device was lost: the next start runs every model one level safer (without the driver's own
        kernels, then also without graph optimizations) before this adapter is given up. Remembered per adapter +
        driver. False when the safest level of the GPU was in use already."""
        used = [LEVELS.index(lv) for lv in self.levels.values() if lv in LEVELS]
        used.append(LEVELS.index(self._start_level(GENERAL_MODEL)))
        nxt = max(used) + 1
        if nxt >= LEVELS.index("cpu"):
            return False
        level = LEVELS[nxt]
        log.warning("The GPU device was lost: the next start runs at %s", LEVEL_NOTES[level])
        self.start_levels[GENERAL_MODEL] = level
        self._save_checks(lambda d: d.setdefault("~level", {}).__setitem__(GENERAL_MODEL, level))
        return True

    def level_of(self, model: str) -> str:
        """The level ``model`` runs at: as its self-test found (now or on an earlier start), else the first it is
        to be tried at."""
        if self.cpu:
            return "cpu"
        return self.levels.get(model) or self._start_level(model)

    # ------------------------------------------------------------- the driver's compile
    def is_prepared(self, path: Path, level: str) -> bool:
        return level == "cpu" or not self.prepare_cmd or f"{path.name}@{level}" in self._prepared()

    def prepare(self, path: Path, level: str) -> bool:
        """Has the GPU driver compile the code of the model at ``path`` for ``level`` in a helper
        process, once per program + GPU + driver (see the module's notes). Only of use before this
        process makes its first session: a process sees only the compiled code that was in the
        driver's cache when it first used the GPU. True when it is prepared; False when it could
        not be (the session is then compiled in the engine itself, as before).

        The helper is a throw-away process, so a level that loses the GPU device (the driver's own
        kernels do on some drivers) is found out here without harm to the engine: the next, safer level
        is tried, and the one that runs is remembered (``start_levels``). Only the small general model - prepared
        first, and the one every photo needs - tries the next levels: the others start at the level it runs at (a
        driver that loses the device with its kernels loses it with theirs), and a loss there is their own (too
        big / slow for this GPU): a face model runs on the processor, an upscaler other than the general one is
        replaced by it (``slow_models``). The general model lost at every level: this GPU is given up."""
        if level == "cpu" or not self.prepare_cmd:
            return False
        model = path.stem
        with self._prepare_lock:
            level = self._start_level(model, level)
            if f"{path.name}@{level}" in self._prepared():
                return True
            lost: str | None = None
            levels = LEVELS[LEVELS.index(level):-1]                 # the GPU's levels, not the processor
            if model != GENERAL_MODEL:
                levels = levels[:1]
            for n, lv in enumerate(levels, 1):
                out = self._helper(path, lv)
                if out.get("ok"):
                    return self._prepared_at(path, lv, out)
                if out.get("lost") and lost is None:
                    lost = out.get("error") or "no reason given"
                if not out.get("retry"):
                    break
                if n < len(levels):
                    log.warning("Preparing %s: %s failed in a test run, %s is tried", model, LEVEL_NOTES[lv],
                                LEVEL_NOTES[levels[n]])
            if lost is None:
                return False
            if model in CPU_OK:
                self._to_processor(model, "the GPU stopped responding in a test run")
            elif model == GENERAL_MODEL:
                err = GpuLost(f"{model}: the GPU stopped responding in a test run ({lost})")
                err.levels_exhausted = True                 # a restart at a safer level would only lose it again
                raise err
            else:
                self._mark_slow(model, "the GPU stopped responding in a test run")
            return False

    def _helper(self, path: Path, level: str) -> dict:
        """One run of the helper process (``prepare_main``) on the model at ``path`` at ``level``:
        ``{"ok": True, "run_s": seconds of a warm call, "took": seconds}`` when it ran, else ``{"error": text,
        "lost": the GPU device was lost, "retry": a safer level may do better}``."""
        model = path.stem
        result_file = path.with_name(f"{model}.prepare-{os.getpid()}.json")
        result_file.unlink(missing_ok=True)
        t0 = time.perf_counter()
        try:
            done = subprocess.run([*self.prepare_cmd, str(path), level, str(self.device_id), str(result_file)],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                  timeout=PREPARE_TIMEOUT_S,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired:
            log.warning("Preparing %s (%s) took over %d s: given up", model, level, PREPARE_TIMEOUT_S)
            return {"error": "no answer", "retry": False}
        except OSError as e:
            log.warning("Preparing %s (%s): the helper process did not start: %s", model, level, e)
            return {"error": str(e), "retry": False}
        took = time.perf_counter() - t0
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = {}
        finally:
            result_file.unlink(missing_ok=True)
        if done.returncode != 0:
            why = result.get("error") or " ".join((done.stderr or b"").decode("utf-8", "replace").split())[-400:]
            log.warning("Preparing %s (%s) failed in %.1fs (exit code %s): %s", model, level, took, done.returncode,
                        why or "no reason given")
            lost = bool(result.get("lost")) or done.returncode == EXIT_PREPARE_LOST
            # a safer level cannot help when DirectML does not start at all or the memory is too small; a crash,
            # a lost device or any other error of the model's run may be the driver's kernels
            low = why.lower()
            level_independent = done.returncode == 1 and any(s in low for s in ("did not start", *_OOM))
            return {"error": why or f"exit code {done.returncode}", "lost": lost, "retry": lost or not level_independent}
        run_s = result.get("run_s")
        log.info("Prepared %s on %s (%s) in %.1fs, one call takes %s", model, self.adapter.name, level, took,
                 f"{run_s:.2f} s" if run_s is not None else "?")
        return {"ok": True, "run_s": run_s, "took": took}

    def _prepared_at(self, path: Path, level: str, out: dict) -> bool:
        """The helper process ran the model at ``level``: what its speed says, and the level is remembered."""
        model, run_s = path.stem, out.get("run_s")
        if level != LEVELS[0] and self.start_levels.get(model) != level:
            log.warning("%s runs at %s: the faster levels lose the GPU device here", model, LEVEL_NOTES[level])
            self.start_levels[model] = level
            self._save_checks(lambda d: d.setdefault("~level", {}).__setitem__(model, level))
        if run_s is not None and run_s > FIXED_CALL_MAX_S and model in CPU_OK:
            self._to_processor(model, f"a call takes {run_s:.1f} s on this GPU")
        elif run_s is not None and run_s > SR_SAMPLE_MAX_S and model not in CPU_OK:
            if model == GENERAL_MODEL:
                raise GpuLost(f"{model}: even the small upscaler is too slow on this GPU "
                              f"(a 64 px call takes {run_s:.1f} s)")
            self._mark_slow(model, f"a 64 px call takes {run_s:.1f} s")
        self._mark_prepared(f"{path.name}@{level}")
        return True

    def _mark_slow(self, model: str, why: str) -> None:
        """The upscaler ``model`` is too slow for this GPU: the small general model does its work."""
        log.warning("%s is too slow for this GPU (%s): the small general model is used instead", model, why)
        self.slow_models.add(model)
        self.check_log[model] = f"too slow for this GPU ({why})"
        slow = sorted(self.slow_models)
        self._save_checks(lambda d: d.__setitem__("~slow", slow))

    def substitute(self, key: str) -> str:
        """The upscaler to use in place of ``key``: the small general model on the processor, or when ``key`` is
        too slow for this GPU (see _mark_slow)."""
        if key != GENERAL_MODEL and (self.cpu or key in self.slow_models):
            return GENERAL_MODEL
        return key

    def _to_processor(self, model: str, why: str) -> None:
        """``model`` is too slow / unsafe for this GPU: it runs on the processor (remembered for this GPU)."""
        log.warning("%s runs on the processor: %s", model, why)
        self.levels[model] = "cpu"
        self.check_log[model] = f"runs on the processor ({why})"
        self._remember(model, "cpu")

    def _prepared(self) -> set[str]:
        try:
            return set(json.loads(self.prepared_file.read_text(encoding="utf-8")).get(self.prepared_key, []))
        except (AttributeError, OSError, ValueError):
            return set()

    def _mark_prepared(self, entry: str) -> None:
        if self.prepared_file is None:
            return
        try:
            data = json.loads(self.prepared_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        entries = set(data.pop(self.prepared_key, [])) | {entry}
        data[self.prepared_key] = sorted(entries)
        data = dict(list(data.items())[-8:])                # other programs / drivers: keep a few
        tmp = self.prepared_file.with_name(f"{self.prepared_file.name}.{os.getpid()}.tmp")
        try:
            self.prepared_file.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(tmp, self.prepared_file)
        except OSError as e:
            log.warning("Could not save which models are prepared: %s", e)
            tmp.unlink(missing_ok=True)

    def loaded(self) -> list[str]:
        with self._cache_lock:
            return list(self._sessions)

    def unload_all(self) -> None:
        with self._cache_lock:
            for key in list(self._sessions):
                self._evict(key)

    def detect_pixels(self) -> int:
        """Most pixels the face detector may be given in one call (~750 bytes of working memory each on the
        GPU; the processor takes minutes over a big image)."""
        if self.cpu:
            return 640 * 480
        area = max(160_000, min(1600 * 1600, 0.5 * self.limit() / 750))
        fit = self.speed_fit("retinaface")
        if fit is None:
            return int(min(area, 640 * 480))       # not timed yet on this GPU: a small first call
        a, b, _ = fit
        return int(max(160_000, min(area, (DETECT_CALL_S - a) / b if b > 0 else area)))

    # --------------------------------------------------------------------- speed
    def note_call(self, model: str, seconds: float, pixels: int) -> None:
        """A call of ``model`` took ``seconds`` for ``pixels`` input pixels: what the tiler sizes the next
        tiles by (``speed_fit``). Calls of the same size are averaged (the first one at a new size takes
        longer); the eight largest sizes are kept."""
        if pixels < 4096:
            return
        calls = self._calls.setdefault(model, {})
        old = calls.get(pixels)
        calls[pixels] = seconds if old is None else 0.5 * seconds + 0.5 * old
        for px in sorted(calls)[:-8]:
            del calls[px]

    def speed_fit(self, model: str) -> tuple[float, float, int] | None:
        """How long a call of ``model`` takes on this PC as (fixed seconds a, seconds per padded input pixel b,
        pixels of the largest call measured): ``a + b * pixels``. Fitted through the largest call and the largest
        one at most 2/3 of its size when the time grows with the size; when it does not (a call is mostly a fixed
        cost), or there is only one size, the largest call alone says it, in proportion: that errs on the side of
        shorter tiles. None: nothing measured yet."""
        calls = self._calls.get(model)
        if not calls:
            return None
        px2 = max(calls)
        t2 = calls[px2]
        smaller = [p for p in calls if p * 1.5 <= px2]
        if smaller:
            px1 = max(smaller)
            t1 = calls[px1]
            if t2 > 1.15 * t1:
                b = (t2 - t1) / (px2 - px1)
                return max(t1 - b * px1, 0.0), b, px2
        return 0.0, t2 / px2, px2

    # ----------------------------------------------------------------------- run
    def run(self, sess: ort.InferenceSession, feeds: dict[str, np.ndarray], need: int | None = None
            ) -> list[np.ndarray]:
        """Runs ``sess``. ``need``: working memory this run takes (bytes), when it depends on the
        input size - other models are unloaded first if it would not fit."""
        if self.lost:
            raise GpuLost(self.lost)
        key = self._key_of.get(id(sess))
        if need is not None and key is not None and not self.cpu:
            extra = need - self._held.get(key, 0)
            if extra > 0:
                self.make_room(extra, keep={key})
        for attempt in (0, 1):
            try:
                return self._run(sess, key, feeds)
            except GpuOutOfMemory:
                if attempt or key is None or len(self._sessions) <= 1:
                    raise
                log.warning("GPU out of memory running %s: unloading the other models and retrying", key)
                self.make_room(1 << 62, keep={key})
        raise AssertionError("unreachable")

    def _run(self, sess, key: str | None, feeds) -> list[np.ndarray]:
        with self.lock:
            before = self.mem.usage()
            t0 = time.perf_counter()
            try:
                if not self.cpu and ("all" in _SIM_CRASH or str(self.device_id) in _SIM_CRASH):
                    os._exit(0xC0000005 - (1 << 32))      # (as a signed int)
                level = getattr(sess, "_boostimise_level", None)
                if not self.cpu and ("all" in _SIM_LOSS or str(self.device_id) in _SIM_LOSS
                                     or level in _SIM_LEVEL_LOSS or f"{level}@engine" in _SIM_LEVEL_LOSS):
                    raise RuntimeError(_SIM_LOSS_TEXT)
                if _SIM_SLOW > 1.0 and not self.cpu:
                    shape = (id(sess), tuple(tuple(v.shape) for v in feeds.values()))
                    if shape not in self._sim_seen:              # the first call of a shape is set-up (CPU work),
                        sess.run(None, feeds)                    # not GPU time: run it once before the timed call
                        self._sim_seen.add(shape)
                    t1 = time.perf_counter()
                    out = sess.run(None, feeds)
                    took = time.perf_counter() - t1
                    time.sleep(took * (_SIM_SLOW - 1.0))
                    if took * _SIM_SLOW > _SIM_TDR_S:
                        raise RuntimeError(f"[ONNXRuntimeError] : 1 : FAIL : simulated 887A0006 a call of "
                                           f"{took * _SIM_SLOW:.1f} s hung the GPU")
                else:
                    out = sess.run(None, feeds)
            except Exception as e:  # noqa: BLE001
                err = classify(e)
                if isinstance(err, GpuLost):
                    self.lost = str(err)
                    log.error("GPU lost (%s, %s): %s", self.adapter.name, key or "?", e)
                raise err from e
            finally:
                self.gpu_seconds += time.perf_counter() - t0
            after = self.mem.usage()
        if key is not None and before and after and after[0] > before[0]:
            self._held[key] = self._held.get(key, 0) + after[0] - before[0]
        return out
