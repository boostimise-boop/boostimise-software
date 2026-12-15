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
  processor). The level that passed is remembered per GPU + driver in ``gpu_checks.json``.
* A lost device (driver reset, GPU unplugged), or an upscaler no level computes right, makes the
  engine unusable: ``GpuLost`` is raised, the engine reports itself unavailable and the app says
  why photos can't be enhanced.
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

log = logging.getLogger(__name__)
MB = 1024 * 1024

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
SETUP_VERSION = 2
WINDOWS_SHARE = 0.85            # of the memory Windows allows this process on the GPU
PREPARE_TIMEOUT_S = 300         # a helper process compiling one model's GPU code (30-60 s is usual)
SLOW_SESSION_S = 8.0            # a session that took longer to make was compiled in the engine itself

# checker(model, session, make, run) -> None if the model computes right, else what is wrong.
# make(initializers) gives another session of that model at the same level (denoise blends).
Checker = Callable[[str, ort.InferenceSession, Callable, Callable], "str | None"]


class GpuOutOfMemory(RuntimeError):
    pass


class GpuLost(RuntimeError):
    pass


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


def prepare_main(argv: list[str]) -> int:
    """``--engine-prepare <model file> <level> <device id>``: makes the model's session as the engine
    does and runs it once, so the GPU driver compiles the model's code into this program's shader
    cache; the engine then makes its own session in about a second (``Runtime.prepare``)."""
    try:
        path, level, device_id = Path(argv[0]), argv[1], int(argv[2])
        so, _keep = _options(level)
        sess = ort.InferenceSession(str(path), so, providers=_providers(level, device_id),
                                    disabled_optimizers=DISABLED_OPTIMIZERS)
        if level != "cpu" and sess.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("DirectML did not start (ONNX Runtime fell back to the processor)")
        sess.run(None, _sample_feeds(sess))
        return 0
    except Exception as e:  # noqa: BLE001 - the engine logs it and makes the session itself
        if sys.stderr is not None:
            print(f"{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        return 1


class Runtime:
    def __init__(self, adapter: Adapter, budget_mb: int | None = None, checker: Checker | None = None,
                 checks_file: Path | None = None, pack_id: str = "", prepare_cmd: list[str] | None = None,
                 prepared_file: Path | None = None):
        """``prepare_cmd``: how to start this program as a helper that compiles a model's GPU code
        (``... --engine-prepare``; None: never, the engine compiles in its own process)."""
        self.adapter = adapter
        self.device_id = adapter.index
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
            need = self._need_to_load(model, path)
            if not self.make_room(need) and model in CPU_OK and self.levels.get(model) != "cpu":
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
        start = LEVELS.index(remembered) if remembered in LEVELS else 0
        failures = []
        for level in LEVELS[start:]:
            if level == "cpu" and model not in CPU_OK:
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
        return [m for m in models if m not in known]

    def _remembered(self) -> dict[str, str]:
        try:
            return json.loads(self.checks_file.read_text(encoding="utf-8")).get(self.checks_key, {})
        except (AttributeError, OSError, ValueError):
            return {}

    def _remember(self, model: str, level: str) -> None:
        if self.checks_file is None:
            return
        try:
            data = json.loads(self.checks_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data.setdefault(self.checks_key, {})[model] = level
        data = dict(list(data.items())[-8:])                # other GPUs / drivers: keep a few
        try:
            self.checks_file.parent.mkdir(parents=True, exist_ok=True)
            self.checks_file.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError as e:
            log.warning("Could not save the self-test results: %s", e)

    def level_of(self, model: str) -> str:
        """The level ``model`` runs at: as its self-test found (now or on an earlier start), else the fastest."""
        return self.levels.get(model) or self._remembered().get(model) or LEVELS[0]

    # ------------------------------------------------------------- the driver's compile
    def is_prepared(self, path: Path, level: str) -> bool:
        return level == "cpu" or not self.prepare_cmd or f"{path.name}@{level}" in self._prepared()

    def prepare(self, path: Path, level: str) -> bool:
        """Has the GPU driver compile the code of the model at ``path`` for ``level`` in a helper
        process, once per program + GPU + driver (see the module's notes). Only of use before this
        process makes its first session: a process sees only the compiled code that was in the
        driver's cache when it first used the GPU. True when it is prepared; False when it could
        not be (the session is then compiled in the engine itself, as before)."""
        if level == "cpu" or not self.prepare_cmd:
            return False
        entry = f"{path.name}@{level}"
        with self._prepare_lock:
            if entry in self._prepared():
                return True
            t0 = time.perf_counter()
            try:
                done = subprocess.run([*self.prepare_cmd, str(path), level, str(self.device_id)],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                      timeout=PREPARE_TIMEOUT_S,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired:
                log.warning("Preparing %s (%s) took over %d s: given up", path.stem, level, PREPARE_TIMEOUT_S)
                return False
            except OSError as e:
                log.warning("Preparing %s (%s): the helper process did not start: %s", path.stem, level, e)
                return False
            took = time.perf_counter() - t0
            if done.returncode != 0:
                why = " ".join((done.stderr or b"").decode("utf-8", "replace").split())[-400:]
                log.warning("Preparing %s (%s) failed in %.1fs (exit code %s): %s", path.stem, level, took,
                            done.returncode, why or "no reason given")
                return False
            log.info("Prepared %s on %s (%s) in %.1fs", path.stem, self.adapter.name, level, took)
            self._mark_prepared(entry)
            return True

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

    # ----------------------------------------------------------------------- run
    def run(self, sess: ort.InferenceSession, feeds: dict[str, np.ndarray], need: int | None = None
            ) -> list[np.ndarray]:
        """Runs ``sess``. ``need``: working memory this run takes (bytes), when it depends on the
        input size - other models are unloaded first if it would not fit."""
        if self.lost:
            raise GpuLost(self.lost)
        key = self._key_of.get(id(sess))
        if need is not None and key is not None:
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
                out = sess.run(None, feeds)
            except Exception as e:  # noqa: BLE001
                err = classify(e)
                if isinstance(err, GpuLost):
                    self.lost = str(err)
                    log.error("GPU lost: %s", e)
                raise err from e
            finally:
                self.gpu_seconds += time.perf_counter() - t0
            after = self.mem.usage()
        if key is not None and before and after and after[0] > before[0]:
            self._held[key] = self._held.get(key, 0) + after[0] - before[0]
        return out
