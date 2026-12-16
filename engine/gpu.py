"""The graphics adapters of this PC (DXGI), and the one the engine runs on.

DirectML numbers adapters the way ``IDXGIFactory1::EnumAdapters1`` lists them, so the index found
here is the ``device_id`` given to ONNX Runtime's DirectML provider. Software adapters (Microsoft
Basic Render Driver) are skipped. On a laptop with an integrated and a discrete GPU the discrete
one (more dedicated memory) is chosen.

No third-party imports: the app imports this to decide whether local enhancement is possible
before the engine process is started.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass

MB = 1024 * 1024
VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x1022: "AMD", 0x8086: "Intel", 0x5143: "Qualcomm", 0x1414: "Microsoft"}
DXGI_ADAPTER_FLAG_SOFTWARE = 2
DXGI_ERROR_NOT_FOUND = 0x887A0002
CPU_INDEX = -1                  # the processor as a backend: no DirectML, ONNX Runtime's CPU provider
BAD_FOR_S = 7 * 24 * 3600       # an adapter that lost its device is left alone this long (see mark_bad)
BAD_VERSION = 4                 # = runtime.SETUP_VERSION: a build with new ways to run a GPU tries every adapter again


@dataclass
class Adapter:
    index: int                 # DirectML device_id
    name: str
    vendor: str
    vendor_id: int
    dedicated_mb: int          # the GPU's own memory (a carve-out of RAM on most integrated GPUs)
    shared_mb: int             # system RAM the GPU may borrow
    integrated: bool
    device_id: int = 0         # PCI device id
    driver: str = ""           # driver version, e.g. 32.0.101.6987
    cpu: bool = False          # the processor, not a graphics adapter (the last resort: slow but always works)

    @property
    def key(self) -> str:
        """Identifies the GPU and its driver: what a model self-test result holds for."""
        if self.cpu:
            return "Processor"
        return f"{self.name} [{self.vendor_id:04x}:{self.device_id:04x}] driver {self.driver or '?'}"

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def memory_budget_mb(self) -> int:
        """Memory one enhancement may use on this GPU (models + one tile's activations)."""
        if self.cpu:
            return int(min(max(768, self.shared_mb * 0.15), 1536))
        if self.integrated and self.vendor in ("NVIDIA", "AMD") and 256 <= self.dedicated_mb < 2048:
            # a small graphics card with its own memory (a 1 GB laptop NVIDIA): it can't borrow system RAM
            # at speed, and going over its memory makes Windows reset the GPU. Half, with no 1 GB floor.
            return int(self.dedicated_mb * 0.5)
        if self.integrated:
            # integrated GPUs work in shared system RAM: a part of it, never all
            return int(max(1024, min(self.shared_mb * 0.3, 3072)))
        return int(max(1024, self.dedicated_mb * 0.7))


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, text: str) -> "_GUID":
        h = text.strip("{}").replace("-", "")
        return cls(int(h[0:8], 16), int(h[8:12], 16), int(h[12:16], 16),
                   (ctypes.c_ubyte * 8)(*bytes.fromhex(h[16:32])))


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class _AdapterDesc1(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", wintypes.UINT), ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", _LUID), ("Flags", wintypes.UINT)]


_IID_IDXGIFactory1 = "{770aae78-f26f-4dba-a829-253c83d1b387}"
_IID_IDXGIDevice = "{54ec77fa-1377-44e6-8c32-88fd5f44c84c}"
# vtable slots: IUnknown 0-2, IDXGIObject 3-6, IDXGIFactory 7-11, IDXGIFactory1::EnumAdapters1 = 12
#               IUnknown 0-2, IDXGIObject 3-6, IDXGIAdapter 7-9 (CheckInterfaceSupport = 9),
#               IDXGIAdapter1::GetDesc1 = 10
_RELEASE, _ENUM_ADAPTERS1, _CHECK_INTERFACE, _GET_DESC1 = 2, 12, 9, 10


def _driver_version(adapter: ctypes.c_void_p) -> str:
    """The user-mode driver version (IDXGIAdapter::CheckInterfaceSupport), e.g. 32.0.101.6987."""
    v = ctypes.c_ulonglong()
    try:
        hr = _method(adapter, _CHECK_INTERFACE, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_ulonglong))(
            adapter, ctypes.byref(_GUID.parse(_IID_IDXGIDevice)), ctypes.byref(v))
    except OSError:
        return ""
    if hr != 0:
        return ""
    n = v.value
    return f"{n >> 48}.{(n >> 32) & 0xFFFF}.{(n >> 16) & 0xFFFF}.{n & 0xFFFF}"


def _method(obj: ctypes.c_void_p, slot: int, restype, *argtypes):
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[slot])


def _release(obj: ctypes.c_void_p) -> None:
    if obj:
        _method(obj, _RELEASE, wintypes.ULONG)(obj)


def list_adapters() -> list[Adapter]:
    """Every hardware graphics adapter, in DirectML's numbering. Empty when there is none (or not Windows)."""
    if sys.platform != "win32":
        return []
    try:
        dxgi = ctypes.WinDLL("dxgi")
    except OSError:
        return []
    create = dxgi.CreateDXGIFactory1
    create.restype = ctypes.HRESULT
    create.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    factory = ctypes.c_void_p()
    try:
        create(ctypes.byref(_GUID.parse(_IID_IDXGIFactory1)), ctypes.byref(factory))
    except OSError:
        return []
    out: list[Adapter] = []
    try:
        enum = _method(factory, _ENUM_ADAPTERS1, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))
        for i in range(16):
            adapter = ctypes.c_void_p()
            hr = enum(factory, i, ctypes.byref(adapter)) & 0xFFFFFFFF
            if hr == DXGI_ERROR_NOT_FOUND or not adapter:
                break
            try:
                desc = _AdapterDesc1()
                if _method(adapter, _GET_DESC1, ctypes.c_long, ctypes.POINTER(_AdapterDesc1))(
                        adapter, ctypes.byref(desc)) != 0:
                    continue
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE or desc.VendorId == 0x1414:
                    continue
                dedicated = int(desc.DedicatedVideoMemory // MB)
                vendor = VENDORS.get(desc.VendorId, f"0x{desc.VendorId:04X}")
                # Intel Arc A-series / NVIDIA / Radeon cards have >= 2 GB of their own memory; an
                # integrated GPU only a small carve-out (AMD APUs up to a few GB, set in the BIOS)
                integrated = dedicated < (4096 if vendor == "AMD" else 2048)
                out.append(Adapter(i, desc.Description.strip(), vendor, int(desc.VendorId), dedicated,
                                   int(desc.SharedSystemMemory // MB), integrated, int(desc.DeviceId),
                                   _driver_version(adapter)))
            finally:
                _release(adapter)
    finally:
        _release(factory)
    return out


class _VideoMemoryInfo(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64), ("CurrentReservation", ctypes.c_uint64)]


_IID_IDXGIAdapter3 = "{645967a4-1392-4310-a798-8053ce3e93fd}"
# IDXGIAdapter3 vtable: ... IDXGIAdapter2::GetDesc2 = 11, 12-13 content protection, QueryVideoMemoryInfo = 14
_QUERY_INTERFACE, _QUERY_VIDEO_MEMORY_INFO = 0, 14


class MemoryMonitor:
    """This process's use of the adapter's memory, as Windows counts it (IDXGIAdapter3::QueryVideoMemoryInfo):
    what DirectML really holds - model weights and the working memory each session keeps after a run."""

    def __init__(self, index: int):
        self._adapter = ctypes.c_void_p()
        self._query = None
        if sys.platform != "win32" or index < 0:      # index < 0: the processor, no adapter to ask
            return
        try:
            dxgi = ctypes.WinDLL("dxgi")
            create = dxgi.CreateDXGIFactory1
            create.restype = ctypes.HRESULT
            create.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
            factory = ctypes.c_void_p()
            create(ctypes.byref(_GUID.parse(_IID_IDXGIFactory1)), ctypes.byref(factory))
        except OSError:
            return
        try:
            a1 = ctypes.c_void_p()
            enum = _method(factory, _ENUM_ADAPTERS1, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))
            if enum(factory, index, ctypes.byref(a1)) != 0 or not a1:
                return
            try:
                qi = _method(a1, _QUERY_INTERFACE, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
                if qi(a1, ctypes.byref(_GUID.parse(_IID_IDXGIAdapter3)), ctypes.byref(self._adapter)) != 0:
                    self._adapter = ctypes.c_void_p()
                    return
            finally:
                _release(a1)
            self._query = _method(self._adapter, _QUERY_VIDEO_MEMORY_INFO, ctypes.c_long, wintypes.UINT, ctypes.c_int,
                                  ctypes.POINTER(_VideoMemoryInfo))
        finally:
            _release(factory)

    @property
    def available(self) -> bool:
        return self._query is not None

    def usage(self) -> tuple[int, int] | None:
        """(bytes this process uses, bytes Windows lets it use) on the adapter's own memory
        (VRAM; on an integrated GPU the shared RAM), or None when it cannot be read."""
        if self._query is None:
            return None
        info = _VideoMemoryInfo()
        if self._query(self._adapter, 0, 0, ctypes.byref(info)) != 0:      # node 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL
            return None
        return int(info.CurrentUsage), int(info.Budget)

    def __del__(self):
        try:
            _release(self._adapter)
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass


def total_ram_mb() -> int:
    """Installed RAM (the processor backend's share of it is the engine's memory budget)."""
    class _Mem(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64), ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64), ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    try:
        m = _Mem()
        m.dwLength = ctypes.sizeof(_Mem)
        if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(m)):
            return int(m.ullTotalPhys // MB)
    except (OSError, AttributeError):
        pass
    return 8192


def cpu_adapter() -> Adapter:
    """The processor as a backend: used when this PC has no usable graphics adapter, or each one
    stopped working (the device was lost). Slower than a GPU, but it does not depend on a driver."""
    return Adapter(CPU_INDEX, "Processor", "CPU", 0, 0, total_ram_mb(), True, 0, "", True)


def best_adapter(adapters: list[Adapter] | None = None) -> Adapter:
    """The backend to run on. BOOSTIMISE_ENGINE_DEVICE (an adapter index, or ``cpu``) forces one;
    otherwise the strongest adapter that has not lost its device lately (see mark_bad), and the
    processor when there is none."""
    forced = os.environ.get("BOOSTIMISE_ENGINE_DEVICE", "").strip().lower()
    if forced == "cpu":
        return cpu_adapter()
    adapters = list_adapters() if adapters is None else adapters
    if forced.isdigit():
        match = next((a for a in adapters if a.index == int(forced)), None)
        if match:
            return match
    bad = _bad_adapters()
    good = [a for a in adapters if a.key not in bad]
    if not good:
        return cpu_adapter()
    # discrete before integrated, then the most memory this engine may use on it (a 1 GB laptop card
    # ranks below an integrated GPU that can borrow 6 GB)
    return max(good, key=lambda a: (not a.integrated, a.memory_budget_mb, a.dedicated_mb))


def _bad_file():
    from core.paths import DATA_DIR
    return DATA_DIR / "engine" / "bad_adapters.json"


def _bad_records() -> dict[str, dict]:
    """The adapters left alone now: {key: {"t": when, "why": text, "v": BAD_VERSION}}. A record of an older
    build (BAD_VERSION), or older than BAD_FOR_S, is forgotten: an update, or a week, tries the adapter again."""
    try:
        data = json.loads(_bad_file().read_text(encoding="utf-8"))
    except (OSError, ValueError, ImportError):
        return {}
    if not isinstance(data, dict):
        return {}
    now = time.time()
    return {k: r for k, r in data.items()
            if isinstance(r, dict) and r.get("v") == BAD_VERSION and isinstance(r.get("t"), (int, float))
            and now - r["t"] < BAD_FOR_S}


def _bad_adapters() -> set[str]:
    return set(_bad_records())


def mark_bad(adapter: Adapter, why: str = "") -> None:
    """This adapter's device was lost (Windows reset it) or it could not run the models: the next start
    uses another adapter, or the processor. ``why``: what to tell the user (``describe_failure``).
    Forgotten after a week, with an update, or by clear_bad() (Try again)."""
    if adapter.cpu:
        return
    try:
        path = _bad_file()
        data = _bad_records()
        data[adapter.key] = {"t": time.time(), "why": why[:300], "v": BAD_VERSION}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except (OSError, ImportError):
        pass


def bad_info() -> list[dict]:
    """The adapters left alone now, newest first: [{"adapter": name, "why": text, "when": time}]."""
    return [{"adapter": k.split(" [")[0], "why": r.get("why") or "", "when": r["t"]}
            for k, r in sorted(_bad_records().items(), key=lambda kv: -kv[1]["t"])]


_LOSS_WORDS = ("device_removed", "device removed", "device hung", "device_hung", "device reset", "been suspended",
               "stopped responding")


def device_lost(why: str) -> bool:
    """Does ``why`` say the GPU device was lost (Windows reset the adapter: DXGI_ERROR_DEVICE_REMOVED / HUNG /
    RESET / DRIVER_INTERNAL_ERROR)?"""
    low = why.lower()
    return bool(re.search(r"887a00(?:05|06|07|20)", low)) or any(s in low for s in _LOSS_WORDS)


def describe_failure(why: str) -> str:
    """What happened to an adapter, in a few plain words after its name ("<name> stopped responding ...")."""
    low = why.lower()
    code = re.search(r"887a00(?:05|06|07|20)", low)
    if "too slow" in low:
        took = re.search(r"takes? ([0-9.]+) s", low)
        return "was too slow to be of use" + (f" (a small test took {took.group(1)} s)" if took else "")
    if "does not compute correctly" in low:
        return "gave wrong results"
    if "exit code" in low and ("stopped" in low or "crash" in low):
        c = re.search(r"exit code (\S+?)\)?\.?$", low.strip())
        return "crashed the enhancer" + (f" (exit code {c.group(1)})" if c else "")
    if "did not get ready" in low or "stopped answering" in low:
        return "hung while the enhancer started"
    if device_lost(why):
        return "stopped responding" + (f" (error {code.group(0).upper()})" if code else "")
    if "887a0004" in low or "not supported on this system" in low:
        return "does not support the enhancer"
    if any(s in low for s in ("out of memory", "outofmemory", "failed to allocate", "8007000e")):
        return "ran out of its own memory"
    if "directml" in low and ("could not" in low or "did not start" in low):
        return "could not start the enhancer"
    one = " ".join(why.split())
    return f"failed ({one[:90]})" if one else "could not be used"


def clear_bad() -> None:
    try:
        _bad_file().unlink()
    except (OSError, ImportError):
        pass


if __name__ == "__main__":
    for a in list_adapters():
        print(a, f"budget {a.memory_budget_mb} MB")
    print("chosen:", best_adapter())
