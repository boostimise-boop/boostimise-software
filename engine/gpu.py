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
import os
import sys
from ctypes import wintypes
from dataclasses import asdict, dataclass

MB = 1024 * 1024
VENDORS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x1022: "AMD", 0x8086: "Intel", 0x5143: "Qualcomm", 0x1414: "Microsoft"}
DXGI_ADAPTER_FLAG_SOFTWARE = 2
DXGI_ERROR_NOT_FOUND = 0x887A0002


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

    @property
    def key(self) -> str:
        """Identifies the GPU and its driver: what a model self-test result holds for."""
        return f"{self.name} [{self.vendor_id:04x}:{self.device_id:04x}] driver {self.driver or '?'}"

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def memory_budget_mb(self) -> int:
        """Memory one enhancement may use on this GPU (models + one tile's activations)."""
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
        if sys.platform != "win32":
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


def best_adapter(adapters: list[Adapter] | None = None) -> Adapter | None:
    """The adapter to run on: BOOSTIMISE_ENGINE_DEVICE (an index) if set, else the strongest one."""
    adapters = list_adapters() if adapters is None else adapters
    if not adapters:
        return None
    forced = os.environ.get("BOOSTIMISE_ENGINE_DEVICE", "").strip()
    if forced.isdigit():
        match = next((a for a in adapters if a.index == int(forced)), None)
        if match:
            return match
    # discrete before integrated, then the most memory of its own
    return max(adapters, key=lambda a: (not a.integrated, a.dedicated_mb))


if __name__ == "__main__":
    for a in list_adapters():
        print(a, f"budget {a.memory_budget_mb} MB")
    print("chosen:", best_adapter())
