"""The engine's AI models ("model pack"): the backend's weights converted to ONNX by
packaging/engine_models.py, published as one ZIP and downloaded once into the data folder.

The ZIP's size and SHA-256 are pinned here, so the app only installs the exact pack it was built
for. Where it is downloaded from can change without a new app: BOOSTIMISE_ENGINE_MODELS_URL, else
``app_settings.engine_models_url`` in Supabase (if that column exists), else DEFAULT_URL.

No third-party imports: the app window imports this to show the download state.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Callable

from core.paths import DATA_DIR

PACK_VERSION = 1
PACK_NAME = f"boostimise-engine-models-{PACK_VERSION}.zip"
PACK_SIZE = 553404769  # bytes, set by packaging/engine_models.py
PACK_SHA256 = "9726c22e2337f533f710610c33b6b16f05f3eca97dc2ae0bbb7bfa5d920c18d1"  # set by packaging/engine_models.py
DEFAULT_URL = ("https://github.com/boostimise-boop/boostimiseios/releases/download/"
               f"engine-models-{PACK_VERSION}/{PACK_NAME}")

ENGINE_DIR = DATA_DIR / "engine"
MODELS_DIR = ENGINE_DIR / f"models-{PACK_VERSION}"
MANIFEST = "manifest.json"


class PackError(RuntimeError):
    pass


def pack_url(supabase_value: str | None = None) -> str:
    return (os.environ.get("BOOSTIMISE_ENGINE_MODELS_URL") or supabase_value or DEFAULT_URL).strip()


def read_manifest(folder: Path = MODELS_DIR) -> dict | None:
    try:
        return json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def installed(folder: Path = MODELS_DIR) -> bool:
    """Every file of the pack is there with its expected size (cheap: no hashing)."""
    m = read_manifest(folder)
    if not m or m.get("pack") != PACK_VERSION:
        return False
    try:
        return all((folder / name).stat().st_size == f["size"] for name, f in m.get("files", {}).items())
    except OSError:
        return False


def sha256_file(path: Path, progress: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    done = 0
    with open(path, "rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done)
    return h.hexdigest()


def install_zip(zip_path: Path, folder: Path = MODELS_DIR, check_pin: bool = True) -> None:
    """Verify a downloaded pack and unpack it into ``folder`` (all or nothing)."""
    if check_pin:
        if PACK_SIZE and zip_path.stat().st_size != PACK_SIZE:
            raise PackError(f"The model download is incomplete ({zip_path.stat().st_size} of {PACK_SIZE} bytes).")
        if PACK_SHA256 and sha256_file(zip_path) != PACK_SHA256:
            raise PackError("The model download is damaged (checksum mismatch).")
    tmp = folder.with_name(folder.name + ".unpack")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                name = Path(info.filename).name  # flat pack: never trust folder parts
                if not name or info.is_dir():
                    continue
                with zf.open(info) as src, open(tmp / name, "wb") as dst:
                    shutil.copyfileobj(src, dst, 4 << 20)
        if not installed(tmp):
            raise PackError("The model pack is incomplete.")
        shutil.rmtree(folder, ignore_errors=True)
        tmp.replace(folder)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # older packs are no longer used
    for old in ENGINE_DIR.glob("models-*"):
        if old.is_dir() and old != folder and not old.name.endswith(".unpack"):
            shutil.rmtree(old, ignore_errors=True)
