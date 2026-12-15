"""Installs or completes the Python packages the app needs, in the Python that runs this script
(run.bat runs it with .venv's Python when something is missing):

    .venv\\Scripts\\python.exe packaging\\setup_env.py            install / complete
    .venv\\Scripts\\python.exe packaging\\setup_env.py --check    exit 1 when something is missing

ONNX Runtime comes as two packages that share one folder ("onnxruntime"): the CPU build and the
DirectML build. The app needs the DirectML build - it runs the AI models on the PC's own graphics
card (NVIDIA, AMD and Intel alike). A CPU build left in the environment is replaced.
"""
from __future__ import annotations

import importlib.metadata as md
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = ("PySide6", "PIL", "numpy", "phonenumbers", "onnxruntime", "cv2")
DML = "onnxruntime-directml"
CPU = "onnxruntime"


def has(dist: str) -> bool:
    try:
        md.version(dist)
        return True
    except md.PackageNotFoundError:
        return False


def problems() -> list[str]:
    out = [f"module {m} is missing" for m in MODULES if importlib.util.find_spec(m) is None]
    if not has(DML):
        out.append(f"{DML} is not installed")
    if has(CPU):
        out.append(f"the CPU build of ONNX Runtime ({CPU}) is installed")
    return out


def pip(*args: str):
    print(">", "pip", *args, flush=True)
    subprocess.run([sys.executable, "-m", "pip", *args], check=True)


def dml_requirement() -> str:
    """The pinned DirectML build from requirements.txt (e.g. onnxruntime-directml==1.23.0)."""
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    m = re.search(rf"^\s*({re.escape(DML)}\S*)", text, re.M)
    return m.group(1) if m else DML


def main() -> int:
    if sys.argv[1:2] == ["--check"]:
        found = problems()
        for p in found:
            print(p)
        return 1 if found else 0
    pip("install", "-r", str(ROOT / "requirements.txt"))
    if has(CPU):
        # removing the CPU build deletes the files both share: put the DirectML build's back
        pip("uninstall", "-y", CPU)
        pip("install", "--force-reinstall", "--no-deps", dml_requirement())
    check = subprocess.run([sys.executable, "-c", "import onnxruntime as o; print(o.get_available_providers())"],
                           capture_output=True, text=True)
    if "DmlExecutionProvider" not in check.stdout:
        print("ONNX Runtime has no DirectML:", check.stdout.strip() or check.stderr.strip())
        return 1
    left = problems()
    for p in left:
        print(p)
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
