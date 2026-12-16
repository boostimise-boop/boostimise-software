# PyInstaller recipe: dist\Boostimise Enhancer\Boostimise Enhancer.exe plus its _internal folder (one
# folder, not one file: a one-file exe would unpack itself on every start). Run build.bat, which makes
# the icon and version info this reads, then tests the result and wraps it in the installer.
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

sys.path.insert(0, SPECPATH)
from build import BUILD, ROOT, app_info  # noqa: E402

NAME = app_info()["name"]

# The sidebar imports each page by name (tools/__init__.py), which PyInstaller can't see.
tool_modules = [".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
                for p in (ROOT / "tools").rglob("*.py")] + ["core.selftest"]
# Phone-number metadata is loaded per country at run time (the mobile-number form).
phone_modules = collect_submodules("phonenumbers")
# The local engine (<name>.exe --engine): its modules import each other inside functions. ONNX
# Runtime's DLLs, DirectML.dll among them, come with PyInstaller's onnxruntime hook.
engine_modules = collect_submodules("engine")

a = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "assets" / "logo.png"), "assets"),  # the logo (core/theme.py)
        (str(ROOT / "assets" / "logo-full.png"), "assets"),  # logo with the wordmark (sign-in pages)
        (str(ROOT / "assets" / "*.svg"), "assets"),  # the style sheet's glyphs
        (str(ROOT / "assets" / "flags" / "*.svg"), "assets/flags"),  # country flags of the mobile-number form
    ],
    hiddenimports=tool_modules + phone_modules + engine_modules + ["PySide6.QtWebSockets", "certifi"],
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "torch", "tensorflow", "paddle", "jax", "openvino",
              "playwright", "anthropic", "rapidocr_onnxruntime"],
    noarchive=False,
)
# ~50 MB nobody uses: OpenCV's video decoder and Qt's software OpenGL (the window is plain widgets).
unused = ("opencv_videoio_ffmpeg", "opengl32sw.dll")
a.binaries = [b for b in a.binaries if not any(u in b[0] for u in unused)]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    icon=str(ROOT / "assets" / "icon.ico"),
    version=str(BUILD / "version_info.txt"),
    console=False,
    upx=False,  # UPX-packed Qt DLLs break, and antivirus programs distrust them
)
coll = COLLECT(exe, a.binaries, a.datas, name=NAME, upx=False)
