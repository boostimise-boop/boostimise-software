"""`Boostimise Enhancer.exe --selftest <report.txt>`: opens every page and loads what the pages only
load later (the style sheet's glyphs, the Photo Enhancer's local GPU engine, Supabase over HTTPS and
Realtime), writes one line per check to the report and quits with 1 if anything failed ("skip"
lines, e.g. no internet, are not failures).

packaging/build.py runs it on the packaged app, so a file or module that PyInstaller missed
shows up at build time instead of on somebody's PC.
"""
from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path


def ui_glyphs():
    """The logo and the check marks and arrows the style sheet draws (assets/*.svg, read by Qt's
    SVG plugin)."""
    from PySide6.QtGui import QImage

    from core import theme
    from core.paths import ASSETS

    bad = [name for name in ("logo.png", "logo-full.png", *theme.UI_ICONS) if QImage(str(ASSETS / name)).isNull()]
    assert not bad, f"missing or unreadable {bad}"














def local_engine():
    """The Photo Enhancer's engine for this PC's GPU: its modules load (ONNX Runtime with DirectML,
    OpenCV, NumPy), and ``Boostimise Enhancer.exe --engine`` starts in its own process and answers. The AI
    models are not part of the build, so with a fresh data folder it answers "not downloaded yet"."""
    import importlib
    import os
    import secrets
    import subprocess
    import time

    import onnxruntime as ort

    from core import net
    from core.local_gpu import free_port
    from core.paths import FROZEN, ROOT

    for name in ("server", "jobs", "pipeline", "runtime", "faces", "sr", "tiling", "verify", "gpu", "models",
                 "quality", "color", "sharpening", "image_utils"):
        importlib.import_module(f"engine.{name}")
    providers = ort.get_available_providers()
    assert "DmlExecutionProvider" in providers, f"ONNX Runtime has no DirectML: {providers}"
    port, token = free_port(), secrets.token_urlsafe(24)
    cmd = ([sys.executable] if FROZEN else [sys.executable, str(ROOT / "app.py")]) + [
        "--engine", "--port", str(port), "--parent-pid", str(os.getpid())]
    proc = subprocess.Popen(cmd, env={**os.environ, "BOOSTIMISE_ENGINE_TOKEN": token}, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        started = time.monotonic()
        while True:
            assert proc.poll() is None, f"the engine stopped (exit code {proc.returncode})"
            try:
                health = net.get_json(f"http://127.0.0.1:{port}/{token}/api/health", timeout=5)
                if health.get("status") != "starting":
                    break
            except net.HttpError:
                pass
            assert time.monotonic() - started < 120, "the engine did not answer within 2 minutes"
            time.sleep(0.3)
        assert health.get("local") is True, f"unexpected answer {health!r}"
        reason = health.get("reason") or ""
        assert health["status"] == "ok" or "not downloaded" in reason or "can't run" in reason, reason
    finally:
        proc.kill()
        proc.wait(10)






def enhancer_fallback():
    """What the enhancer tells the user when this PC's graphics hardware fails and it runs on the processor
    (engine/gpu.py): the plain-words reason, in the neutral wording of the app, and the lost-device test that
    makes the engine start again one level safer."""
    from engine import gpu

    lost = "GpuLost: The GPU stopped responding ([ONNXRuntimeError] : 1 : FAIL : 887A0005 The GPU device instance)"
    assert gpu.device_lost(lost) and not gpu.device_lost("DirectML did not start"), "device_lost is wrong"
    said = [gpu.describe_failure(w) for w in (
        lost, "even the small upscaler is too slow on this GPU (a 64 px call takes 0.9 s)",
        "x does not compute correctly on AMD (gpu: wrong)", "This PC's enhancement engine stopped (exit code 0xc0000005).",
        "The enhancer took too long to get ready.", "GpuOutOfMemory: DirectML could not create the session: out of memory",
        "887A0004 The specified device interface or feature level is not supported on this system", "")]
    assert said[0] == "stopped responding (error 887A0005)", said[0]
    bad = [t for t in said if not t or any(w in t.lower() for w in ("gpu", "graphics card", "ai model"))]
    assert not bad, f"empty or not in the app's neutral wording: {bad}"


def account_config():
    """The Supabase key shipped in the app must be the publishable one, never the secret key."""
    import base64
    import json

    from core import config

    key = config.SUPABASE_KEY
    assert config.SUPABASE_URL.startswith("https://") and key, "Supabase URL / key missing"
    assert not key.startswith("sb_secret_"), "a SECRET Supabase key is in core/config.py"
    if key.count(".") == 2:  # legacy JWT key: must be the anon role
        part = key.split(".")[1]
        role = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))).get("role")
        assert role == "anon", f"the Supabase key has role {role!r}, not anon"


def account_libs():
    """Phone numbers (every country), the flags, Realtime's WebSocket, the sign-in screens."""
    import phonenumbers
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWebSockets import QWebSocket  # noqa: F401

    from core.account_widgets import all_countries, flag_pixmap
    from core.paths import ASSETS

    ex = phonenumbers.example_number_for_type("BD", phonenumbers.PhoneNumberType.MOBILE)
    assert phonenumbers.is_valid_number(ex), "phone metadata missing"
    assert len(all_countries()) > 200, "country list incomplete"
    assert QSvgRenderer(str(ASSETS / "flags" / "BD.svg")).isValid(), "flags missing"
    assert not flag_pixmap("US").isNull()


class Skip(Exception):
    """A check that can't run on this PC right now (no internet): reported, not counted as a failure."""


def online_services():
    """The packaged app really reaches Supabase: HTTPS through Python's TLS (accounts, quota) and a
    Realtime WebSocket through Qt's TLS plugin (live updates), joined as a guest on the public plans."""
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtNetwork import QHostInfo

    from core import supabase
    from core.config import SUPABASE_URL
    from core.realtime import RealtimeChannel

    host = SUPABASE_URL.split("//", 1)[1].split("/")[0]
    if QHostInfo.fromName(host).error() != QHostInfo.HostInfoError.NoError:
        raise Skip("no internet: can't look up Supabase")
    limits = supabase.public_limits()
    assert "guest" in limits, f"unexpected answer {limits!r}"

    channel = RealtimeChannel("selftest", [{"event": "*", "schema": "public", "table": "plans"}])
    loop = QEventLoop()
    states: list[str] = []
    channel.state.connect(lambda s: (states.append(s), s == "subscribed" and loop.quit()))
    QTimer.singleShot(20_000, loop.quit)
    channel.start(None)
    loop.exec()
    subscribed = channel.subscribed
    error = channel.ws.errorString()
    channel.stop()
    assert subscribed, f"Realtime not subscribed within 20 s (states {states}, socket: {error})"


CHECKS = [ui_glyphs, local_engine, enhancer_fallback, account_config, account_libs, online_services]


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def run(win, report: Path) -> int:
    lines: list[str] = []
    errors = _Collect()
    logging.getLogger().addHandler(errors)
    # No message boxes: nobody is there to close them.
    sys.excepthook = lambda *exc: errors.messages.append("".join(traceback.format_exception(*exc)))

    for key, tool in win.tools.items():
        before = len(errors.messages)
        win.open_tool(key)
        if key in win.pages:
            lines.append(f"ok    tool {tool.title}")
        else:
            lines.append(f"FAIL  tool {tool.title}\n" + "\n".join(errors.messages[before:]))
    for check in CHECKS:
        try:
            check()
            lines.append(f"ok    {check.__name__}")
        except Skip as e:
            lines.append(f"skip  {check.__name__} ({e})")
        except Exception:  # noqa: BLE001 - report everything
            lines.append(f"FAIL  {check.__name__}\n{traceback.format_exc()}")
    win.close()
    stray = [m for m in errors.messages if not any(m in line for line in lines)]
    lines += [f"FAIL  error while running\n{m}" for m in stray]

    failed = sum(line.startswith("FAIL") for line in lines)
    skipped = sum(line.startswith("skip") for line in lines)
    lines.append(f"{len(lines) - failed - skipped} passed, {failed} failed" + (f", {skipped} skipped" if skipped else ""))
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if failed else 0
