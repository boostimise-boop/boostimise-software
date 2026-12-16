# Boostimise Enhancer

The AI Photo Enhancer of Boostimise as a program of its own. Photos are enhanced on **this PC's own
graphics card** (NVIDIA, AMD or Intel, through ONNX Runtime + DirectML). There is no online
enhancement server.

It is made from the `boostimise` project: the same sign-in, daily quota, Dashboard and Plans, the
same `engine/` and the same Photo Enhancer page. The WhatsApp, Pathao, rename and match tools are not
part of it.

## Run

```
run.bat
```

The first run sets up a private Python environment (`.venv`) and installs `requirements.txt`.

## Build the Windows installer

```
build.bat
```

Needs Inno Setup 6. Makes `dist\Boostimise Enhancer-Setup-<version>.exe`. The name and version are in
`core/theme.py` (`APP_NAME`, `APP_VERSION`). The build runs `--selftest` on the packaged app first.

## How it works

- **Sign-in and quota**: Google sign-in and the daily limits through Supabase (`core/account.py`,
  `core/supabase.py`), exactly like Boostimise. The key in `core/config.py` is the publishable one;
  never put the secret (service role) key in the app.
- **Engine**: `app.py --engine` runs `engine/` as a separate process on a local port with a random
  token. `core/local_gpu.py` starts it, watches it, restarts it up to three times in 10 minutes, and says why when
  photos can't be enhanced. Photos wait while the GPU is getting ready.
- **Backends and fallback**: the engine runs on the best graphics adapter and tests every model once on a
  new adapter / driver before it takes photos (`Preparing ...` / `Testing ...` in the setup page). Windows
  resets a GPU that does not answer for ~2 s ("device removed", 887A0005/6), so GPU calls are kept short:
  a probe times two tile calls and tiles are sized so a call takes about 3 s (`engine/tiling.py`; healthy
  GPUs are not limited by it, weak ones get small tiles). An upscaler too slow for the GPU is replaced by the
  small general model, a face model whose one fixed-size call is too slow runs on the processor
  (`engine/runtime.py`). The helper processes that compile each model also try it without the driver's own
  kernels ("metacommands", some drivers lose the device with them) before the adapter is given up; the level
  that runs is remembered (`~level` in `gpu_checks.json`). A device lost later (the engine's own tests, or a
  photo) makes the engine report `retry` and the next start runs one level safer (`Runtime.step_down`). Only
  when the safest level loses it too, or the engine crashes twice / hangs, the adapter is remembered with the
  reason (`engine/gpu.py`, `bad_adapters.json`, a week or until the next build) and `core/local_gpu.py` starts
  the engine again: on the next adapter, finally on the processor (slower, small upscaler only). In that
  "compatibility mode" the status card says why and has "Try faster mode again" and "Details" links (the
  latter writes and opens `engine\details.txt`: the adapters, the reason, the log's warnings); "Try again"
  forgets the bad adapters too. Log: `engine\engine.log` in the data folder. Test knobs (environment):
  `BOOSTIMISE_ENGINE_DEVICE` (adapter index or `cpu`), `BOOSTIMISE_ENGINE_CALL_S` (tile call length, 0 = by
  memory only), `BOOSTIMISE_ENGINE_FIXED_CALL_S`, `BOOSTIMISE_ENGINE_SIMULATE_LOSS` / `_CRASH` (adapter
  indexes or `all`), `BOOSTIMISE_ENGINE_SIMULATE_LEVEL_LOSS` (levels such as `gpu`, or `gpu@engine` for the
  engine only), `BOOSTIMISE_ENGINE_SIMULATE_SLOW` (factor) with `BOOSTIMISE_ENGINE_SIMULATE_TDR_S` (default 2).
- **Models**: downloaded on first use (`engine/models.py`, `BOOSTIMISE_ENGINE_MODELS_URL` overrides
  the address) into the data folder.
- **Data**: `data/` when run from source; `%LOCALAPPDATA%\BoostimiseEnhancer` when installed. The
  `BOOSTIMISE_ENHANCER_DATA` environment variable overrides both.
- **ONNX Runtime 1.23.0 DirectML**: destroying a session that is the newest one crashes the others, so
  `engine/runtime.py` always keeps a tiny "anchor" session newest. Sessions are unloaded under the GPU
  lock.

## Layout

```
app.py              entry point (also --engine, --engine-prepare, --selftest)
core/               account, gate, guard, shell (sidebar), theme, local_gpu, supabase, webui ...
engine/             the GPU enhancement engine
tools/photo_enhancer/   the Photo Enhancer page
tools/account/      Dashboard and Plans
packaging/          PyInstaller spec, Inno Setup script, build, setup_env
```
