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
  token. `core/local_gpu.py` starts it, watches it, restarts it twice in 10 minutes, and says why when
  photos can't be enhanced. Photos wait while the GPU is getting ready.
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
