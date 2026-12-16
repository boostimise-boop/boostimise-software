# Boostimise Enhancer

The AI Photo Enhancer of Boostimise as a program of its own. Photos are **uploaded to the Boostimise
enhancement server** (`boostimise-backend`, the same API the website uses) and enhanced there; the installed
program downloads nothing extra.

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
- **Server**: `core/server.py` takes the address from `app_settings.api_base` (Supabase; built-in default
  `https://bmapi.boostimise.com`, `BOOSTIMISE_API_BASE` overrides both) and watches `/api/health`. Photos wait
  while it is being looked for and say why when it can't be reached.
- **`engine/`** is not part of the installed program. It stays here because the server runs it from this folder
  (`boostimise-backend/run_gpu.py`, with this `.venv`; `app.py --engine-prepare` is one of its helpers).
- **Data**: `data/` when run from source; `%LOCALAPPDATA%\BoostimiseEnhancer` when installed. The
  `BOOSTIMISE_ENHANCER_DATA` environment variable overrides both.

## Layout

```
app.py              entry point (also --selftest; --engine and --engine-prepare serve the server)
core/               account, gate, guard, shell (sidebar), theme, server, supabase, webui ...
engine/             the server's enhancement engine (not installed)
tools/photo_enhancer/   the Photo Enhancer page
tools/account/      Dashboard and Plans
packaging/          PyInstaller spec, Inno Setup script, build, setup_env
```
