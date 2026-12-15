"""The online services Boostimise talks to (the same ones as the website, boostimise.com).

  Supabase       accounts (Google sign-in), daily quota, plans, history, Realtime updates
  AI models      photos are enhanced only on the PC's own GPU (core/local_gpu.py, engine/) - there is
                 no online enhancement server. The AI models are downloaded once from
                 app_settings.engine_models_url if that column is set, else from engine/models.py's
                 DEFAULT_URL.

The Supabase key is the *publishable* key: it is public by design (the website ships it to every
browser); Row Level Security and the database functions in boostimise/supabase/schema.sql do the
checks. Never put the secret (service role) key here.

Environment variables override the defaults (for testing):
  BOOSTIMISE_SUPABASE_URL, BOOSTIMISE_SUPABASE_KEY, BOOSTIMISE_ENGINE_MODELS_URL
"""
from __future__ import annotations

import os

SUPABASE_URL = (os.environ.get("BOOSTIMISE_SUPABASE_URL") or "https://pfdpgttxobqcirfzgrjo.supabase.co").rstrip("/")
SUPABASE_KEY = os.environ.get("BOOSTIMISE_SUPABASE_KEY") or "sb_publishable_2kuJo7V-RnyDYp6mNTDvdA_UH-R0bJT"


def engine_models_url() -> str | None:
    """app_settings.engine_models_url: where this PC's GPU engine downloads its AI models from, when
    that column exists and is set (else engine/models.py's default address). Blocking."""
    if os.environ.get("BOOSTIMISE_ENGINE_MODELS_URL"):
        return None  # engine.models.pack_url() takes the environment variable first anyway
    from . import supabase
    try:
        rows = supabase.select("app_settings", "select=engine_models_url&id=eq.1")
    except Exception:  # noqa: BLE001 - no such column (yet), or offline: the default address
        return None
    return ((rows[0].get("engine_models_url") if rows else None) or "").strip() or None


# Google sign-in comes back to the app on this address (a tiny local web server that only runs
# while signing in). It must be listed in Supabase: Authentication -> URL Configuration -> Redirect URLs.
AUTH_PORT = 53214
AUTH_REDIRECT = f"http://127.0.0.1:{AUTH_PORT}/auth/callback"

SITE_URL = "https://boostimise.com"
TERMS_URL = f"{SITE_URL}/terms"
PRIVACY_URL = f"{SITE_URL}/privacy"
