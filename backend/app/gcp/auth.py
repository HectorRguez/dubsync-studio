"""Optional Google Cloud OAuth2 token helper for Cloud Run / Firestore deployment mode only.

Never imported or required by the 100% open-weight DubSync dubbing pipeline.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.request

METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/token"
)

_TOKEN_CACHE_LOCK = threading.Lock()
_TOKEN_CACHE_VALUE: str = ""
_TOKEN_CACHE_EXPIRES_AT: float = 0.0
_TOKEN_CACHE_TTL_S: float = 900.0


def resolve_gcp_access_token(explicit_token: str = "", *, force_refresh: bool = False) -> str:
    """Resolve a Google Cloud OAuth2 bearer token for Cloud Run Jobs v2 dispatch."""
    global _TOKEN_CACHE_VALUE, _TOKEN_CACHE_EXPIRES_AT

    token = (explicit_token or os.environ.get("GCP_ACCESS_TOKEN", "")).strip()
    if token:
        return token

    now = time.monotonic()
    if not force_refresh and _TOKEN_CACHE_VALUE and now < _TOKEN_CACHE_EXPIRES_AT:
        return _TOKEN_CACHE_VALUE

    with _TOKEN_CACHE_LOCK:
        now = time.monotonic()
        if not force_refresh and _TOKEN_CACHE_VALUE and now < _TOKEN_CACHE_EXPIRES_AT:
            return _TOKEN_CACHE_VALUE

        resolved = ""
        try:
            req = urllib.request.Request(
                METADATA_TOKEN_URL,
                headers={"Metadata-Flavor": "Google"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                meta_token = str(payload.get("access_token") or "").strip()
                if meta_token:
                    resolved = meta_token
        except Exception:
            pass

        if not resolved:
            try:
                import google.auth  # type: ignore
                from google.auth.transport.requests import Request as GoogleAuthRequest  # type: ignore

                creds, _ = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
                creds.refresh(GoogleAuthRequest())
                if creds.token:
                    resolved = str(creds.token)
            except Exception:
                pass

        if not resolved:
            try:
                proc = subprocess.run(
                    ["gcloud", "auth", "print-access-token"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    resolved = proc.stdout.strip()
            except Exception:
                pass

        if not resolved:
            raise RuntimeError(
                "Unable to obtain a Google Cloud access token for Cloud Run dispatch. "
                "Set GCP_ACCESS_TOKEN or authenticate via `gcloud auth login`."
            )

        _TOKEN_CACHE_VALUE = resolved
        _TOKEN_CACHE_EXPIRES_AT = time.monotonic() + _TOKEN_CACHE_TTL_S
        return resolved
