"""Google Cloud Vertex AI authentication & BCP-47 locale resolution helpers.

Supports zero-config authentication on Google Cloud L4 VMs (via GCE metadata server / ADC)
as well as local developer workstations (`VERTEX_ACCESS_TOKEN` or `gcloud auth print-access-token`).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request

METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/token"
)

# Maps (ISO-639-1 language code, lowercased accent substring) -> BCP-47 code for Vertex TTS
_ACCENT_BCP47_RULES: list[tuple[str, str, str]] = [
    ("es", "spain", "es-ES"),
    ("es", "castilian", "es-ES"),
    ("es", "madrid", "es-ES"),
    ("es", "mexico", "es-MX"),
    ("es", "cdmx", "es-MX"),
    ("es", "colombia", "es-CO"),
    ("es", "bogot", "es-CO"),
    ("es", "argentina", "es-AR"),
    ("es", "rioplatense", "es-AR"),
    ("es", "latin america", "es-419"),
    ("en", "american", "en-US"),
    ("en", "us", "en-US"),
    ("en", "british", "en-GB"),
    ("en", "uk", "en-GB"),
    ("en", "australian", "en-AU"),
    ("en", "irish", "en-IE"),
    ("fr", "quebec", "fr-CA"),
    ("fr", "canada", "fr-CA"),
    ("fr", "france", "fr-FR"),
    ("fr", "paris", "fr-FR"),
    ("fr", "metropolitan", "fr-FR"),
    ("de", "austrian", "de-AT"),
    ("de", "germany", "de-DE"),
    ("pt", "brazil", "pt-BR"),
    ("pt", "european", "pt-PT"),
    ("pt", "portugal", "pt-PT"),
]

_DEFAULT_BCP47_BY_LANG: dict[str, str] = {
    "es": "es-ES",
    "en": "en-US",
    "fr": "fr-FR",
    "de": "de-DE",
    "it": "it-IT",
    "pt": "pt-BR",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "zh": "cmn-CN",
}


def vertex_api_base(location: str = "global") -> str:
    """Return the Vertex AI REST API base URL for `location`."""
    loc = (location or "global").strip().lower()
    if loc == "global":
        return "https://aiplatform.googleapis.com"
    return f"https://{loc}-aiplatform.googleapis.com"


def resolve_bcp47_language_code(target_lang: str, accent: str = "") -> str:
    """Resolve `(target_lang, accent)` to a BCP-47 locale code accepted by Vertex AI TTS."""
    raw_lang = (target_lang or "es").strip()
    if "-" in raw_lang and len(raw_lang) >= 5:
        parts = raw_lang.split("-", 1)
        return f"{parts[0].lower()}-{parts[1].upper()}"

    lang = raw_lang.lower().split("_")[0]
    acc_lower = (accent or "").strip().lower()
    for rule_lang, needle, bcp47 in _ACCENT_BCP47_RULES:
        if lang == rule_lang and needle in acc_lower:
            return bcp47

    return _DEFAULT_BCP47_BY_LANG.get(lang, f"{lang}-{lang.upper()}")


def resolve_gcp_access_token(explicit_token: str = "") -> str:
    """Resolve a Google Cloud OAuth2 bearer token for Vertex AI.

    Resolution order:
      1. `explicit_token` argument or `VERTEX_ACCESS_TOKEN` environment variable.
      2. Google Compute Engine metadata server (automatic IAM auth on GCP L4 VMs).
      3. `google.auth.default()` Application Default Credentials (if installed).
      4. `gcloud auth print-access-token` CLI fallback.
    """
    token = (explicit_token or os.environ.get("VERTEX_ACCESS_TOKEN", "")).strip()
    if token:
        return token

    # 2. GCE metadata server (fast fail off-GCP)
    try:
        req = urllib.request.Request(
            METADATA_TOKEN_URL,
            headers={"Metadata-Flavor": "Google"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            meta_token = str(payload.get("access_token") or "").strip()
            if meta_token:
                return meta_token
    except Exception:
        pass

    # 3. google-auth Application Default Credentials (optional dependency)
    try:
        import google.auth  # type: ignore
        from google.auth.transport.requests import Request as GoogleAuthRequest  # type: ignore

        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        creds.refresh(GoogleAuthRequest())
        if creds.token:
            return str(creds.token)
    except Exception:
        pass

    # 4. gcloud CLI fallback for local development
    try:
        proc = subprocess.run(
            ["gcloud", "auth", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass

    raise RuntimeError(
        "Unable to obtain a Google Cloud access token for Vertex AI. "
        "Attach a GCP service account (on Google Cloud L4), set VERTEX_ACCESS_TOKEN, "
        "set GOOGLE_APPLICATION_CREDENTIALS, or run `gcloud auth login`."
    )


def _clean_vertex_error(err_body: str) -> str:
    try:
        parsed = json.loads(err_body)
        err = parsed.get("error") if isinstance(parsed, dict) else None
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"]).strip()
    except Exception:
        pass
    return " ".join(err_body.split())[:240]


def vertex_http_json(
    url: str,
    *,
    method: str = "POST",
    payload: dict | None = None,
    access_token: str,
    timeout_s: float = 180.0,
    max_retries: int = 6,
) -> dict:
    """Send an authenticated JSON request to Vertex AI with retry on transient/shard errors."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {access_token}"}
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:800]
            low = err_body.lower()
            retryable = (
                exc.code in (429, 500, 502, 503, 504)
                or (
                    exc.code == 400
                    and (
                        "resource setup is in progress" in low
                        or "servingprofile" in low
                    )
                )
            )
            if retryable and attempt < max_retries:
                delay = min(12.0, 1.5 * (attempt + 1)) if "servingprofile" in low else min(20.0, 4.0 * (attempt + 1))
                time.sleep(delay)
                continue
            clean_msg = _clean_vertex_error(err_body)
            last_exc = RuntimeError(f"Vertex AI error ({exc.code}): {clean_msg}")
            raise last_exc from exc
        except urllib.error.URLError as exc:
            if attempt < max_retries:
                time.sleep(min(15.0, 3.0 * (attempt + 1)))
                continue
            raise RuntimeError(f"Vertex AI network error on {method} {url}: {exc}") from exc
    assert last_exc is not None
    raise last_exc
