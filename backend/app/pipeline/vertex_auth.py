"""Google Cloud Vertex AI authentication & BCP-47 locale resolution helpers.

Supports zero-config authentication on Google Cloud L4 VMs (via GCE metadata server / ADC)
as well as local developer workstations (`VERTEX_ACCESS_TOKEN` or `gcloud auth print-access-token`).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.request

try:
    import httpx  # type: ignore
except ImportError:
    httpx = None  # type: ignore

_TOKEN_CACHE_LOCK = threading.Lock()
_TOKEN_CACHE_VALUE: str = ""
_TOKEN_CACHE_EXPIRES_AT: float = 0.0
_TOKEN_CACHE_TTL_S: float = 900.0  # 15 minutes (safe margin when gcloud returns an already-aged token)

_HTTP_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT = None
_FRESH_HTTP_CLIENT = None


def _get_vertex_http_client(*, fresh: bool = False):
    """Return a shared thread-safe httpx.Client.

    - `fresh=False` (default, ideal for rapid high-concurrency TTS batches): HTTP/1.1 keep-alive
      pool (max 64 connections, 32 keep-alive) avoiding repeated TLS handshakes.
    - `fresh=True` (used for long-running Gemini 4 Hydrogen multimodal calls): disables keep-alive
      pooling (`max_keepalive_connections=0`) so Google Front End (GFE) load-balances each call
      onto a fresh healthy backend instead of stalling on a sticky keep-alive socket.
    """
    global _HTTP_CLIENT, _FRESH_HTTP_CLIENT
    if httpx is None:
        return None
    if fresh:
        if _FRESH_HTTP_CLIENT is not None:
            return _FRESH_HTTP_CLIENT
        with _HTTP_CLIENT_LOCK:
            if _FRESH_HTTP_CLIENT is None:
                _FRESH_HTTP_CLIENT = httpx.Client(
                    http2=False,
                    limits=httpx.Limits(max_connections=64, max_keepalive_connections=0),
                    timeout=httpx.Timeout(connect=15.0, read=240.0, write=120.0, pool=30.0),
                    follow_redirects=True,
                )
        return _FRESH_HTTP_CLIENT
    if _HTTP_CLIENT is not None:
        return _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is None:
            _HTTP_CLIENT = httpx.Client(
                http2=False,
                limits=httpx.Limits(
                    max_connections=64,
                    max_keepalive_connections=32,
                    keepalive_expiry=30.0,
                ),
                timeout=httpx.Timeout(connect=15.0, read=240.0, write=120.0, pool=30.0),
                follow_redirects=True,
            )
    return _HTTP_CLIENT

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


def resolve_gcp_access_token(explicit_token: str = "", *, force_refresh: bool = False) -> str:
    """Resolve a Google Cloud OAuth2 bearer token for Vertex AI (with thread-safe 45-min TTL cache).

    Resolution order:
      1. `explicit_token` argument or `VERTEX_ACCESS_TOKEN` environment variable.
      2. Cached auto-resolved token (valid for 45 minutes).
      3. Google Compute Engine metadata server (automatic IAM auth on GCP L4 VMs).
      4. `google.auth.default()` Application Default Credentials (if installed).
      5. `gcloud auth print-access-token` CLI fallback.
    """
    global _TOKEN_CACHE_VALUE, _TOKEN_CACHE_EXPIRES_AT

    token = (explicit_token or os.environ.get("VERTEX_ACCESS_TOKEN", "")).strip()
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
        # 2. GCE metadata server (fast fail off-GCP)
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

        # 3. google-auth Application Default Credentials (optional dependency)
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

        # 4. gcloud CLI fallback for local development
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

        if resolved:
            _TOKEN_CACHE_VALUE = resolved
            _TOKEN_CACHE_EXPIRES_AT = time.monotonic() + _TOKEN_CACHE_TTL_S
            return resolved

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


def _is_retryable_status(status_code: int, err_body_lower: str) -> bool:
    return status_code in (429, 500, 502, 503, 504) or (
        status_code == 400
        and (
            "resource setup is in progress" in err_body_lower
            or "servingprofile" in err_body_lower
        )
    )


def _retry_delay_s(attempt: int, err_body_lower: str = "") -> float:
    jitter = random.uniform(0.05, 0.35)
    if "servingprofile" in err_body_lower or "resource setup is in progress" in err_body_lower:
        return min(10.0, 1.0 * (attempt + 1) + jitter)
    return min(16.0, (1.2 * (1.7 ** attempt)) + jitter)


def vertex_http_json(
    url: str,
    *,
    method: str = "POST",
    payload: dict | None = None,
    access_token: str,
    timeout_s: float = 180.0,
    max_retries: int = 6,
    fresh_connection: bool | None = None,
) -> dict:
    """Send an authenticated JSON request to Vertex AI.

    Automatically uses fresh non-sticky connections (`Connection: close`) for `gemini-4-hydrogen`
    calls (preventing GFE sticky-socket ReadTimeout stalls) while keeping persistent HTTP/1.1
    keep-alive pooling for high-QPS Stage 3 TTS calls.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    use_fresh = (
        bool(fresh_connection)
        if fresh_connection is not None
        else ("hydrogen" in url.lower())
    )
    headers = {"Authorization": f"Bearer {access_token}"}
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    if use_fresh:
        headers["Connection"] = "close"

    client = _get_vertex_http_client(fresh=use_fresh)
    last_exc: Exception | None = None
    refreshed_401 = False

    def _try_refresh_401() -> bool:
        nonlocal refreshed_401
        if refreshed_401 or os.environ.get("VERTEX_ACCESS_TOKEN", "").strip():
            return False
        refreshed_401 = True
        try:
            new_tok = resolve_gcp_access_token(force_refresh=True)
            if new_tok and new_tok != headers.get("Authorization", "").removeprefix("Bearer "):
                headers["Authorization"] = f"Bearer {new_tok}"
                return True
        except Exception:
            pass
        return False

    if client is not None:
        for attempt in range(max_retries + 1):
            try:
                resp = client.request(
                    method,
                    url,
                    content=data,
                    headers=headers,
                    timeout=timeout_s,
                )
                if 200 <= resp.status_code < 300:
                    body = resp.text
                    return json.loads(body) if body.strip() else {}
                if resp.status_code == 401 and attempt < max_retries and _try_refresh_401():
                    continue
                err_body = resp.text[:800]
                low = err_body.lower()
                if _is_retryable_status(resp.status_code, low) and attempt < max_retries:
                    time.sleep(_retry_delay_s(attempt, low))
                    continue
                clean_msg = _clean_vertex_error(err_body)
                last_exc = RuntimeError(f"Vertex AI error ({resp.status_code}): {clean_msg}")
                raise last_exc
            except Exception as exc:
                if isinstance(exc, RuntimeError) and str(exc).startswith("Vertex AI error ("):
                    raise
                if httpx is not None and isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
                    if attempt < max_retries:
                        # On fresh non-sticky sockets, retry timeouts promptly onto a new GFE backend
                        if isinstance(exc, httpx.TimeoutException) and use_fresh:
                            time.sleep(0.25)
                        else:
                            time.sleep(_retry_delay_s(attempt))
                        continue
                    raise RuntimeError(f"Vertex AI network error on {method} {url}: {exc}") from exc
                raise
        assert last_exc is not None
        raise last_exc

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and attempt < max_retries and _try_refresh_401():
                continue
            err_body = exc.read().decode("utf-8", errors="replace")[:800]
            low = err_body.lower()
            if _is_retryable_status(exc.code, low) and attempt < max_retries:
                time.sleep(_retry_delay_s(attempt, low))
                continue
            clean_msg = _clean_vertex_error(err_body)
            last_exc = RuntimeError(f"Vertex AI error ({exc.code}): {clean_msg}")
            raise last_exc from exc
        except urllib.error.URLError as exc:
            if attempt < max_retries:
                time.sleep(_retry_delay_s(attempt))
                continue
            raise RuntimeError(f"Vertex AI network error on {method} {url}: {exc}") from exc
    assert last_exc is not None
    raise last_exc
