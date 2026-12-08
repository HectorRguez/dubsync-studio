"""Private Firebase Auth verification and email allowlist enforcement for DubSync Studio."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass

log = logging.getLogger("dubsync.auth")


@dataclass(frozen=True)
class AuthUser:
    uid: str
    email: str
    name: str = ""
    picture: str = ""


def allowed_emails_from_env() -> set[str]:
    raw = os.environ.get("DUBSYNC_ALLOWED_EMAILS", "hectorrodriguezrodriguez52@gmail.com")
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def public_firebase_web_config() -> dict[str, str]:
    return {
        "apiKey": os.environ.get("FIREBASE_WEB_API_KEY", "").strip(),
        "authDomain": os.environ.get("FIREBASE_WEB_AUTH_DOMAIN", "").strip(),
        "projectId": os.environ.get("FIREBASE_WEB_PROJECT_ID", "").strip(),
        "appId": os.environ.get("FIREBASE_WEB_APP_ID", "").strip(),
    }


class FirebaseAuthVerifier:
    """Thread-safe wrapper around firebase_admin.auth (mockable in tests)."""

    def __init__(self, project_id: str | None = None) -> None:
        self._project_id = project_id
        self._initialized = False
        self._lock = threading.Lock()
        self._auth = None

    def _ensure_init(self):
        if self._initialized:
            return self._auth
        with self._lock:
            if self._initialized:
                return self._auth
            import firebase_admin
            from firebase_admin import auth

            if not firebase_admin._apps:
                pid = (
                    self._project_id
                    or os.environ.get("FIREBASE_WEB_PROJECT_ID")
                    or os.environ.get("GOOGLE_CLOUD_PROJECT")
                    or None
                )
                firebase_admin.initialize_app(options={"projectId": pid} if pid else None)
            self._auth = auth
            self._initialized = True
            return self._auth

    def verify_id_token(self, id_token: str) -> AuthUser:
        auth = self._ensure_init()
        claims = auth.verify_id_token(id_token, check_revoked=False, clock_skew_seconds=10)
        email = str(claims.get("email") or "").strip().lower()
        return AuthUser(
            uid=str(claims.get("uid") or claims.get("sub") or ""),
            email=email,
            name=str(claims.get("name") or ""),
            picture=str(claims.get("picture") or ""),
        )
