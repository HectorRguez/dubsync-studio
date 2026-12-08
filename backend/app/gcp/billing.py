"""audioepub-style per-minute EUR pricing, prepaid balance & Stripe Checkout integration."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import time
from urllib.parse import urlencode

import httpx

STRIPE_API = "https://api.stripe.com/v1"
DEFAULT_PRICE_PER_MINUTE_CENTS = 100  # €1.00 per minute
DEFAULT_BILLING_INTERVAL_MINUTES = 1  # billed per started minute
DEFAULT_WELCOME_BONUS_CENTS = 500     # €5.00 welcome balance (~5 free minutes)
ELECTRONIC_SERVICES_TAX_CODE = "txcd_10000000"


def pricing_model() -> dict:
    """Return prepaid EUR per-minute pricing parameters (mirrors audioepub)."""
    price_per_minute_cents = max(
        1,
        int(os.environ.get("DUBSYNC_PRICE_PER_MINUTE_CENTS", str(DEFAULT_PRICE_PER_MINUTE_CENTS))),
    )
    interval_minutes = max(
        1,
        int(os.environ.get("DUBSYNC_BILLING_INTERVAL_MINUTES", str(DEFAULT_BILLING_INTERVAL_MINUTES))),
    )
    welcome_bonus_cents = max(
        0,
        int(os.environ.get("DUBSYNC_WELCOME_BONUS_CENTS", str(DEFAULT_WELCOME_BONUS_CENTS))),
    )
    currency = os.environ.get("DUBSYNC_CURRENCY", "eur").strip().lower() or "eur"
    return {
        "price_per_minute_cents": price_per_minute_cents,
        "interval_minutes": interval_minutes,
        "min_topup_cents": 500,
        "max_topup_cents": 10_000,
        "welcome_bonus_cents": welcome_bonus_cents,
        "currency": currency,
    }


def quote_video(duration_s: float) -> dict:
    """Compute EUR price from video duration, rounded up to billing minute intervals."""
    dur = max(1.0, float(duration_s or 1.0))
    model = pricing_model()
    exact_minutes = dur / 60.0
    interval = model["interval_minutes"]
    billing_units = max(1, math.ceil(exact_minutes / interval))
    billed_minutes = billing_units * interval
    price_cents = max(1, billed_minutes * model["price_per_minute_cents"])
    return {
        "duration_s": round(dur, 2),
        "estimated_minutes": max(1, math.ceil(exact_minutes)),
        "billed_minutes": billed_minutes,
        "billing_units": billing_units,
        "price_per_minute_cents": model["price_per_minute_cents"],
        "price_cents": price_cents,
        "balance_price_cents": price_cents,
        "currency": model["currency"],
    }


def topup_packs() -> list[dict]:
    """Prepaid Euro balance top-up presets (€5, €15, €50) plus custom amounts €5–€100."""
    model = pricing_model()
    currency = model["currency"]
    per_min = model["price_per_minute_cents"]

    def _pack(pack_id: str, eur: int) -> dict:
        cents = eur * 100
        est_mins = max(1, round(cents / per_min))
        return {
            "id": pack_id,
            "label": f"€{eur} (~{est_mins} min)",
            "amount_cents": cents,
            "price_cents": cents,
            "estimated_minutes": est_mins,
            "currency": currency,
        }

    return [_pack("topup_5", 5), _pack("topup_15", 15), _pack("topup_50", 50)]


def get_topup_pack(pack_id: str) -> dict | None:
    aliases = {"pack_5": "topup_5", "pack_15": "topup_15", "pack_50": "topup_50"}
    target = aliases.get(pack_id, pack_id)
    for pack in topup_packs():
        if pack["id"] == target:
            return pack
    return None


def build_custom_topup(amount_cents: int) -> dict:
    """Create a custom Euro balance top-up for a whole-euro amount from €5 to €100."""
    cents = int(amount_cents)
    if cents < 500 or cents > 10_000:
        raise ValueError("Top-up amount must be between €5.00 and €100.00.")
    if cents % 100:
        raise ValueError("Top-up amount must be a whole-euro amount (no cents).")
    model = pricing_model()
    est_mins = max(1, round(cents / model["price_per_minute_cents"]))
    eur = cents / 100
    return {
        "id": "custom",
        "label": f"€{eur:.2f} (~{est_mins} min)",
        "amount_cents": cents,
        "price_cents": cents,
        "estimated_minutes": est_mins,
        "currency": model["currency"],
    }


def quote_with_balance(balance_price_cents: int, available_balance_cents: int) -> dict:
    """Compare a video dubbing fee against the user's prepaid EUR balance."""
    model = pricing_model()
    cost = max(1, int(balance_price_cents))
    avail = max(0, int(available_balance_cents))
    applied_cents = min(avail, cost)
    missing_cents = max(0, cost - applied_cents)
    return {
        "balance_price_cents": cost,
        "balance_applied_cents": applied_cents,
        "missing_cents": missing_cents,
        "price_cents": missing_cents,
        "has_enough_balance": missing_cents == 0,
        "currency": model["currency"],
    }


def verify_webhook_signature(
    payload: bytes,
    sig_header: str,
    secret: str,
    *,
    now: float | None = None,
    tolerance: int = 300,
) -> dict:
    """Verify Stripe's HMAC-SHA256 webhook signature and return the parsed event."""
    if not secret:
        raise ValueError("Stripe webhook secret is not configured.")
    if not sig_header:
        raise ValueError("Missing Stripe-Signature header.")

    timestamp = None
    signatures = []
    for part in sig_header.split(","):
        if "=" not in part:
            continue
        k, v = part.strip().split("=", 1)
        if k == "t":
            timestamp = v
        elif k == "v1":
            signatures.append(v)

    if not timestamp or not signatures:
        raise ValueError("Malformed Stripe-Signature header.")
    try:
        ts = int(timestamp)
    except ValueError as exc:
        raise ValueError("Invalid Stripe-Signature timestamp.") from exc

    current = time.time() if now is None else now
    if abs(current - ts) > tolerance:
        raise ValueError("Stripe webhook timestamp outside tolerance.")

    signed = f"{ts}.".encode("ascii") + payload
    expected = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    if not any(hmac.compare_digest(expected, sig) for sig in signatures):
        raise ValueError("Invalid Stripe webhook signature.")

    try:
        event = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("Invalid JSON payload in Stripe webhook.") from exc
    if not isinstance(event, dict) or not event.get("id") or not event.get("type"):
        raise ValueError("Incomplete Stripe webhook event.")
    return event


def tax_fields() -> dict:
    if os.environ.get("STRIPE_AUTOMATIC_TAX", "").lower() != "true":
        return {}
    return {
        "automatic_tax[enabled]": "true",
        "tax_id_collection[enabled]": "true",
        "line_items[0][price_data][tax_behavior]": "inclusive",
        "line_items[0][price_data][product_data][tax_code]": ELECTRONIC_SERVICES_TAX_CODE,
    }


class StripeClient:
    """Minimal Stripe REST client using httpx (mirrors audioepub, zero heavy SDK)."""

    def __init__(
        self,
        *,
        secret_key: str | None = None,
        webhook_secret: str | None = None,
        client: httpx.Client | None = None,
    ):
        self._secret_key = secret_key
        self._webhook_secret = webhook_secret
        self._client = client

    @property
    def secret_key(self) -> str:
        return (
            self._secret_key if self._secret_key is not None else os.environ.get("STRIPE_SECRET_KEY", "")
        ).strip()

    @property
    def webhook_secret(self) -> str:
        return (
            self._webhook_secret
            if self._webhook_secret is not None
            else os.environ.get("STRIPE_WEBHOOK_SECRET", "")
        ).strip()

    def configured(self) -> bool:
        return bool(self.secret_key)

    def _http(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(
            base_url=STRIPE_API,
            timeout=httpx.Timeout(25, connect=10),
            follow_redirects=False,
        )

    def _headers(self, idempotency_key: str | None = None) -> dict:
        if not self.secret_key:
            raise RuntimeError("Stripe is not configured on this server yet.")
        headers = {"Authorization": f"Bearer {self.secret_key}"}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    def create_topup_checkout_session(
        self,
        *,
        user_id: str,
        user_email: str,
        pack: dict,
        success_url: str,
        cancel_url: str,
    ) -> dict:
        amount_cents = int(pack["amount_cents"])
        amt_str = f"€{amount_cents / 100:.2f}"
        form = {
            "mode": "payment",
            "locale": "en",
            "success_url": success_url,
            "cancel_url": cancel_url,
            "client_reference_id": user_id,
            "metadata[kind]": "topup",
            "metadata[user_id]": user_id,
            "metadata[pack_id]": pack["id"],
            "metadata[amount_cents]": str(amount_cents),
            "line_items[0][quantity]": "1",
            "line_items[0][price_data][currency]": pack["currency"],
            "line_items[0][price_data][unit_amount]": str(amount_cents),
            "line_items[0][price_data][product_data][name]": f"DubSync Studio Balance: {amt_str}",
            "line_items[0][price_data][product_data][description]": (
                f"{pack['label']} · Prepaid dubbing balance · Never expires"
            ),
        }
        if user_email and "@" in user_email:
            form["customer_email"] = user_email
        form.update(tax_fields())

        close_after = self._client is None
        http = self._http()
        try:
            resp = http.post(
                "/checkout/sessions",
                content=urlencode(form),
                headers={**self._headers(), "Content-Type": "application/x-www-form-urlencoded"},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Stripe rejected top-up checkout session (HTTP {resp.status_code}).")
            data = resp.json()
            return {"id": data["id"], "url": data["url"]}
        finally:
            if close_after:
                http.close()

    def create_job_checkout_session(
        self,
        *,
        job_id: str,
        user_id: str,
        user_email: str,
        filename: str,
        price_cents: int,
        currency: str,
        billed_minutes: int,
        success_url: str,
        cancel_url: str,
        balance_applied_cents: int = 0,
    ) -> dict:
        desc = f"AI Video Dubbing & Lip-Sync ({billed_minutes} billed min)"
        if balance_applied_cents > 0:
            desc += f" · €{balance_applied_cents / 100:.2f} balance applied"
        form = {
            "mode": "payment",
            "locale": "en",
            "success_url": success_url,
            "cancel_url": cancel_url,
            "client_reference_id": job_id,
            "metadata[kind]": "dubbing_job",
            "metadata[job_id]": job_id,
            "metadata[user_id]": user_id,
            "metadata[balance_applied_cents]": str(max(0, int(balance_applied_cents))),
            "line_items[0][quantity]": "1",
            "line_items[0][price_data][currency]": currency,
            "line_items[0][price_data][unit_amount]": str(int(price_cents)),
            "line_items[0][price_data][product_data][name]": f"DubSync Studio: {filename[:72]}",
            "line_items[0][price_data][product_data][description]": desc,
        }
        if user_email and "@" in user_email:
            form["customer_email"] = user_email
        form.update(tax_fields())

        close_after = self._client is None
        http = self._http()
        try:
            idem = f"dubsync-checkout-{job_id}-{int(price_cents)}-{int(balance_applied_cents)}"
            resp = http.post(
                "/checkout/sessions",
                content=urlencode(form),
                headers={**self._headers(idem), "Content-Type": "application/x-www-form-urlencoded"},
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"Stripe rejected job checkout session (HTTP {resp.status_code}).")
            data = resp.json()
            return {"id": data["id"], "url": data["url"]}
        finally:
            if close_after:
                http.close()

    def retrieve_checkout_session(self, session_id: str) -> dict:
        close_after = self._client is None
        http = self._http()
        try:
            resp = http.get(f"/checkout/sessions/{session_id}", headers=self._headers())
            if resp.status_code >= 400:
                raise RuntimeError(f"Stripe session lookup failed (HTTP {resp.status_code}).")
            return resp.json()
        finally:
            if close_after:
                http.close()
