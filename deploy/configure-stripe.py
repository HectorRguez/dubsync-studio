#!/usr/bin/env python3
"""Configure Stripe Secret Key + Webhook for DubSync Studio (mirrors audioepub/scripts/configure-stripe.py)."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from urllib.parse import urlencode

import httpx

STRIPE_API = "https://api.stripe.com/v1"


def upsert_secret(project: str, name: str, value: bytes) -> None:
    exists = (
        subprocess.run(
            ["gcloud", "secrets", "describe", name, f"--project={project}", "--quiet"],
            capture_output=True,
        ).returncode
        == 0
    )
    if not exists:
        subprocess.run(
            [
                "gcloud", "secrets", "create", name,
                "--replication-policy=automatic",
                f"--project={project}", "--quiet",
            ],
            check=True,
        )
    subprocess.run(
        [
            "gcloud", "secrets", "versions", "add", name,
            "--data-file=-",
            f"--project={project}", "--quiet",
        ],
        input=value,
        check=True,
    )


def register_webhook(secret_key: str, webhook_url: str) -> str | None:
    headers = {"Authorization": f"Bearer {secret_key}"}
    with httpx.Client(base_url=STRIPE_API, headers=headers, timeout=25) as client:
        existing = client.get("/webhook_endpoints", params={"limit": 100})
        if existing.status_code >= 400:
            raise RuntimeError(f"Stripe API rejected key or list webhooks (HTTP {existing.status_code}).")
        for ep in existing.json().get("data", []):
            if ep.get("url") == webhook_url:
                client.delete(f"/webhook_endpoints/{ep['id']}")
        resp = client.post(
            "/webhook_endpoints",
            content=urlencode([
                ("url", webhook_url),
                ("enabled_events[]", "checkout.session.completed"),
                ("description", "DubSync Studio — Per-minute EUR balance & dubbing checkout"),
            ]),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Stripe failed to create webhook endpoint (HTTP {resp.status_code}).")
        return resp.json().get("secret")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", default="hectorr-lab")
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--origin", default="https://dubsync-studio-hector.web.app")
    args = p.parse_args()

    secret_key = args.key_file.read_text().strip()
    if not (secret_key.startswith("sk_test_") or secret_key.startswith("sk_live_") or secret_key.startswith("rk_")):
        raise SystemExit("Key does not look like a Stripe secret/restricted key (sk_test_/sk_live_/rk_).")

    mode = "TEST" if "_test_" in secret_key else "LIVE"
    webhook_url = args.origin.rstrip("/") + "/api/stripe/webhook"

    upsert_secret(args.project, "dubsync-stripe-secret-key", secret_key.encode())
    wh_secret = register_webhook(secret_key, webhook_url)
    if not wh_secret:
        raise SystemExit("Stripe did not return a webhook signing secret.")
    upsert_secret(args.project, "dubsync-stripe-webhook-secret", wh_secret.encode())
    print(json.dumps({"ok": True, "mode": mode, "webhook_url": webhook_url}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
