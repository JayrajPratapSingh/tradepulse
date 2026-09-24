"""Sends messages via a Telegram bot. Needs two things from you (one-time
setup, see backend/README.md for the exact steps):
  1. TELEGRAM_BOT_TOKEN — create a bot via @BotFather on Telegram
  2. TELEGRAM_CHAT_ID   — your own chat id (message the bot once, then check
     https://api.telegram.org/bot<TOKEN>/getUpdates to find it)
Both go in .env (see .env.example) — never hardcode them here.
"""
from __future__ import annotations

import os

import requests
from dotenv import load_dotenv

load_dotenv()

TELEGRAM_API_BASE = "https://api.telegram.org"


def send_telegram_message(text: str) -> bool:
    """Returns True if sent successfully, False otherwise (never raises —
    a notification failure shouldn't crash the scan that triggered it)."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print("Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing in .env) — skipping notification.")
        return False

    url = f"{TELEGRAM_API_BASE}/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=10,
        )
        resp.raise_for_status()
        return True
    except requests.exceptions.RequestException as err:
        print(f"Telegram send failed: {err}")
        return False


if __name__ == "__main__":
    ok = send_telegram_message("tradepulse: test message — if you see this, Telegram alerts are working.")
    print("Sent OK" if ok else "Failed — check .env TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID")
