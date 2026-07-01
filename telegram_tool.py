#!/usr/bin/env python3
"""
Telegram bot integration for Jarvis.

Uses long-polling (getUpdates with timeout=30) — no public URL, no webhooks.
Every message sent to the bot is routed through Jarvis and replied to instantly.

Setup:
  1. Message @BotFather on Telegram → /newbot → copy the token.
  2. Add to .env:  TELEGRAM_BOT_TOKEN=<token>
  3. Restart Jarvis and message your bot.
"""
import os
import json
import urllib.request
import urllib.parse
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

TELEGRAM_API = "https://api.telegram.org/bot"


class TelegramError(Exception):
    pass


def _token() -> str:
    t = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not t:
        raise TelegramError("TELEGRAM_BOT_TOKEN not set in .env")
    return t


def _call(method: str, params: dict | None = None, timeout: int = 10) -> dict:
    url = f"{TELEGRAM_API}{_token()}/{method}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def send_message(chat_id: int | str, text: str) -> None:
    """Send a text message to a Telegram chat."""
    url = f"{TELEGRAM_API}{_token()}/sendMessage"
    # Telegram caps messages at 4096 chars; split if needed.
    for chunk in _split(text, 4000):
        payload = json.dumps({"chat_id": chat_id, "text": chunk}).encode()
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10):
            pass


def _split(text: str, limit: int) -> list[str]:
    """Split text into chunks of at most `limit` characters, breaking on newlines."""
    if len(text) <= limit:
        return [text]
    chunks, current = [], []
    for line in text.splitlines(keepends=True):
        if sum(len(l) for l in current) + len(line) > limit and current:
            chunks.append("".join(current))
            current = []
        current.append(line)
    if current:
        chunks.append("".join(current))
    return chunks


def notify(text: str) -> None:
    """Push a message to the owner's chat without waiting for an incoming message.

    Reads TELEGRAM_NOTIFY_CHAT_ID from .env.  Falls back to the first entry in
    TELEGRAM_ALLOWED_CHAT_IDS if the dedicated key is not set.
    Silently no-ops when no token or chat ID is configured.
    """
    try:
        token = _token()
    except TelegramError:
        return
    chat_id_str = os.getenv("TELEGRAM_NOTIFY_CHAT_ID", "").strip()
    if not chat_id_str:
        raw = os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "").strip()
        chat_id_str = raw.split(",")[0].strip() if raw else ""
    if not chat_id_str:
        return
    try:
        send_message(int(chat_id_str), text)
    except Exception:
        pass


def listen(callback, allowed_chat_ids: list[int] | None = None) -> None:
    """Block forever, calling callback(text, chat_id) for every incoming message.

    Uses long-polling (30s timeout) — responses feel instant.
    Pass allowed_chat_ids to ignore messages from unknown users.
    """
    offset = 0
    while True:
        try:
            data = _call("getUpdates", {"offset": offset, "timeout": 30}, timeout=35)
            for update in data.get("result", []):
                offset = update["update_id"] + 1
                msg = update.get("message") or update.get("edited_message")
                if not msg:
                    continue
                text = msg.get("text", "").strip()
                chat_id = msg["chat"]["id"]
                if not text:
                    continue
                if allowed_chat_ids and chat_id not in allowed_chat_ids:
                    send_message(chat_id, "Sorry, I'm a private assistant.")
                    continue
                callback(text, chat_id)
        except Exception:
            import time
            time.sleep(2)
