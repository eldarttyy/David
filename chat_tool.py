#!/usr/bin/env python3
"""
Google Chat integration for Jarvis.

Two modes:
  Webhook (outbound)  — post messages to a space instantly; no OAuth, just a URL.
  API (read + write)  — list messages, check for commands, send as the authed user.

Setup:
  Webhook (required for "send me a chat message"):
    1. Open a Chat space → click its name → Apps & integrations → Manage webhooks → Add.
    2. Copy the webhook URL.
    3. Add to .env:  GOOGLE_CHAT_WEBHOOK_URL=https://chat.googleapis.com/v1/spaces/...

  API read/write (optional — lets Jarvis also read messages you post in Chat):
    1. Enable "Google Chat API" in the Google Cloud Console for your OAuth project.
    2. Find the space ID in the Chat URL: chat.google.com/room/XXXXXXXXX/...
    3. Add to .env:  GOOGLE_CHAT_SPACE_NAME=spaces/XXXXXXXXX
    4. Run:  python chat_tool.py auth
       (adds chat.messages + chat.spaces.readonly scopes to token.json)

CLI:
    python chat_tool.py send "Hello from Jarvis!"   # send via webhook
    python chat_tool.py recent [N]                   # list last N messages (API)
    python chat_tool.py auth                         # one-time re-auth with Chat scopes
"""
import os
import sys
import re
import json
from datetime import datetime, timezone

from dotenv import load_dotenv

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))


class ChatError(Exception):
    pass


def _webhook_url() -> str:
    url = os.getenv("GOOGLE_CHAT_WEBHOOK_URL", "")
    if not url:
        raise ChatError(
            "GOOGLE_CHAT_WEBHOOK_URL not set in .env. "
            "Create an incoming webhook in your Chat space and paste the URL there."
        )
    return url


def _space_name() -> str:
    space = os.getenv("GOOGLE_CHAT_SPACE_NAME", "")
    if not space:
        raise ChatError(
            "GOOGLE_CHAT_SPACE_NAME not set in .env. "
            "Add GOOGLE_CHAT_SPACE_NAME=spaces/XXXXXXXXX (from the Chat space URL)."
        )
    return space


def _get_service():
    try:
        from googleapiclient.discovery import build
        from google_auth import get_credentials, GoogleAuthError
        return build("chat", "v1", credentials=get_credentials())
    except Exception as e:
        raise ChatError(f"Could not build Chat API service: {e}")


# ---------------------------------------------------------------------------
# Outbound: Incoming Webhook (no OAuth required)
# ---------------------------------------------------------------------------

def send_webhook(text: str) -> str:
    """Post a plain-text message to the configured Chat space via incoming webhook."""
    import urllib.request
    url = _webhook_url()
    payload = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        if resp.status != 200:
            raise ChatError(f"Webhook returned HTTP {resp.status}")
    preview = text[:60] + ("..." if len(text) > 60 else "")
    return f"Sent to Chat: {preview}"


# ---------------------------------------------------------------------------
# API: Read & Write (requires OAuth + chat.messages scope)
# ---------------------------------------------------------------------------

def list_messages(max_results: int = 5) -> list[dict]:
    """Return the most recent messages from the configured Chat space."""
    service = _get_service()
    space = _space_name()
    resp = (
        service.spaces()
        .messages()
        .list(parent=space, pageSize=max_results, orderBy="createTime desc")
        .execute()
    )
    result = []
    for m in resp.get("messages", []):
        result.append({
            "sender": m.get("sender", {}).get("displayName", "unknown"),
            "text": m.get("text", ""),
            "time": m.get("createTime", ""),
            "name": m.get("name", ""),
        })
    return result


def send_api_message(text: str) -> str:
    """Send a message to the configured Chat space via the API (as the authed user)."""
    service = _get_service()
    space = _space_name()
    service.spaces().messages().create(parent=space, body={"text": text}).execute()
    preview = text[:60] + ("..." if len(text) > 60 else "")
    return f"Sent to Chat: {preview}"


def get_messages_since(timestamp_utc: float) -> list[dict]:
    """Return messages created after `timestamp_utc` (Unix timestamp in seconds)."""
    service = _get_service()
    space = _space_name()
    dt = datetime.fromtimestamp(timestamp_utc, tz=timezone.utc)
    filter_str = f'createTime > "{dt.strftime("%Y-%m-%dT%H:%M:%SZ")}"'
    resp = (
        service.spaces()
        .messages()
        .list(parent=space, filter=filter_str, pageSize=20)
        .execute()
    )
    result = []
    for m in resp.get("messages", []):
        result.append({
            "sender": m.get("sender", {}).get("displayName", "unknown"),
            "sender_type": m.get("sender", {}).get("type", "HUMAN"),  # "HUMAN" or "BOT"
            "text": m.get("text", ""),
            "time": m.get("createTime", ""),
            "name": m.get("name", ""),
        })
    return result


def format_messages_brief(messages: list[dict]) -> str:
    if not messages:
        return "No recent messages in your Chat space."
    lines = [f"{m['sender']}: {m['text'][:120]}" for m in messages[:5]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Send to a specific space by name (used to reply to Pub/Sub events)
# ---------------------------------------------------------------------------

def send_to_space(space_name: str, text: str) -> str:
    """Send a message to a specific Chat space by its resource name."""
    service = _get_service()
    service.spaces().messages().create(parent=space_name, body={"text": text}).execute()
    return f"Sent to {space_name}"


# ---------------------------------------------------------------------------
# Pub/Sub listener (real-time inbound commands from Google Chat)
# ---------------------------------------------------------------------------

def listen_pubsub(callback, project_id: str, subscription_id: str) -> None:
    """Subscribe to a Pub/Sub subscription and call callback(text, space_name)
    for every human message received. Blocks forever — run in a daemon thread."""
    import threading
    from google.cloud import pubsub_v1
    from google_auth import get_credentials

    creds = get_credentials()
    subscriber = pubsub_v1.SubscriberClient(credentials=creds)
    subscription_path = f"projects/{project_id}/subscriptions/{subscription_id}"

    def _handle(message):
        try:
            event = json.loads(message.data.decode("utf-8"))
            message.ack()
            event_type = event.get("type")
            if event_type == "ADDED_TO_SPACE":
                space = event.get("space", {}).get("name", "")
                if space:
                    try:
                        send_to_space(space, "Jarvis online. Send me a command.")
                    except Exception:
                        pass
                return
            if event_type != "MESSAGE":
                return
            msg = event.get("message", {})
            if msg.get("sender", {}).get("type") == "BOT":
                return
            text = msg.get("text", "").strip()
            space = event.get("space", {}).get("name", "")
            if text and space:
                callback(text, space)
        except Exception:
            pass

    subscriber.subscribe(subscription_path, callback=_handle)
    threading.Event().wait()  # block the thread forever


# ---------------------------------------------------------------------------
# NL intent router (called from jarvis.py)
# ---------------------------------------------------------------------------

def handle_chat_intent(transcript: str) -> str | None:
    t = transcript.lower()

    send_words = ("send", "post", "message me", "notify me", "tell me", "ping me")
    read_words = ("read", "check", "show", "recent", "what did", "messages", "chat")

    if any(w in t for w in send_words):
        body_m = re.search(
            r"\b(?:saying|that|message|tell me|send me|notify me with|ping me with)\s+(.+)$",
            transcript, re.I,
        )
        text = body_m.group(1).strip() if body_m else transcript
        try:
            return send_webhook(text)
        except ChatError:
            return send_api_message(text)

    if any(w in t for w in read_words):
        try:
            msgs = list_messages(max_results=5)
            return format_messages_brief(msgs)
        except ChatError as e:
            return str(e)

    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0].lower()
    if cmd == "auth":
        _get_service()
        print("Authorised. token.json updated with Chat scopes.")
    elif cmd == "send":
        if len(argv) < 2:
            print('Usage: chat_tool.py send "message text"')
            return 1
        print(send_webhook(" ".join(argv[1:])))
    elif cmd == "recent":
        n = int(argv[1]) if len(argv) > 1 else 10
        msgs = list_messages(max_results=n)
        if not msgs:
            print("No messages found.")
        for m in msgs:
            print(f"[{m['time']}] {m['sender']}: {m['text']}")
    else:
        print(f"Unknown command: {cmd}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
