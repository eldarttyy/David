#!/usr/bin/env python3
"""
Google Assistant → Jarvis webhook bridge.

The Google Assistant embedded gRPC SDK (google-assistant-library) was shut
down in January 2022. This module implements the only reliable alternative:
a lightweight HTTP listener that receives webhook POSTs from IFTTT (or
Zapier/Make) when a Google Assistant routine fires, then forwards the command
into Jarvis's processing pipeline.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
One-time setup
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Add to .env:
       GA_WEBHOOK_SECRET=<any random string — use `python -c "import secrets; print(secrets.token_hex(16))">`
       GA_WEBHOOK_PORT=8765        # optional, default 8765

2. Expose Jarvis to the internet (Tailscale or ngrok work well):
       ngrok http 8765
       # note the https URL, e.g. https://abc123.ngrok.io

3. In IFTTT (ifttt.com):
       New Applet
         IF:   Google Assistant → "Say a specific phrase"
               Phrase: "jarvis good morning"     ← whatever triggers this routine
         THEN: Webhooks → Make a web request
               URL:           https://abc123.ngrok.io/command
               Method:        POST
               Content-Type:  application/json
               Body:          {"command":"good morning","token":"YOUR_GA_WEBHOOK_SECRET"}

   Repeat for each Google Assistant routine you want to bridge.
   The "command" value in the Body is what Jarvis will hear and act on.

4. Start Jarvis normally (python jarvis.py) — the webhook listener starts
   automatically if GA_WEBHOOK_SECRET is set.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
API
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
start(callback)  — start the webhook server in a background daemon thread.
                   callback(command: str) -> str is called for each
                   authenticated POST. Runs in the HTTP server thread.

CLI:
    python google_assistant_tool.py listen         # start standalone listener
    python google_assistant_tool.py listen 9000    # custom port
    python google_assistant_tool.py test "play jazz"  # POST to local listener (for testing)
"""
import json
import os
import sys
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer

from dotenv import load_dotenv

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

GA_WEBHOOK_SECRET = os.getenv("GA_WEBHOOK_SECRET", "").strip()
GA_WEBHOOK_PORT = int(os.getenv("GA_WEBHOOK_PORT", "8765"))


class WebhookError(Exception):
    pass


# Simple per-IP rate limiter: max 10 requests per 60 seconds.
_RATE_WINDOW = 60
_RATE_LIMIT = 10
_rate_counters: dict = defaultdict(list)
_rate_lock = threading.Lock()


def _is_rate_limited(ip: str) -> bool:
    now = time.monotonic()
    with _rate_lock:
        timestamps = _rate_counters[ip]
        _rate_counters[ip] = [t for t in timestamps if now - t < _RATE_WINDOW]
        if len(_rate_counters[ip]) >= _RATE_LIMIT:
            return True
        _rate_counters[ip].append(now)
        return False


def _make_handler(secret: str, callback):
    """Return a request-handler class closed over secret and callback."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # silence default access log
            pass

        def _send(self, code: int, body: str) -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):  # noqa: N802
            if self.path != "/command":
                self._send(404, '{"error":"not found"}')
                return

            client_ip = self.client_address[0]
            if _is_rate_limited(client_ip):
                self._send(429, '{"error":"too many requests"}')
                return

            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, ValueError):
                self._send(400, '{"error":"invalid JSON"}')
                return

            # Token auth — constant-time compare to resist timing attacks
            import hmac
            provided = str(payload.get("token", "")).encode()
            expected = secret.encode()
            if not hmac.compare_digest(provided, expected):
                self._send(401, '{"error":"unauthorized"}')
                return

            command = str(payload.get("command", "")).strip()
            if not command:
                self._send(400, '{"error":"empty command"}')
                return

            try:
                result = callback(command)
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}))
                return

            self._send(200, json.dumps({"ok": True, "reply": result or ""}))

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send(200, '{"status":"ok"}')
            else:
                self._send(404, '{"error":"not found"}')

    return _Handler


def start(callback, port: int = GA_WEBHOOK_PORT) -> None:
    """Start the webhook HTTP server in a background daemon thread.

    callback(command: str) -> str  — called with each authenticated command.
    Raises WebhookError if GA_WEBHOOK_SECRET is not configured.
    """
    if not GA_WEBHOOK_SECRET:
        raise WebhookError(
            "GA_WEBHOOK_SECRET is not set in .env — "
            "add GA_WEBHOOK_SECRET=<random string> to enable the Google Assistant bridge."
        )

    handler = _make_handler(GA_WEBHOOK_SECRET, callback)
    # Bind to loopback only — ngrok/Tailscale forward to localhost, no LAN exposure.
    server = HTTPServer(("127.0.0.1", port), handler)

    def _run():
        print(f"[GA-WEBHOOK] Listening on :{port}  (GET /health · POST /command)")
        server.serve_forever()

    t = threading.Thread(target=_run, daemon=True, name="ga-webhook")
    t.start()


# ---------------------------------------------------------------------------
# Standalone / CLI mode
# ---------------------------------------------------------------------------

def _echo_callback(command: str) -> str:
    """Standalone mode — just echo the command back (no Jarvis pipeline)."""
    print(f"[GA-WEBHOOK] received: {command!r}")
    return f"Echo: {command}"


def main(argv):
    if not argv:
        print(__doc__)
        return 1

    cmd = argv[0].lower()

    if cmd == "listen":
        port = int(argv[1]) if len(argv) > 1 else GA_WEBHOOK_PORT
        if not GA_WEBHOOK_SECRET:
            print(
                "ERROR: GA_WEBHOOK_SECRET is not set.\n"
                "Add  GA_WEBHOOK_SECRET=<random string>  to your .env first."
            )
            return 1
        start(_echo_callback, port=port)
        print(f"Webhook listener started on :{port}")
        print(f"Test with:  python google_assistant_tool.py test 'play jazz'")
        print("Press Ctrl-C to stop.")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            print("\nStopped.")
        return 0

    if cmd == "test":
        import urllib.request
        command = " ".join(argv[1:]) or "hello jarvis"
        port = GA_WEBHOOK_PORT
        payload = json.dumps({"command": command, "token": GA_WEBHOOK_SECRET}).encode()
        req = urllib.request.Request(
            f"http://localhost:{port}/command",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read())
                print(f"Response: {body}")
        except Exception as e:
            print(f"Error: {e}")
        return 0

    print(f"Unknown command: {cmd}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
