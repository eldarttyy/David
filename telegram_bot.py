#!/usr/bin/env python3
"""
Standalone Telegram bot — full Jarvis brain accessible from your phone.

Run with:  python telegram_bot.py
Stop with: Ctrl-C

Setup:
  1. Message @BotFather on Telegram → /newbot → copy the token
  2. Find your chat ID: message @userinfobot on Telegram
  3. Add to .env:
       TELEGRAM_BOT_TOKEN=<token>
       TELEGRAM_ALLOWED_CHAT_IDS=<your_chat_id>   # comma-separated for multiple users
       TELEGRAM_NOTIFY_CHAT_ID=<your_chat_id>      # where to push proactive notifications

Commands:
  Any text message  → routed through the full Jarvis brain (Groq + tools + Claude fallback)
  /run <command>    → execute a shell command on this Mac and return the output
  /j <text>         → add a journal entry
  /j                → show last 5 journal entries
  /j search <kw>    → search journal
  /help             → show this list
"""

import os
import sys
import subprocess

# Importing jarvis loads the full brain (AI clients, tool modules, memory, etc.).
# pyaudio + pywhispercpp also load but are never called — audio hardware stays idle.
import jarvis
import telegram_tool

# Switch to text mode: detailed responses, higher token limits, structured formatting.
jarvis.set_response_mode("text")

JARVIS_DIR = os.path.dirname(os.path.abspath(__file__))
# Full path so the CLI is found even when the bot runs with a minimal PATH (e.g. launchd).
CLAUDE_BIN = os.getenv("CLAUDE_BIN", "/opt/homebrew/bin/claude")


def _allowed_ids() -> list[int] | None:
    raw = os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "").strip()
    if not raw:
        return None
    return [int(x) for x in raw.split(",") if x.strip().lstrip("-").isdigit()]


def handle(text: str, chat_id: int) -> None:
    jarvis.log("TELEGRAM", f"{chat_id}: {text!r}")

    reply: str | None = None

    # /help
    if text.strip().lower() in ("/help", "/start"):
        reply = (
            "Jarvis bot ready.\n\n"
            "Send any message to talk to Jarvis.\n\n"
            "/claude <prompt> — run a Claude Code CLI prompt in the Jarvis directory\n"
            "/run <command> — run a shell command on your Mac\n"
            "/j <text> — add journal entry\n"
            "/j — show recent journal entries\n"
            "/j search <keyword> — search journal\n"
            "/help — show this message"
        )

    # /claude <prompt> — run Claude Code CLI non-interactively in the Jarvis project dir
    elif text.startswith("/claude ") or text.strip() == "/claude":
        prompt = text[7:].strip() if text.startswith("/claude ") else ""
        if not prompt:
            reply = "Usage: /claude <prompt>\nExample: /claude fix the bug in calendar_tool.py"
        else:
            jarvis.log("TELEGRAM-CLAUDE", prompt)
            telegram_tool.send_message(chat_id, f"Running Claude Code...\n$ claude -p \"{prompt}\"")
            try:
                result = subprocess.run(
                    [CLAUDE_BIN, "-p", prompt, "--dangerously-skip-permissions"],
                    capture_output=True, text=True, timeout=180,
                    cwd=JARVIS_DIR,
                )
                stdout = result.stdout.strip()
                stderr = result.stderr.strip()
                parts = []
                if stdout:
                    parts.append(stdout)
                if stderr:
                    parts.append(f"[stderr]\n{stderr}")
                if result.returncode != 0 and not parts:
                    parts.append(f"[exit {result.returncode}]")
                reply = "\n".join(parts) if parts else "(no output)"
            except subprocess.TimeoutExpired:
                reply = "Claude Code timed out after 3 minutes."
            except FileNotFoundError:
                reply = f"claude CLI not found at {CLAUDE_BIN}.\nOverride with CLAUDE_BIN=/path/to/claude in .env"
            except Exception as exc:
                reply = f"Error: {exc}"

    # /run <shell command> — execute on the Mac and return output
    elif text.startswith("/run "):
        cmd = text[5:].strip()
        if not cmd:
            reply = "Usage: /run <command>"
        else:
            jarvis.log("TELEGRAM-RUN", cmd)
            try:
                result = subprocess.run(
                    cmd, shell=True, capture_output=True, text=True, timeout=30
                )
                stdout = result.stdout.strip()
                stderr = result.stderr.strip()
                parts = []
                if stdout:
                    parts.append(stdout)
                if stderr:
                    parts.append(f"[stderr]\n{stderr}")
                if result.returncode != 0:
                    parts.append(f"[exit {result.returncode}]")
                reply = "\n".join(parts) if parts else "(no output)"
            except subprocess.TimeoutExpired:
                reply = "Command timed out after 30 seconds."
            except Exception as exc:
                reply = f"Error: {exc}"

    # /run with no argument
    elif text.strip() == "/run":
        reply = "Usage: /run <shell command>"

    # Journal commands (/j ...)
    elif text.startswith("/j") and jarvis.journal_tool:
        body = text[2:].strip()
        if not body:
            reply = jarvis.journal_tool.get_recent(5)
        elif body.lower().startswith("search "):
            reply = jarvis.journal_tool.search_entries(body[7:].strip())
        else:
            reply = jarvis.journal_tool.add_entry(body)

    # Everything else → full Jarvis routing pipeline
    else:
        # Stage 1: fast regex routes (Spotify, TV, Calendar, Gmail, etc.)
        reply = jarvis.route_command(text)

        # Stage 2: Groq tool router (function calling)
        if reply is None:
            ctx = jarvis.time_context(text)
            if jarvis.journal_tool:
                jctx = jarvis.journal_tool.get_all_as_context(20)
                if jctx:
                    ctx = f"{jctx}\n\n{ctx}" if ctx else jctx
            if jarvis.GROQ_API_KEY:
                reply = jarvis.groq_route(text, extra_context=ctx)

            # Stage 3: full conversational brain
            if reply is None:
                reply = jarvis.ask_claude(text, extra_context=ctx)

        if reply:
            jarvis.remember("user", text)
            jarvis.remember("assistant", reply)

    if reply:
        jarvis.log("TELEGRAM-REPLY", reply)
        try:
            telegram_tool.send_message(chat_id, reply)
        except telegram_tool.TelegramError as exc:
            jarvis.log("TELEGRAM-ERR", str(exc))


def main() -> None:
    if not os.getenv("TELEGRAM_BOT_TOKEN"):
        print("[ERROR] TELEGRAM_BOT_TOKEN not set in .env")
        print("  1. Message @BotFather on Telegram → /newbot")
        print("  2. Add TELEGRAM_BOT_TOKEN=<token> to your .env file")
        sys.exit(1)

    jarvis.load_conversation()

    allowed = _allowed_ids()
    if allowed:
        print(f"[TELEGRAM] Allowed chat IDs: {allowed}")
    else:
        print("[TELEGRAM] WARNING: TELEGRAM_ALLOWED_CHAT_IDS not set — bot replies to anyone.")
        print("  Add your chat ID (from @userinfobot) to .env to restrict access.")

    print(f"[TELEGRAM] Brain: {jarvis.BRAIN}  |  Listening for messages ... (Ctrl-C to stop)")

    try:
        telegram_tool.listen(handle, allowed_chat_ids=allowed)
    except KeyboardInterrupt:
        print("\n[TELEGRAM] Stopped.")


if __name__ == "__main__":
    main()
