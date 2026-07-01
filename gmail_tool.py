#!/usr/bin/env python3
"""
Gmail integration for Jarvis.

Read, summarize, search, draft, and send emails.
Uses the same OAuth token as calendar_tool, tasks_tool, drive_tool (gmail.modify scope).

First run: delete token.json and run auth to include the new Gmail scope.

CLI:
    python gmail_tool.py auth                                      # one-time re-auth
    python gmail_tool.py unread                                    # list unread emails
    python gmail_tool.py search "from:alice"                       # search emails
    python gmail_tool.py draft "to@x.com" "Subject" "Body text"   # create a draft
    python gmail_tool.py send  "to@x.com" "Subject" "Body text"   # send immediately
"""
import os
import sys
import re
import base64
import email as email_lib
from datetime import datetime
from email.mime.text import MIMEText

from dotenv import load_dotenv
from googleapiclient.discovery import build

from google_auth import get_credentials, GoogleAuthError

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))


class GmailError(Exception):
    pass


def _get_service():
    try:
        return build("gmail", "v1", credentials=get_credentials())
    except GoogleAuthError as e:
        raise GmailError(str(e))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _decode_body(payload: dict) -> str:
    """Extract plain text from a Gmail message payload (handles multipart)."""
    mime_type = payload.get("mimeType", "")

    if mime_type == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="replace")

    if mime_type == "text/html":
        data = payload.get("body", {}).get("data", "")
        if data:
            html = base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="replace")
            return re.sub(r"<[^>]+>", " ", html).strip()

    # Multipart — walk parts, prefer text/plain
    parts = payload.get("parts", [])
    plain = ""
    html = ""
    for part in parts:
        result = _decode_body(part)
        if part.get("mimeType") == "text/plain" and result:
            plain = result
        elif part.get("mimeType") == "text/html" and result:
            html = result
        elif result and not plain:
            plain = result  # nested multipart hit
    return (plain or html).strip()


def _header(headers: list[dict], name: str) -> str:
    name_lower = name.lower()
    for h in headers:
        if h.get("name", "").lower() == name_lower:
            return h.get("value", "")
    return ""


def _parse_message(msg: dict) -> dict:
    """Turn a raw Gmail message into a clean dict."""
    payload = msg.get("payload", {})
    headers = payload.get("headers", [])
    sender = _header(headers, "From")
    subject = _header(headers, "Subject") or "(no subject)"
    date_str = _header(headers, "Date")
    body = _decode_body(payload)
    snippet = msg.get("snippet", "")
    return {
        "id": msg["id"],
        "thread_id": msg.get("threadId", ""),
        "sender": sender,
        "subject": subject,
        "date": date_str,
        "snippet": snippet,
        "body": body[:800],  # cap to keep context manageable
    }


def _build_mime(to: str, subject: str, body: str,
                reply_to_message_id: str = "", references: str = "") -> str:
    """Build a base64url-encoded MIME message."""
    msg = MIMEText(body, "plain", "utf-8")
    msg["To"] = to
    msg["Subject"] = subject
    if reply_to_message_id:
        msg["In-Reply-To"] = reply_to_message_id
        msg["References"] = references or reply_to_message_id
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def get_unread(max_results: int = 5) -> list[dict]:
    """Return up to `max_results` unread inbox messages, newest first."""
    service = _get_service()
    res = service.users().messages().list(
        userId="me",
        labelIds=["UNREAD", "INBOX"],
        maxResults=max_results,
    ).execute()
    msg_stubs = res.get("messages", [])
    messages = []
    for stub in msg_stubs:
        full = service.users().messages().get(
            userId="me", id=stub["id"], format="full"
        ).execute()
        messages.append(_parse_message(full))
    return messages


def count_unread() -> int:
    service = _get_service()
    res = service.users().messages().list(
        userId="me", labelIds=["UNREAD", "INBOX"], maxResults=1
    ).execute()
    return res.get("resultSizeEstimate", 0)


def search_emails(query: str, max_results: int = 5) -> list[dict]:
    """Search using Gmail query syntax (e.g. 'from:alice subject:meeting')."""
    service = _get_service()
    res = service.users().messages().list(
        userId="me", q=query, maxResults=max_results
    ).execute()
    messages = []
    for stub in res.get("messages", []):
        full = service.users().messages().get(
            userId="me", id=stub["id"], format="full"
        ).execute()
        messages.append(_parse_message(full))
    return messages


def format_emails_for_llm(emails: list[dict]) -> str:
    """Return a structured text block suitable for LLM summarization."""
    if not emails:
        return ""
    lines = []
    for e in emails:
        lines.append(
            f"From: {e['sender']} | Subject: {e['subject']} | Date: {e['date']}\n"
            f"{e['body'] or e['snippet']}"
        )
    return "\n---\n".join(lines)


def format_unread_brief(emails: list[dict]) -> str:
    """Short spoken summary — used when no LLM synthesis is needed."""
    if not emails:
        return "Your inbox is clear — no unread emails."
    n = len(emails)
    intros = []
    for e in emails[:3]:
        sender = e["sender"].split("<")[0].strip().rstrip(",") or e["sender"]
        intros.append(f"{sender} re: {e['subject']}")
    more = f" and {n - 3} more" if n > 3 else ""
    return (
        f"You have {n} unread email{'s' if n != 1 else ''}. "
        + "; ".join(intros) + more + "."
    )


# ---------------------------------------------------------------------------
# Drafting & Sending
# ---------------------------------------------------------------------------

def create_draft(to: str, subject: str, body: str,
                 reply_to_message_id: str = "", references: str = "") -> str:
    """Create a draft in Gmail. Returns a spoken confirmation."""
    if "@" not in to:
        raise GmailError(
            f"'{to}' doesn't look like a valid email address. "
            "Please say the full address, like 'john at example dot com'."
        )
    service = _get_service()
    raw = _build_mime(to, subject, body, reply_to_message_id, references)
    thread_id = None
    if reply_to_message_id:
        # look up the thread so the draft threads correctly
        try:
            orig = service.users().messages().get(
                userId="me", id=reply_to_message_id, format="metadata",
                metadataHeaders=["threadId"]
            ).execute()
            thread_id = orig.get("threadId")
        except Exception:
            pass
    body_obj: dict = {"message": {"raw": raw}}
    if thread_id:
        body_obj["message"]["threadId"] = thread_id
    service.users().drafts().create(userId="me", body=body_obj).execute()
    return f"Draft saved — '{subject}' to {to}."


def send_email(to: str, subject: str, body: str) -> str:
    """Send an email immediately. Returns a spoken confirmation."""
    if "@" not in to:
        raise GmailError(
            f"'{to}' doesn't look like a valid email address. "
            "Please say the full address, like 'john at example dot com'."
        )
    service = _get_service()
    raw = _build_mime(to, subject, body)
    service.users().messages().send(
        userId="me", body={"raw": raw}
    ).execute()
    return f"Email sent to {to}."


def mark_as_read(message_id: str) -> None:
    service = _get_service()
    service.users().messages().modify(
        userId="me",
        id=message_id,
        body={"removeLabelIds": ["UNREAD"]},
    ).execute()


# ---------------------------------------------------------------------------
# NL parsing
# ---------------------------------------------------------------------------

def parse_compose_command(text: str) -> dict:
    """Extract {to, subject, body} from a voice compose command.

    Examples:
        "draft an email to alice@x.com about lunch saying sounds good"
        "send an email to Mom about the weekend saying I'll be there at 6"
        "write to john saying thanks for the update"
    """
    result: dict = {"to": "", "subject": "", "body": ""}

    # recipient: "to <name/email>"
    to_m = re.search(r"\bto\s+([\w._%+\-]+@[\w.\-]+|[\w]+(?:\s+[\w]+)?)\b", text, re.I)
    if to_m:
        result["to"] = to_m.group(1).strip()

    # subject: "about X" / "subject: X" / "re: X"
    subj_m = re.search(r"\b(?:about|subject:|re:)\s+(.+?)(?:\s+saying|\s+that\b|$)", text, re.I)
    if subj_m:
        result["subject"] = subj_m.group(1).strip().rstrip(",")

    # body: "saying X" / "that X" / "with message X"
    body_m = re.search(r"\b(?:saying|that|with message)\s+(.+)$", text, re.I)
    if body_m:
        result["body"] = body_m.group(1).strip()

    return result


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
        print("Authorised. token.json updated with Gmail scope.")
    elif cmd == "unread":
        emails = get_unread()
        print(format_unread_brief(emails))
        for e in emails:
            print(f"\n  From: {e['sender']}\n  Subject: {e['subject']}\n  {e['snippet']}")
    elif cmd == "search":
        if len(argv) < 2:
            print("Usage: gmail_tool.py search <query>")
            return 1
        emails = search_emails(" ".join(argv[1:]))
        print(format_unread_brief(emails))
    elif cmd == "draft":
        if len(argv) < 4:
            print('Usage: gmail_tool.py draft "to@x.com" "Subject" "Body"')
            return 1
        print(create_draft(argv[1], argv[2], argv[3]))
    elif cmd == "send":
        if len(argv) < 4:
            print('Usage: gmail_tool.py send "to@x.com" "Subject" "Body"')
            return 1
        print(send_email(argv[1], argv[2], argv[3]))
    else:
        print(f"Unknown command: {cmd}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
