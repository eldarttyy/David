#!/usr/bin/env python3
"""
Journal tool for Jarvis.

One Notion page per day inside the "Journal" database.  Entries made on
the same day are appended to that day's page; the next day a new page is
created automatically.  Entries are also backed up locally in
data/journal.jsonl.

CLI:
  python journal_tool.py add "had a great run this morning"
  python journal_tool.py recent            # last 5 entries
  python journal_tool.py search "run"      # keyword search
"""
import os
import json
import requests
from datetime import datetime
from dotenv import load_dotenv

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

JOURNAL_PATH = os.path.join(_DIR, "data", "journal.jsonl")

# ── Notion ────────────────────────────────────────────────────────────────────
_NOTION_KEY      = os.getenv("NOTION_API_KEY", "")
_JOURNAL_PAGE_ID = "bad08404-9d03-4de0-8530-7fd0de3eba0a"   # "Journal" page
_VERSION         = "2022-06-28"
_BASE            = "https://api.notion.com/v1"
_TIMEOUT         = 12

_db_id_cache: str | None = None


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {_NOTION_KEY}",
        "Notion-Version": _VERSION,
        "Content-Type": "application/json",
    }


def _get_or_create_db() -> str:
    global _db_id_cache
    if _db_id_cache:
        return _db_id_cache

    resp = requests.get(
        f"{_BASE}/blocks/{_JOURNAL_PAGE_ID}/children",
        headers=_headers(), timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    for block in resp.json().get("results", []):
        if block.get("type") == "child_database":
            if block.get("child_database", {}).get("title") == "Journal":
                _db_id_cache = block["id"]
                return _db_id_cache

    # Create the database (first-time setup)
    payload = {
        "parent": {"type": "page_id", "page_id": _JOURNAL_PAGE_ID},
        "icon": {"type": "emoji", "emoji": "📓"},
        "title": [{"type": "text", "text": {"content": "Journal"}}],
        "properties": {
            "Day": {"title": {}},
            "Date": {"date": {}},
        },
        "is_inline": True,
    }
    r = requests.post(f"{_BASE}/databases", headers=_headers(), json=payload, timeout=_TIMEOUT)
    r.raise_for_status()
    _db_id_cache = r.json()["id"]
    return _db_id_cache


def _get_day_page_id(db_id: str, date_str: str) -> str | None:
    """Return the Notion page ID for the given date (YYYY-MM-DD), or None."""
    payload = {
        "filter": {
            "property": "Date",
            "date": {"equals": date_str},
        }
    }
    r = requests.post(
        f"{_BASE}/databases/{db_id}/query",
        headers=_headers(), json=payload, timeout=_TIMEOUT,
    )
    r.raise_for_status()
    results = r.json().get("results", [])
    return results[0]["id"] if results else None


def _create_day_page(db_id: str, dt: datetime) -> str:
    """Create a new day page for dt and return its ID."""
    day_label = dt.strftime("%A, %B %-d %Y")   # "Monday, June 30 2026"
    date_str  = dt.strftime("%Y-%m-%d")

    payload = {
        "parent": {"database_id": db_id},
        "icon": {"type": "emoji", "emoji": "📓"},
        "properties": {
            "Day":  {"title": [{"type": "text", "text": {"content": day_label}}]},
            "Date": {"date": {"start": date_str}},
        },
        "children": [
            {
                "object": "block",
                "type": "heading_1",
                "heading_1": {
                    "rich_text": [{
                        "type": "text",
                        "text": {"content": f"📅  {day_label}"},
                    }]
                },
            },
            {"object": "block", "type": "divider", "divider": {}},
        ],
    }
    r = requests.post(f"{_BASE}/pages", headers=_headers(), json=payload, timeout=_TIMEOUT)
    r.raise_for_status()
    return r.json()["id"]


def _append_entry(page_id: str, text: str, dt: datetime) -> None:
    """Append a timestamped entry to an existing day page."""
    time_label = dt.strftime("%-I:%M %p")   # "2:35 PM"

    blocks = [
        {
            "object": "block",
            "type": "paragraph",
            "paragraph": {
                "rich_text": [{
                    "type": "text",
                    "text": {"content": f"🕐  {time_label}"},
                    "annotations": {"color": "gray", "italic": True},
                }]
            },
        },
        {
            "object": "block",
            "type": "callout",
            "callout": {
                "icon": {"type": "emoji", "emoji": "💭"},
                "color": "blue_background",
                "rich_text": [{"type": "text", "text": {"content": text}}],
            },
        },
        {"object": "block", "type": "divider", "divider": {}},
    ]

    r = requests.patch(
        f"{_BASE}/blocks/{page_id}/children",
        headers=_headers(),
        json={"children": blocks},
        timeout=_TIMEOUT,
    )
    r.raise_for_status()


def _notion_add(text: str, dt: datetime) -> None:
    if not _NOTION_KEY:
        return
    db_id    = _get_or_create_db()
    date_str = dt.strftime("%Y-%m-%d")
    page_id  = _get_day_page_id(db_id, date_str)
    if not page_id:
        page_id = _create_day_page(db_id, dt)
    _append_entry(page_id, text, dt)


# ── Local storage ─────────────────────────────────────────────────────────────

def _local_add(text: str, dt: datetime) -> None:
    os.makedirs(os.path.dirname(JOURNAL_PATH), exist_ok=True)
    entry = {"ts": dt.strftime("%Y-%m-%dT%H:%M:%S"), "text": text.strip()}
    with open(JOURNAL_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _load_entries() -> list[dict]:
    if not os.path.exists(JOURNAL_PATH):
        return []
    entries = []
    with open(JOURNAL_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


# ── Public API ────────────────────────────────────────────────────────────────

def add_entry(text: str) -> str:
    """Save a new journal entry locally and append it to today's Notion page."""
    dt   = datetime.now()
    text = text.strip()

    _local_add(text, dt)

    notion_ok = False
    if _NOTION_KEY:
        try:
            _notion_add(text, dt)
            notion_ok = True
        except Exception:
            pass

    ts     = dt.strftime("%b %-d, %-I:%M %p")
    suffix = " · saved to Notion" if notion_ok else ""
    return f"Journal entry saved ({ts}){suffix}."


def get_recent(n: int = 5) -> str:
    entries = _load_entries()
    if not entries:
        return "No journal entries yet."
    recent = entries[-n:][::-1]
    lines = []
    for e in recent:
        try:
            dt    = datetime.fromisoformat(e["ts"])
            label = dt.strftime("%b %-d, %-I:%M %p")
        except Exception:
            label = e.get("ts", "?")
        lines.append(f"[{label}] {e['text']}")
    return "\n".join(lines)


def search_entries(keyword: str) -> str:
    entries = _load_entries()
    kw      = keyword.lower()
    matches = [e for e in entries if kw in e.get("text", "").lower()]
    if not matches:
        return f"No journal entries matching '{keyword}'."
    lines = []
    for e in matches[-10:]:
        try:
            dt    = datetime.fromisoformat(e["ts"])
            label = dt.strftime("%b %-d, %-I:%M %p")
        except Exception:
            label = e.get("ts", "?")
        lines.append(f"[{label}] {e['text']}")
    return "\n".join(lines)


def get_all_as_context(limit: int = 20) -> str:
    entries = _load_entries()
    if not entries:
        return ""
    recent = entries[-limit:]
    lines  = [f"[{e['ts']}] {e['text']}" for e in recent]
    return "User's recent journal entries:\n" + "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if not args or args[0] == "recent":
        print(get_recent(10))
    elif args[0] == "add" and len(args) > 1:
        print(add_entry(" ".join(args[1:])))
    elif args[0] == "search" and len(args) > 1:
        print(search_entries(" ".join(args[1:])))
    else:
        print("Usage: journal_tool.py [recent | add <text> | search <keyword>]")
