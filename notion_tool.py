#!/usr/bin/env python3
"""
Notion integration for Jarvis — search pages and read their content by voice.

Setup:
  1. Go to https://www.notion.so/my-integrations → New integration → copy the secret.
  2. Add NOTION_API_KEY=<secret> to .env
  3. In each Notion page you want Jarvis to read: open "..." menu → Connections → add your integration.

CLI:
    python notion_tool.py search "meeting notes"
    python notion_tool.py search "project ideas"
"""
import os
import sys
import requests
from dotenv import load_dotenv

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

NOTION_API_KEY = os.getenv("NOTION_API_KEY", "")
_VERSION = "2022-06-28"
_BASE = "https://api.notion.com/v1"
_TIMEOUT = 10
_MAX_RESULTS = 3
_MAX_CONTENT_CHARS = 1500


class NotionError(Exception):
    pass


def _headers() -> dict:
    if not NOTION_API_KEY:
        raise NotionError("NOTION_API_KEY is not set in .env")
    return {
        "Authorization": f"Bearer {NOTION_API_KEY}",
        "Notion-Version": _VERSION,
        "Content-Type": "application/json",
    }


def _get_title(item: dict) -> str:
    props = item.get("properties", {})
    for key in ("Name", "Title", "title"):
        prop = props.get(key, {})
        rich_text = prop.get("title") or prop.get("rich_text", [])
        if rich_text:
            return rich_text[0].get("plain_text", "Untitled")
    return item.get("url", "Untitled").split("/")[-1].replace("-", " ")


def _page_text(page_id: str) -> str:
    """Fetch block children and return flattened plain text."""
    try:
        resp = requests.get(
            f"{_BASE}/blocks/{page_id}/children",
            headers=_headers(),
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
    except Exception:
        return ""
    lines = []
    for block in resp.json().get("results", []):
        btype = block.get("type", "")
        rich_text = block.get(btype, {}).get("rich_text", [])
        text = "".join(rt.get("plain_text", "") for rt in rich_text).strip()
        if text:
            lines.append(text)
    return "\n".join(lines)[:_MAX_CONTENT_CHARS]


def search(query: str) -> str:
    """Search Notion, fetch the top matching pages, and return combined content for the LLM."""
    try:
        resp = requests.post(
            f"{_BASE}/search",
            headers=_headers(),
            json={"query": query, "page_size": _MAX_RESULTS, "filter": {"value": "page", "property": "object"}},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
    except NotionError as e:
        raise
    except Exception as e:
        raise NotionError(f"Notion API error: {e}")

    results = resp.json().get("results", [])
    if not results:
        return f"I couldn't find anything in your notes about '{query}'."

    parts = [f'Notion notes search: "{query}"\n']
    for item in results:
        title = _get_title(item)
        content = _page_text(item["id"])
        parts.append(f"--- {title} ---\n{content}" if content else f"--- {title} --- (no content)")

    return "\n\n".join(parts)


if __name__ == "__main__":
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    if cmd == "search" and len(sys.argv) > 2:
        try:
            print(search(" ".join(sys.argv[2:])))
        except NotionError as e:
            print(f"Error: {e}")
    else:
        print(__doc__)
