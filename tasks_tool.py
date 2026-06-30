#!/usr/bin/env python3
"""
Google Tasks integration for Jarvis — read tasks/reminders by date.

CLI:
    python tasks_tool.py today
    python tasks_tool.py tomorrow
    python tasks_tool.py all
"""
import os
import re
import sys
from datetime import datetime, timedelta
from dateutil import parser as dateparser

from dotenv import load_dotenv
from googleapiclient.discovery import build

from google_auth import get_credentials, GoogleAuthError

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))


class TasksError(Exception):
    pass


def _get_service():
    try:
        return build("tasks", "v1", credentials=get_credentials())
    except GoogleAuthError as e:
        raise TasksError(str(e))


def get_tasks(day_offset: int = 0) -> list[dict]:
    """Return incomplete tasks due on the given day offset (0=today, 1=tomorrow)."""
    service = _get_service()
    now = datetime.now().astimezone()
    day = now + timedelta(days=day_offset)
    start = day.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)

    lists = service.tasklists().list().execute().get("items", [])
    results = []
    for tl in lists:
        tasks = service.tasks().list(
            tasklist=tl["id"],
            showCompleted=False,
            dueMin=start.isoformat(),
            dueMax=end.isoformat(),
        ).execute().get("items", [])
        for t in tasks:
            t["_list"] = tl["title"]
            results.append(t)
    return results


def get_all_tasks() -> list[dict]:
    """Return all incomplete tasks across all lists."""
    service = _get_service()
    lists = service.tasklists().list().execute().get("items", [])
    results = []
    for tl in lists:
        tasks = service.tasks().list(
            tasklist=tl["id"],
            showCompleted=False,
        ).execute().get("items", [])
        for t in tasks:
            t["_list"] = tl["title"]
            results.append(t)
    return results


def create_task(title: str, due_dt: datetime = None, notes: str = "") -> str:
    """Create a task in the default task list."""
    service = _get_service()
    task = {"title": title, "status": "needsAction"}
    if due_dt:
        # Google Tasks requires due date in RFC 3339 UTC midnight format
        due_utc = due_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        task["due"] = due_utc.strftime("%Y-%m-%dT00:00:00.000Z")
    if notes:
        task["notes"] = notes
    service.tasks().insert(tasklist="@default", body=task).execute()
    date_str = f" for {due_dt.strftime('%A, %B %-d')}" if due_dt else ""
    return f"Reminder set{date_str}: {title}."


def delete_task_by_title(query: str) -> str:
    """Find and delete a task whose title loosely matches query."""
    service = _get_service()
    lists = service.tasklists().list().execute().get("items", [])
    query_lower = query.lower().strip()
    for tl in lists:
        tasks = service.tasks().list(
            tasklist=tl["id"], showCompleted=False).execute().get("items", [])
        for t in tasks:
            title = t.get("title", "").lower()
            # match if all words of query appear in the title
            if all(w in title for w in query_lower.split()):
                service.tasks().delete(tasklist=tl["id"], task=t["id"]).execute()
                return f"Sounds good, removed '{t['title']}' from your tasks."
    return f"I couldn't find a task matching '{query}'."


def parse_and_create_task(text: str) -> str:
    """Parse a free-form reminder string and create the task."""
    now = datetime.now().astimezone()

    # strip common prefixes
    text = re.sub(r"(?i)^(add|create|set|remind me|set a reminder|add a reminder|create a reminder)\s+(a\s+|an\s+)?reminder\s*(for\s+|to\s+)?", "", text).strip()
    text = re.sub(r"(?i)^reminder\s+(for\s+)?", "", text).strip()

    # extract due date
    due_dt = None
    day_offset = None
    if re.search(r"\btoday\b", text, re.I):
        day_offset = 0
    elif re.search(r"\btomorrow\b", text, re.I):
        day_offset = 1
    else:
        # look for day names or dates like "Monday", "June 30", "next Friday"
        date_match = re.search(
            r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?)\b",
            text, re.I)
        if date_match:
            try:
                due_dt = dateparser.parse(date_match.group(1), default=now)
            except Exception:
                pass

    if day_offset is not None:
        due_dt = now + timedelta(days=day_offset)

    # use the date as the task title prefix if a date was found
    date_label = ""
    if due_dt:
        date_label = due_dt.strftime("%B %-d") + " — "

    # strip date words from title
    title_text = re.sub(r"(?i)\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", "", text)
    title_text = re.sub(r"(?i)\b((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?)\b", "", title_text)
    title_text = re.sub(r"(?i)\b(remind\s+me\s+to|remind\s+me)\b", "", title_text)
    title_text = re.sub(r"(?i)^\s*(for|on|at|to)\s+", "", title_text).strip().strip(",").strip()

    title = f"{date_label}{title_text.capitalize()}" if title_text else f"{date_label}Reminder"
    return create_task(title, due_dt)


def format_tasks(tasks: list[dict], label: str = "today") -> str:
    if not tasks:
        return f"You have no tasks or reminders due {label}."
    lines = []
    for t in tasks:
        title = t.get("title", "Untitled")
        due = t.get("due", "")
        notes = t.get("notes", "").strip()
        lst = t.get("_list", "")
        due_str = ""
        if due:
            due_dt = dateparser.parse(due)
            due_str = f" (due {due_dt.strftime('%b %-d')})"
        line = f"{title}{due_str}"
        if notes:
            line += f" — {notes}"
        if lst and lst.lower() != "my tasks":
            line += f" [{lst}]"
        lines.append(line)
    return f"You have {len(tasks)} task{'s' if len(tasks) > 1 else ''} {label}: " + "; ".join(lines) + "."


if __name__ == "__main__":
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "today"
    if cmd == "today":
        print(format_tasks(get_tasks(0), "today"))
    elif cmd == "tomorrow":
        print(format_tasks(get_tasks(1), "tomorrow"))
    elif cmd == "all":
        print(format_tasks(get_all_tasks(), "in total"))
    else:
        print(__doc__)
