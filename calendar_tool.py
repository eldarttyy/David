#!/usr/bin/env python3
"""
Google Calendar integration for Jarvis.

First run: opens a browser for OAuth consent → saves token.json for future runs.

CLI:
    python calendar_tool.py auth          # one-time browser login
    python calendar_tool.py today         # list today's events
    python calendar_tool.py tomorrow      # list tomorrow's events
    python calendar_tool.py add "Meeting with John at 3pm tomorrow"
"""
import os
import sys
import re
from datetime import datetime, timedelta, timezone
from dateutil import parser as dateparser

from dotenv import load_dotenv
from googleapiclient.discovery import build

from google_auth import get_credentials, GoogleAuthError

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))


class CalendarError(Exception):
    pass


def _get_service():
    try:
        return build("calendar", "v3", credentials=get_credentials())
    except GoogleAuthError as e:
        raise CalendarError(str(e))


def get_events(day_offset: int = 0) -> list[dict]:
    """Return events for today (0) or tomorrow (1), etc."""
    service = _get_service()
    now = datetime.now().astimezone()
    day = now + timedelta(days=day_offset)
    start = day.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)
    result = service.events().list(
        calendarId="primary",
        timeMin=start.isoformat(),
        timeMax=end.isoformat(),
        singleEvents=True,
        orderBy="startTime",
    ).execute()
    return result.get("items", [])


def format_events(events: list[dict], label: str = "today") -> str:
    if not events:
        return f"You have nothing on your calendar {label}."
    lines = []
    for e in events:
        title = e.get("summary", "Untitled")
        description = e.get("description", "").strip()
        start = e["start"].get("dateTime", e["start"].get("date", ""))
        end = e["end"].get("dateTime", e["end"].get("date", ""))
        if "T" in start:
            start_dt = dateparser.parse(start)
            end_dt = dateparser.parse(end)
            duration_mins = int((end_dt - start_dt).total_seconds() / 60)
            if duration_mins < 60:
                duration_str = f"{duration_mins}m"
            elif duration_mins % 60 == 0:
                duration_str = f"{duration_mins // 60}h"
            else:
                duration_str = f"{duration_mins // 60}h {duration_mins % 60}m"
            t_start = start_dt.strftime("%-I:%M %p")
            t_end = end_dt.strftime("%-I:%M %p")
            line = f"{t_start} to {t_end} ({duration_str}) — {title}"
        else:
            line = f"All day — {title}"
        if description:
            line += f". Note: {description}"
        lines.append(line)
    return f"You have {len(events)} event{'s' if len(events)>1 else ''} {label}: " + "; ".join(lines) + "."


def create_event(summary: str, start_dt: datetime, duration_minutes: int = 60, description: str = "") -> str:
    service = _get_service()
    end_dt = start_dt + timedelta(minutes=duration_minutes)
    import tzlocal
    tz_name = str(tzlocal.get_localzone())
    event = {
        "summary": summary,
        "start": {"dateTime": start_dt.strftime("%Y-%m-%dT%H:%M:%S"), "timeZone": tz_name},
        "end":   {"dateTime": end_dt.strftime("%Y-%m-%dT%H:%M:%S"),   "timeZone": tz_name},
    }
    if description:
        event["description"] = description
    service.events().insert(calendarId="primary", body=event).execute()
    t = start_dt.strftime("%-I:%M %p")
    reply = f"Added '{summary}' at {t}."
    if description:
        reply += f" Note: {description}"
    return reply


def is_wipe_all_query(text: str) -> bool:
    """True if text asks to delete every event on a day, e.g. 'clear everything'."""
    return bool(re.search(r"\b(all|everything|entire|whole)\b", text, re.I))


def delete_events(day_offset: int = 0) -> str:
    service = _get_service()
    events = get_events(day_offset)
    label = "today" if day_offset == 0 else "tomorrow"
    if not events:
        return f"No events to delete {label}."
    for e in events:
        service.events().delete(calendarId="primary", eventId=e["id"]).execute()
    return f"Deleted {len(events)} event{'s' if len(events) > 1 else ''} {label}."


def delete_event_by_query(text: str, day_offset: int = 0) -> str:
    """Delete a specific event matching text (by time or title).
    Falls back to deleting all events when 'all'/'everything' is in text or no match found."""
    label = "today" if day_offset == 0 else "tomorrow"

    # "clear everything", "delete all" → nuke the whole day
    if is_wipe_all_query(text):
        return delete_events(day_offset)

    events = get_events(day_offset)
    if not events:
        return f"No events to delete {label}."

    # Try to match by specific time ("at 3pm", "at 9:30am")
    time_match = re.search(r"\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", text, re.I)
    if time_match:
        target = dateparser.parse(time_match.group(1))
        if target:
            matched = [
                e for e in events
                if "T" in e["start"].get("dateTime", "")
                and dateparser.parse(e["start"]["dateTime"]).hour == target.hour
                and dateparser.parse(e["start"]["dateTime"]).minute == target.minute
            ]
            if matched:
                service = _get_service()
                for e in matched:
                    service.events().delete(calendarId="primary", eventId=e["id"]).execute()
                titles = ", ".join(f"'{e.get('summary', 'Untitled')}'" for e in matched)
                return f"Deleted {titles}."

    # Try to match by keywords in title
    _FILLER = {"delete", "remove", "cancel", "clear", "my", "the", "a", "an",
               "today", "tomorrow", "meeting", "event", "appointment", "schedule"}
    keywords = [w for w in re.sub(r"[^\w\s]", "", text.lower()).split() if w not in _FILLER]
    if keywords:
        matched = [e for e in events if any(k in e.get("summary", "").lower() for k in keywords)]
        if len(matched) == 1:
            service = _get_service()
            service.events().delete(calendarId="primary", eventId=matched[0]["id"]).execute()
            return f"Deleted '{matched[0].get('summary', 'event')}'."
        if len(matched) > 1:
            titles = ", ".join(f"'{e.get('summary', 'Untitled')}'" for e in matched)
            return f"I found multiple matches: {titles}. Be more specific."

    # Nothing matched — tell the user rather than silently wiping the day
    titles = ", ".join(f"'{e.get('summary', 'Untitled')}'" for e in events)
    return f"I couldn't find a specific match. Your events {label} are: {titles}. Say 'delete all my events' to remove them all."


def parse_and_create(text: str) -> str:
    """Best-effort NL parser: extract title, time, and optional description."""
    now = datetime.now().astimezone()

    # strip common prefixes
    text = re.sub(r"(?i)^(add|schedule|create|set up|put)\s+(a\s+|an\s+)?", "", text).strip()

    # extract description — anything after 'marked as', 'note:', or 'description:'
    description = ""
    desc_match = re.search(r"\bmarked\s+as\s+(.+)$", text, re.I)
    if not desc_match:
        desc_match = re.search(r"(?:note|description)[:\s]+(.+)$", text, re.I)
    if desc_match:
        description = desc_match.group(1).strip()
        text = text[:desc_match.start()].strip()

    day_offset = 0
    if re.search(r"\btomorrow\b", text, re.I):
        day_offset = 1

    # Try "from X to Y" / "X to Y" range first
    range_match = re.search(
        r"\bfrom\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s+to\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b",
        text, re.I)
    if not range_match:
        range_match = re.search(
            r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s+to\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b",
            text, re.I)

    if range_match:
        start_raw = range_match.group(1).strip()
        end_raw = range_match.group(2).strip()
        # If start has no am/pm qualifier, inherit it from the end time
        if not re.search(r"(?:am|pm)", start_raw, re.I):
            suffix_m = re.search(r"(am|pm)", end_raw, re.I)
            if suffix_m:
                start_raw = start_raw + suffix_m.group(1).lower()
        parsed_start = dateparser.parse(start_raw, default=now.replace(minute=0, second=0))
        parsed_end = dateparser.parse(end_raw, default=now.replace(minute=0, second=0))
        base = now + timedelta(days=day_offset)
        start_dt = base.replace(hour=parsed_start.hour, minute=parsed_start.minute, second=0, microsecond=0)
        end_dt = base.replace(hour=parsed_end.hour, minute=parsed_end.minute, second=0, microsecond=0)
        if end_dt <= start_dt:
            end_dt += timedelta(days=1)
        duration_minutes = int((end_dt - start_dt).total_seconds() / 60)
        title = re.sub(r"\bfrom\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s+to\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", "", text, flags=re.I)
        title = re.sub(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s+to\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", "", title, flags=re.I)
        title = re.sub(r"\b(tomorrow|today)\b", "", title, flags=re.I).strip().strip(",").strip()
        title = title.capitalize() or "Event"
        return create_event(title, start_dt, duration_minutes=duration_minutes, description=description)

    # Fall back to "at X" with default 60-minute duration
    time_match = re.search(r"\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\b", text, re.I)
    if not time_match:
        raise CalendarError(
            "I couldn't figure out the time. Try saying 'add a meeting at 3pm' or 'schedule a meeting from 6 to 10pm'.")

    time_str = time_match.group(1).strip()
    parsed_time = dateparser.parse(time_str, default=now.replace(minute=0, second=0))
    start_dt = (now + timedelta(days=day_offset)).replace(
        hour=parsed_time.hour, minute=parsed_time.minute, second=0, microsecond=0)

    # title = everything except the time/day parts
    title = re.sub(r"\bat\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b", "", text, flags=re.I)
    title = re.sub(r"\b(tomorrow|today)\b", "", title, flags=re.I).strip().strip(",").strip()
    title = title.capitalize() or "Event"

    return create_event(title, start_dt, description=description)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0].lower()
    if cmd == "auth":
        _get_service()
        print("Authorised. token.json saved.")
    elif cmd == "today":
        print(format_events(get_events(0), "today"))
    elif cmd == "tomorrow":
        print(format_events(get_events(1), "tomorrow"))
    elif cmd == "add":
        print(parse_and_create(" ".join(argv[1:])))
    else:
        print(f"Unknown command: {cmd}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
