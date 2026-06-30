#!/usr/bin/env python3
"""
Google Sheets integration for Jarvis — log and analyze personal data.

One spreadsheet ("Jarvis Log") holds three sheets:
  Expenses  — date, amount, category, note
  Habits    — date, habit, done (Yes/No), note
  Workouts  — date, exercise, sets, reps, weight, duration, note

CLI:
    python sheets_tool.py auth
    python sheets_tool.py log expense "$45 on groceries"
    python sheets_tool.py log habit "meditation done"
    python sheets_tool.py log workout "3 sets of 10 pull-ups"
    python sheets_tool.py query expenses
    python sheets_tool.py query habits
    python sheets_tool.py query workouts
"""
import os
import re
import json
import sys
from datetime import datetime

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from google_auth import get_credentials, GoogleAuthError

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

SPREADSHEET_NAME = "Jarvis Log"
_CONFIG_FILE = os.path.join(_DIR, "sheets_config.json")

SHEET_HEADERS = {
    "Expenses": ["Date", "Amount", "Category", "Note"],
    "Habits":   ["Date", "Habit", "Done", "Note"],
    "Workouts": ["Date", "Exercise", "Sets", "Reps", "Weight", "Duration (min)", "Note"],
}

SHEET_ALIASES = {
    "expense": "Expenses", "expenses": "Expenses", "spending": "Expenses",
    "habit": "Habits", "habits": "Habits",
    "workout": "Workouts", "workouts": "Workouts", "exercise": "Workouts", "gym": "Workouts",
}


class SheetsError(Exception):
    pass


def _get_service():
    try:
        return build("sheets", "v4", credentials=get_credentials())
    except GoogleAuthError as e:
        raise SheetsError(str(e))


def _load_config() -> dict:
    if os.path.exists(_CONFIG_FILE):
        with open(_CONFIG_FILE) as f:
            return json.load(f)
    return {}


def _save_config(config: dict) -> None:
    with open(_CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)


def _get_or_create_spreadsheet() -> str:
    config = _load_config()
    if "spreadsheet_id" in config:
        return config["spreadsheet_id"]

    service = _get_service()
    body = {
        "properties": {"title": SPREADSHEET_NAME},
        "sheets": [{"properties": {"title": name}} for name in SHEET_HEADERS],
    }
    result = service.spreadsheets().create(body=body).execute()
    spreadsheet_id = result["spreadsheetId"]

    # Write header rows
    data = [
        {"range": f"{name}!A1", "values": [headers]}
        for name, headers in SHEET_HEADERS.items()
    ]
    service.spreadsheets().values().batchUpdate(
        spreadsheetId=spreadsheet_id,
        body={"valueInputOption": "RAW", "data": data},
    ).execute()

    config["spreadsheet_id"] = spreadsheet_id
    _save_config(config)
    return spreadsheet_id


def _append_row(sheet_name: str, values: list) -> None:
    service = _get_service()
    spreadsheet_id = _get_or_create_spreadsheet()
    try:
        service.spreadsheets().values().append(
            spreadsheetId=spreadsheet_id,
            range=f"{sheet_name}!A1",
            valueInputOption="USER_ENTERED",
            insertDataOption="INSERT_ROWS",
            body={"values": [values]},
        ).execute()
    except HttpError as e:
        raise SheetsError(f"Sheets API error: {e}")


def _read_sheet(sheet_name: str, max_rows: int = 200) -> list[dict]:
    service = _get_service()
    spreadsheet_id = _get_or_create_spreadsheet()
    try:
        result = service.spreadsheets().values().get(
            spreadsheetId=spreadsheet_id,
            range=f"{sheet_name}!A1:Z{max_rows + 1}",
        ).execute()
    except HttpError as e:
        raise SheetsError(f"Sheets API error: {e}")
    rows = result.get("values", [])
    if len(rows) < 2:
        return []
    headers = rows[0]
    return [
        dict(zip(headers, row + [""] * (len(headers) - len(row))))
        for row in rows[1:]
        if any(cell.strip() for cell in row)
    ]


# ---------------------------------------------------------------------------
# Logging functions
# ---------------------------------------------------------------------------

def log_expense(command: str) -> str:
    t = command.lower()

    m = re.search(r'\$?\s*(\d+(?:\.\d+)?)', command)
    if not m:
        return "I couldn't find a dollar amount. Try saying something like 'spent $45 on groceries'."
    amount = float(m.group(1))

    cat_m = re.search(r'\b(?:on|at|for|in)\s+([a-zA-Z][a-zA-Z\s]{1,30}?)(?:\s*[.,!]|$)', t)
    category = cat_m.group(1).strip() if cat_m else "other"

    date_str = datetime.now().strftime("%Y-%m-%d")
    _append_row("Expenses", [date_str, amount, category, command.strip()])
    return f"Logged ${amount:.2f} on {category}."


def log_habit(command: str) -> str:
    t = command.lower()

    done = "No" if re.search(r"\b(not|didn'?t|skipped?|missed?|failed?)\b", t) else "Yes"

    habit = re.sub(
        r"\b(mark|log|track|i|did|done|habit|completed?|finished?|"
        r"skipped?|missed?|failed?|today|yes|no|as|my)\b",
        " ", t, flags=re.I,
    )
    habit = re.sub(r"\s+", " ", habit).strip(" ,.-")
    if not habit:
        return "I couldn't identify the habit name. Try saying 'mark meditation as done'."

    date_str = datetime.now().strftime("%Y-%m-%d")
    _append_row("Habits", [date_str, habit, done, command.strip()])
    return f"Logged {habit} as {'done' if done == 'Yes' else 'not done'} for today."


def log_workout(command: str) -> str:
    t = command.lower()

    # Sets × reps: "3 sets of 10", "3x10", "3×10"
    sets, reps = "", ""
    sr_m = re.search(r"(\d+)\s*(?:sets?\s+of|x|×)\s*(\d+)", t)
    if sr_m:
        sets, reps = sr_m.group(1), sr_m.group(2)
    else:
        s_m = re.search(r"(\d+)\s*sets?", t)
        r_m = re.search(r"(\d+)\s*reps?", t)
        if s_m:
            sets = s_m.group(1)
        if r_m:
            reps = r_m.group(1)

    # Weight: "50kg", "50 lbs"
    weight = ""
    w_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:kg|kgs|kilos?|pounds?|lbs?)", t)
    if w_m:
        weight = w_m.group(1)

    # Duration: "20 minutes", "20 min"
    duration = ""
    d_m = re.search(r"(\d+)\s*(?:minutes?|mins?)", t)
    if d_m:
        duration = d_m.group(1)

    # Exercise name: strip noise patterns then filler words
    exercise = re.sub(r"\d+\s*(?:x|×)\s*\d+", " ", t)           # "3x10"
    exercise = re.sub(r"\d+(?:\.\d+)?\s*(?:kg|kgs|kilos?|pounds?|lbs?)", " ", exercise)  # "80kg"
    exercise = re.sub(r"\d+\s*(?:minutes?|mins?)", " ", exercise)  # "30 min"
    exercise = re.sub(r"\d+\s*(?:sets?|reps?)", " ", exercise)     # "3 sets"
    exercise = re.sub(
        r"\b(?:log|workout|exercise|did|do|i|at|of|for|today|and)\b",
        " ", exercise, flags=re.I,
    )
    exercise = re.sub(r"\b\d+\b", " ", exercise)                   # stray numbers
    exercise = re.sub(r"\s+", " ", exercise).strip(" ,.-")
    if not exercise:
        exercise = "workout"

    date_str = datetime.now().strftime("%Y-%m-%d")
    _append_row("Workouts", [date_str, exercise, sets, reps, weight, duration, command.strip()])

    parts = [exercise]
    if sets and reps:
        parts.append(f"{sets}×{reps}")
    elif sets:
        parts.append(f"{sets} sets")
    if weight:
        parts.append(f"{weight} kg")
    if duration:
        parts.append(f"{duration} min")
    return f"Logged {' '.join(parts)}."


# ---------------------------------------------------------------------------
# Query function
# ---------------------------------------------------------------------------

def get_sheet_summary(sheet_alias: str) -> str:
    """Return a plain-text data dump of the requested sheet for LLM analysis."""
    canonical = SHEET_ALIASES.get(sheet_alias.lower(), sheet_alias.capitalize())
    if canonical not in SHEET_HEADERS:
        return f"Unknown sheet '{sheet_alias}'. Choose from: Expenses, Habits, Workouts."

    rows = _read_sheet(canonical)
    if not rows:
        return f"No data logged in {canonical} yet."

    lines = [f"[{canonical} — {len(rows)} entries]"]
    for row in rows[-100:]:
        lines.append("  " + " | ".join(f"{k}: {v}" for k, v in row.items() if str(v).strip()))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] == "auth":
        # Trigger auth flow
        try:
            _get_service()
            sid = _get_or_create_spreadsheet()
            print(f"Authenticated. Spreadsheet ID: {sid}")
        except SheetsError as e:
            print(f"Error: {e}")
        sys.exit(0)

    if args[0] == "log" and len(args) >= 3:
        kind, text = args[1], " ".join(args[2:])
        try:
            if kind in ("expense", "expenses"):
                print(log_expense(text))
            elif kind in ("habit", "habits"):
                print(log_habit(text))
            elif kind in ("workout", "workouts", "exercise"):
                print(log_workout(text))
            else:
                print(f"Unknown type '{kind}'. Use: expense, habit, workout")
        except SheetsError as e:
            print(f"Error: {e}")
        sys.exit(0)

    if args[0] == "query" and len(args) >= 2:
        sheet = args[1]
        try:
            print(get_sheet_summary(sheet))
        except SheetsError as e:
            print(f"Error: {e}")
        sys.exit(0)

    print(__doc__)
