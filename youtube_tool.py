#!/usr/bin/env python3
"""
YouTube integration for Jarvis — search, summarize, and control browser playback.

Functions:
  search_videos(query, max_results=5)  → list of video metadata dicts
  play_video(query)                    → open top result in browser
  get_video_details(video_id)          → title, channel, duration, views, description
  get_transcript(video_id)             → captions text (empty string if unavailable)
  get_video_content(query)             → formatted text block for AI summarization
  pause_playback()                     → pause video in active browser tab
  resume_playback()                    → resume video in active browser tab
  toggle_playback()                    → toggle play/pause in active browser tab
  seek_video(seconds)                  → seek forward/backward by seconds
  close_playback()                     → close YouTube watch tabs in browser

CLI:
    python youtube_tool.py play "lofi hip hop"
    python youtube_tool.py search "python tutorial"
    python youtube_tool.py summarize "veritasium black holes"
    python youtube_tool.py pause
    python youtube_tool.py resume
    python youtube_tool.py close
"""
import os
import re
import sys
import subprocess
import webbrowser

import requests
from dotenv import load_dotenv

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")
_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"

# Transcript lines to keep for summarization (~6–8 min of speech)
_MAX_TRANSCRIPT_CHARS = 5000


class YouTubeError(Exception):
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_key() -> None:
    if not YOUTUBE_API_KEY:
        raise YouTubeError("YOUTUBE_API_KEY is not set in .env")


def _parse_duration(iso: str) -> str:
    """Convert ISO 8601 duration (PT4M13S) to human-readable (4:13)."""
    m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso or "")
    if not m:
        return "?"
    h, mins, s = (int(x or 0) for x in m.groups())
    if h:
        return f"{h}:{mins:02d}:{s:02d}"
    return f"{mins}:{s:02d}"


def _fmt_views(count_str: str) -> str:
    try:
        n = int(count_str)
        if n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        if n >= 1_000:
            return f"{n / 1_000:.0f}K"
        return str(n)
    except (ValueError, TypeError):
        return "?"


# ---------------------------------------------------------------------------
# Data API: search and video details
# ---------------------------------------------------------------------------

def search_videos(query: str, max_results: int = 5) -> list[dict]:
    """Return up to max_results YouTube video results with basic metadata."""
    _require_key()
    resp = requests.get(_SEARCH_URL, params={
        "key": YOUTUBE_API_KEY,
        "q": query,
        "part": "snippet",
        "type": "video",
        "maxResults": max_results,
    }, timeout=10)
    resp.raise_for_status()
    items = resp.json().get("items", [])
    results = []
    for item in items:
        video_id = item["id"]["videoId"]
        snip = item["snippet"]
        results.append({
            "video_id": video_id,
            "title": snip["title"],
            "channel": snip["channelTitle"],
            "description": snip.get("description", "")[:300],
            "url": f"https://www.youtube.com/watch?v={video_id}",
        })
    return results


def get_video_details(video_id: str) -> dict:
    """Fetch full metadata for a single video (duration, views, description)."""
    _require_key()
    resp = requests.get(_VIDEOS_URL, params={
        "key": YOUTUBE_API_KEY,
        "id": video_id,
        "part": "snippet,contentDetails,statistics",
    }, timeout=10)
    resp.raise_for_status()
    items = resp.json().get("items", [])
    if not items:
        raise YouTubeError(f"Video '{video_id}' not found via Data API.")
    item = items[0]
    snip = item["snippet"]
    stats = item.get("statistics", {})
    return {
        "video_id": video_id,
        "title": snip["title"],
        "channel": snip["channelTitle"],
        "description": snip.get("description", ""),
        "duration": _parse_duration(item["contentDetails"].get("duration", "")),
        "views": _fmt_views(stats.get("viewCount", "")),
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }


# ---------------------------------------------------------------------------
# Transcript
# ---------------------------------------------------------------------------

def get_transcript(video_id: str) -> str:
    """
    Fetch auto-generated or manual captions for a video.
    Returns the transcript as a single string, or '' if unavailable.
    """
    try:
        from youtube_transcript_api import (
            YouTubeTranscriptApi,
            NoTranscriptFound,
            TranscriptsDisabled,
            VideoUnavailable,
        )
        try:
            entries = YouTubeTranscriptApi.get_transcript(
                video_id, languages=["en", "en-US", "en-GB"]
            )
            text = " ".join(e["text"] for e in entries)
            return text[:_MAX_TRANSCRIPT_CHARS]
        except (NoTranscriptFound, TranscriptsDisabled, VideoUnavailable):
            return ""
    except ImportError:
        return ""


# ---------------------------------------------------------------------------
# High-level: combined content block for AI
# ---------------------------------------------------------------------------

def get_video_content(query: str) -> str:
    """
    Search for the best matching video, fetch its transcript or description,
    and return a formatted text block suitable for passing to an AI summarizer.
    """
    if not YOUTUBE_API_KEY:
        raise YouTubeError("YOUTUBE_API_KEY is not set in .env")

    videos = search_videos(query, max_results=1)
    if not videos:
        raise YouTubeError(f"No YouTube results found for '{query}'.")

    v = videos[0]
    try:
        details = get_video_details(v["video_id"])
    except Exception:
        details = {**v, "duration": "?", "views": "?"}

    transcript = get_transcript(v["video_id"])

    lines = [
        f'YouTube video: "{details["title"]}"',
        f'Channel: {details["channel"]}  |  Duration: {details["duration"]}  |  Views: {details["views"]}',
        f'URL: {details["url"]}',
    ]
    if transcript:
        lines += ["\nTranscript:", transcript]
    else:
        desc = details.get("description", "")
        lines += ["\nDescription:", desc[:1500] if desc else "(no description available)"]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Simple play (existing behaviour)
# ---------------------------------------------------------------------------

def play_video(query: str) -> str:
    """Search for query and open the top result in the default browser."""
    videos = search_videos(query, max_results=1)
    if not videos:
        raise YouTubeError(f"No YouTube results found for '{query}'.")
    v = videos[0]
    webbrowser.open(v["url"])
    return f"Opening \"{v['title']}\" on YouTube."


# ---------------------------------------------------------------------------
# Browser playback control via AppleScript
# ---------------------------------------------------------------------------

def _browser_is_running(name: str) -> bool:
    result = subprocess.run(
        ["osascript", "-e", f'tell application "System Events" to (name of processes) contains "{name}"'],
        capture_output=True, text=True,
    )
    return result.stdout.strip() == "true"


def _run_js_in_browser(js: str) -> bool:
    """Execute JS in the frontmost browser tab. Returns True on success."""
    chrome_script = (
        'tell application "Google Chrome"\n'
        '  if (count of windows) > 0 then\n'
        '    tell active tab of front window\n'
        f'      execute javascript "{js}"\n'
        '    end tell\n'
        '  end if\n'
        'end tell'
    )
    safari_script = (
        'tell application "Safari"\n'
        '  if (count of documents) > 0 then\n'
        f'    do JavaScript "{js}" in front document\n'
        '  end if\n'
        'end tell'
    )
    for browser, script in [("Google Chrome", chrome_script), ("Safari", safari_script)]:
        if not _browser_is_running(browser):
            continue
        try:
            subprocess.run(["osascript", "-e", script], check=True, capture_output=True)
            return True
        except subprocess.CalledProcessError:
            continue
    return False


def pause_playback() -> str:
    """Pause the video playing in the active browser tab."""
    ok = _run_js_in_browser("document.querySelector(\\'video\\').pause()")
    return "Paused." if ok else "Couldn't reach a browser tab."


def resume_playback() -> str:
    """Resume the video playing in the active browser tab."""
    ok = _run_js_in_browser("document.querySelector(\\'video\\').play()")
    return "Resuming." if ok else "Couldn't reach a browser tab."


def toggle_playback() -> str:
    """Toggle play/pause for the video in the active browser tab."""
    js = "var v=document.querySelector(\\'video\\'); v ? (v.paused ? v.play() : v.pause()) : null"
    ok = _run_js_in_browser(js)
    return "Toggled playback." if ok else "Couldn't reach a browser tab."


def seek_video(seconds: int) -> str:
    """Seek forward (positive) or backward (negative) in the active tab's video."""
    js = f"var v=document.querySelector(\\'video\\'); if(v) v.currentTime += {seconds}"
    ok = _run_js_in_browser(js)
    direction = "forward" if seconds > 0 else "back"
    return f"Seeked {direction} {abs(seconds)} seconds." if ok else "Couldn't reach a browser tab."


def close_playback() -> str:
    """Close all YouTube watch tabs in Chrome or Safari."""
    chrome_close = (
        'tell application "Google Chrome"\n'
        '  set closedCount to 0\n'
        '  repeat with w in (every window)\n'
        '    set tabsToClose to {}\n'
        '    repeat with t in (every tab of w)\n'
        '      if (URL of t) contains "youtube.com/watch" then\n'
        '        set end of tabsToClose to t\n'
        '      end if\n'
        '    end repeat\n'
        '    repeat with t in tabsToClose\n'
        '      close t\n'
        '      set closedCount to closedCount + 1\n'
        '    end repeat\n'
        '  end repeat\n'
        '  return closedCount\n'
        'end tell'
    )
    safari_close = (
        'tell application "Safari"\n'
        '  set closedCount to 0\n'
        '  repeat with w in (every window)\n'
        '    set tabsToClose to {}\n'
        '    repeat with t in (every tab of w)\n'
        '      if (URL of t) contains "youtube.com/watch" then\n'
        '        set end of tabsToClose to t\n'
        '      end if\n'
        '    end repeat\n'
        '    repeat with t in tabsToClose\n'
        '      close t\n'
        '      set closedCount to closedCount + 1\n'
        '    end repeat\n'
        '  end repeat\n'
        '  return closedCount\n'
        'end tell'
    )
    total = 0
    for browser, script in [("Google Chrome", chrome_close), ("Safari", safari_close)]:
        if not _browser_is_running(browser):
            continue
        try:
            result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
            count = int(result.stdout.strip() or 0)
            total += count
        except Exception:
            continue
    return f"Closed {total} YouTube tab{'s' if total != 1 else ''}." if total else "No YouTube tabs found."


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1].lower()
    args_rest = " ".join(sys.argv[2:])

    try:
        if cmd == "play":
            print(play_video(args_rest))
        elif cmd == "search":
            for i, v in enumerate(search_videos(args_rest), 1):
                print(f"{i}. {v['title']} ({v['channel']})\n   {v['url']}")
        elif cmd in ("summarize", "summary", "info"):
            print(get_video_content(args_rest))
        elif cmd == "transcript":
            # usage: python youtube_tool.py transcript <video_id>
            print(get_transcript(args_rest))
        elif cmd == "pause":
            print(pause_playback())
        elif cmd == "resume":
            print(resume_playback())
        elif cmd == "toggle":
            print(toggle_playback())
        elif cmd == "close":
            print(close_playback())
        elif cmd == "seek":
            # usage: python youtube_tool.py seek 30  (or -30)
            print(seek_video(int(args_rest or 0)))
        else:
            # backwards-compat: single-arg = play
            print(play_video(" ".join(sys.argv[1:])))
    except YouTubeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
