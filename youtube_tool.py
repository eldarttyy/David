#!/usr/bin/env python3
"""
YouTube search tool for Jarvis — find and open the top video result in the browser.

CLI:
    python youtube_tool.py "lofi hip hop"
    python youtube_tool.py "how to make pasta"
"""
import os
import sys
import webbrowser

import requests
from dotenv import load_dotenv

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")
SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"


class YouTubeError(Exception):
    pass


def search_video(query: str) -> dict:
    """Return the top YouTube video result for the query."""
    if not YOUTUBE_API_KEY:
        raise YouTubeError("YOUTUBE_API_KEY is not set in .env")
    resp = requests.get(SEARCH_URL, params={
        "key": YOUTUBE_API_KEY,
        "q": query,
        "part": "snippet",
        "type": "video",
        "maxResults": 1,
    }, timeout=10)
    resp.raise_for_status()
    items = resp.json().get("items", [])
    if not items:
        raise YouTubeError(f"No YouTube results found for '{query}'.")
    return items[0]


def play_video(query: str) -> str:
    """Search for query and open the top result in the browser."""
    video = search_video(query)
    video_id = video["id"]["videoId"]
    title = video["snippet"]["title"]
    url = f"https://www.youtube.com/watch?v={video_id}"
    webbrowser.open(url)
    return f"Opening '{title}' on YouTube."


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    query = " ".join(sys.argv[1:])
    try:
        print(play_video(query))
    except YouTubeError as e:
        print(f"Error: {e}")
        sys.exit(1)
