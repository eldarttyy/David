#!/usr/bin/env python3
"""
Google Maps / Places integration for Jarvis.

Features:
  - nearby_search(query, location)  — coffee shops, restaurants, pharmacies nearby
  - travel_time(origin, destination, mode) — drive/walk/transit duration
  - geocode(address)                — address → (lat, lng)
  - reverse_geocode(lat, lng)       — (lat, lng) → address string

Requires: GOOGLE_MAPS_API_KEY in .env
Optional: HOME_ADDRESS in .env  (used as default "here" origin)

CLI:
    python maps_tool.py nearby "coffee shops"
    python maps_tool.py travel "1600 Amphitheatre Pkwy" "JFK Airport"
    python maps_tool.py geocode "Empire State Building"
"""

import os
import re
import sys
import urllib.parse
import urllib.request
import json

from dotenv import load_dotenv

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")
HOME_ADDRESS = os.getenv("HOME_ADDRESS", "")

_PLACES_URL = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
_DIRECTIONS_URL = "https://maps.googleapis.com/maps/api/directions/json"
_GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
_DISTANCE_URL = "https://maps.googleapis.com/maps/api/distancematrix/json"


class MapsError(Exception):
    pass


def _get() -> str:
    if not MAPS_API_KEY:
        raise MapsError("GOOGLE_MAPS_API_KEY not set in .env")
    return MAPS_API_KEY


def _fetch(url: str, params: dict) -> dict:
    key = _get()
    params["key"] = key
    full_url = url + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(full_url, timeout=8) as resp:
        data = json.loads(resp.read().decode())
    status = data.get("status", "UNKNOWN")
    if status not in ("OK", "ZERO_RESULTS"):
        raise MapsError(f"Maps API error: {status} — {data.get('error_message', '')}")
    return data


def geocode(address: str) -> tuple[float, float]:
    """Return (lat, lng) for an address string."""
    data = _fetch(_GEOCODE_URL, {"address": address})
    results = data.get("results", [])
    if not results:
        raise MapsError(f"No location found for: {address}")
    loc = results[0]["geometry"]["location"]
    return loc["lat"], loc["lng"]


def reverse_geocode(lat: float, lng: float) -> str:
    """Return a human-readable address for a lat/lng pair."""
    data = _fetch(_GEOCODE_URL, {"latlng": f"{lat},{lng}"})
    results = data.get("results", [])
    if not results:
        return f"{lat}, {lng}"
    return results[0].get("formatted_address", f"{lat}, {lng}")


def nearby_search(query: str, location: str | None = None, radius_m: int = 2000) -> str:
    """Find places near a location matching a search query."""
    if location:
        lat, lng = geocode(location)
    elif HOME_ADDRESS:
        lat, lng = geocode(HOME_ADDRESS)
    else:
        raise MapsError(
            "No location provided and HOME_ADDRESS is not set in .env. "
            "Say 'near [address]' or add HOME_ADDRESS to your .env."
        )

    data = _fetch(_PLACES_URL, {
        "location": f"{lat},{lng}",
        "radius": radius_m,
        "keyword": query,
    })
    places = data.get("results", [])
    if not places:
        return f"I couldn't find any {query} within {radius_m // 1000} km."

    top = places[:5]
    parts = []
    for p in top:
        name = p.get("name", "Unknown")
        rating = p.get("rating")
        open_now = p.get("opening_hours", {}).get("open_now")
        status = ""
        if open_now is True:
            status = " (open now)"
        elif open_now is False:
            status = " (closed)"
        rating_str = f", {rating}★" if rating else ""
        parts.append(f"{name}{rating_str}{status}")

    return f"Nearby {query}: " + "; ".join(parts) + "."


def travel_time(origin: str | None, destination: str, mode: str = "driving") -> str:
    """Return travel duration between two addresses."""
    if not origin:
        if HOME_ADDRESS:
            origin = HOME_ADDRESS
        else:
            raise MapsError(
                "No origin provided and HOME_ADDRESS is not set. "
                "Say 'from [address]' or add HOME_ADDRESS to .env."
            )

    mode = mode.lower()
    if mode not in ("driving", "walking", "bicycling", "transit"):
        mode = "driving"

    data = _fetch(_DISTANCE_URL, {
        "origins": origin,
        "destinations": destination,
        "mode": mode,
        "units": "imperial",
    })

    try:
        element = data["rows"][0]["elements"][0]
    except (KeyError, IndexError):
        raise MapsError("Couldn't parse distance matrix response.")

    el_status = element.get("status", "")
    if el_status == "NOT_FOUND":
        raise MapsError(f"Couldn't find route from '{origin}' to '{destination}'.")
    if el_status == "ZERO_RESULTS":
        return f"No {mode} route found from {origin} to {destination}."

    duration = element["duration"]["text"]
    distance = element["distance"]["text"]
    mode_label = {"driving": "drive", "walking": "walk", "bicycling": "bike ride", "transit": "transit ride"}.get(mode, mode)
    return f"It's a {duration} {mode_label} ({distance}) to {destination}."


# ---------------------------------------------------------------------------
# Natural-language intent handler (called from jarvis.py)
# ---------------------------------------------------------------------------

_NEARBY_RE = re.compile(
    r"(?:what'?s?|find|are there|any|show me|look up)?\s*"
    r"(?:nearby|near me|close by|around here|around me|close to me)?\s*"
    r"(.+?)\s*"
    r"(?:nearby|near me|near(?:\s+(?:me|here|my\s+\w+))?|close by|around here)?$",
    re.I,
)
_NEAR_PLACE_RE = re.compile(r"(.+?)\s+near\s+(.+)", re.I)
_TRAVEL_RE = re.compile(
    r"(?:how long|how far|travel time|drive|walk|transit|get)\s+(?:to|from)?\s*(.+?)(?:\s+from\s+(.+))?$",
    re.I,
)
_MODE_RE = re.compile(r"\b(walk(?:ing)?|driv(?:e|ing)|transit|bus|train|bik(?:e|ing))\b", re.I)


def handle_maps_intent(command: str) -> str:
    cmd = command.strip()
    lower = cmd.lower()

    # Travel time queries
    if any(k in lower for k in ("how long", "how far", "travel time", "drive to", "walk to", "get to", "directions to")):
        mode = "driving"
        m = _MODE_RE.search(lower)
        if m:
            raw = m.group(1).lower()
            if "walk" in raw:
                mode = "walking"
            elif "bik" in raw:
                mode = "bicycling"
            elif raw in ("transit", "bus", "train"):
                mode = "transit"

        dest = re.sub(r"(?i)(how long|how far|travel time|to get to|get to|drive to|walk to|directions to|from\s+\S+.*)", "", cmd).strip()
        dest = re.sub(r"(?i)\b(walking|driving|biking|by transit|by bus|by train)\b", "", dest).strip()
        dest = dest.strip("?, ")

        from_match = re.search(r"\bfrom\s+(.+?)(?:\s+to\s+|$)", cmd, re.I)
        origin = from_match.group(1).strip() if from_match else None
        to_match = re.search(r"\bto\s+(.+?)(?:\s+(?:walk|drive|by|from)|$)", cmd, re.I)
        if to_match:
            dest = to_match.group(1).strip()

        if not dest:
            return "Where would you like to go?"
        try:
            return travel_time(origin, dest, mode)
        except MapsError as e:
            return str(e)

    # Nearby search
    near_place = _NEAR_PLACE_RE.match(cmd)
    if near_place:
        query = near_place.group(1).strip()
        query = re.sub(r"(?i)^(find|show me|any|are there|what'?s?)", "", query).strip()
        location = near_place.group(2).strip()
        try:
            return nearby_search(query, location)
        except MapsError as e:
            return str(e)

    if any(k in lower for k in ("nearby", "near me", "close by", "around here", "around me", "what's near")):
        query = re.sub(r"(?i)(nearby|near me|close by|around here|around me|what'?s?\s+near\s+me|find|show me|any|are there)", "", cmd).strip()
        query = query.strip("?, ") or "places"
        try:
            return nearby_search(query)
        except MapsError as e:
            return str(e)

    return "I'm not sure what you'd like to look up on Maps. Try 'what's nearby' or 'how long to drive to X'."


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    subcmd = sys.argv[1].lower()
    args_rest = sys.argv[2:]

    try:
        if subcmd == "nearby":
            query = args_rest[0] if args_rest else "restaurants"
            location = args_rest[1] if len(args_rest) > 1 else None
            print(nearby_search(query, location))
        elif subcmd == "travel":
            if len(args_rest) < 2:
                print("Usage: maps_tool.py travel <origin> <destination> [mode]")
            else:
                mode = args_rest[2] if len(args_rest) > 2 else "driving"
                print(travel_time(args_rest[0], args_rest[1], mode))
        elif subcmd == "geocode":
            addr = " ".join(args_rest)
            lat, lng = geocode(addr)
            print(f"{addr} → {lat}, {lng}")
        else:
            print(__doc__)
    except MapsError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
