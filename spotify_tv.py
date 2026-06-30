#!/usr/bin/env python3
"""
Spotify Connect control for Jarvis — play songs on the TV's Spotify app.

Requires Spotify Premium and a (free) Spotify developer app for credentials.

CLI:
    python spotify_tv.py auth              # one-time browser login (caches token)
    python spotify_tv.py devices           # list Spotify Connect devices
    python spotify_tv.py play <query>      # search a track and play it on the TV
    python spotify_tv.py pause | resume | next | prev
"""
import os
import sys

from dotenv import load_dotenv
import spotipy
from spotipy.oauth2 import SpotifyOAuth

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID", "")
CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET", "")
REDIRECT_URI = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback")
TV_DEVICE_NAME = os.getenv("SPOTIFY_TV_DEVICE_NAME", "").strip()

SCOPE = "user-read-playback-state user-modify-playback-state"
CACHE_PATH = os.path.join(_DIR, ".spotify_token_cache")


class SpotifyTVError(Exception):
    pass


def get_client(open_browser=True) -> spotipy.Spotify:
    if not CLIENT_ID or not CLIENT_SECRET:
        raise SpotifyTVError(
            "SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET not set in .env")
    auth = SpotifyOAuth(
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        redirect_uri=REDIRECT_URI,
        scope=SCOPE,
        cache_path=CACHE_PATH,
        open_browser=open_browser,
    )
    return spotipy.Spotify(auth_manager=auth)


class SpotifyTV:
    def __init__(self, open_browser=False, sp=None):
        # Pass an existing spotipy.Spotify client (e.g. from jarvis.py) to share
        # the same OAuth session. When sp=None, a new client is created.
        self.sp = sp if sp is not None else get_client(open_browser=open_browser)

    def list_devices(self):
        return self.sp.devices().get("devices", [])

    def find_tv_device(self):
        devices = self.list_devices()
        if not devices:
            raise SpotifyTVError(
                "No Spotify Connect devices found. Open the Spotify app on the TV "
                "and make sure it's logged in to the same account.")
        if TV_DEVICE_NAME:
            for d in devices:
                if TV_DEVICE_NAME.lower() in d["name"].lower():
                    return d
        for d in devices:
            n = d["name"].lower()
            if any(k in n for k in ("tv", "lg", "webos")):
                return d
        if len(devices) == 1:
            return devices[0]
        names = ", ".join(d["name"] for d in devices)
        raise SpotifyTVError(
            f"Couldn't tell which device is the TV. Found: {names}. "
            "Set SPOTIFY_TV_DEVICE_NAME in .env to the exact name.")

    def play(self, query: str) -> str:
        dev = self.find_tv_device()
        results = self.sp.search(q=query, type="track", limit=1)
        items = results.get("tracks", {}).get("items", [])
        if not items:
            raise SpotifyTVError(f"Couldn't find a track for '{query}'.")
        track = items[0]
        self.sp.start_playback(device_id=dev["id"], uris=[track["uri"]])
        artist = track["artists"][0]["name"] if track["artists"] else ""
        return f"Playing {track['name']} by {artist} on the TV."

    def pause(self):
        self.sp.pause_playback(device_id=self.find_tv_device()["id"])
        return "Paused."

    def resume(self):
        self.sp.start_playback(device_id=self.find_tv_device()["id"])
        return "Resuming."

    def next(self):
        self.sp.next_track(device_id=self.find_tv_device()["id"])
        return "Next track."

    def prev(self):
        self.sp.previous_track(device_id=self.find_tv_device()["id"])
        return "Previous track."


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0].lower()

    if cmd == "auth":
        sp = get_client(open_browser=True)
        me = sp.me()
        print(f"Authorized as {me.get('display_name') or me.get('id')} "
              f"({me.get('product')}). Token cached.")
        return 0

    tv = SpotifyTV(open_browser=False)
    if cmd == "devices":
        devs = tv.list_devices()
        if not devs:
            print("No devices. Open Spotify on the TV first.")
        for d in devs:
            print(f"  {d['name']}  (type={d['type']}, active={d['is_active']})")
    elif cmd == "play":
        print(tv.play(" ".join(argv[1:])))
    elif cmd == "pause":
        print(tv.pause())
    elif cmd in ("resume", "play_pause"):
        print(tv.resume())
    elif cmd == "next":
        print(tv.next())
    elif cmd in ("prev", "previous"):
        print(tv.prev())
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except SpotifyTVError as e:
        print("Error:", e)
        sys.exit(2)
