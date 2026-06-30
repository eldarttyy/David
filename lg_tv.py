#!/usr/bin/env python3
"""
LG webOS TV controller for Jarvis.

Used as a library (LGTV class) by jarvis.py, and as a CLI for pairing/testing:

    python lg_tv.py pair                 # one-time: accept the prompt on the TV
    python lg_tv.py on                   # Wake-on-LAN power on
    python lg_tv.py off                  # WebOS power off
    python lg_tv.py app Netflix          # launch an app by name
    python lg_tv.py input "HDMI 2"       # switch input/source
    python lg_tv.py volup | voldown | mute | unmute
    python lg_tv.py button HOME          # send a remote button
    python lg_tv.py apps                 # list installed apps
    python lg_tv.py inputs               # list available inputs/sources
"""
import os
import sys

from dotenv import load_dotenv
from pywebostv.connection import WebOSClient
from pywebostv.controls import (
    MediaControl, SystemControl, ApplicationControl, InputControl, SourceControl,
)
from wakeonlan import send_magic_packet

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

LG_TV_IP = os.getenv("LG_TV_IP", "")
LG_TV_MAC = os.getenv("LG_TV_MAC", "")
LG_TV_CLIENT_KEY = os.getenv("LG_TV_CLIENT_KEY", "")

# Friendly name -> substring to match against the TV's app titles.
APP_ALIASES = {
    "netflix": "netflix",
    "youtube": "youtube",
    "prime": "prime",
    "prime video": "prime",
    "amazon": "prime",
    "disney": "disney",
    "disney+": "disney",
    "hulu": "hulu",
    "spotify": "spotify",
    "apple tv": "apple tv",
    "max": "max",
    "hbo": "max",
    "plex": "plex",
}


class LGTVError(Exception):
    pass


class LGTV:
    def __init__(self, ip=LG_TV_IP, mac=LG_TV_MAC, client_key=LG_TV_CLIENT_KEY):
        if not ip:
            raise LGTVError("LG_TV_IP is not set in .env")
        self.ip = ip
        self.mac = mac
        self.store = {"client_key": client_key} if client_key else {}
        self.client = None

    # -- connection / pairing -------------------------------------------------
    def connect(self):
        """Connect and register. On first run (no client key) the TV shows a
        prompt the user must accept; the resulting client key is saved in self.store."""
        self.client = WebOSClient(self.ip, secure=True)
        self.client.connect()
        for status in self.client.register(self.store):
            if status == WebOSClient.PROMPTED:
                print(">>> Accept the connection request on the TV screen (use the remote). <<<",
                      flush=True)
            elif status == WebOSClient.REGISTERED:
                pass
        self.media = MediaControl(self.client)
        self.system = SystemControl(self.client)
        self.app = ApplicationControl(self.client)
        self.source = SourceControl(self.client)
        self.input = InputControl(self.client)
        return self.store.get("client_key")

    # -- power ----------------------------------------------------------------
    def power_on(self):
        """Wake-on-LAN. Requires 'Mobile TV On' / Wake-on-LAN enabled in TV settings."""
        if not self.mac:
            raise LGTVError("LG_TV_MAC is not set — needed for Wake-on-LAN")
        # Send to the subnet broadcast so it reaches the TV on the same /24.
        broadcast = self.ip.rsplit(".", 1)[0] + ".255"
        send_magic_packet(self.mac, ip_address=broadcast)
        return f"Wake-on-LAN sent to {self.mac}"

    def power_off(self):
        self.system.power_off()
        return "TV powering off"

    # -- apps / inputs --------------------------------------------------------
    def launch_app(self, name):
        target = APP_ALIASES.get(name.lower().strip(), name.lower().strip())
        apps = self.app.list_apps()
        for a in apps:
            if target in a["title"].lower():
                self.app.launch(a)
                return f"Launching {a['title']}"
        raise LGTVError(f"App matching '{name}' not found on the TV")

    def list_apps(self):
        return [a["title"] for a in self.app.list_apps()]

    def set_input(self, label):
        sources = self.source.list_sources()
        for s in sources:
            if label.lower().strip() in s["label"].lower():
                self.source.set_source(s)
                return f"Switched to {s['label']}"
        raise LGTVError(f"Input matching '{label}' not found")

    def list_inputs(self):
        return [s["label"] for s in self.source.list_sources()]

    # -- volume ---------------------------------------------------------------
    def volume_up(self):
        self.media.volume_up()
        return "Volume up"

    def volume_down(self):
        self.media.volume_down()
        return "Volume down"

    def set_volume(self, level: int):
        level = max(0, min(100, level))
        self.media.set_volume(level)
        return f"Volume set to {level}."

    def mute(self, value=True):
        self.media.mute(value)
        return "Muted" if value else "Unmuted"

    # -- raw remote button ----------------------------------------------------
    def button(self, name):
        self.input.connect_input()
        try:
            self.input.button(name.upper())
        finally:
            self.input.disconnect_input()
        return f"Sent button {name.upper()}"


# ----------------------------------------------------------------------------
# Helpers for pairing: persist the client key into .env
# ----------------------------------------------------------------------------

def _save_client_key(key: str) -> None:
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    lines = []
    found = False
    if os.path.exists(env_path):
        with open(env_path) as f:
            lines = f.read().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("LG_TV_CLIENT_KEY="):
            lines[i] = f"LG_TV_CLIENT_KEY={key}"
            found = True
            break
    if not found:
        lines.append(f"LG_TV_CLIENT_KEY={key}")
    with open(env_path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main(argv):
    if not argv:
        print(__doc__)
        return 1

    cmd = argv[0].lower()
    args = argv[1:]
    tv = LGTV()

    # power_on doesn't need a live connection.
    if cmd == "on":
        print(tv.power_on())
        return 0

    tv.connect()

    if cmd == "pair":
        key = tv.store.get("client_key")
        if key:
            _save_client_key(key)
            print(f"Paired! Client key saved to .env (LG_TV_CLIENT_KEY).")
        else:
            print("Pairing did not return a client key.")
    elif cmd == "off":
        print(tv.power_off())
    elif cmd == "app":
        print(tv.launch_app(" ".join(args)))
    elif cmd == "input":
        print(tv.set_input(" ".join(args)))
    elif cmd == "volup":
        print(tv.volume_up())
    elif cmd == "voldown":
        print(tv.volume_down())
    elif cmd == "mute":
        print(tv.mute(True))
    elif cmd == "unmute":
        print(tv.mute(False))
    elif cmd == "button":
        print(tv.button(" ".join(args)))
    elif cmd == "apps":
        print("\n".join(tv.list_apps()))
    elif cmd == "inputs":
        print("\n".join(tv.list_inputs()))
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
