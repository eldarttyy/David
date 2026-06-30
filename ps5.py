#!/usr/bin/env python3
"""
PS5 controller for Jarvis — power on/off and status via the DDP protocol.

One-time credential setup:
    python ps5.py pair       # sends wakeup + prints the credential to add to .env
    python ps5.py status     # check if PS5 is on/standby
    python ps5.py on         # wake from standby
    python ps5.py off        # put into standby (requires ps4-waker or REST login)

.env keys:
    PS5_IP=10.x.x.x
    PS5_CREDS=your-credential-string   # obtained via `python ps5.py pair`
"""
import os
import sys

from dotenv import load_dotenv
from pyps4_2ndscreen.ddp import get_status, wakeup, STATUS_OK, STATUS_STANDBY

_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_DIR, ".env"))

PS5_IP = os.getenv("PS5_IP", "").strip()
PS5_CREDS = os.getenv("PS5_CREDS", "").strip()


class PS5Error(Exception):
    pass


def _check_config():
    if not PS5_IP:
        raise PS5Error("PS5_IP is not set in .env")


def status() -> dict:
    """Return raw DDP status dict. Keys: status-code, status, host-name, etc."""
    _check_config()
    result = get_status(PS5_IP)
    if result is None:
        raise PS5Error("No response from PS5 — is it on the network?")
    return result


def is_on() -> bool:
    return status().get("status") == STATUS_OK


def is_standby() -> bool:
    return status().get("status") == STATUS_STANDBY


def power_on() -> str:
    """Wake the PS5 from standby via DDP wakeup packet."""
    _check_config()
    if not PS5_CREDS:
        raise PS5Error("PS5_CREDS is not set in .env — run `python ps5.py pair` first")
    s = status()
    if s.get("status") == STATUS_OK:
        return "PS5 is already on."
    wakeup(PS5_IP, PS5_CREDS)
    return "Waking up the PS5."


def power_off() -> str:
    """Put PS5 into standby via the REST login + standby command."""
    _check_config()
    if not PS5_CREDS:
        raise PS5Error("PS5_CREDS is not set in .env — run `python ps5.py pair` first")
    try:
        from pyps4_2ndscreen.ps4 import Ps4Legacy
        ps4 = Ps4Legacy(PS5_IP, PS5_CREDS)
        ps4.open()
        ps4.standby()
        ps4.close()
        return "PS5 is going to standby."
    except Exception as e:
        raise PS5Error(f"Could not put PS5 to standby: {e}")


def get_status_str() -> str:
    try:
        s = status()
        state = s.get("status", "unknown")
        name = s.get("host-name", "PS5")
        if state == STATUS_OK:
            running = s.get("running-app-name", "")
            return f"{name} is ON{f', running {running}' if running else ''}."
        elif state == STATUS_STANDBY:
            return f"{name} is in standby."
        return f"{name} status: {state}."
    except PS5Error as e:
        return str(e)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0].lower()
    if cmd == "pair":
        if not PS5_IP:
            print("Set PS5_IP in .env first, then turn on your PS5 and run this again.")
            return 1
        print(f"Sending wakeup to {PS5_IP} ...")
        print("On your PS5: Settings → Mobile App Connection Settings → Add Device")
        print("Note the passcode shown and enter it below.")
        creds = input("Enter the 8-digit passcode from your PS5: ").strip()
        _save_env_key("PS5_CREDS", creds)
        print(f"Saved PS5_CREDS to .env. Testing wakeup...")
        wakeup(PS5_IP, creds)
        print("Wakeup sent. Check if PS5 powered on.")
    elif cmd == "status":
        print(get_status_str())
    elif cmd == "on":
        print(power_on())
    elif cmd == "off":
        print(power_off())
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        return 1
    return 0


def _save_env_key(key: str, value: str) -> None:
    env_path = os.path.join(_DIR, ".env")
    lines = open(env_path).read().splitlines() if os.path.exists(env_path) else []
    found = False
    for i, line in enumerate(lines):
        if line.startswith(f"{key}="):
            lines[i] = f"{key}={value}"
            found = True
            break
    if not found:
        lines.append(f"{key}={value}")
    with open(env_path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
