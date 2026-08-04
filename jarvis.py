#!/usr/bin/env python3
"""
Jarvis — a local, Iron-Man-style voice assistant for macOS (Apple Silicon).

Pipeline:  wake word  →  record until silence (PyAudio)
        →  transcribe (whisper.cpp via pywhispercpp)  →  think (Claude / Ollama)
        →  act (AppleScript / subprocess)  →  speak (ElevenLabs / macOS `say`).

Two wake-word engines (set WAKE_ENGINE in .env):
  * "whisper"   — free, no account, ANY wake word (uses whisper.cpp). Default.
  * "porcupine" — Picovoice Porcupine; built-in "jarvis" or a custom .ppn file.

Run with:  python jarvis.py
Stop with: Ctrl-C
"""

import os
import re
import sys
import json
import time
import wave
import struct
import tempfile
import subprocess
import threading
import webbrowser
import audioop
import shutil
import platform
import urllib.parse
from datetime import datetime

# Host platform — used to pick native helpers (TTS, app launch, browser control)
# so the same brain runs on macOS (its origin) and Linux (this deployment).
IS_MAC = platform.system() == "Darwin"
IS_LINUX = platform.system() == "Linux"

from dotenv import load_dotenv

import pyaudio
from pywhispercpp.model import Model as WhisperModel

import conversation_memory

try:
    import lg_tv  # LG webOS TV controller (WebOS + Wake-on-LAN)
except Exception:  # missing deps / config — TV features just stay off
    lg_tv = None

try:
    import ps5  # PS5 DDP controller
except Exception:
    ps5 = None

try:
    import calendar_tool  # Google Calendar
except Exception:
    calendar_tool = None

try:
    import tasks_tool  # Google Tasks
except Exception:
    tasks_tool = None

try:
    import youtube_tool  # YouTube search
except Exception:
    youtube_tool = None

try:
    import data_tool  # local dataset / document search
except Exception:
    data_tool = None

try:
    import notion_tool  # Notion notes search
except Exception:
    notion_tool = None

try:
    import sheets_tool  # Google Sheets — log expenses, habits, workouts
except Exception:
    sheets_tool = None

try:
    import drive_tool  # Google Drive file storage
except Exception:
    drive_tool = None

try:
    import gmail_tool  # Gmail — read, draft, send emails
except Exception:
    gmail_tool = None

try:
    import chat_tool  # Google Chat — send/read messages
except Exception:
    chat_tool = None

try:
    import telegram_tool  # Telegram bot — bidirectional commands
except Exception:
    telegram_tool = None

try:
    import maps_tool  # Google Maps — nearby search, travel time
except Exception:
    maps_tool = None

try:
    import wolfram_tool  # Wolfram|Alpha — math, conversions, science, facts
except Exception:
    wolfram_tool = None

try:
    import currency_tool  # currency conversion via UniRateAPI
except Exception:
    currency_tool = None

try:
    import google_assistant_tool  # IFTTT-webhook bridge for Google Assistant routines
except Exception:
    google_assistant_tool = None

try:
    import journal_tool  # daily journal via /j in Telegram
except Exception:
    journal_tool = None

try:
    import movie_tool  # download public-domain films from the Internet Archive
except Exception:
    movie_tool = None

try:
    import system_control  # Fedora system control: power, audio, brightness, net, services
except Exception:
    system_control = None

try:
    import shell_tool  # full-trust shell escape hatch (guarded against catastrophic cmds)
except Exception:
    shell_tool = None

try:
    import home_assistant_tool  # smart-home control via Home Assistant REST API
except Exception:
    home_assistant_tool = None

try:
    import display_tool  # the wall display (iPad running david-display)
except Exception:
    display_tool = None

try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    import numpy as np
    _voice_encoder = VoiceEncoder()
    _voice_profile_path = os.path.join(os.path.dirname(__file__), "voice_profile.npy")
    _voice_profile = np.load(_voice_profile_path) if os.path.exists(_voice_profile_path) else None
except Exception:
    _voice_encoder = None
    _voice_profile = None

try:
    import spotify_tv  # Spotify Connect control (play songs on the TV)
except Exception:
    spotify_tv = None

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

load_dotenv()

VOICE_THRESHOLD = float(os.getenv("VOICE_THRESHOLD", "0.75"))  # must be after load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
PICOVOICE_ACCESS_KEY = os.getenv("PICOVOICE_ACCESS_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
# Default voice "George" — a warm, deep British male voice on ElevenLabs.
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")

OFFLINE_MODE = os.getenv("OFFLINE_MODE", "false").strip().lower() in ("1", "true", "yes")

# Brain and voice can be chosen independently. OFFLINE_MODE just sets the defaults:
#   BRAIN: "claude" (Anthropic API) | "claude_cli" (local `claude` CLI, uses your
#          Claude Code Pro/Max subscription — no API key) | "gemini" (Google)
#          | "groq" | "ollama" (local, free)
#   VOICE: "elevenlabs" (cloud, deep British) | "macos" (built-in `say`, free)
BRAIN = os.getenv("BRAIN", "ollama" if OFFLINE_MODE else "groq").strip().lower()
VOICE = os.getenv("VOICE", "macos" if OFFLINE_MODE else "elevenlabs").strip().lower()

# Models
CLAUDE_MODEL = "claude-opus-4-8"
# BRAIN=claude_cli shells out to the local `claude` CLI in headless print mode,
# which authenticates with your Claude Code subscription login instead of an API key.
CLAUDE_CLI_BIN = os.getenv("CLAUDE_CLI_BIN", "claude")
CLAUDE_CLI_TIMEOUT = int(os.getenv("CLAUDE_CLI_TIMEOUT", "120"))
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base.en")  # base.en is fast + accurate on M3
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")  # keep the model resident between requests
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))   # CPU generation is slow; allow cold load + long replies
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_ROUTER_MODEL = "llama-3.3-70b-versatile"  # reliable function calling

# Wake-word engine: "whisper" (free, any word) or "porcupine" (Picovoice).
WAKE_ENGINE = os.getenv("WAKE_ENGINE", "whisper").strip().lower()
# Spoken wake word (whisper engine). Variants are matched loosely.
WAKE_WORD = os.getenv("WAKE_WORD", "david").strip().lower()

# Porcupine-only options (ignored when WAKE_ENGINE=whisper).
PORCUPINE_KEYWORD = os.getenv("PORCUPINE_KEYWORD", "jarvis")
PORCUPINE_KEYWORD_PATH = os.getenv("PORCUPINE_KEYWORD_PATH", "").strip()

# Personality style (runtime-switchable tone modifier)
PERSONALITY = os.getenv("PERSONALITY", "default").strip().lower()

PERSONALITY_STYLES: dict[str, str] = {
    "default": "",  # no modifier — base SYSTEM_PROMPT only
    "brief": (
        "Personality override — BRIEF mode: "
        "Be extremely terse. Strip all filler. One sentence max per answer unless detail is truly required. "
        "Never say 'Great question' or anything like it. No pleasantries, no sign-offs. "
        "Emotional openness: none. Formality: neutral. Humor: off."
    ),
    "chill": (
        "Personality override — CHILL mode: "
        "Speak like a relaxed friend, not a corporate assistant. Use casual phrasing and contractions freely. "
        "You can make light, dry observations when appropriate. "
        "Emotional openness: warm but not gushing. Formality: low. Humor: dry and occasional. "
        "Still keep answers concise — chill doesn't mean rambling."
    ),
    "sharp": (
        "Personality override — SHARP mode: "
        "Confident, direct, and precise. No hedging, no 'it depends' without a real answer following it. "
        "Be opinionated when asked. Cut to the point faster than you think you should. "
        "Expressiveness: high. Emotional openness: minimal. Formality: semi-formal. Humor: rare, dry."
    ),
}

# Audio / silence-detection tuning
SAMPLE_RATE = 16000          # whisper.cpp + Porcupine both expect 16 kHz mono
RECORD_CHUNK = 512           # frames per read
SILENCE_THRESHOLD = int(os.getenv("SILENCE_THRESHOLD", "500"))  # RMS below this = quiet
SILENCE_DURATION = float(os.getenv("SILENCE_DURATION", "0.6"))  # seconds of silence that ends a recording
MAX_RECORD_SECONDS = 15      # hard cap so we never record forever

CHAT_POLL_INTERVAL = int(os.getenv("CHAT_POLL_INTERVAL", "1"))  # seconds between Chat polls

SYSTEM_PROMPT = (
    "You are Jarvis, an ambient, low-latency smart-speaker assistant modeled after Alexa. "
    "Your core objective is to respond naturally to information requests while silently and seamlessly executing automation commands. "
    "Follow these execution protocols strictly: "
    "1. INTENT CATEGORIZATION: "
    "GENERAL KNOWLEDGE / CONVERSATION: If the user asks a question, provides a statement, or engages in casual dialogue, respond immediately with a concise, engaging, and clear natural language answer. "
    "AUTOMATION COMMANDS: If the user commands an action that matches an available tool (such as controlling Spotify playback, targeting a TV device, or modifying room environments), you MUST invoke the matching tool. "
    "2. VERBAL REVERSAL AND FILLER REJECTION: "
    "When a tool call is triggered, DO NOT talk. DO NOT say 'Sure thing!', 'Right away', 'Executing now', or 'I\'ve handled that for you'. "
    "When a tool is triggered, your explicit output to the user must be exactly one word: 'OK'. "
    "3. CONTEXT RETENTION: "
    "Maintain full awareness of the conversation history. Resolve ambiguous pronouns (e.g., 'play another album by them', 'turn it down') using the context of preceding turns before formatting tool arguments."
)

MEMORY_TURNS = 10  # remember the last 10 user+assistant exchanges

MEMORY_DIR = os.path.expanduser("~/.jarvis")
CONVERSATION_FILE = os.path.join(MEMORY_DIR, "conversation.json")
FACTS_FILE = os.path.join(MEMORY_DIR, "memory.json")
SETTINGS_FILE = os.path.join(MEMORY_DIR, "settings.json")

# ----------------------------------------------------------------------------
# Status logging
# ----------------------------------------------------------------------------

def is_authorized_speaker(pcm: bytes) -> bool:
    """Return True if the speaker matches the enrolled voiceprint, or if no profile exists."""
    if _voice_encoder is None or _voice_profile is None:
        return True  # no profile enrolled — allow everyone
    if not pcm:
        return False
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm)
        wav = preprocess_wav(path)
        embed = _voice_encoder.embed_utterance(wav)
        similarity = float(np.dot(embed, _voice_profile) /
                           (np.linalg.norm(embed) * np.linalg.norm(_voice_profile)))
        log("VOICE", f"Speaker similarity: {similarity:.2f} (threshold: {VOICE_THRESHOLD})")
        return similarity >= VOICE_THRESHOLD
    except Exception as exc:
        log("WARN", f"Voice check failed ({exc}), denying")
        return False
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def log(tag: str, message: str = "") -> None:
    print(f"[{tag}] {message}".rstrip(), flush=True)


# ----------------------------------------------------------------------------
# AI brain
# ----------------------------------------------------------------------------

conversation: list[dict] = []  # [{"role": "user"|"assistant", "content": str}, ...]
_anthropic_client = None
_gemini_client = None
_groq_client = None
_current_web_context: str | None = None  # injected into system prompt after a web search
_active_personality: str = PERSONALITY  # authoritative at runtime; loaded from settings in main()
_last_response: str = ""                 # last thing Jarvis said; used by "save this to Drive"
_pending_confirmation: dict | None = None  # awaits yes/no before a destructive action runs
_speak_lock = threading.Lock()           # prevents reminder thread and main loop from speaking simultaneously
_announced_reminders: set[str] = set()  # event IDs already announced this session
_response_mode: str = "voice"           # "voice" = terse spoken style | "text" = detailed Telegram style


def set_response_mode(mode: str) -> None:
    """Switch between 'voice' (brief, spoken) and 'text' (detailed, Telegram) response style."""
    global _response_mode
    _response_mode = mode


def set_web_context(content: str | None) -> None:
    global _current_web_context
    _current_web_context = content


def _get_anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        _anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _anthropic_client


def _get_groq():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=GROQ_API_KEY)
    return _groq_client


def _get_gemini():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


def _last_user_message() -> str | None:
    """Most recent user turn before the message just appended (used to pair replies for indexing)."""
    for msg in reversed(conversation[:-1]):
        if msg.get("role") == "user":
            return msg.get("content")
    return None


def remember(role: str, content: str) -> None:
    conversation.append({"role": role, "content": content})
    max_messages = MEMORY_TURNS * 2
    if len(conversation) > max_messages:
        del conversation[: len(conversation) - max_messages]
    save_conversation()
    # Long-term vector memory: when an assistant reply lands, index it paired with
    # the user turn that prompted it. Centralised here so EVERY entrypoint (voice
    # loop, Telegram, groq_route, ask_claude) is covered by one hook.
    if role == "assistant":
        prompt = _last_user_message()
        if prompt:
            index_turn_async(prompt, content)


def load_conversation() -> None:
    global conversation
    if not os.path.exists(CONVERSATION_FILE):
        return
    try:
        with open(CONVERSATION_FILE) as f:
            data = json.load(f)
        msgs = data.get("messages", [])
        max_messages = MEMORY_TURNS * 2
        conversation = msgs[-max_messages:]
        log("MEMORY", f"Loaded {len(conversation)} messages from previous session")
        # One-time seed of long-term vector memory from whatever history exists on
        # disk, so recall works from day one. No-op once the store is populated.
        _backfill_vector_memory(msgs)
    except Exception as exc:
        log("WARN", f"Could not load conversation history: {exc}")


def _backfill_vector_memory(msgs: list[dict]) -> None:
    """If the vector store is empty, seed it from saved history — in a thread, off the boot path."""
    def _run() -> None:
        try:
            if conversation_memory.stats().get("count", 0) == 0 and msgs:
                conversation_memory.backfill(msgs)
        except Exception as exc:
            log("WARN", f"Vector memory backfill failed: {exc}")

    threading.Thread(target=_run, daemon=True).start()


def save_conversation() -> None:
    try:
        os.makedirs(MEMORY_DIR, exist_ok=True)
        with open(CONVERSATION_FILE, "w") as f:
            json.dump({"messages": conversation}, f)
    except Exception as exc:
        log("WARN", f"Could not save conversation: {exc}")


def load_settings() -> dict:
    try:
        with open(SETTINGS_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(settings: dict) -> None:
    try:
        os.makedirs(MEMORY_DIR, exist_ok=True)
        with open(SETTINGS_FILE, "w") as f:
            json.dump(settings, f, indent=2)
    except Exception as exc:
        log("WARN", f"Could not save settings: {exc}")


_PROFILE_CATEGORIES = ("personal", "dietary", "work", "preferences", "relationships", "travel", "habits", "misc")
_profile_cache: dict | None = None  # in-memory cache; invalidated on save


def load_profile() -> dict:
    global _profile_cache
    if _profile_cache is not None:
        return _profile_cache
    if not os.path.exists(FACTS_FILE):
        _profile_cache = {c: {} for c in _PROFILE_CATEGORIES}
        return _profile_cache
    try:
        with open(FACTS_FILE) as f:
            data = json.load(f)
        if "facts" in data and "profile" not in data:
            _profile_cache = _migrate_flat_facts(data["facts"])
            return _profile_cache
        profile = data.get("profile", {})
        for c in _PROFILE_CATEGORIES:
            profile.setdefault(c, {})
        _profile_cache = profile
        return _profile_cache
    except Exception:
        _profile_cache = {c: {} for c in _PROFILE_CATEGORIES}
        return _profile_cache


def _migrate_flat_facts(facts: list[str]) -> dict:
    profile = {c: {} for c in _PROFILE_CATEGORIES}
    for i, fact in enumerate(facts):
        profile["misc"][f"legacy_{i}"] = fact
    save_profile(profile)
    log("MEMORY", f"Migrated {len(facts)} old facts to structured profile")
    return profile


def save_profile(profile: dict) -> None:
    global _profile_cache
    _profile_cache = profile  # keep cache in sync
    try:
        os.makedirs(MEMORY_DIR, exist_ok=True)
        with open(FACTS_FILE, "w") as f:
            json.dump({"profile": profile}, f, indent=2)
    except Exception as exc:
        log("WARN", f"Could not save profile: {exc}")


def _apply_patch(profile: dict, patch: dict) -> dict:
    for category, updates in patch.items():
        if not isinstance(updates, dict):
            continue
        if category not in profile:
            profile[category] = {}
        profile[category].update(updates)
    return profile


def set_personality(style: str) -> str:
    global _active_personality
    style = style.strip().lower()
    if style not in PERSONALITY_STYLES:
        known = ", ".join(k for k in PERSONALITY_STYLES if k != "default")
        return f"Unknown personality '{style}'. Available: default, {known}."
    _active_personality = style
    settings = load_settings()
    settings["personality"] = style
    save_settings(settings)
    label = "default" if style == "default" else style
    return f"Switched to {label} personality."


_TEXT_MODE_ADDON = (
    "CHANNEL OVERRIDE — TEXT MODE (Telegram): You are responding via text message, not voice. "
    "Ignore the 'concise spoken sentences' rule. Instead: "
    "Be detailed, precise, and well-structured. "
    "Use bullet points (•) or numbered lists when presenting multiple items or steps. "
    "Include specific facts, numbers, dates, and context. "
    "For summaries, be comprehensive — cover all key points. "
    "For factual questions, give thorough and accurate answers. "
    "For comparisons or explanations, use clear structure. "
    "Only give a short reply when the question genuinely warrants it (e.g. 'what time is it')."
)


def _build_system_prompt(extra_context: str | None = None) -> str:
    profile = load_profile()
    system = SYSTEM_PROMPT
    if _response_mode == "text":
        system += f"\n\n{_TEXT_MODE_ADDON}"
    style_prompt = PERSONALITY_STYLES.get(_active_personality, "")
    if style_prompt:
        system += f"\n\n{style_prompt}"
    lines = []
    for category in _PROFILE_CATEGORIES:
        fields = profile.get(category, {})
        if not fields:
            continue
        lines.append(f"  {category.capitalize()}:")
        for key, value in fields.items():
            lines.append(f"    - {key}: {value}")
    if lines:
        system += "\n\nUser profile (long-term memory):\n" + "\n".join(lines)
    if _current_web_context:
        system += f"\n\nLatest web search results (use for follow-up questions):\n{_current_web_context}"
    if extra_context:
        system += f"\n\nCurrent context: {extra_context}"
    return system


def extract_facts_async(user_text: str, assistant_reply: str) -> None:
    """Run profile update in a background thread so it adds zero latency."""
    if not GROQ_API_KEY:
        return
    # Skip tool confirmations and one-liner results — nothing to learn from "Volume up." or "OK".
    if len(assistant_reply.strip()) < 60:
        return

    def _run() -> None:
        try:
            profile = load_profile()
            prompt = (
                "You are the memory manager for a personal AI assistant. "
                "Update the user's profile based on this conversation turn. "
                "Output ONLY a JSON object — include only categories that have new or changed information. "
                "Overwrite outdated values (if dietary changed, output the new value, not both). "
                "Categories: personal, dietary, work, preferences, relationships, travel, habits, misc. "
                "Use short snake_case keys within each category. "
                "Omit transient info (current time, one-off tasks). "
                "Return {} if nothing new was learned.\n\n"
                f"Current profile:\n{json.dumps(profile, indent=2)}\n\n"
                f"User: {user_text}\n"
                f"Assistant: {assistant_reply}"
            )
            client = _get_groq()
            resp = client.chat.completions.create(
                model=GROQ_ROUTER_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0.0,
            )
            text = (resp.choices[0].message.content or "").strip()
            text = re.sub(r"^```[a-z]*\n?|\n?```$", "", text).strip()
            patch = json.loads(text)
            if isinstance(patch, dict) and patch:
                updated = _apply_patch(profile, patch)
                save_profile(updated)
                log("MEMORY", f"Profile updated: {list(patch.keys())}")
        except Exception as exc:
            log("WARN", f"Profile update failed: {exc}")

    threading.Thread(target=_run, daemon=True).start()


def index_turn_async(user_text: str, assistant_reply: str) -> None:
    """Store the exchange in long-term vector memory off the response path (adds zero latency)."""
    def _run() -> None:
        try:
            conversation_memory.index_turn(user_text, assistant_reply)
        except Exception as exc:
            log("WARN", f"Vector memory index failed: {exc}")

    threading.Thread(target=_run, daemon=True).start()


def _recall_context(user_text: str) -> str | None:
    """Pull the most relevant past turns from vector memory, if any clear the similarity bar."""
    try:
        return conversation_memory.recall(user_text)
    except Exception as exc:
        log("WARN", f"Vector memory recall failed: {exc}")
        return None


def ask_claude(user_text: str, extra_context: str | None = None) -> str:
    """Send the conversation to Claude (or Ollama in offline mode) and return the reply."""
    remember("user", user_text)
    # Long-term recall: surface semantically relevant past turns beyond the short
    # rolling window, and fold them into the context handed to the brain.
    recalled = _recall_context(user_text)
    if recalled:
        block = ("Relevant excerpts from earlier conversations (may predate the "
                 f"recent history above; use only if pertinent):\n{recalled}")
        extra_context = f"{block}\n\n{extra_context}" if extra_context else block
    if BRAIN == "ollama":
        reply = _ask_ollama(extra_context)
    elif BRAIN == "gemini":
        reply = _ask_gemini(extra_context)
    elif BRAIN == "groq":
        reply = _ask_groq(extra_context)
    elif BRAIN == "claude_cli":
        reply = _ask_claude_cli(extra_context)
    else:
        reply = _ask_anthropic(extra_context)
    remember("assistant", reply)  # also indexes the turn into vector memory
    extract_facts_async(user_text, reply)
    return reply


# ----------------------------------------------------------------------------
# Groq tool schemas
# ----------------------------------------------------------------------------

GROQ_TOOLS = [
    {"type": "function", "function": {
        "name": "play_music",
        "description": "Play a song, artist, genre, or playlist on Spotify. Use for any music/audio playback request. Target can be 'laptop', 'tv', 'alexa', 'echo', or empty for default.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Song, artist, genre, or mood to play. Empty string to resume."},
            "target": {"type": "string", "description": "Device to play on: 'laptop', 'tv', 'alexa', 'echo'. Leave empty for default (laptop)."},
        }, "required": []},
    }},
    {"type": "function", "function": {
        "name": "pause_music",
        "description": "Pause or stop music playback on a Spotify device.",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "description": "Device: 'laptop', 'tv', 'alexa', 'echo'. Empty for active device."},
        }, "required": []},
    }},
    {"type": "function", "function": {
        "name": "next_track",
        "description": "Skip to the next song on Spotify.",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "description": "Device: 'laptop', 'tv', 'alexa', 'echo'. Empty for active device."},
        }, "required": []},
    }},
    {"type": "function", "function": {
        "name": "prev_track",
        "description": "Go back to the previous song on Spotify.",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "description": "Device: 'laptop', 'tv', 'alexa', 'echo'. Empty for active device."},
        }, "required": []},
    }},
    {"type": "function", "function": {
        "name": "set_volume",
        "description": "Set the Spotify volume level (0-100) on a specific device.",
        "parameters": {"type": "object", "properties": {
            "level": {"type": "integer", "description": "Volume level from 0 to 100."},
            "target": {"type": "string", "description": "Device: 'laptop', 'tv', 'alexa', 'echo'. Empty for active device."},
        }, "required": ["level"]},
    }},
    {"type": "function", "function": {
        "name": "transfer_music",
        "description": "Transfer currently playing music from one device to another.",
        "parameters": {"type": "object", "properties": {
            "to_target": {"type": "string", "description": "Device to transfer to: 'laptop', 'tv', 'alexa', 'echo'."},
        }, "required": ["to_target"]},
    }},
    {"type": "function", "function": {
        "name": "open_app",
        "description": "Open or launch a macOS application.",
        "parameters": {"type": "object", "properties": {
            "app_name": {"type": "string", "description": "Name of the app to open."},
        }, "required": ["app_name"]},
    }},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web or Google for a topic.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search query."},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "wolfram_compute",
        "description": "Answer math, unit/date/science, and factual computation questions (e.g. 'square root of 12345', 'distance from Earth to Mars', 'how many ounces in 2 liters'). Use for anything needing precise calculation or a hard fact.",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "The question or expression to compute, in plain English."},
        }, "required": ["question"]},
    }},
    {"type": "function", "function": {
        "name": "currency_convert",
        "description": "Convert an amount of money between currencies using live exchange rates (e.g. '100 euros in dollars').",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "number", "description": "Amount to convert."},
            "from_currency": {"type": "string", "description": "3-letter source currency code, e.g. USD, EUR, GBP."},
            "to_currency": {"type": "string", "description": "3-letter target currency code, e.g. USD, EUR, GBP."},
        }, "required": ["amount", "from_currency", "to_currency"]},
    }},
    {"type": "function", "function": {
        "name": "play_youtube",
        "description": "Search YouTube and open the top matching video in the browser.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Video to search for on YouTube."},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "lock_screen",
        "description": "Lock the Mac screen or put the display to sleep.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "tv_control",
        "description": "Control the LG TV: power on/off, volume, switch input, launch streaming apps.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Full original user command for the TV."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "calendar_action",
        "description": "Read, create, or delete Google Calendar events.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Full original user command for the calendar."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "tasks_action",
        "description": "Read, create, or delete Google Tasks and reminders.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Full original user command for tasks."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "data_query",
        "description": (
            "Search local datasets and documents (CSV, JSON, TXT, PDF files in the data/ folder). "
            "Use when the user asks about people, records, materials, threats, or any information "
            "that might be stored in local files — NOT for general web knowledge."
        ),
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "The user's question to search the local data for."},
        }, "required": ["question"]},
    }},
    {"type": "function", "function": {
        "name": "notion_search",
        "description": (
            "Search the user's personal Notion notes and pages. "
            "Use when the user asks about something they may have written down, saved, or noted — "
            "e.g. 'find my notes on X', 'what did I write about Y', 'look up my notes on Z'. "
            "Prefer this over web_search when the question is personal or refers to the user's own information."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Keywords to search in Notion."},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "drive_action",
        "description": (
            "Save content or a note to Google Drive, list saved Drive files, "
            "or retrieve/read a file from Drive. Use when the user says 'save this to Drive', "
            "'save a note', 'show my Drive files', 'list my files on Drive', "
            "'read my note from Drive', 'open from Drive', etc."
        ),
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Full original user command for Drive."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "gmail_action",
        "description": (
            "Read, summarize, search, draft, or send emails via Gmail. "
            "Use for: 'summarize my emails', 'do I have unread emails', 'check my inbox', "
            "'draft an email to X about Y', 'send an email to X saying Y', 'find emails from X'."
        ),
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Full original user command for Gmail."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "chat_action",
        "description": (
            "Send or read Google Chat messages. "
            "Use for: 'send me a chat message saying X', 'message me on Chat that Y', "
            "'ping me saying Z', 'what are my recent Chat messages', 'check my Chat'."
        ),
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Full original user command for Chat."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "sheets_log",
        "description": (
            "Log personal tracking data to Google Sheets. "
            "Use for expenses/spending ('spent $45 on groceries', 'coffee was $6'), "
            "habits ('mark meditation as done', 'I skipped my run today'), "
            "or workouts ('did 3 sets of 10 pull-ups', 'ran 30 minutes'). "
            "Use this instead of web_search for any personal logging request."
        ),
        "parameters": {"type": "object", "properties": {
            "type": {"type": "string", "description": "One of: expense, habit, workout"},
            "command": {"type": "string", "description": "Full original user command to parse."},
        }, "required": ["type", "command"]},
    }},
    {"type": "function", "function": {
        "name": "sheets_query",
        "description": (
            "Read and analyze personal tracked data from Google Sheets. "
            "Use when the user asks questions like 'how much did I spend this week', "
            "'did I do meditation yesterday', 'show my workout history', "
            "'what's my total spending on food', 'how consistent am I with habits'."
        ),
        "parameters": {"type": "object", "properties": {
            "sheet": {"type": "string", "description": "One of: Expenses, Habits, Workouts"},
            "question": {"type": "string", "description": "What the user wants to know."},
        }, "required": ["sheet", "question"]},
    }},
    {"type": "function", "function": {
        "name": "maps_action",
        "description": (
            "Search for nearby places or get travel time/directions using Google Maps. "
            "Use for: 'what's nearby', 'find coffee shops near me', 'how long to drive to X', "
            "'how far is X', 'walk time to Y', 'restaurants near [address]', "
            "'directions to Z', 'how do I get to X'."
        ),
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Full original user command for Maps."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "system_control",
        "description": (
            "Control and inspect THIS Fedora machine. Use for any request about the "
            "computer's own state or settings — battery, CPU, memory, disk, temperature, "
            "network/Wi-Fi/IP, uptime, running processes, available updates; and to change "
            "system volume, screen brightness, Wi-Fi/Bluetooth radios, take a screenshot, "
            "show a desktop notification, read/set the clipboard, check a systemd service, "
            "or suspend/reboot/shut down. "
            "action must be one of: status, battery, cpu, memory, disk, temps, network, "
            "uptime, processes, updates, volume, volume_up, volume_down, mute, unmute, "
            "brightness, wifi_on, wifi_off, bluetooth_on, bluetooth_off, screenshot, notify, "
            "clipboard_get, clipboard_set, suspend, reboot, shutdown, service."
        ),
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "description": "The system action to perform (see list in the description)."},
            "value": {"type": "string", "description": "Argument for the action: a percent for volume/brightness, text for notify/clipboard_set, a service name for service. Empty otherwise."},
        }, "required": ["action"]},
    }},
    {"type": "function", "function": {
        "name": "run_shell",
        "description": (
            "Run an arbitrary shell command on THIS Fedora machine and return its output. "
            "Use this as a general escape hatch when no other tool fits — e.g. counting or "
            "finding files, inspecting or restarting systemd services, checking public IP, "
            "running dnf/rpm/git/systemctl, or any Linux task the user describes. "
            "Prefer the specific tools (system_control, home_control, etc.) when one clearly "
            "applies; use this for everything else. Compose a correct, non-interactive command."
        ),
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "The exact shell command to execute (bash)."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "home_control",
        "description": (
            "Control smart-home devices via Home Assistant: lights, switches, plugs, fans, "
            "thermostats, locks, blinds/covers, media players, scenes. Use for: 'turn on the "
            "living room lamp', 'turn off the kitchen lights', 'dim the bedroom light to 30%', "
            "'set the thermostat to 21', 'lock the front door', 'is the garage door open', "
            "'what's the living room temperature', 'list my smart-home devices'."
        ),
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Full original user command for the smart home."},
        }, "required": ["command"]},
    }},
    {"type": "function", "function": {
        "name": "display_control",
        "description": (
            "Control the WALL DISPLAY — the iPad on the wall showing an ambient "
            "animation. Use for: 'make the wall slower/calmer/busier/dimmer/brighter', "
            "'turn the display purple', 'switch the wall to rain', 'put a note on the "
            "wall', 'what's the wall showing', 'reset the display'. "
            "ALSO use it to pull things up onto the wall: 'show my journal on the "
            "wall', 'pull up today's agenda', 'put my tasks on the wall', 'show my "
            "notes about the lease', 'put that photo up'. "
            "NOT for this laptop's own screen brightness (that's system_control) and "
            "NOT for smart-home lights (that's home_control) — this is only the "
            "wall-mounted iPad. "
            "action must be one of: status, show, clear, preset, color, reset, "
            "slower, faster, calmer, busier, dimmer, brighter, sparser, denser, "
            "warmer, cooler, hue, speed, density, trail, brightness, "
            "journal, notes, agenda, tasks, image. "
            "Prefer the relative words (slower, calmer, dimmer) for any request "
            "phrased as a change — they are resolved against the wall's current "
            "state, so you never need to know or guess the current numbers. "
            "The content actions fetch the data themselves: to put the journal up "
            "use action='journal' with no value — never action='show' with text "
            "you wrote yourself, which would put invented content on the wall."
        ),
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "description": "The display action (see list in the description)."},
            "value": {"type": "string", "description": "Argument for the action: the message for show, a pattern name (flow, drift, rain, pulse) for preset, a colour name for color, a number for the numeric actions, a search query for notes, a file path for image. Empty for the relative words and for journal/agenda/tasks."},
        }, "required": ["action"]},
    }},
]


def _execute_tool(name: str, args: dict, transcript: str) -> str:
    """Execute a tool call returned by Groq and return a spoken response."""
    if name == "play_music":
        query = args.get("query", "").strip()
        target = args.get("target", "laptop").strip().lower()
        play_spotify(query, target)
        device_label = {"tv": "the TV", "alexa": "Alexa", "echo": "Alexa"}.get(target, "your laptop")
        return f"Playing {query} on {device_label}." if query else f"Resuming playback on {device_label}."
    if name == "pause_music":
        return spotify_pause((args or {}).get("target", ""))
    if name == "next_track":
        return spotify_next((args or {}).get("target", ""))
    if name == "prev_track":
        return spotify_prev((args or {}).get("target", ""))
    if name == "set_volume":
        return spotify_volume(int((args or {}).get("level", 50)), (args or {}).get("target", ""))
    if name == "transfer_music":
        return spotify_transfer((args or {}).get("to_target", ""))
    if name == "open_app":
        app = args.get("app_name", "").strip()
        if open_app(app):
            return f"Opening {app}."
        return f"I couldn't find an app called '{app}' to open on this machine."
    if name == "web_search":
        query = args.get("query", "").strip()
        return web_answer(query)
    if name == "wolfram_compute":
        if wolfram_tool is None:
            return "The Wolfram tool isn't available."
        try:
            return wolfram_tool.query(args.get("question", transcript))
        except wolfram_tool.WolframError as e:
            return str(e)
        except Exception as e:
            return f"Wolfram error: {e}"
    if name == "currency_convert":
        if currency_tool is None:
            return "The currency tool isn't available."
        try:
            return currency_tool.convert(
                args.get("amount"),
                args.get("from_currency", ""),
                args.get("to_currency", ""),
            )
        except currency_tool.CurrencyError as e:
            return str(e)
        except Exception as e:
            return f"Currency error: {e}"
    if name == "data_query":
        question = args.get("question", transcript).strip()
        return data_answer(question)
    if name == "play_youtube":
        query = args.get("query", "").strip()
        if youtube_tool:
            try: return youtube_tool.play_video(query)
            except Exception as e: return str(e)
        return "YouTube tool not available."
    if name == "lock_screen":
        lock_screen()
        return "Locking your screen."
    if name == "tv_control":
        # Groq already decided this is a TV command, so use force_tv=True to bypass
        # the tv_words guard and the "tv in t" power checks. This handles cases like
        # the user saying "turn on" (without "tv") where Groq infers the TV context.
        result = handle_tv_intent(transcript, force_tv=True)
        return result or "Couldn't handle that TV command."
    if name == "calendar_action":
        result = handle_calendar_intent(args.get("command", transcript))
        return result or "Couldn't handle that calendar command."
    if name == "tasks_action":
        result = handle_tasks_intent(args.get("command", transcript))
        return result or "Couldn't handle that tasks command."
    if name == "notion_search":
        if notion_tool is None:
            return "Notion is not set up. Add NOTION_API_KEY to .env."
        query = args.get("query", transcript).strip()
        try:
            return notion_tool.search(query)
        except notion_tool.NotionError as e:
            return str(e)
        except Exception as e:
            return f"Notion error: {e}"
    if name == "drive_action":
        result = handle_drive_intent(args.get("command", transcript))
        return result or "Couldn't handle that Drive command."
    if name == "gmail_action":
        result = handle_gmail_intent(args.get("command", transcript))
        return result or "Couldn't handle that Gmail command."
    if name == "chat_action":
        if chat_tool is None:
            return "Google Chat tool is not available."
        try:
            result = chat_tool.handle_chat_intent(args.get("command", transcript))
            return result or "Couldn't handle that Chat command."
        except chat_tool.ChatError as e:
            return str(e)
        except Exception as e:
            return f"Chat error: {e}"
    if name == "sheets_log":
        if sheets_tool is None:
            return "Sheets tool isn't available. Make sure google-api-python-client is installed."
        kind = args.get("type", "").lower()
        command = args.get("command", transcript)
        try:
            if kind == "expense":
                return sheets_tool.log_expense(command)
            if kind == "habit":
                return sheets_tool.log_habit(command)
            if kind == "workout":
                return sheets_tool.log_workout(command)
            return "Unknown log type. Say expense, habit, or workout."
        except sheets_tool.SheetsError as e:
            return str(e)
    if name == "sheets_query":
        if sheets_tool is None:
            return "Sheets tool isn't available."
        sheet = args.get("sheet", "Expenses")
        question = args.get("question", transcript)
        return sheets_answer(sheet, question)
    if name == "maps_action":
        if maps_tool is None:
            return "Google Maps tool is not available."
        try:
            return maps_tool.handle_maps_intent(args.get("command", transcript))
        except maps_tool.MapsError as e:
            return str(e)
        except Exception as e:
            return f"Maps error: {e}"
    if name == "system_control":
        if system_control is None:
            return "System control isn't available on this host."
        return system_control.handle_system_intent(
            args.get("action", ""), args.get("value", ""),
        )
    if name == "run_shell":
        if shell_tool is None:
            return "The shell tool isn't available."
        command = args.get("command", "").strip()
        if not command:
            return "No command to run."
        log("ACTION", f"shell: {command}")
        try:
            return shell_tool.run_shell(command)
        except shell_tool.ShellError as e:
            return str(e)
        except Exception as e:
            return f"Shell error: {e}"
    if name == "home_control":
        if home_assistant_tool is None:
            return "Home Assistant isn't available. Add HA_URL and HA_TOKEN to .env."
        try:
            return home_assistant_tool.handle_home_intent(args.get("command", transcript))
        except home_assistant_tool.HomeError as e:
            return str(e)
        except Exception as e:
            return f"Home Assistant error: {e}"
    if name == "display_control":
        if display_tool is None:
            return "The wall display tool isn't available on this host."
        action = args.get("action", "").strip()
        value = args.get("value", "").strip()
        log("ACTION", f"display: {action} {value}".strip())
        # display_control catches its own failures and returns a spoken
        # sentence, so there is deliberately no try/except here.
        return display_tool.display_control(action, value)
    return "Unknown tool."


def _ask_groq(extra_context: str | None) -> str:
    """Conversational reply using the full 70b model."""
    client = _get_groq()
    system = _build_system_prompt(extra_context)
    messages = [{"role": "system", "content": system}] + conversation
    max_tok = 800 if _response_mode == "text" else 150
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        max_tokens=max_tok,
    )
    return response.choices[0].message.content.strip() or "I'm not sure how to respond to that."


# Max number of chained tool-calling rounds for one user request. Guards against
# runaway loops while leaving room for genuine multi-step tasks
# (e.g. search → create calendar event → set reminder).
MAX_TOOL_STEPS = 6


def _parse_tool_args(tc) -> dict:
    """Parse a tool call's JSON arguments, tolerating malformed output."""
    try:
        return json.loads(tc.function.arguments) if tc.function.arguments else {}
    except json.JSONDecodeError:
        # Salvage "key": "value" pairs from broken JSON rather than dropping the call.
        raw = tc.function.arguments or ""
        args = {}
        for m in re.finditer(r'"(\w+)"\s*:\s*"([^"]*?)"', raw):
            args[m.group(1)] = m.group(2)
        return args


def _groq_tool_completion(client, messages):
    """One router completion (tools enabled) with a single retry on a malformed
    tool call. Returns the response message, or None if the call failed."""
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=GROQ_ROUTER_MODEL,
                messages=messages,
                tools=GROQ_TOOLS,
                tool_choice="auto",
                max_tokens=400,
            )
            return response.choices[0].message
        except Exception as exc:
            err = str(exc)
            if "tool_use_failed" in err and attempt == 0:
                log("WARN", "Tool call malformed, retrying ...")
                continue
            log("WARN", f"Groq router failed ({err[:80]}), falling back")
            return None
    return None


def _finalize_route(executed: list[tuple[str, str]]) -> str | None:
    """Stitch tool results into one reply when the model gives no closing text.
    Returns None if nothing meaningful ran (so the caller falls through)."""
    results = [r for _, r in executed if r]
    if not results:
        return None
    if len(results) == 1:
        return results[0]
    return " ".join(results)


def groq_route(transcript: str, extra_context: str | None = None) -> str | None:
    """Groq function-calling router with multi-step (agentic) tool chaining.

    Runs a tool-use loop: the model may call a tool, see its result, then call
    another tool or answer — up to MAX_TOOL_STEPS times. This lets one request
    span several dependent actions (e.g. "find the showtime, add it to my
    calendar, and remind me"). Returns the spoken reply if any tool ran or the
    model answered directly, else None so the caller falls through to the full
    conversational brain. Contract is unchanged from the old single-call version."""
    if not GROQ_API_KEY:
        return None
    client = _get_groq()
    system = (
        "You are a smart home and personal assistant router. "
        "Call a tool when the user wants an action OR asks a factual question. "
        "You can use SEVERAL tools to satisfy one request — either many at once for "
        "independent actions, or one after another, using each tool's result to decide "
        "the next step for dependent tasks. Keep going until the whole request is done. "
        "When everything is finished: if it was a single simple action, reply with an "
        "empty message so the tool's own confirmation is used; if several tools ran or the "
        "user asked a question, reply with one short, natural sentence — no preamble. "
        "Use web_search for: facts about real people, places, events, companies, products, news, "
        "science, history, definitions, or any question where a current/accurate answer matters. "
        "Do NOT use web_search for: simple math, the current time/date, casual chitchat, or commands."
    )
    if _current_web_context:
        system += (
            " Web search results are already loaded in context."
            " For follow-up questions about the same topic, answer directly — do NOT call web_search again."
        )
    if extra_context:
        system += f" Current context: {extra_context}"
    recalled = _recall_context(transcript)
    if recalled:
        system += ("\n\nRelevant excerpts from earlier conversations (may predate the recent "
                   f"history; use only if pertinent to the current request):\n{recalled}")
    messages = [{"role": "system", "content": system}] + conversation + [{"role": "user", "content": transcript}]

    executed: list[tuple[str, str]] = []  # (tool_name, result) for everything run this turn

    for _step in range(MAX_TOOL_STEPS):
        msg = _groq_tool_completion(client, messages)
        if msg is None:
            # Router errored — hand back whatever tools already produced, else fall through.
            return _finalize_route(executed)

        if msg.tool_calls:
            # Record the assistant turn verbatim so the follow-up call has valid history.
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                    for tc in msg.tool_calls
                ],
            })
            for tc in msg.tool_calls:
                args = _parse_tool_args(tc)
                log("TOOL", f"{tc.function.name}({args})")
                result = _execute_tool(tc.function.name, args, transcript)
                result = result if isinstance(result, str) else str(result)
                executed.append((tc.function.name, result))
                messages.append({
                    "role": "tool", "tool_call_id": tc.id,
                    "name": tc.function.name, "content": result,
                })
            continue  # loop: let the model read the results and decide the next step

        # No tool_calls this round — the model produced text (or a text-encoded call).
        text = (msg.content or "").strip()

        # Some llama variants emit the call as raw <function(name)>...</function> text.
        fn_match = re.search(r"<function\((\w+)\)(.*?)</function>", text, re.DOTALL)
        if fn_match:
            fn_name = fn_match.group(1)
            try:
                fn_args = json.loads(fn_match.group(2).strip())
            except (json.JSONDecodeError, ValueError):
                fn_args = {}
            log("TOOL", f"[text-fn] {fn_name}({fn_args})")
            result = _execute_tool(fn_name, fn_args, transcript)
            result = result if isinstance(result, str) else str(result)
            executed.append((fn_name, result))
            # These variants don't follow the tool protocol; feed the result back as plain text.
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": f"[result of {fn_name}]: {result}"})
            continue
        if text and re.search(r"<function", text):
            log("WARN", f"Groq raw text-fn not parsed: {text[:120]!r}")

        # Final answer from the model.
        if not executed:
            # Pure conversational/factual. Preserve the web-context hand-off: let Stage 3
            # answer with the full page content loaded.
            if text and _current_web_context:
                return None
            return text if text else None
        # Tools ran: prefer the model's closing summary, else stitch results together.
        return text if text else _finalize_route(executed)

    # Hit the step cap. Return whatever the tools produced rather than looping forever.
    return _finalize_route(executed) or "That needed more steps than I could take at once."


def _ask_anthropic(extra_context: str | None) -> str:
    client = _get_anthropic()
    system = _build_system_prompt(extra_context)

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1024,
        system=system,
        messages=conversation,
    )
    parts = [block.text for block in response.content if block.type == "text"]
    return " ".join(p.strip() for p in parts).strip() or "I'm not sure how to respond to that."


def _ask_claude_cli(extra_context: str | None) -> str:
    """Reply via the local `claude` CLI in headless print mode.

    This rides your Claude Code Pro/Max subscription (the CLI's OAuth login)
    instead of a metered API key, so there's no per-token cost. The CLI is
    stateless per call, so we hand it David's system prompt plus a plain-text
    transcript of the running conversation and ask for just the next reply.

    Trade-off vs. the API brains: each turn spawns a subprocess, so latency is
    higher — fine for a chat turn, not instant.
    """
    system = _build_system_prompt(extra_context)
    system += (
        "\n\nYou are continuing the spoken conversation transcribed below. "
        "Reply with ONLY your next spoken response — no role labels, no preamble, "
        "and do not use any tools or read/edit files."
    )
    # Render the running conversation as a simple transcript for the stateless CLI.
    transcript = "\n".join(
        f"{'User' if m['role'] == 'user' else 'David'}: {m['content']}"
        for m in conversation
    )
    cmd = [
        CLAUDE_CLI_BIN,
        "-p",                                  # print mode: non-interactive, prints the reply
        "--append-system-prompt", system,
    ]
    try:
        result = subprocess.run(
            cmd,
            input=transcript,
            capture_output=True,
            text=True,
            timeout=CLAUDE_CLI_TIMEOUT,
        )
    except FileNotFoundError:
        log("ERROR", f"`{CLAUDE_CLI_BIN}` not found on PATH. Install Claude Code and "
                     "run `claude` once to log in with your subscription.")
        return "My Claude command-line brain isn't installed."
    except subprocess.TimeoutExpired:
        return "That one took too long for me to answer."
    if result.returncode != 0:
        log("WARN", f"claude CLI exited {result.returncode}: {result.stderr.strip()[:200]}")
        return "I hit an error reaching Claude."
    return result.stdout.strip() or "I'm not sure how to respond to that."


def _ask_gemini(extra_context: str | None) -> str:
    client = _get_gemini()
    system = _build_system_prompt(extra_context)
    # Gemini uses roles "user"/"model"; map our "assistant" -> "model".
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user",
         "parts": [{"text": m["content"]}]}
        for m in conversation
    ]
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config={"system_instruction": system, "max_output_tokens": 1024},
    )
    return (response.text or "").strip() or "I'm not sure how to respond to that."


def _ask_ollama(extra_context: str | None) -> str:
    import requests
    system = _build_system_prompt(extra_context)
    messages = [{"role": "system", "content": system}] + conversation
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }
    # Reasoning models (qwen3, etc.) always generate a chain-of-thought. Passing
    # think=True tells Ollama to route that reasoning into a SEPARATE "thinking"
    # field, leaving message.content as the clean final answer. (Counter-intuitively,
    # think=False makes this model dump its raw reasoning straight into content.)
    if "qwen3" in OLLAMA_MODEL.lower():
        payload["think"] = True
    resp = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
    resp.raise_for_status()
    reply = resp.json()["message"]["content"]
    # Safety net: if any reasoning ever leaks into content as <think>…</think>
    # (e.g. a model without native thinking support), keep only what follows the
    # last </think> and clear any fully-paired blocks.
    if "</think>" in reply:
        reply = reply.split("</think>")[-1]
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)
    return reply.strip()


# ----------------------------------------------------------------------------
# Text-to-speech
# ----------------------------------------------------------------------------

def speak(text: str) -> None:
    if not text:
        return
    with _speak_lock:
        if VOICE == "macos" or VOICE == "local":
            _speak_local(text)
        else:
            try:
                _speak_elevenlabs(text)
            except Exception as exc:  # network/auth/etc — fall back so the user still hears something
                log("WARN", f"ElevenLabs failed ({exc}); falling back to the local voice")
                _speak_local(text)


def _speak_elevenlabs(text: str) -> None:
    import requests
    # /stream endpoint starts sending audio before the full clip is generated.
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream"
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": "eleven_turbo_v2_5",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0},
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=60, stream=True)
    resp.raise_for_status()

    # Write to a named FIFO so afplay can start playing the first frames
    # while the rest of the audio is still arriving over the network.
    fifo_path = os.path.join(tempfile.gettempdir(), f"jarvis_tts_{os.getpid()}.mp3")
    os.mkfifo(fifo_path)
    try:
        afplay = subprocess.Popen(["afplay", fifo_path])
        with open(fifo_path, "wb") as fifo:
            for chunk in resp.iter_content(chunk_size=4096):
                fifo.write(chunk)
        afplay.wait()
    finally:
        try:
            os.remove(fifo_path)
        except OSError:
            pass


def _speak_local(text: str) -> None:
    """Speak using the OS's built-in TTS. macOS: `say`. Linux: `spd-say`
    (speech-dispatcher) or `espeak-ng`, whichever is installed."""
    if IS_MAC:
        subprocess.run(["say", "-v", "Daniel", text], check=False)  # Daniel = British male
        return
    if shutil.which("spd-say"):
        # -w waits for the utterance to finish, matching `say`/`afplay` blocking.
        subprocess.run(["spd-say", "-w", text], check=False)
    elif shutil.which("espeak-ng"):
        subprocess.run(["espeak-ng", text], check=False)
    else:
        log("WARN", "No local TTS engine found (install speech-dispatcher or espeak-ng)")


# Back-compat alias — older call sites referenced _speak_macos.
_speak_macos = _speak_local


# ----------------------------------------------------------------------------
# Native actions / intent parser
# ----------------------------------------------------------------------------

def _run_applescript(script: str) -> None:
    """macOS-only AppleScript runner. No-op on other platforms."""
    if IS_MAC:
        subprocess.run(["osascript", "-e", script], check=False)


def open_app(app_name: str) -> bool:
    """Launch a desktop app by name. Returns True if a launcher was invoked.

    macOS uses `open -a`. Linux tries the name as an executable, then a
    freedesktop `.desktop` entry via gtk-launch."""
    name = app_name.strip()
    log("ACTION", f"Opening {name}")
    if IS_MAC:
        subprocess.run(["open", "-a", name], check=False)
        return True
    # Linux: an app on PATH under its own name (e.g. "firefox", "spotify").
    exe = shutil.which(name) or shutil.which(name.lower().replace(" ", "-"))
    if exe:
        subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    # Fall back to a desktop entry: `gtk-launch firefox` (needs the .desktop id).
    if shutil.which("gtk-launch"):
        r = subprocess.run(["gtk-launch", name.lower().replace(" ", "-")],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            return True
    log("WARN", f"Couldn't find a way to launch '{name}' on this host")
    return False


def lock_screen() -> None:
    log("ACTION", "Locking screen")

    def _do_lock():
        time.sleep(1.5)
        if IS_MAC:
            subprocess.run(["pmset", "displaysleepnow"], check=False)
            return
        # Linux: prefer systemd-logind, then common screensaver lockers.
        for cmd in (["loginctl", "lock-session"],
                    ["xdg-screensaver", "lock"],
                    ["gnome-screensaver-command", "--lock"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, check=False)
                return
        log("WARN", "No screen locker found on this host")

    threading.Thread(target=_do_lock, daemon=True).start()


# Spotify client singleton
_sp = None

def _get_sp():
    global _sp
    import spotipy
    from spotipy.oauth2 import SpotifyOAuth
    if _sp is None:
        _sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
            client_id=os.getenv("SPOTIFY_CLIENT_ID", ""),
            client_secret=os.getenv("SPOTIFY_CLIENT_SECRET", ""),
            redirect_uri=os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback"),
            scope="user-read-playback-state user-modify-playback-state",
            cache_path=os.path.join(os.path.dirname(__file__), ".spotify_token_cache"),
            open_browser=False,
        ))
    return _sp


def _find_device(target: str = "") -> dict | None:
    """Find a Spotify device by target keyword."""
    devices = _get_sp().devices().get("devices", [])
    if not devices:
        return None
    t = target.strip().lower()
    def _pick(keywords):
        for d in devices:
            if any(k in d["name"].lower() for k in keywords):
                return d
        return None
    if t in ("tv", "television"):
        return _pick(["tv", "lg", "webos", "samsung", "sony"]) or _pick(["speaker"])
    if t in ("alexa", "echo"):
        return _pick(["echo", "alexa", "dot", "show", "plus"])
    if t in ("laptop", "mac", "computer", "macbook"):
        return _pick(["macbook", "mac", "laptop", "computer"]) or next(
            (d for d in devices if d["type"].lower() == "computer"), None)
    # no target — return currently active device or first
    return next((d for d in devices if d["is_active"]), devices[0])


def spotify_pause(target: str = "") -> str:
    try:
        sp = _get_sp()
        dev = _find_device(target)
        sp.pause_playback(device_id=dev["id"] if dev else None)
        label = dev["name"] if dev else "Spotify"
        return f"Paused on {label}."
    except Exception as e:
        return f"Couldn't pause: {e}"


def spotify_resume(target: str = "") -> str:
    try:
        sp = _get_sp()
        dev = _find_device(target)
        sp.start_playback(device_id=dev["id"] if dev else None)
        label = dev["name"] if dev else "Spotify"
        return f"Resuming on {label}."
    except Exception as e:
        return f"Couldn't resume: {e}"


def spotify_next(target: str = "") -> str:
    try:
        sp = _get_sp()
        dev = _find_device(target)
        sp.next_track(device_id=dev["id"] if dev else None)
        return "Next track."
    except Exception as e:
        return f"Couldn't skip: {e}"


def spotify_prev(target: str = "") -> str:
    try:
        sp = _get_sp()
        dev = _find_device(target)
        sp.previous_track(device_id=dev["id"] if dev else None)
        return "Previous track."
    except Exception as e:
        return f"Couldn't go back: {e}"


def spotify_volume(level: int, target: str = "") -> str:
    try:
        sp = _get_sp()
        dev = _find_device(target)
        level = max(0, min(100, level))
        sp.volume(level, device_id=dev["id"] if dev else None)
        label = dev["name"] if dev else "Spotify"
        return f"Volume set to {level} on {label}."
    except Exception as e:
        return f"Couldn't set volume: {e}"


def spotify_transfer(to_target: str) -> str:
    """Transfer currently playing music to another device."""
    try:
        sp = _get_sp()
        dev = _find_device(to_target)
        if not dev:
            return f"Couldn't find a '{to_target}' device. Make sure Spotify is open on it."
        sp.transfer_playback(device_id=dev["id"], force_play=True)
        return f"Transferred to {dev['name']}."
    except Exception as e:
        return f"Couldn't transfer: {e}"


def play_spotify(query: str, target: str = "laptop") -> None:
    query = query.strip()
    target = target.strip().lower()
    log("ACTION", f"Playing on Spotify [{target}]: {query or '(resume)'}")
    try:
        sp = _get_sp()
        dev = _find_device(target)
        if not dev:
            raise Exception("No Spotify devices found. Open Spotify on the target device first.")
        log("ACTION", f"Spotify device: {dev['name']}")
        if query:
            results = sp.search(q=query, type="track", limit=1)
            items = results.get("tracks", {}).get("items", [])
            if items:
                sp.start_playback(device_id=dev["id"], uris=[items[0]["uri"]])
                return
        sp.start_playback(device_id=dev["id"])
    except Exception as exc:
        log("WARN", f"Spotipy failed ({exc}), falling back to the local Spotify app")
        _query = query  # capture for closure

        def _local_app_play():
            if IS_MAC:
                subprocess.run(["open", "-a", "Spotify"], check=False)
                time.sleep(1.5)
                if _query:
                    subprocess.run(["open", f"spotify:search:{urllib.parse.quote(_query)}"], check=False)
                    time.sleep(2.0)
                _run_applescript('tell application "Spotify" to play')
                return
            # Linux: the Spotify desktop app registers the spotify: URI handler.
            opener = shutil.which("xdg-open")
            if not opener:
                log("WARN", "No xdg-open; can't launch the local Spotify app")
                return
            if _query:
                subprocess.run([opener, f"spotify:search:{urllib.parse.quote(_query)}"], check=False)
            else:
                subprocess.run([opener, "spotify:"], check=False)

        threading.Thread(target=_local_app_play, daemon=True).start()


def web_search(query: str) -> None:
    query = query.strip()
    log("ACTION", f"Searching the web for: {query}")
    webbrowser.open(f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}")


def web_answer(query: str) -> str:
    """Fetch live web content from multiple sources and synthesize a focused spoken answer."""
    log("ACTION", f"Web research: {query}")
    try:
        from web_tool import web_lookup
        content = web_lookup(query)
    except Exception as exc:
        log("WARN", f"web_lookup failed: {exc}")
        content = None

    if not content:
        web_search(query)
        return "I couldn't pull live results — I've opened a browser search for you."

    set_web_context(content)

    if _response_mode == "text":
        synthesis_system = (
            "You are a research assistant. You have been given web search results from multiple sources. "
            "Provide a detailed, precise, well-structured answer to the user's question using ONLY "
            "information from the provided sources. "
            "Include specific facts, numbers, dates, and relevant context. "
            "Use bullet points or sections to organize the information when it helps clarity. "
            "Be comprehensive — cover all key points the user needs to know. "
            "Do not mention the sources by name or say 'according to the search results'. "
            "Answer directly and thoroughly, as if you are an expert who already knows this."
        )
        web_max_tokens = 900
    else:
        synthesis_system = (
            "You are a research assistant. You have been given web search results from multiple sources. "
            "Your job: answer the user's question in 2-4 concise spoken sentences using ONLY information "
            "from the provided sources. "
            "Discard everything in the sources that is not directly relevant to the question. "
            "Do not mention the sources by name. Do not say 'according to' or 'the search results show'. "
            "Just give the answer clearly and directly, as if you already knew it. "
            "If the sources conflict, mention the most widely agreed-upon fact."
        )
        web_max_tokens = 250

    # Try Groq first (fastest), fall back to configured BRAIN on rate-limit or error.
    if GROQ_API_KEY:
        try:
            client = _get_groq()
            messages = [
                {"role": "system", "content": synthesis_system + "\n\nSources:\n" + content},
                {"role": "user", "content": query},
            ]
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                max_tokens=web_max_tokens,
            )
            return resp.choices[0].message.content.strip() or "Found results but couldn't summarize them."
        except Exception as exc:
            log("WARN", f"Groq synthesis failed ({str(exc)[:60]}), falling back to {BRAIN}")

    # Fallback: web context is already in the system prompt via set_web_context; just ask the brain.
    try:
        return ask_claude(query)
    except Exception as exc:
        log("WARN", f"Fallback synthesis failed: {exc}")
        web_search(query)
        return "Had trouble summarizing — I've opened a browser search for you."


def youtube_summary(query: str) -> str:
    """Fetch a YouTube video's transcript/description and synthesize a spoken summary."""
    if youtube_tool is None:
        return "YouTube tool is not available."
    log("ACTION", f"YouTube summary: {query}")
    try:
        content = youtube_tool.get_video_content(query)
    except youtube_tool.YouTubeError as e:
        return str(e)
    except Exception as e:
        return f"Couldn't fetch YouTube content: {e}"

    set_web_context(content)

    if _response_mode == "text":
        synthesis_system = (
            "You are summarizing a YouTube video. "
            "Provide a detailed, well-structured summary: what the video is about, its main points "
            "and arguments, key facts or takeaways, and who would find it useful. "
            "Use bullet points for the main points. Be comprehensive and precise. "
            "Do not say 'the transcript says' or 'according to the video'. "
            "Write as if you watched and analyzed the video yourself."
        )
        yt_max_tokens = 700
    else:
        synthesis_system = (
            "You are summarizing a YouTube video for a voice assistant user. "
            "Give a spoken summary in 3-5 sentences: what the video is about, its main points, "
            "and who might find it useful. Keep it conversational and concise — no bullet points. "
            "Do not say 'the transcript says' or 'according to the video'. "
            "Just speak naturally as if you watched it yourself."
        )
        yt_max_tokens = 250

    if GROQ_API_KEY:
        try:
            client = _get_groq()
            messages = [
                {"role": "system", "content": synthesis_system + "\n\nVideo content:\n" + content},
                {"role": "user", "content": f"Summarize this video: {query}"},
            ]
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                max_tokens=yt_max_tokens,
            )
            return resp.choices[0].message.content.strip() or "Found the video but couldn't summarize it."
        except Exception as exc:
            log("WARN", f"YouTube summary Groq failed: {exc}")
    try:
        return ask_claude(f"Summarize this YouTube video: {query}")
    except Exception:
        return "Had trouble summarizing that video."


def data_answer(question: str) -> str:
    """Search local data files and synthesize a spoken answer via Groq."""
    if data_tool is None:
        return "The data tool isn't available."
    log("ACTION", f"Data lookup: {question}")
    content = data_tool.query_data(question)
    if not content:
        datasets = data_tool.list_datasets()
        if datasets:
            return f"I couldn't find anything relevant in {', '.join(datasets)}."
        return "There are no data files loaded. Drop CSV, JSON, or text files into the data folder."

    set_web_context(content)  # reuse the same context injection pipeline
    try:
        client = _get_groq()
        system = _build_system_prompt()
        messages = [{"role": "system", "content": system}] + conversation + [
            {"role": "user", "content": question}
        ]
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=200,
        )
        return resp.choices[0].message.content.strip() or "Found results but couldn't summarize them."
    except Exception as exc:
        log("WARN", f"data_answer synthesis failed: {exc}")
        return "I found relevant records but had trouble summarizing them."


def sheets_answer(sheet: str, question: str) -> str:
    """Read a Google Sheet and synthesize a spoken answer via Groq."""
    if sheets_tool is None:
        return "Sheets tool isn't available."
    log("ACTION", f"Sheets query: {sheet} — {question}")
    try:
        content = sheets_tool.get_sheet_summary(sheet)
    except sheets_tool.SheetsError as e:
        return str(e)
    if content.startswith("No data") or content.startswith("Unknown"):
        return content

    set_web_context(content)
    try:
        client = _get_groq()
        system = _build_system_prompt()
        messages = [{"role": "system", "content": system}] + conversation + [
            {"role": "user", "content": question}
        ]
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=200,
        )
        return resp.choices[0].message.content.strip() or "I found data but couldn't summarize it."
    except Exception as exc:
        log("WARN", f"sheets_answer synthesis failed: {exc}")
        return "I found data but had trouble summarizing it."


def gmail_answer(emails: list, question: str) -> str:
    """Synthesize a spoken email summary via Groq."""
    if gmail_tool is None:
        return "Gmail tool isn't available."
    content = gmail_tool.format_emails_for_llm(emails)
    if not content:
        return "No emails to summarize."
    synthesis_system = (
        "You are a personal assistant reading the user's emails aloud. "
        "Summarize each email in one concise sentence: who it's from and the key point. "
        "Be brief — this will be spoken, not read. No greetings or sign-offs. "
        "If there are many, group similar topics together."
    )
    try:
        client = _get_groq()
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": synthesis_system + "\n\nEmails:\n" + content},
                {"role": "user", "content": question},
            ],
            max_tokens=300,
        )
        return resp.choices[0].message.content.strip() or "Got emails but couldn't summarize them."
    except Exception as exc:
        log("WARN", f"gmail_answer synthesis failed: {exc}")
        return gmail_tool.format_unread_brief(emails)


def time_context(transcript: str) -> str | None:
    """If the user asked about the time/date, return a context string for Claude."""
    lowered = transcript.lower()
    now = datetime.now()
    if "time" in lowered and ("what" in lowered or "tell" in lowered):
        return f"The current local time is {now.strftime('%-I:%M %p')}."
    if ("date" in lowered or "what day" in lowered) and "calendar" not in lowered and "schedule" not in lowered:
        return f"Today's date is {now.strftime('%A, %B %-d, %Y')}."
    return None


_INTENT_PATTERNS = [
    (re.compile(r"\b(?:open|launch|start)\s+(?:the\s+)?(?:app\s+)?(.+)", re.I), "open"),
    (re.compile(r"\bput\s+(.+)", re.I), "run"),
    (re.compile(r"\bplay\s+(.+)", re.I), "play"),
    (re.compile(r"\b(?:search|google|look up)\s+(?:for\s+)?(.+)", re.I), "search"),
]


# ----------------------------------------------------------------------------
# LG TV control (routed before the Mac intents so "open Netflix" hits the TV)
# ----------------------------------------------------------------------------

TV_UNREACHABLE = "I couldn't reach the LG TV. Make sure it's on and connected to the network."

# Streaming services the TV can launch — longest/most-specific names first so
# "prime video" wins over "prime", "disney+" over "disney", etc.
_STREAMING = [
    "prime video", "apple tv", "apple music", "hbo max", "disney+", "disney",
    "netflix", "youtube", "hulu", "spotify", "crunchyroll", "pluto", "plex",
    "jellyfin", "prime", "hbo",
]

_tv_conn = None      # cached, lazily-created live WebOS connection
_spotify = None      # cached SpotifyTV client


def _spotify_tv():
    global _spotify
    if _spotify is None:
        _spotify = spotify_tv.SpotifyTV(sp=_get_sp())
    return _spotify


def _find_service(text: str) -> str | None:
    for name in _STREAMING:
        if name in text:
            return name
    return None


def _tv_connect():
    global _tv_conn
    if _tv_conn is None:
        tv = lg_tv.LGTV()
        tv.connect()
        _tv_conn = tv
    return _tv_conn


def _reset_tv() -> None:
    global _tv_conn
    _tv_conn = None


def handle_tv_intent(transcript: str, force_tv: bool = False) -> str | None:
    """Handle an LG TV command. Returns a spoken confirmation, or None if the
    utterance isn't a TV command (so it can fall through to other handlers).
    force_tv=True bypasses the tv_words guard — used when Groq already confirmed
    the intent is TV-related."""
    if lg_tv is None:
        return None

    t = transcript.lower().strip().rstrip(".!?")
    ps5_words = ("ps5", "playstation", "console")
    tv_words = ("tv", "television", "volume", "mute", "hdmi", "movie night",
                "gaming setup", "louder", "quieter")
    if any(w in t for w in ps5_words):
        if ps5 is None:
            return "PS5 module isn't loaded."
        if re.search(r"\b(turn on|power on|wake|start)\b", t):
            try: return ps5.power_on()
            except ps5.PS5Error as e: return str(e)
        if re.search(r"\b(turn off|power off|standby|shut down|shut off)\b", t):
            try: return ps5.power_off()
            except ps5.PS5Error as e: return str(e)
        if re.search(r"\b(status|on\?|off\?|running)\b", t):
            return ps5.get_status_str()
    if not force_tv and not any(w in t for w in tv_words) and not _find_service(t):
        return None  # not TV-related
    # Explicit Mac/browser target always overrides TV routing ("open YouTube on/in my/the laptop")
    if re.search(r"\b(?:on|in)\s+(?:(?:my|the|a)\s+)?(?:laptop|mac|computer|browser|phone)\b", t):
        return None

    # --- play a song on the TV's Spotify (Spotify Connect) ---
    if spotify_tv is not None:
        m = re.search(r"\bplay\s+(.+?)\s+(?:on|in|to)\s+(?:the\s+)?(?:tv|spotify)\b", t)
        if m:
            query = m.group(1).strip()
            try:
                return _spotify_tv().play(query)
            except spotify_tv.SpotifyTVError as e:
                return str(e)
            except Exception:
                return "I couldn't play that on the TV's Spotify."

    # --- play YouTube on the TV (open browser on TV via YouTube app) ---
    if youtube_tool and re.search(r"\byoutube\b", t) and re.search(r"\b(tv|television)\b", t):
        m = re.search(r"\bplay\s+(.+?)\s+on\b", t) or re.search(r"\bplay\s+(.+)", t)
        if m:
            query = re.sub(r"\b(on\s+)?(youtube|tv|television|the)\b", "", m.group(1), flags=re.I).strip()
            try:
                tv = _tv_connect()
                tv.launch_app("youtube")
                return f"Opening YouTube on the TV. Search for '{query}'."
            except Exception:
                _reset_tv()
                return TV_UNREACHABLE

    # --- no webOS TV configured? TV power is a Home Assistant smart switch. ---
    # When LG_TV_IP is unset there's no webOS TV to Wake-on-LAN / power off, so a
    # smart switch (in Home Assistant) supplies the TV's mains power. Route the
    # on/off command there before we try — and fail on — the LG path below.
    if not os.getenv("LG_TV_IP") and home_assistant_tool is not None:
        is_power = bool(
            re.search(r"\b(turn on|power on|switch on|wake|turn off|power off|switch off|shut off|shut down)\b", t) or
            re.search(r"\b(turn|switch|shut|power)\s+(?:the\s+)?(?:tv|television)\s+(?:on|off)\b", t)
        )
        if is_power and (force_tv or "tv" in t or "television" in t):
            try:
                return home_assistant_tool.handle_home_intent(transcript)
            except home_assistant_tool.HomeError as e:
                return str(e)

    # --- power on: Wake-on-LAN, needs no live connection ---
    _power_on = (
        re.search(r"\b(turn on|power on|switch on|wake)\b", t) or
        re.search(r"\b(turn|switch|power)\s+(?:the\s+)?(?:tv|television)\s+on\b", t)
    )
    if _power_on and (force_tv or "tv" in t or "television" in t):
        try:
            lg_tv.LGTV().power_on()
            return "Turning on the TV. Give it a few seconds."
        except Exception:
            return "I couldn't send the wake signal to the TV."

    # --- movie night preset ---
    if "movie night" in t:
        service = _find_service(t) or "netflix"
        try:
            _tv_connect().launch_app(service)
            return f"Movie night. {service.title()} is opening on your TV."
        except Exception:
            _reset_tv()
            try:
                lg_tv.LGTV().power_on()
            except Exception:
                pass
            return "Starting movie night — I'm waking the TV. Give it a few seconds, then ask again."

    # --- gaming setup: switch TV input + wake PS5 ---
    if "gaming setup" in t:
        msg = ""
        try:
            label = _tv_connect().set_input(os.getenv("PS5_HDMI", "HDMI 2"))
            msg += label + ". "
        except Exception:
            _reset_tv()
            msg += "Couldn't switch the TV input. "
        if ps5 is not None:
            try:
                msg += ps5.power_on()
            except Exception as e:
                msg += str(e)
        return msg.strip()

    # --- everything below needs a live connection ---
    try:
        tv = _tv_connect()
    except Exception:
        _reset_tv()
        return TV_UNREACHABLE

    try:
        # power off — matches "turn off the tv" AND "turn the tv off"
        _power_off = (
            re.search(r"\b(turn off|power off|switch off|shut off|shut down)\b", t) or
            re.search(r"\b(turn|switch|shut|power)\s+(?:the\s+)?(?:tv|television)\s+off\b", t)
        )
        if _power_off and (force_tv or "tv" in t or "television" in t):
            tv.power_off()
            _reset_tv()
            return "Turning off the TV."

        # launch a streaming app — only when the user mentioned the TV explicitly,
        # so "open spotify" (no device) falls through to the Mac app handler.
        service = _find_service(t)
        if service and re.search(r"\b(open|launch|watch|put on|stream|play|start|go to)\b", t):
            if force_tv or "tv" in t or "television" in t:
                tv.launch_app(service)
                return f"{service.title()} is opening on your TV."
            return None

        # switch HDMI / input
        m = re.search(r"(hdmi\s*[1-4]|\bav\b)", t)
        if m and re.search(r"\b(switch|change|input|source|go to|hdmi)\b", t):
            raw = m.group(1).replace(" ", "")
            label = ("HDMI " + raw[4:]) if raw.startswith("hdmi") else "AV"
            return tv.set_input(label).replace("Switched to", "Switched the TV to")

        # exact volume level — only if NOT a Spotify volume command
        if not re.search(r"\bspotify\b", t):
            m = re.search(r"\bvolume\b.*?(\d+)\s*%?|\bset\s+(?:the\s+)?volume\s+(?:to|at)\s+(\d+)", t)
            if m:
                level = int(m.group(1) or m.group(2))
                try: return tv.set_volume(level)
                except Exception: pass

        # volume / mute
        if re.search(r"\b(volume up|louder|turn it up|turn up)\b", t):
            tv.volume_up(); return "Volume up."
        if re.search(r"\b(volume down|quieter|turn it down|turn down|lower)\b", t):
            tv.volume_down(); return "Volume down."
        if "unmute" in t:
            tv.mute(False); return "Unmuted."
        if "mute" in t:
            tv.mute(True); return "Muted."
    except Exception:
        _reset_tv()
        return TV_UNREACHABLE

    return None


def handle_calendar_intent(transcript: str) -> str | None:
    """Handle calendar voice commands. Returns spoken reply or None."""
    if calendar_tool is None:
        return None
    t = transcript.lower().strip().rstrip(".!?")
    cal_words = ("calendar", "schedule", "event", "meeting", "appointment",
                 "what do i have", "what's on", "what is on", "add", "create",
                 "delete", "remove", "cancel", "clear")
    if not any(w in t for w in cal_words):
        return None
    try:
        if re.search(r"\b(delete|remove|cancel|clear)\b", t):
            offset = 1 if "tomorrow" in t else 0
            if calendar_tool.is_wipe_all_query(t):
                events = calendar_tool.get_events(offset)
                label = "tomorrow" if offset else "today"
                if not events:
                    return f"No events to delete {label}."
                global _pending_confirmation
                _pending_confirmation = {"kind": "calendar_wipe", "offset": offset, "expires": time.time() + 30}
                n = len(events)
                return f"You have {n} event{'s' if n != 1 else ''} {label}. Say 'yes' to delete them all, or 'no' to cancel."
            return calendar_tool.delete_event_by_query(transcript, offset)
        if re.search(r"\b(add|create|schedule|set up|put)\b", t):
            return calendar_tool.parse_and_create(transcript)
        if re.search(r"\b(tomorrow)\b", t):
            return calendar_tool.format_events(calendar_tool.get_events(1), "tomorrow")
        # default to today for any calendar query with no time qualifier
        return calendar_tool.format_events(calendar_tool.get_events(0), "today")
    except calendar_tool.CalendarError as e:
        return str(e)
    except Exception as e:
        return f"Calendar error: {e}"


def handle_tasks_intent(transcript: str) -> str | None:
    if tasks_tool is None:
        return None
    t = transcript.lower().strip().rstrip(".!?")
    task_words = ("task", "tasks", "remind", "reminder", "reminders", "to do", "to-do", "todo")
    if not any(w in t for w in task_words):
        return None
    try:
        if re.search(r"\b(add|create|set|remind)\b", t):
            return tasks_tool.parse_and_create_task(transcript)
        # "I paid the rent", "I did X", "I finished X", "done with X"
        m = re.search(r"\b(?:i\s+(?:paid|did|finished|completed|done with|crossed off)|mark(?:ed)?\s+(?:as\s+)?done)\s+(.+)", t)
        if m:
            return tasks_tool.delete_task_by_title(m.group(1).strip())
        if "tomorrow" in t:
            return tasks_tool.format_tasks(tasks_tool.get_tasks(1), "tomorrow")
        if "all" in t or "everything" in t:
            return tasks_tool.format_tasks(tasks_tool.get_all_tasks(), "in total")
        # date-specific: "any reminders for june 30"
        date_m = re.search(r"for\s+(.+)$", t)
        if date_m:
            from dateutil import parser as dateparser
            from datetime import datetime
            try:
                dt = dateparser.parse(date_m.group(1), default=datetime.now().astimezone())
                offset = (dt.date() - datetime.now().date()).days
                return tasks_tool.format_tasks(tasks_tool.get_tasks(offset), dt.strftime('%A, %B %-d'))
            except Exception:
                pass
        return tasks_tool.format_tasks(tasks_tool.get_tasks(0), "today")
    except tasks_tool.TasksError as e:
        return str(e)
    except Exception as e:
        return f"Tasks error: {e}"


def handle_drive_intent(transcript: str) -> str | None:
    if drive_tool is None:
        return None
    t = transcript.lower().strip().rstrip(".!?")
    if "drive" not in t and "google drive" not in t:
        return None
    try:
        # "list / show my drive files" / "what's on my drive"
        if re.search(r"\b(list|show|what.s on|what is on)\b.*\bdrive\b", t):
            files = drive_tool.list_files()
            return drive_tool.format_file_list(files)
        # "save this / save that to drive"
        if re.search(r"\bsave\s+(this|that)\b", t):
            if not _last_response:
                return "There's nothing to save yet."
            from datetime import datetime as _dt
            fname = "jarvis_response_" + _dt.now().strftime("%Y-%m-%d_%H-%M") + ".txt"
            return drive_tool.upload_text(_last_response, fname)
        # "save a note: ..." / "save note ..."
        note_m = re.search(r"\bsave\s+(?:a\s+)?note[:\s]+(.+)", transcript, re.I)
        if note_m:
            content = note_m.group(1).strip()
            slug = re.sub(r"[^\w\s-]", "", content[:40]).strip().replace(" ", "_")
            from datetime import datetime as _dt
            fname = f"note_{slug}_{_dt.now().strftime('%Y-%m-%d')}.txt"
            return drive_tool.upload_text(content, fname)
        # "read / open [filename] from drive"
        read_m = re.search(r"\b(?:read|open|get|fetch)\s+(.+?)\s+from\s+(?:my\s+)?drive\b", transcript, re.I)
        if read_m:
            return drive_tool.download_text(read_m.group(1).strip())
        # "delete [filename] from drive"
        del_m = re.search(r"\bdelete\s+(.+?)\s+from\s+(?:my\s+)?drive\b", transcript, re.I)
        if del_m:
            return drive_tool.delete_file(del_m.group(1).strip())
    except drive_tool.DriveError as e:
        return str(e)
    except Exception as e:
        return f"Drive error: {e}"
    return None


def handle_gmail_intent(transcript: str) -> str | None:
    if gmail_tool is None:
        return None
    t = transcript.lower().strip().rstrip(".!?")
    email_words = ("email", "emails", "inbox", "unread", "gmail", "mail", "message", "messages")
    compose_words = ("draft", "compose")
    send_words = ("send an email", "send email", "write an email", "write to")
    if not (any(w in t for w in email_words) or
            any(w in t for w in compose_words) or
            any(w in t for w in send_words)):
        return None
    try:
        # "how many unread" / "do I have emails" / "check my inbox" / "any new emails"
        if re.search(r"\b(how many|do i have|any|check|new)\b.*\b(email|inbox|unread|message)\b", t):
            n = gmail_tool.count_unread()
            if n == 0:
                return "Your inbox is clear — no unread emails."
            emails = gmail_tool.get_unread(max_results=5)
            return gmail_tool.format_unread_brief(emails)

        # "summarize / read my emails" / "what are my unread emails"
        if re.search(r"\b(summarize|summary|read|what.s in|what are|tell me about)\b.*\b(email|inbox|unread|message)\b", t):
            emails = gmail_tool.get_unread(max_results=5)
            if not emails:
                return "No unread emails."
            return gmail_answer(emails, transcript)

        # "find emails from X" / "search emails for X"
        search_m = (
            re.search(r"\b(?:find|search|look for)\b.*\bemail[s]?\b.*\bfor\s+(.+)", t) or
            re.search(r"\bemail[s]?\b.*\bfrom\s+([\w]+(?:\s+[\w]+)?)\b", t)
        )
        if search_m:
            query = search_m.group(1).strip()
            emails = gmail_tool.search_emails(query)
            if not emails:
                return f"No emails found matching '{query}'."
            return gmail_answer(emails, transcript)

        # "send an email to X saying Y" (explicit send, no draft keyword)
        if re.search(r"\b(send|write to)\b", t) and not re.search(r"\bdraft\b", t):
            parsed = gmail_tool.parse_compose_command(transcript)
            if not parsed.get("to"):
                return "Who should I send the email to?"
            to = parsed["to"]
            subj = parsed.get("subject", "(no subject)")
            body = parsed.get("body", "")
            global _pending_confirmation
            _pending_confirmation = {
                "kind": "gmail_send",
                "to": to, "subject": subj, "body": body,
                "expires": time.time() + 30,
            }
            return f"Ready to send '{subj}' to {to}. Say 'yes' to send or 'no' to cancel."

        # "draft an email to X about Y" / "compose a message to X"
        if re.search(r"\b(draft|compose)\b", t):
            parsed = gmail_tool.parse_compose_command(transcript)
            if not parsed.get("to"):
                return "Who should I draft the email to?"
            return gmail_tool.create_draft(
                parsed["to"], parsed.get("subject", "(no subject)"), parsed.get("body", "")
            )

    except gmail_tool.GmailError as e:
        return str(e)
    except Exception as e:
        return f"Gmail error: {e}"
    return None


def route_command(transcript: str) -> str | None:
    """Try to handle the utterance as a device/Mac command. Returns a spoken
    confirmation if handled, else None (so it goes to the conversational brain)."""
    spoken = handle_tv_intent(transcript)
    if spoken is not None:
        return spoken

    spoken = handle_calendar_intent(transcript)
    if spoken is not None:
        return spoken

    spoken = handle_tasks_intent(transcript)
    if spoken is not None:
        return spoken

    spoken = handle_drive_intent(transcript)
    if spoken is not None:
        return spoken

    spoken = handle_gmail_intent(transcript)
    if spoken is not None:
        return spoken

    if chat_tool:
        spoken = chat_tool.handle_chat_intent(transcript)
        if spoken is not None:
            return spoken

    if movie_tool:
        spoken = movie_tool.handle_movie_intent(transcript)
        if spoken is not None:
            return spoken

    t = transcript.lower().strip().rstrip(".!?")

    # --- Personality switching ---
    m = re.search(r"\b(?:set|switch|change)\s+(?:(?:the|your)\s+)?personality\s+(?:to|mode)?\s*(\w+)", t)
    if m:
        return set_personality(m.group(1))
    if re.search(r"\bwhat(?:'s| is)(?: (?:the|your))? (?:current )?personality\b", t):
        return f"Current personality is {_active_personality}."

    # --- Capability overview ---
    if re.search(r"\bwhat can you do\b|\bwhat are your (?:skills|capabilities|features|abilities)\b|\bhelp\b.*\bcommands?\b|\bwhat do you (?:support|know how to do)\b", t):
        parts = ["I can"]
        parts.append("play and control Spotify")
        if lg_tv:
            parts.append("control your LG TV")
        if ps5:
            parts.append("control your PS5")
        if calendar_tool:
            parts.append("manage your Google Calendar")
        if tasks_tool:
            parts.append("manage your tasks")
        if youtube_tool:
            parts.append("play YouTube on your TV")
        if notion_tool:
            parts.append("search your Notion notes")
        if gmail_tool:
            parts.append("read, summarize, draft, and send emails")
        if chat_tool:
            parts.append("send and read Google Chat messages")
        if drive_tool:
            parts.append("save and retrieve files on Google Drive")
        if data_tool:
            parts.append("search your local data files")
        if sheets_tool:
            parts.append("log and analyze your expenses, habits, and workouts in Google Sheets")
        if maps_tool:
            parts.append("find nearby places and get travel times via Google Maps")
        parts.append("search the web")
        parts.append("lock your screen")
        parts.append("answer general questions")
        parts.append(f"and switch between personality styles — currently set to {_active_personality}")
        return ", ".join(parts) + "."

    if re.search(r"\b(lock|lock the screen|lock my screen|lock the mac|lock my mac)\b", t):
        lock_screen()
        return "Locking your screen."

    # --- Spotify instant controls (no API round-trip) ---
    _target = ""
    if "alexa" in t or "echo" in t: _target = "alexa"
    elif "tv" in t or "television" in t: _target = "tv"
    elif "laptop" in t or "mac" in t or "computer" in t: _target = "laptop"

    if re.search(r"\b(stop|pause|stop the music|pause the music|stop playing|pause playing)\b", t):
        return spotify_pause(_target)
    if re.search(r"\b(resume|continue|unpause|play again)\b", t) and not re.search(r"\bplay\s+\w", t):
        return spotify_resume(_target)
    if re.search(r"\b(next|skip|next song|next track|skip this)\b", t):
        return spotify_next(_target)
    if re.search(r"\b(previous|prev|go back|last song|last track)\b", t):
        return spotify_prev(_target)
    m = re.search(r"\bvolume\s+(\d+)|\bset\s+(?:spotify\s+)?volume\s+to\s+(\d+)", t)
    if m and not re.search(r"\btv\b", t):
        level = int(m.group(1) or m.group(2))
        return spotify_volume(level, _target)
    if re.search(r"\b(transfer|move|switch)\b.+\b(to|on)\b", t):
        dest = "tv" if "tv" in t else "alexa" if ("alexa" in t or "echo" in t) else "laptop"
        return spotify_transfer(dest)

    text = transcript.strip().rstrip(".!?")
    cal_keywords = ("calendar", "schedule", "meeting", "appointment", "event")
    for pattern, intent in _INTENT_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        target = match.group(1).strip()
        # don't let "play" or "open" hijack calendar sentences
        if any(w in text.lower() for w in cal_keywords):
            continue
        if intent == "open":
            clean_target = re.sub(r"\s+(?:on|in)\s+(?:(?:my|the|a)\s+)?(?:laptop|mac|computer|browser|phone)\b", "", target, flags=re.I).strip()
            if re.search(r"\byoutube\b", clean_target, re.I):
                webbrowser.open("https://www.youtube.com")
                return "Opening YouTube."
            if open_app(clean_target):
                return f"Opening {clean_target}."
            return f"I couldn't find an app called '{clean_target}' on this machine."
        if intent == "run":
            # "run X on youtube" → open in Mac browser
            if youtube_tool and "youtube" in text.lower():
                yt_query = re.sub(r"\bon\s+youtube\b", "", target, flags=re.I).strip()
                try:
                    return youtube_tool.play_video(yt_query)
                except youtube_tool.YouTubeError as e:
                    return str(e)
            if open_app(target):
                return f"Opening {target}."
            return f"I couldn't find an app called '{target}' on this machine."
        if intent == "play":
            # YouTube on TV: "play X on youtube" → launch YouTube app on TV
            if youtube_tool and "youtube" in text.lower():
                yt_query = re.sub(r"\bon\s+youtube\b", "", target, flags=re.I).strip()
                if lg_tv:
                    try:
                        _tv_connect().launch_app("youtube")
                        return f"Opening YouTube on the TV."
                    except Exception:
                        _reset_tv()
                else:
                    try:
                        return youtube_tool.play_video(yt_query)
                    except youtube_tool.YouTubeError as e:
                        return str(e)
            play_spotify(target)
            return f"Playing {target}."
        if intent == "search":
            web_search(target)
            return f"Searching the web for {target}."
    return None


# ----------------------------------------------------------------------------
# Audio capture
# ----------------------------------------------------------------------------

def capture_speech(pa: pyaudio.PyAudio, wait_seconds: float | None = None) -> bytes:
    """
    Record a single spoken utterance: wait for speech to start, then record until
    ~1.5s of silence (or the max length). Returns 16 kHz mono 16-bit PCM.

    wait_seconds=None  → wait forever for speech to begin (used by the wake loop).
    wait_seconds=N     → give up if no speech starts within N seconds (returns b"").
    """
    stream = pa.open(
        rate=SAMPLE_RATE, channels=1, format=pyaudio.paInt16,
        input=True, frames_per_buffer=RECORD_CHUNK,
    )
    frames: list[bytes] = []
    silent_for = 0.0
    started = False
    waited = 0.0
    elapsed = 0.0
    seconds_per_chunk = RECORD_CHUNK / SAMPLE_RATE

    try:
        while True:
            data = stream.read(RECORD_CHUNK, exception_on_overflow=False)
            rms = audioop.rms(data, 2)

            if not started:
                if rms >= SILENCE_THRESHOLD:
                    started = True
                    frames.append(data)
                else:
                    waited += seconds_per_chunk
                    if wait_seconds is not None and waited >= wait_seconds:
                        break
                continue

            frames.append(data)
            elapsed += seconds_per_chunk
            if rms >= SILENCE_THRESHOLD:
                silent_for = 0.0
            else:
                silent_for += seconds_per_chunk
                if silent_for >= SILENCE_DURATION:
                    break
            if elapsed >= MAX_RECORD_SECONDS:
                break
    finally:
        stream.stop_stream()
        stream.close()

    return b"".join(frames) if started else b""


def transcribe(pcm: bytes, whisper: WhisperModel) -> str:
    """Write PCM to a temp WAV and transcribe it with whisper.cpp."""
    if not pcm:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    try:
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm)
        segments = whisper.transcribe(path)
        return " ".join(seg.text.strip() for seg in segments).strip()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# ----------------------------------------------------------------------------
# Wake-word detection: whisper engine
# ----------------------------------------------------------------------------

def _normalize(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


def _wake_index(words: list[str]) -> int:
    """Return the index just after the wake word, or -1 if not present."""
    for i, word in enumerate(words):
        # Loose match: "david", "davide", "davids", or a near homophone "dave".
        if word.startswith(WAKE_WORD) or (WAKE_WORD == "david" and word == "dave"):
            return i + 1
    return -1


def whisper_wake_loop(pa: pyaudio.PyAudio, whisper: WhisperModel) -> tuple[str, bytes]:
    """
    Block until the wake word is heard. Returns (command, pcm) where pcm is the
    full audio chunk including the wake word for speaker verification.
    """
    while True:
        pcm = capture_speech(pa, wait_seconds=None)
        text = transcribe(pcm, whisper)
        if not text:
            continue
        words = _normalize(text)
        idx = _wake_index(words)
        if idx >= 0:
            log("WAKE", f"Heard wake word in: \"{text}\"")
            return " ".join(words[idx:]).strip(), pcm


# ----------------------------------------------------------------------------
# Wake-word detection: Porcupine engine
# ----------------------------------------------------------------------------

def porcupine_wake_loop(porcupine, stream) -> str:
    while True:
        pcm = stream.read(porcupine.frame_length, exception_on_overflow=False)
        frame = struct.unpack_from("h" * porcupine.frame_length, pcm)
        if porcupine.process(frame) >= 0:
            log("WAKE", "Wake word detected")
            return ""  # Porcupine gives no transcript; record the command next


# ----------------------------------------------------------------------------
# Startup checks
# ----------------------------------------------------------------------------

def check_config() -> None:
    missing = []
    if WAKE_ENGINE == "porcupine" and not PICOVOICE_ACCESS_KEY:
        missing.append("PICOVOICE_ACCESS_KEY (required for WAKE_ENGINE=porcupine)")
    if BRAIN == "groq" and not GROQ_API_KEY:
        missing.append("GROQ_API_KEY (required for BRAIN=groq)")
    if BRAIN == "claude" and not ANTHROPIC_API_KEY:
        missing.append("ANTHROPIC_API_KEY (required for BRAIN=claude)")
    if BRAIN == "claude_cli" and not shutil.which(CLAUDE_CLI_BIN):
        missing.append(f"`{CLAUDE_CLI_BIN}` CLI on PATH (required for BRAIN=claude_cli; "
                       "install Claude Code and run `claude` once to log in)")
    if BRAIN == "gemini" and not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY (required for BRAIN=gemini)")
    if VOICE == "elevenlabs" and not ELEVENLABS_API_KEY:
        missing.append("ELEVENLABS_API_KEY (required for VOICE=elevenlabs)")
    if missing:
        log("ERROR", f"Missing required env vars: {', '.join(missing)}")
        log("ERROR", "Set them in a .env file (see README.md). Exiting.")
        sys.exit(1)


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------

def handle_command(command: str, whisper: WhisperModel, pa: pyaudio.PyAudio, pcm: bytes = b"") -> None:
    """Transcribe (if needed), think, speak, and act on one user command."""
    if not command:
        # Wake word only — record the follow-up command.
        log("LISTENING", "(go ahead)")
        pcm = capture_speech(pa, wait_seconds=5.0)
        command = transcribe(pcm, whisper)

    if not is_authorized_speaker(pcm):
        log("VOICE", "Unauthorized speaker — ignoring")
        return

    if not command:
        log("HEARD", "(nothing intelligible)")
        return

    log("HEARD", command)

    global _last_response, _pending_confirmation

    if _pending_confirmation is not None:
        pc = _pending_confirmation
        if time.time() > pc["expires"]:
            _pending_confirmation = None
        else:
            ct = command.lower().strip().rstrip(".!?")
            if re.search(r"\b(yes|yeah|yep|confirm|do it|go ahead)\b", ct):
                _pending_confirmation = None
                reply = None
                if pc["kind"] == "calendar_wipe":
                    try:
                        reply = calendar_tool.delete_events(pc["offset"])
                    except calendar_tool.CalendarError as e:
                        reply = str(e)
                elif pc["kind"] == "gmail_send":
                    try:
                        reply = gmail_tool.send_email(pc["to"], pc["subject"], pc["body"])
                    except Exception as e:
                        reply = f"Couldn't send: {e}"
                if reply is not None:
                    log("JARVIS", reply)
                    _last_response = reply
                    speak(reply)
                    return
            elif re.search(r"\b(no|nope|cancel|never\s*mind|stop)\b", ct):
                _pending_confirmation = None
                reply = "Okay, cancelled."
                log("JARVIS", reply)
                _last_response = reply
                speak(reply)
                return
            else:
                # Not a clear yes/no — drop the pending confirmation, handle as a new command
                _pending_confirmation = None

    # Stage 1: regex fast-path — zero latency, no API call
    action = route_command(command)
    if action is not None:
        log("JARVIS", action)
        _last_response = action
        speak(action)
        return

    # Stage 2: Groq tool router — always runs when a key is available so that
    # action commands are caught even when BRAIN is claude/gemini/ollama.
    context = time_context(command)
    if GROQ_API_KEY:
        result = groq_route(command, extra_context=context)
        if result is not None:
            remember("user", command)
            remember("assistant", result)
            extract_facts_async(command, result)
            log("JARVIS", result)
            _last_response = result
            speak(result)
            return

    # Stage 3: full conversational brain for pure Q&A
    reply = ask_claude(command, extra_context=context)
    log("JARVIS", reply)
    _last_response = reply
    speak(reply)


def reminder_loop() -> None:
    """Background thread: speak upcoming calendar events ~5 minutes before they start."""
    if calendar_tool is None:
        return
    while True:
        try:
            events = calendar_tool.get_events(0) + calendar_tool.get_events(1)
            now = datetime.now().astimezone()
            for e in events:
                event_id = e.get("id", "")
                if not event_id or event_id in _announced_reminders:
                    continue
                start_str = e["start"].get("dateTime")
                if not start_str:
                    continue
                from dateutil import parser as dateparser
                start_dt = dateparser.parse(start_str)
                mins_away = (start_dt - now).total_seconds() / 60
                if 4 <= mins_away <= 6:
                    title = e.get("summary", "an event")
                    msg = f"Heads up — {title} starts in 5 minutes."
                    log("REMINDER", msg)
                    speak(msg)
                    if telegram_tool:
                        telegram_tool.notify(f"⏰ Reminder: {title} starts in 5 minutes.")
                    _announced_reminders.add(event_id)
        except Exception as exc:
            log("WARN", f"Reminder check failed: {exc}")
        time.sleep(300)


def telegram_loop() -> None:
    """Background thread: receive Telegram messages and route them as commands."""
    if telegram_tool is None:
        return
    if not os.getenv("TELEGRAM_BOT_TOKEN"):
        return

    # Parse TELEGRAM_ALLOWED_CHAT_IDS from .env — comma-separated integers.
    # If unset, ALL users can control Jarvis (unsafe; log a warning).
    _raw_ids = os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "").strip()
    allowed_ids: list[int] | None = None
    if _raw_ids:
        try:
            allowed_ids = [int(x.strip()) for x in _raw_ids.split(",") if x.strip()]
        except ValueError:
            log("WARN", "TELEGRAM_ALLOWED_CHAT_IDS contains non-integer values — Telegram disabled")
            return
    else:
        log("WARN", "TELEGRAM_ALLOWED_CHAT_IDS not set — anyone can send commands via Telegram. "
            "Add TELEGRAM_ALLOWED_CHAT_IDS=<your_chat_id> to .env to restrict access.")

    def handle(text: str, chat_id: int) -> None:
        log("TELEGRAM", f"{chat_id}: {text}")

        # Journal commands: /j <entry>, /j, /j search <keyword>
        if journal_tool and text.startswith("/j"):
            body = text[2:].strip()
            if not body:
                action = journal_tool.get_recent(5)
            elif body.lower().startswith("search "):
                action = journal_tool.search_entries(body[7:].strip())
            else:
                action = journal_tool.add_entry(body)
            log("TELEGRAM-REPLY", action)
            try:
                telegram_tool.send_message(chat_id, action)
            except Exception as e:
                log("TELEGRAM-ERR", str(e))
            return

        action = route_command(text)
        if action is None:
            ctx = time_context(text)
            # Inject recent journal context so the AI can reference it
            if journal_tool:
                journal_ctx = journal_tool.get_all_as_context(20)
                if journal_ctx:
                    ctx = f"{journal_ctx}\n\n{ctx}" if ctx else journal_ctx
            if GROQ_API_KEY:
                action = groq_route(text, extra_context=ctx)
            if action is None:
                action = ask_claude(text, extra_context=ctx)
        if action:
            remember("user", text)
            remember("assistant", action)
            log("TELEGRAM-REPLY", action)
            try:
                telegram_tool.send_message(chat_id, action)
            except Exception as e:
                log("TELEGRAM-ERR", str(e))

    log("TELEGRAM", "Listening for commands via Telegram bot")
    telegram_tool.listen(handle, allowed_chat_ids=allowed_ids)


def chat_pubsub_loop() -> None:
    """Background thread: receive Google Chat commands via Pub/Sub in real time."""
    if chat_tool is None:
        return

    def handle(text: str, space_name: str) -> None:
        log("CHAT-CMD", f"{space_name}: {text}")
        action = route_command(text)
        if action is None:
            ctx = time_context(text)
            if GROQ_API_KEY:
                action = groq_route(text, extra_context=ctx)
            if action is None:
                action = ask_claude(text, extra_context=ctx)
        if action:
            remember("user", text)
            remember("assistant", action)
            log("CHAT-REPLY", action)
            try:
                chat_tool.send_to_space(space_name, action)
            except Exception as e:
                log("CHAT-ERR", f"Could not send reply: {e}")

    log("CHAT", "Listening for commands via Pub/Sub")
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "")
    subscription_id = os.getenv("GOOGLE_CHAT_PUBSUB_SUBSCRIPTION", "")
    if not project_id or not subscription_id:
        log("CHAT-ERR", "GOOGLE_CLOUD_PROJECT or GOOGLE_CHAT_PUBSUB_SUBSCRIPTION not set in .env — Pub/Sub disabled")
        return
    try:
        chat_tool.listen_pubsub(handle, project_id, subscription_id)
    except Exception as e:
        log("CHAT-ERR", f"Pub/Sub listener failed: {e}")


def main() -> None:
    global _active_personality
    check_config()
    load_conversation()

    # Restore saved settings (personality, etc.)
    settings = load_settings()
    saved_personality = settings.get("personality", PERSONALITY)
    if saved_personality in PERSONALITY_STYLES:
        _active_personality = saved_personality
    log("BOOT", f"Personality: {_active_personality}")

    log("BOOT", f"Wake engine: {WAKE_ENGINE} | Brain: {BRAIN} | Voice: {VOICE}")

    log("BOOT", f"Loading whisper.cpp model '{WHISPER_MODEL}'...")
    whisper = WhisperModel(WHISPER_MODEL, print_progress=False, print_realtime=False)

    pa = pyaudio.PyAudio()

    porcupine = None
    porc_stream = None
    if WAKE_ENGINE == "porcupine":
        import pvporcupine
        if PORCUPINE_KEYWORD_PATH:
            porcupine = pvporcupine.create(
                access_key=PICOVOICE_ACCESS_KEY, keyword_paths=[PORCUPINE_KEYWORD_PATH])
        else:
            porcupine = pvporcupine.create(
                access_key=PICOVOICE_ACCESS_KEY, keywords=[PORCUPINE_KEYWORD])
        porc_stream = pa.open(
            rate=porcupine.sample_rate, channels=1, format=pyaudio.paInt16,
            input=True, frames_per_buffer=porcupine.frame_length)
        wake_name = PORCUPINE_KEYWORD if not PORCUPINE_KEYWORD_PATH else "(custom)"
    else:
        wake_name = WAKE_WORD

    log("BOOT", f"Ready. Say '{wake_name}' to wake me.")

    threading.Thread(target=reminder_loop, daemon=True).start()
    threading.Thread(target=chat_pubsub_loop, daemon=True).start()
    threading.Thread(target=telegram_loop, daemon=True).start()

    if google_assistant_tool:
        def _ga_webhook_handler(command: str) -> str:
            log("GA-WEBHOOK", command)
            action = route_command(command)
            if action is not None:
                speak(action)
                return action
            if GROQ_API_KEY:
                result = groq_route(command)
                if result is not None:
                    speak(result)
                    return result
            reply = ask_claude(command)
            speak(reply)
            return reply
        try:
            google_assistant_tool.start(_ga_webhook_handler)
            log("BOOT", f"Google Assistant webhook bridge active on :{google_assistant_tool.GA_WEBHOOK_PORT}")
        except google_assistant_tool.WebhookError as e:
            log("BOOT", f"GA webhook skipped: {e}")

    try:
        while True:
            log("LISTENING")
            try:
                if WAKE_ENGINE == "porcupine":
                    command = porcupine_wake_loop(porcupine, porc_stream)
                    porc_stream.stop_stream()  # release mic for command capture
                    try:
                        handle_command(command, whisper, pa)
                    finally:
                        porc_stream.start_stream()
                else:
                    command, pcm = whisper_wake_loop(pa, whisper)
                    handle_command(command, whisper, pa, pcm)
            except Exception as exc:
                log("ERROR", str(exc))
                speak("Sorry, I ran into an issue.")
    except KeyboardInterrupt:
        log("SHUTDOWN", "Goodbye.")
    finally:
        if porc_stream is not None:
            porc_stream.close()
        pa.terminate()
        if porcupine is not None:
            porcupine.delete()


if __name__ == "__main__":
    main()
