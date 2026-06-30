# Jarvis 🤖 — a local voice assistant for macOS (Apple Silicon)

An Iron-Man-style, always-listening voice assistant that runs on your Mac.

**Wake word** (whisper, free) → **record until silence** (PyAudio) → **transcribe locally**
(whisper.cpp) → **think** (Groq `llama-3.3-70b`) → **act** (open apps, play music,
Spotify, LG TV, PS5, Google Calendar, Tasks, YouTube) → **speak** (ElevenLabs, deep British voice).

An **offline mode** swaps Groq → Ollama (`llama3`) and ElevenLabs → the built-in
macOS `say` command, so it works with zero cloud calls.

---

## 1. System dependencies (Homebrew)

```bash
# PortAudio is required to build/run PyAudio
brew install portaudio

# Required for offline mode only (local LLM)
brew install ollama
ollama pull llama3
```

> whisper.cpp itself is bundled by the `pywhispercpp` wheel — no separate brew install needed.
> The Metal-accelerated build runs fast on M3.

## 2. Python setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `pip install pyaudio` fails to find PortAudio, point it at the Homebrew prefix:

```bash
export CFLAGS="-I$(brew --prefix portaudio)/include"
export LDFLAGS="-L$(brew --prefix portaudio)/lib"
pip install --no-cache-dir pyaudio
```

## 3. API keys (`.env`)

Create a `.env` file next to `jarvis.py`:

```dotenv
# Required (defaults: Groq brain + ElevenLabs voice)
GROQ_API_KEY=gsk_...
ELEVENLABS_API_KEY=...
ELEVENLABS_VOICE_ID=JBFqnCBsd6RMkjVDRZzb   # "George" — deep, calm British male

# Wake word (whisper engine, free — default "david")
WAKE_WORD=david
WHISPER_MODEL=base.en       # try tiny.en for speed, small.en for accuracy

# Optional brain overrides
BRAIN=groq                  # groq | claude | gemini | ollama
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=...

# Optional: Picovoice Porcupine wake engine (needs account)
# WAKE_ENGINE=porcupine
# PICOVOICE_ACCESS_KEY=...
# PORCUPINE_KEYWORD_PATH=/path/to/custom.ppn

# Offline mode: Ollama brain + macOS say (no API keys needed)
# OFFLINE_MODE=true
```

Where to get the keys:
- **Groq** — <https://console.groq.com> → API Keys (free tier available)
- **ElevenLabs** — <https://elevenlabs.io> → Profile → API key. Browse voices to pick a
  deep British male and copy its Voice ID (the default `JBFqnCBsd6RMkjVDRZzb` is "George").
- **Anthropic** — <https://console.anthropic.com> → API Keys (optional, if using `BRAIN=claude`)
- **Picovoice (Porcupine)** — <https://console.picovoice.ai> → free AccessKey (optional)

## 4. Wake-word setup

Porcupine ships a **built-in `jarvis` keyword**, so no `.ppn` file is required — it works
out of the box. To use a custom wake phrase (e.g. "hey jarvis"), train one in the
[Picovoice Console](https://console.picovoice.ai/ppn), download the macOS `.ppn`, and set
`PORCUPINE_KEYWORD_PATH` in `.env`.

## 5. Permissions

On first run, macOS will prompt for **Microphone** access (and possibly **Automation** so
AppleScript can control Spotify). Grant both in
*System Settings → Privacy & Security*. Run from a terminal app you've allowed mic access for.

## 6. Run

```bash
source .venv/bin/activate
python jarvis.py
```

Say your wake word (default: **"David"**), wait for the `[WAKE]` log, then speak. Stop with `Ctrl-C`.

```
[BOOT] Ready. Say 'david' to wake me.
[LISTENING]
[WAKE] Heard wake word in: "david what time is it"
[HEARD] what time is it
[JARVIS] It's 3:42 in the afternoon.
```

---

## Voice commands

| Say…                         | What happens                                  |
|------------------------------|-----------------------------------------------|
| "open Safari"                | Launches the app via `open -a`                |
| "play Daft Punk"             | Opens Spotify, searches, and starts playback  |
| "search for the weather"     | Opens a Google search in your browser         |
| "what time is it" / "what's the date" | Current time/date is injected into context |
| anything else                | Conversational reply from Jarvis              |

Jarvis remembers the **last 10 exchanges** for context.

## Tuning

- **Silence too eager / too slow?** Adjust `SILENCE_THRESHOLD` (RMS) and `SILENCE_DURATION`
  in `jarvis.py` or via the `SILENCE_THRESHOLD` env var.
- **Transcription slow?** Use `WHISPER_MODEL=tiny.en`. **Inaccurate?** Use `small.en`.

## Offline mode

```dotenv
OFFLINE_MODE=true
```

Start Ollama (`ollama serve`) and run as usual. No Anthropic/ElevenLabs keys needed —
only `PICOVOICE_ACCESS_KEY` is still required for the wake word.
