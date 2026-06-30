#!/usr/bin/env python3
"""
Voice enrollment for Jarvis — record your voice and save a voiceprint.

Run once:
    python enroll.py

Speak naturally for ~10 seconds when prompted.
Saves your voiceprint to voice_profile.npy.
"""
import sys
import wave
import tempfile
import numpy as np
import pyaudio
from resemblyzer import VoiceEncoder, preprocess_wav
from pathlib import Path

SAMPLE_RATE = 16000
RECORD_CHUNK = 512
PROFILE_PATH = Path(__file__).parent / "voice_profile.npy"
RECORD_SECONDS = 10


def record(seconds: int) -> bytes:
    pa = pyaudio.PyAudio()
    stream = pa.open(rate=SAMPLE_RATE, channels=1, format=pyaudio.paInt16,
                     input=True, frames_per_buffer=RECORD_CHUNK)
    frames = []
    total = int(SAMPLE_RATE / RECORD_CHUNK * seconds)
    for i in range(total):
        frames.append(stream.read(RECORD_CHUNK, exception_on_overflow=False))
        remaining = seconds - int(i * RECORD_CHUNK / SAMPLE_RATE)
        print(f"\r  Recording... {remaining}s remaining  ", end="", flush=True)
    print()
    stream.stop_stream()
    stream.close()
    pa.terminate()
    return b"".join(frames)


def pcm_to_wav(pcm: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return path


def main():
    print("=== Jarvis Voice Enrollment ===")
    print(f"Speak naturally for {RECORD_SECONDS} seconds.")
    print("Say anything — read something, talk about your day, count numbers.")
    input("Press Enter when ready...")

    pcm = record(RECORD_SECONDS)
    print("Processing voiceprint...")

    wav_path = pcm_to_wav(pcm)
    wav = preprocess_wav(wav_path)
    encoder = VoiceEncoder()
    embed = encoder.embed_utterance(wav)
    np.save(str(PROFILE_PATH), embed)

    print(f"✅ Voiceprint saved to {PROFILE_PATH.name}")
    print("Jarvis will now only respond to your voice.")


if __name__ == "__main__":
    main()
