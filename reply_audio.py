"""Read PCM replies from the Home Assistant TTS API."""

import io
import re
import struct
import wave

import numpy as np
import requests


def decode_wav(content: bytes):
    """Decode PCM, including Wyoming's zero-length streaming WAV header."""
    with wave.open(io.BytesIO(content), "rb") as reader:
        sample_rate = reader.getframerate()
        channels = reader.getnchannels()
        if reader.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM in the TTS reply")
        audio = reader.readframes(reader.getnframes())

    if not audio:
        # Wyoming writes a WAV header before the final frame count is known.
        offset = 12
        while offset + 8 <= len(content):
            chunk, size = struct.unpack_from("<4sI", content, offset)
            offset += 8
            if chunk == b"data" and size == 0:
                audio = content[offset:]
                break
            offset += size + size % 2

    if not audio or len(audio) % (2 * channels):
        raise ValueError("Empty or incomplete PCM reply")
    samples = np.frombuffer(audio, "<i2").reshape(-1, channels)
    return samples.astype(np.float32).mean(axis=1) / 32768.0, sample_rate


def fetch_wav(base_url: str, token: str, engine: str, language: str, voice: str, text: str):
    """Synthesize a reply via the configured HA instance and read its WAV."""
    url = base_url.rstrip("/")
    prepared = requests.post(
        url + "/api/tts_get_url",
        headers={"Authorization": "Bearer " + token},
        json={
            "engine_id": engine,
            "message": text,
            "language": language,
            "options": {"voice": voice, "preferred_format": "wav"},
            "cache": False,
        },
        timeout=(3, 10),
        allow_redirects=False,
    )
    prepared.raise_for_status()
    path = prepared.json().get("path", "")
    if not re.fullmatch(r"/api/tts_proxy/[\w.-]+", path):
        raise ValueError("Unexpected TTS reply path")

    audio = requests.get(url + path, timeout=(3, 12), allow_redirects=False)
    audio.raise_for_status()
    return decode_wav(audio.content)
