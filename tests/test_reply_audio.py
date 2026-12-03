"""Regression tests for complete satellite speech playback."""

import io
import struct
from unittest.mock import Mock
import wave

import numpy as np
import pytest

import reply_audio
import utils


@pytest.fixture
def pcm_reply():
    """An ordinary WAV and the equivalent Wyoming streaming response."""
    samples = np.arange(3200, dtype="<i2")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(samples.tobytes())
    wav = stream.getvalue()
    streaming = bytearray(wav)
    struct.pack_into("<I", streaming, 4, 36)
    struct.pack_into("<I", streaming, 40, 0)
    return samples, wav, bytes(streaming)


def test_streaming_wav_keeps_the_last_samples(pcm_reply):
    """A placeholder frame count must not remove the final syllable."""
    samples, wav, streaming = pcm_reply
    for payload in (wav, streaming):
        waveform, rate = reply_audio.decode_wav(payload)
        assert rate == 16000
        np.testing.assert_allclose(waveform, samples / 32768)


def test_download_stays_on_configured_home_assistant(monkeypatch, pcm_reply):
    """Fetch the relative TTS path without following an alternate origin."""
    _, _, streaming = pcm_reply
    post = Mock()
    post.return_value.json.return_value = {
        "path": "/api/tts_proxy/example",
        "url": "http://other.invalid/unused",
    }
    get = Mock()
    get.return_value.content = streaming
    monkeypatch.setattr(reply_audio.requests, "post", post)
    monkeypatch.setattr(reply_audio.requests, "get", get)

    reply_audio.fetch_wav(
        "http://ha.invalid:8123", "sample-token", "tts.piper", "en_US", "voice", "Test"
    )
    assert post.call_args.kwargs["json"]["options"]["preferred_format"] == "wav"
    assert post.call_args.kwargs["allow_redirects"] is False
    get.assert_called_once_with(
        "http://ha.invalid:8123/api/tts_proxy/example",
        timeout=(3, 12),
        allow_redirects=False,
    )


@pytest.mark.parametrize(
    ("host", "expected_url"),
    [
        ("192.168.0.20:8123", "http://192.168.0.20:8123"),
        ("ha.example.com", "https://ha.example.com"),
        ("http://homeassistant.local:8123", "http://homeassistant.local:8123"),
    ],
)
def test_completion_waits_for_audio_and_padding(monkeypatch, pcm_reply, host, expected_url):
    """Queue the original PCM and the trailing silence before reporting completion."""
    samples, _, streaming = pcm_reply
    outcomes = []
    play = Mock()
    settings = {
        "HA_REPLY_TTS_ENGINE": "tts.piper",
        "HA_OUTPUT_SAMPLE_RATE": 16000,
    }
    monkeypatch.setattr(utils, "get_env", lambda key, default=None, *_: settings.get(key, default))
    fetch_wav = Mock(return_value=reply_audio.decode_wav(streaming))
    monkeypatch.setattr(reply_audio, "fetch_wav", fetch_wav)
    monkeypatch.setattr(utils.sd, "play", play)
    monkeypatch.setattr(utils.sd, "wait", lambda: outcomes.append("audio drained"))

    assert utils.play_audio_from_url(
        "http://ha.invalid:8123/api/tts_proxy/original",
        host,
        reply_text="Test",
        done_callback=lambda: outcomes.append("callback"),
    )
    assert fetch_wav.call_args.args[0] == expected_url
    waveform, rate = play.call_args.args
    assert len(waveform) == len(samples) + round(rate * 0.350)
    np.testing.assert_allclose(waveform[: len(samples)], samples / 32768)
    assert np.all(waveform[len(samples) :] == 0)
    assert outcomes == ["audio drained", "callback"]
