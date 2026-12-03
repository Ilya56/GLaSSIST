"""Regression tests for playback of Home Assistant's streamed MP3 responses."""

import tempfile
from pathlib import Path
from unittest.mock import Mock

import audioread
import numpy as np

import utils


def test_downloaded_vbr_mp3_plays_its_complete_tail(monkeypatch, tmp_path):
    """Play all MP3 frames even when the stream has no Xing frame count."""
    # FFmpeg pipe output from a stereo test signal: brief noise, then tones.
    # It contains 33 MPEG frames of 576 samples at 22,050 Hz.
    fixture = Path(__file__).with_name("fixtures") / "vbr-without-xing.mp3"
    response = Mock(status_code=200, content=fixture.read_bytes())
    done = Mock()
    audio_open = Mock(side_effect=RuntimeError("No system decoder"))
    play = Mock()
    wait = Mock()

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(utils.requests, "get", Mock(return_value=response))
    monkeypatch.setattr(audioread, "audio_open", audio_open)
    monkeypatch.setattr(utils, "get_output_device_index", lambda: None)
    monkeypatch.setattr(utils, "get_output_sample_rate", lambda: None)
    monkeypatch.setattr(utils.sd, "play", play)
    monkeypatch.setattr(utils.sd, "wait", wait)

    played = utils.play_audio_from_url(
        "http://192.0.2.2:8123/api/tts_proxy/test.mp3",
        "192.0.2.2:8123",
        done_callback=done,
    )

    assert played is True
    samples, rate = play.call_args.args
    assert rate == 22050
    assert samples.shape == (33 * 576, 2)
    assert samples.dtype == np.float32
    assert np.max(np.abs(samples[-1200:-600]), axis=0).min() > 0.03
    wait.assert_called_once_with()
    done.assert_called_once_with()
