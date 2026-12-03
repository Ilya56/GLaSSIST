"""Tests for the ESPHome indicator and audio playback notifications."""

import asyncio
import json
from unittest.mock import Mock, call

import numpy as np
import pytest
import websockets
from aioesphomeapi.api_pb2 import VoiceAssistantConfigurationRequest
from aioesphomeapi.model import VoiceAssistantEventType as Event

import utils
from animation_server import AnimationServer
from satellite_protocol import SatelliteServer


def test_websocket_indicator_snapshot_and_updates():
    """Deliver the current phase to a client and then send one-shot cues."""
    async def run():
        overlay = AnimationServer()
        overlay.loop = asyncio.get_running_loop()
        overlay.show_indicator("idle")
        async with websockets.serve(overlay._handle_client, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as client:
                assert json.loads(await client.recv())["type"] == "state_change"
                snapshot = json.loads(await asyncio.wait_for(client.recv(), 2))
                assert snapshot == {"type": "status_indicator", "phase": "idle"}
                overlay.show_indicator("idle", "wake")
                overlay.show_indicator("listening")
                wake = json.loads(await asyncio.wait_for(client.recv(), 2))
                listening = json.loads(await asyncio.wait_for(client.recv(), 2))
                assert wake == {"type": "status_indicator", "phase": "idle", "cue": "wake"}
                assert listening == {"type": "status_indicator", "phase": "listening"}

    asyncio.run(run())


def test_indicator_follows_wake_reply_and_follow_up(monkeypatch):
    """Follow actual playback and return to listening without a second wake cue."""
    monkeypatch.setattr(utils, "play_feedback_sound", Mock())
    overlay = Mock()
    playback = Mock()
    satellite = SatelliteServer("Test satellite", overlay, playback, Mock())

    async def run():
        protocol = satellite._make_protocol()
        protocol.connection_made(Mock())
        list(protocol.handle_message(VoiceAssistantConfigurationRequest()))
        satellite.wakeup()
        protocol._handle_voice_event(Event.VOICE_ASSISTANT_RUN_START, {})
        protocol._handle_voice_event(Event.VOICE_ASSISTANT_STT_VAD_END, {})
        protocol._handle_voice_event(Event.VOICE_ASSISTANT_STT_END, {})
        protocol._handle_voice_event(
            Event.VOICE_ASSISTANT_INTENT_END, {"continue_conversation": "1"}
        )
        protocol._handle_voice_event(Event.VOICE_ASSISTANT_TTS_END, {"url": "/reply.wav"})
        protocol._handle_voice_event(Event.VOICE_ASSISTANT_RUN_END, {})
        assert call("speaking", None) not in overlay.show_indicator.call_args_list
        playback.call_args.kwargs["playback_status"]("started")
        await asyncio.sleep(0)
        assert overlay.show_indicator.call_args == call("speaking", None)
        playback.call_args.kwargs["done_callback"]()
        await asyncio.sleep(0)
        assert overlay.show_indicator.call_args_list == [
            call("idle", None),
            call("idle", cue="wake"),
            call("listening", None),
            call("listening", None),
            call("processing", None),
            call("speaking", None),
            call("idle", None),
            call("listening", None),
        ]

    asyncio.run(run())


def test_indicator_reports_disconnect_and_offline_wake(monkeypatch):
    """Report loss of the Assist connection and keep local wake detection visible."""
    monkeypatch.setattr(utils, "play_feedback_sound", Mock())
    overlay = Mock()
    satellite = SatelliteServer("Test satellite", overlay, Mock(), Mock())
    protocol = satellite._make_protocol()
    protocol.connection_made(Mock())
    list(protocol.handle_message(VoiceAssistantConfigurationRequest()))
    protocol.connection_lost(None)
    satellite.wakeup()
    assert overlay.show_indicator.call_args_list == [
        call("idle", None),
        call("offline", "error"),
        call("offline", cue="wake"),
        call("offline", cue="error"),
    ]


@pytest.mark.parametrize("with_fft", [False, True])
def test_audio_start_and_completion_order(monkeypatch, tmp_path, with_fft):
    """Place the start cue after output opens and finish after waiting for audio."""
    events = []
    monkeypatch.setattr(utils.sf, "read", lambda _: (np.zeros(64), 16000))
    monkeypatch.setattr(utils, "get_output_device_index", lambda: None)
    monkeypatch.setattr(utils, "get_output_sample_rate", lambda: None)
    monkeypatch.setattr(utils.sd, "play", lambda *args, **kwargs: events.append("play"))
    monkeypatch.setattr(utils.sd, "wait", lambda: events.append("wait"))
    assert utils.play_audio_from_url(
        str(tmp_path / "reply.wav"),
        "",
        Mock() if with_fft else None,
        done_callback=lambda: events.append("done"),
        playback_status=events.append,
    )
    assert events == ["play", "started", "wait", "done"]


def test_audio_download_error_notifies_and_completes(monkeypatch):
    """Flash on a bad TTS response and release the pipeline completion callback."""
    monkeypatch.setattr(utils.requests, "get", lambda *args, **kwargs: Mock(status_code=404))
    events = []
    assert not utils.play_audio_from_url(
        "http://localhost/reply.wav",
        "",
        done_callback=lambda: events.append("done"),
        playback_status=events.append,
    )
    assert events == ["error", "done"]
