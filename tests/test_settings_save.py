"""Saving UI settings preserves local Home Assistant overrides."""

import pytest

import flet_settings
import utils


def test_save_keeps_settings_not_in_the_dialog(tmp_path, monkeypatch):
    """Preserve WAV settings, the satellite identity and existing comments."""
    path = tmp_path / ".env"
    path.write_text(
        "# Setup\n"
        "HA_HOST=old.invalid\n"
        "HA_PIPELINE_ID=old-choice\n"
        "# Reply output\n"
        "HA_REPLY_TTS_ENGINE=tts.piper\n"
        "HA_REPLY_TTS_VOICE=example-voice\n"
        "DEVICE_MAC=02:00:00:00:00:01\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(flet_settings, "__file__", str(tmp_path / "flet_settings.py"))

    result = flet_settings.FletSettingsApp()._save_env_file(
        {"HA_HOST": "new.invalid", "HA_PIPELINE_ID": "", "DEBUG": "true"}
    )

    assert result["success"]
    assert path.read_text(encoding="utf-8") == (
        "# Setup\n"
        "HA_HOST=new.invalid\n"
        "HA_PIPELINE_ID=\n"
        "# Reply output\n"
        "HA_REPLY_TTS_ENGINE=tts.piper\n"
        "HA_REPLY_TTS_VOICE=example-voice\n"
        "DEVICE_MAC=02:00:00:00:00:01\n"
        "DEBUG=true\n"
    )


def test_failed_replace_leaves_existing_settings(tmp_path, monkeypatch):
    """Avoid losing user settings if the updated file cannot be installed."""
    path = tmp_path / ".env"
    path.write_text("DEBUG=false\n", encoding="utf-8")

    def fail_replace(*_args):
        raise PermissionError("Can't replace the settings file")

    monkeypatch.setattr(type(path), "replace", fail_replace)
    with pytest.raises(PermissionError):
        utils.save_env_settings(path, {"DEBUG": "true"})
    assert path.read_text(encoding="utf-8") == "DEBUG=false\n"
    assert list(tmp_path.iterdir()) == [path]
