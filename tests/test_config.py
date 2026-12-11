"""Config loading + personality loading."""

import pytest
import yaml

from shikigami.config import REPO_ROOT, load_config
from shikigami.personality.loader import load_personality


def test_load_default_config(monkeypatch):
    monkeypatch.delenv("SHIKIGAMI_BACKEND", raising=False)
    cfg = load_config()
    assert cfg.backend == "picrawler"
    assert cfg.llm.model
    assert cfg.llm.max_tokens >= 1024  # hidden reasoning tokens count against the cap
    assert cfg.sim.input == "mic"
    assert cfg.reflexes.hz >= 20
    assert cfg.tts.provider == "openai"
    assert cfg.tts.model == "openai/gpt-4o-mini-tts"
    assert cfg.stt.model == "mistral/voxtral-small-transcribe-3-0"
    assert cfg.tts.base_url == "https://router.eu.requesty.ai/v1"
    assert cfg.voice.barge_in is True
    assert cfg.voice.interrupt_while_moving is False
    assert cfg.voice.smart_turn is False
    assert cfg.voice.echo_guard is True
    assert cfg.voice.echo_tail_secs == 0.3
    assert cfg.voice.transport == "sounddevice"
    assert cfg.gil_switch_ms <= 1.0  # 5 ms (Python's default) made servo frames 37 ms


def test_env_overrides_backend(monkeypatch):
    monkeypatch.setenv("SHIKIGAMI_BACKEND", "sim")
    assert load_config().backend == "sim"


def test_body_controller_can_be_switched_per_run(monkeypatch):
    monkeypatch.delenv("SHIKIGAMI_BODY", raising=False)
    pi = REPO_ROOT / "config" / "pi.yaml"
    assert load_config().body.enabled  # sim
    assert load_config(pi).body.enabled  # robot
    monkeypatch.setenv("SHIKIGAMI_BODY", "0")  # one run with V1 behaviour
    assert not load_config(pi).body.enabled


def test_env_overrides_llm(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://jesktop:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("SHIKIGAMI_API_KEY", "sk-test")
    cfg = load_config()
    assert cfg.llm.base_url == "http://jesktop:11434/v1"
    assert cfg.llm.model == "qwen2.5:7b"
    assert cfg.llm.api_key == "sk-test"
    # stt falls back to the llm base url; tts has its own own Requesty default
    assert cfg.stt.base_url == "http://jesktop:11434/v1"
    assert cfg.tts.base_url == "https://router.eu.requesty.ai/v1"


def test_voice_env_overrides(monkeypatch):
    monkeypatch.setenv("VOICE_BARGE_IN", "false")
    monkeypatch.setenv("VOICE_INTERRUPT_WHILE_MOVING", "yes")
    monkeypatch.setenv("VOICE_SMART_TURN", "0")
    monkeypatch.setenv("VOICE_ECHO_GUARD", "false")
    monkeypatch.setenv("VOICE_ECHO_TAIL_SECS", "0.5")
    monkeypatch.setenv("SHIKIGAMI_VOICE_TRANSPORT", "fake")
    cfg = load_config()
    assert cfg.voice.barge_in is False
    assert cfg.voice.interrupt_while_moving is True
    assert cfg.voice.smart_turn is False
    assert cfg.voice.echo_guard is False
    assert cfg.voice.echo_tail_secs == 0.5
    assert cfg.voice.transport == "fake"


def test_custom_config_merges_over_default(tmp_path, monkeypatch):
    monkeypatch.delenv("SHIKIGAMI_BACKEND", raising=False)
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(yaml.safe_dump({"backend": "sim", "sim": {"window": False}}))
    cfg = load_config(overlay)
    assert cfg.backend == "sim"  # overlay wins
    assert cfg.sim.window is False
    assert cfg.tts.provider == "openai"  # the rest comes from default.yaml
    assert cfg.perception.detect_hz == load_config().perception.detect_hz


def test_pi_overlay_is_headless(monkeypatch):
    monkeypatch.delenv("SHIKIGAMI_BACKEND", raising=False)
    cfg = load_config(REPO_ROOT / "config" / "pi.yaml")
    assert cfg.backend == "picrawler"
    assert cfg.sim.window is False
    assert cfg.sim.camera_preview is False
    assert cfg.perception.track_faces is True  # camera stays on without a display


def test_personality_loads():
    p = load_personality(REPO_ROOT / "config" / "personality.yaml")
    assert p.name == "Kogane"
    assert p.character
    assert p.language == "German"  # keep in sync with the TTS voice
    assert len(p.rules) >= 3


def test_stt_elevenlabs_provider(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el-key")
    monkeypatch.setenv("STT_MODEL", "mistral/voxtral-small-transcribe-3-0")
    monkeypatch.setenv("STT_BASE_URL", "")
    cfg = load_config()
    assert cfg.stt.provider == "elevenlabs"
    assert cfg.stt.api_key == "el-key"
    assert cfg.stt.model == "scribe_v3_live"  # an OpenAI-side model id is not carried over
    assert cfg.stt.base_url == ""  # never the LLM router


def test_stt_provider_rejects_unknown(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "deepgram")
    with pytest.raises(ValueError):
        load_config()
