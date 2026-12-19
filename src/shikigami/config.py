"""Configuration loading: config/default.yaml + personality path + .env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"
ELEVENLABS_STT_MODEL = "scribe_v3_live"
ELEVENLABS_STT_FILE_MODEL = "scribe_v2"  # stt.streaming: false (one upload per turn)
ELEVENLABS_TTS_MODEL = "eleven_flash_v2_5"  # lowest-latency ElevenLabs model, speaks German
ELEVENLABS_TTS_VOICE = "EXAVITQu4vr4xnSDxMaL"  # premade "Sarah"; override with ELEVENLABS_VOICE_ID


class LLMConfig(BaseModel):
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 1536  # hidden reasoning tokens count against this too
    timeout_s: float = 30.0
    mock: bool = False  # canned reply, no network (dev/tests)


STTProvider = Literal["openai", "elevenlabs"]


class STTConfig(BaseModel):
    provider: STTProvider = "openai"  # openai = /audio/transcriptions; elevenlabs = Scribe realtime
    base_url: str = ""  # openai: falls back to llm.base_url; elevenlabs: websocket host
    api_key: str = ""
    model: str = "whisper-1"
    language: str = ""  # optional ISO-639-1 or name (German/de); empty = auto-detect
    timeout_s: float = 30.0
    enabled: bool = True
    # elevenlabs only. true = Scribe realtime (websocket, text while you speak);
    # false = upload each turn when it ends (scribe_v2): a little slower, but on the
    # robot's noisy mic it got clearly more sentences right.
    streaming: bool = True
    keyterms: list[str] = Field(default_factory=list)  # elevenlabs: words to favour (names)


TTSProvider = Literal["openai", "elevenlabs", "piper", "piper-http", "none"]
VoiceTransport = Literal["sounddevice", "fake"]


class VoiceConfig(BaseModel):
    barge_in: bool = True
    interrupt_while_moving: bool = False
    smart_turn: bool = False
    vad_confidence: float = 0.7
    # Silero stop. Each stop also cuts the speech-to-text segment (uploaded or committed
    # alone), so 0.2 s split sentences at every short pause. See config/default.yaml.
    vad_stop_secs: float = 0.6
    echo_guard: bool = True  # close the mic while the speaker is audible
    echo_tail_secs: float = 0.3  # plus device latency
    transport: VoiceTransport = "sounddevice"
    ready_chime: bool = True  # a short chime once the robot is up and listening
    # Save every heard turn as a WAV (what the STT got), for judging the mic; "" = off.
    # Relative paths are under the repo root. Keeps the newest 200 files.
    turn_audio_dir: str = ""


class TTSConfig(BaseModel):
    provider: TTSProvider = "piper-http"
    base_url: str = ""  # falls back to llm.base_url
    api_key: str = ""
    model: str = "gpt-4o-mini-tts"
    voice: str = "alloy"
    instructions: str = ""  # gpt-4o-mini-tts speaking style; empty = not sent
    speed: float | None = None  # 0.25..4.0; None = model default
    # elevenlabs only: high stability = same delivery every sentence (less expressive)
    stability: float | None = None  # 0.0..1.0; None = voice default
    similarity_boost: float | None = None  # 0.0..1.0; how closely to match the voice
    piper_voice: str = ""
    response_format: Literal["wav"] = "wav"  # sounddevice cannot decode mp3/opus
    timeout_s: float = 30.0
    enabled: bool = True


class SimConfig(BaseModel):
    window: bool = True
    camera_preview: bool = True
    camera_index: int = 0
    fake_touch_prob: float = 0.0  # per tick
    fake_sound_prob: float = 0.0  # per tick
    vad_threshold: float = 40.0  # min speech RMS (int16), raised above the noise floor
    vad_silence_s: float = 0.2  # after the VAD stop; turn ends after both (0.8 s)
    vad_listen_s: float = 3.0  # give up waiting for speech after this long
    mic_device: int | None = None
    speaker_device: int | None = None  # null = prefer MacBook speakers over external DACs
    speaker_volume: float = 1.0  # 0..1; lower draws less amp current on the Pi
    mic_gain: float = 8.0  # MacBook mics peak around 200
    mic_highpass_hz: float = 100.0  # cuts servo rumble below speech; 0 = off
    sample_rate: int = 16000  # STT rate; capture uses the device rate
    input: str = "mic"  # text | mic


class CameraConfig(BaseModel):
    backend: str = "auto"  # auto | picamera2 | webcam | file
    file: str = ""  # video file or image folder, looped
    fps: float = 15.0
    main_size: tuple[int, int] = (1280, 960)  # snapshots
    detect_size: tuple[int, int] = (320, 240)  # detector stream
    pi_profile: bool = True  # webcam/file: emulate Pi stream sizes and rate
    flip: str = "none"  # none | h | v | both
    snapshot_max_side: int = 768


class WebcamConfig(BaseModel):
    """Live camera page served by the running service (the camera is exclusive)."""

    enabled: bool = False
    host: str = "127.0.0.1"  # "" = every interface (LAN, IPv4 + IPv6); 0.0.0.0 = IPv4 only
    port: int = 8080
    fps: float = 10.0  # stream rate cap (the camera itself runs at camera.fps)
    max_side: int = 960
    quality: int = 75
    # HTTPS with a self-signed certificate (made once in tls_dir). Browsers only allow
    # the mic on HTTPS pages, so the page's push-to-talk button needs it.
    tls: bool = False
    tls_dir: str = "data/tls"
    push_to_talk: bool = True  # "Hold to talk" button: the viewer's mic feeds the robot


class PerceptionConfig(BaseModel):
    track_faces: bool = True
    face_cooldown_s: float = 2.0
    detect_hz: float = 10.0
    face_detector: str = "yunet"  # yunet | haar
    face_score: float = 0.7
    cats: bool = True
    models_dir: str = "data/models"  # filled by `make setup-vision`
    recognize: bool = True  # SFace; needs face_detector: yunet
    match_threshold: float = 0.40  # SFace cosine; OpenCV suggests 0.363
    recheck_unknown_s: float = 1.5
    recheck_known_s: float = 10.0
    arrive_after_s: float = 0.6
    leave_after_s: float = 10.0
    enroll_samples: int = 5
    look: bool = True
    vision_model: str = ""  # empty = llm.model
    look_timeout_s: float = 12.0
    look_max_tokens: int = 1536  # hidden reasoning tokens count against this too
    objects: bool = False  # NanoDet-Plus COCO objects; halves walking speed on a Pi 4
    objects_hz: float = 2.0
    objects_score: float = 0.5
    objects_labels: list[str] = Field(default_factory=list)  # COCO names; empty = all 80
    objects_appear_frames: int = 2
    objects_gone_after_s: float = 5.0
    objects_events: list[str] = Field(default_factory=lambda: ["cat", "dog"])
    follow: list[str] = Field(default_factory=lambda: ["person", "cat", "dog"])
    follow_after_s: float = 3.0  # no face this long before following a body
    cv_threads: int = 0  # OpenCV worker threads; 0 = OpenCV default (all cores)


class AttentionConfig(BaseModel):
    proactive: bool = True
    greet_cooldown_h: float = 3.0
    ask_unknown: bool = True
    unknown_ask_cooldown_min: float = 30.0
    min_gap_s: float = 60.0
    busy_window_s: float = 20.0
    quiet_default_min: float = 30.0
    notice_pets: bool = True  # say something when a cat/dog shows up
    pet_cooldown_min: float = 60.0


class UltrasonicConfig(BaseModel):
    """PiCrawler distance sensor on the Robot HAT (feeds reflexes.obstacle_cm)."""

    enabled: bool = True
    trig: str = "D2"
    echo: str = "D3"
    hz: float = 10.0
    max_cm: float = 300.0  # farther readings are dropped as unreliable


class OledConfig(BaseModel):
    """1.3" SH1106 I2C OLED behind the PiCrawler visor (eyes). Real robot only."""

    enabled: bool = True
    bus: int = 1  # /dev/i2c-<bus>
    address: int = 0x3C
    rotate_180: bool = False  # flip if the eyes are upside down after mounting
    contrast: int = 207  # 0..255
    eye_size: float = 2.2  # eye scale vs. the 64 px screen height
    threshold: int = 90  # 0..255: RGB brightness that lights a pixel


class ReflexConfig(BaseModel):
    hz: float = 20.0
    obstacle_cm: float = 25.0
    touch_react: bool = True
    emote_gestures: bool = True
    gesture_cooldown_s: float = 20.0


class PowerConfig(BaseModel):
    allow_shutdown: bool = False  # sleep runs `shutdown -h now`; only config/pi.yaml enables it
    # Sleep / power-off pose: the normal X stand, body lowered so the feet sit this many
    # mm below the hips (standing = 50). Below 25 the femur servos hit their limit.
    rest_height_mm: float = Field(default=30.0, ge=25.0, le=50.0)
    # Brownout guard (real PiCrawler only), see hal/picrawler/power.py.
    guard: bool = True
    min_move_v: float = 7.2  # below: no walk, turn, dance or push-ups
    critical_v: float = 6.6  # below: lie down and power off cleanly
    dip_hold_s: float = 30.0  # after a Pi under-voltage alarm: no moves this long


class BodyConfig(BaseModel):
    """V2 body controller (PiCrawler): breathing and gaze, see hal/picrawler/body.py."""

    enabled: bool = True
    hz: float = Field(default=50.0, gt=0.0, le=100.0)
    breath_mm: float = Field(default=2.5, ge=0.0, le=5.0)
    breaths_per_min: float = Field(default=15.0, gt=0.0)
    gaze_yaw_deg: float = Field(default=25.0, ge=0.0, le=30.0)
    gaze_pitch_deg: float = Field(default=7.0, ge=0.0, le=10.0)
    camera_hfov_deg: float = 54.0
    camera_vfov_deg: float = 41.0
    gain: float = Field(default=0.6, gt=0.0, le=1.0)
    hold_s: float = 2.5
    omega: float = Field(default=6.0, gt=0.0)
    conversation: bool = True  # phase 2: posture per conversation phase, nods, speech motion
    # Hip (coxa) swing towards the middle of the robot's side, all four legs, deg (servo max 60).
    # Beyond ~48 the right rear leg swings into the mic arm on the shell; walking uses up to 46.
    coxa_inward_limit_deg: float = Field(default=48.0, ge=20.0, le=60.0)


class SoundsConfig(BaseModel):
    """Short interjections in Kogane's voice (app/sounds.py, voice/voice_lines.py)."""

    enabled: bool = True
    lines_dir: str = "data/voice_lines"  # made once: `make voice-lines`
    volume: float = Field(default=1.0, ge=0.0, le=1.0)  # relative to speech
    min_gap_s: float = 6.0  # at most one sound this often


class AffectConfig(BaseModel):
    """Inner state (brain/affect.py): mood plus energy, need for company, boredom."""

    enabled: bool = True
    wake_hour: float = Field(default=7.0, ge=0.0, lt=24.0)  # energy ramps up from here
    bed_hour: float = Field(default=22.5, ge=0.0, lt=24.0)  # ...and down towards here
    resting_valence: float = Field(default=0.1, ge=-1.0, le=1.0)  # mood drifts back here
    mood_tau_s: float = 600.0  # how long a mood lingers (time constant)
    energy_tau_s: float = 1200.0
    social_rise_tau_s: float = 3600.0  # alone: the need for company builds over an hour
    social_fall_tau_s: float = 300.0  # with someone: it fades within minutes
    boredom_tau_s: float = 1200.0
    save_every_s: float = 60.0


class BehaviourConfig(BaseModel):
    """What it does on its own between conversations (brain/behaviour.py)."""

    enabled: bool = True
    hz: float = Field(default=2.0, gt=0.0, le=10.0)
    engaged_s: float = 30.0  # a turn this recent: still in a conversation
    doze_energy: float = Field(default=0.35, ge=0.0, le=1.0)  # below: it may doze off...
    doze_after_s: float = 300.0  # ...after this long without a conversation
    seek_social: float = Field(default=0.6, ge=0.0, le=1.0)  # lonely above this...
    seek_after_s: float = 120.0  # ...and someone it knows quiet this long: start a chat
    seek_cooldown_s: float = 1200.0  # at most one such try this often
    # Bored above this (and awake) with someone it knows quiet: a remark or a question.
    # Shares seek_after_s and seek_cooldown_s with the lonely chat.
    seek_boredom: float = Field(default=0.7, ge=0.0, le=1.0)
    glance_every_s: tuple[float, float] = (4.0, 10.0)  # alone: look around this often
    glance_aside_every_s: tuple[float, float] = (15.0, 35.0)  # watching: a glance aside
    look_yaw_deg: float = 25.0
    look_up_deg: float = 7.0


class WebSearchConfig(BaseModel):
    """Web search through SearXNG, which the app runs itself (skills/searxng.py)."""

    enabled: bool = True
    # Empty: start SearXNG from .searxng/ (scripts/setup-searxng.sh) on 127.0.0.1:port.
    # A URL: use that instance instead and start nothing.
    url: str = ""
    port: int = 8889
    settings: str = "config/searxng.yml"
    language: str = "de"
    max_results: int = Field(default=4, ge=1, le=10)
    timeout_s: float = 8.0


class HomeAssistantConfig(BaseModel):
    """Home Assistant through its MCP server (Settings > Devices & services > Model
    Context Protocol Server). Only what HA exposes to Assist is visible at all."""

    enabled: bool = True  # still off until url and token are set
    url: str = ""  # e.g. http://homeassistant.local:8123 (env HA_URL); /api/mcp is added
    token: str = ""  # long-lived access token (env HA_TOKEN), never in the config
    allow_control: bool = True  # false = it may only read states
    # The one rule: never unlock or open a door (skills/home.py DoorGuard). Door-like:
    # every lock, covers of these device classes, and switches / buttons / scripts /
    # covers / valves whose name has an opener word anywhere ("Türöffner") or whose
    # last word ends in a door word ("Haustür", "Garagentor"; not "Haustür Klingel").
    door_device_classes: list[str] = Field(default_factory=lambda: ["door", "garage", "gate"])
    opener_words: list[str] = Field(
        default_factory=lambda: ["öffner", "oeffner", "opener", "summer", "öffnen", "open"]
    )
    door_endings: list[str] = Field(
        default_factory=lambda: ["tür", "tuer", "door", "gate", "pforte", "garagentor"]
    )
    # whole last word only ("Tor", "Hoftor" would need an ending; "Motor" is no door)
    door_last_words: list[str] = Field(
        default_factory=lambda: ["tor", "hoftor", "gartentor", "rolltor", "einfahrt"]
    )
    # HA's MCP tools (names without HA's "domain__" prefix). Every offered tool costs
    # prompt tokens on every turn (~13k for all 71 here), so: ``tools`` are always
    # offered (the everyday ones); ``on_demand`` ones ("*" = all the rest) are only
    # listed by name, and the model loads them with find_tools when it needs one
    # ("tool search"). Excluded ones are never offered.
    tools: list[str] = Field(
        default_factory=lambda: [
            "GetLiveContext",
            "GetDateTime",
            "HassTurnOn",
            "HassTurnOff",
            "HassLightSet",
            "HassClimateSetTemperature",
            "HassMediaPause",
            "HassMediaUnpause",
            "HassSetVolume",
            "get_items",
            "HassListAddItem",
            "HassListCompleteItem",
            "HassListRemoveItem",
            "calendar_get_events",
        ]
    )
    on_demand: list[str] = Field(default_factory=lambda: ["*"])
    # look_camera: HA camera snapshots described by the vision model (perception.look)
    cameras: bool = True
    exclude_tools: list[str] = Field(default_factory=list)
    timeout_s: float = 10.0
    max_result_chars: int = 6000  # GetLiveContext without a filter lists everything


class SkillsConfig(BaseModel):
    web_search: WebSearchConfig = Field(default_factory=WebSearchConfig)
    home_assistant: HomeAssistantConfig = Field(default_factory=HomeAssistantConfig)


class MemoryConfig(BaseModel):
    path: str = "data/memory.sqlite3"
    # After a restart the LLM gets the last turns before it, so it can pick up the
    # conversation (in the system prompt, marked as earlier). 0 = off.
    history_turns: int = Field(default=12, ge=0, le=50)
    history_max_age_h: float = Field(default=48.0, gt=0.0)


class PersonalityRef(BaseModel):
    path: str = "config/personality.yaml"


class EyesConfigModel(BaseModel):
    color: tuple[int, int, int] = (255, 255, 255)
    glow: float = 0.35
    base_width: float = 1.0
    base_height: float = 1.0
    corner_radius: float = 0.85
    gap: float = 1.0
    blink_rate_per_min: float = 8.0
    double_blink_prob: float = 0.08
    gaze_wander: float = 0.35
    saccade_amp: float = 0.04
    breath_amp: float = 0.025
    spring_omega: float = 14.0
    gaze_spring_omega: float = 22.0
    blink_spring_omega: float = 40.0
    personality: str = "curious"  # curious | calm | mischievous
    seed: int | None = None


class Config(BaseModel):
    backend: str = Field(default="sim")  # sim | pidog | picrawler
    log_level: str = "INFO"
    # Python thread switch interval (ms; Python's default is 5). Every I2C write gives
    # the GIL away and must win it back from busy threads: lower = faster servo frames.
    gil_switch_ms: float = Field(default=0.5, ge=0.1, le=5.0)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    sim: SimConfig = Field(default_factory=SimConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    webcam: WebcamConfig = Field(default_factory=WebcamConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    attention: AttentionConfig = Field(default_factory=AttentionConfig)
    reflexes: ReflexConfig = Field(default_factory=ReflexConfig)
    ultrasonic: UltrasonicConfig = Field(default_factory=UltrasonicConfig)
    oled: OledConfig = Field(default_factory=OledConfig)
    power: PowerConfig = Field(default_factory=PowerConfig)
    body: BodyConfig = Field(default_factory=BodyConfig)
    sounds: SoundsConfig = Field(default_factory=SoundsConfig)
    affect: AffectConfig = Field(default_factory=AffectConfig)
    behaviour: BehaviourConfig = Field(default_factory=BehaviourConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    personality: PersonalityRef = Field(default_factory=PersonalityRef)
    eyes: EyesConfigModel = Field(default_factory=EyesConfigModel)


_TTS_PROVIDERS = ("openai", "elevenlabs", "piper", "piper-http", "none")
_STT_PROVIDERS = ("openai", "elevenlabs")
_VOICE_TRANSPORTS = ("sounddevice", "fake")
_TRUE = {"1", "true", "yes", "on"}


def _env(*names: str) -> str | None:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return None


def _looks_like_elevenlabs_voice(voice: str) -> bool:
    """ElevenLabs voice ids are 20 alphanumerics; OpenAI presets are short names."""
    return len(voice) == 20 and voice.isalnum()


def _env_bool(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    return raw.strip().lower() in _TRUE


def _deep_merge(base: dict, overlay: dict) -> dict:
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> Config:
    """Load config/default.yaml, merge an optional overlay over it, apply env overrides."""
    path = Path(path or os.environ.get("SHIKIGAMI_CONFIG") or DEFAULT_CONFIG_PATH).resolve()
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    if path != DEFAULT_CONFIG_PATH:
        overlay = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data = _deep_merge(data, overlay)
    cfg = Config(**data)

    if v := _env("SHIKIGAMI_BACKEND"):
        cfg.backend = v
    if v := _env("SHIKIGAMI_LOG_LEVEL"):
        cfg.log_level = v
    if v := _env("SHIKIGAMI_BODY"):  # body controller on/off for one run
        cfg.body.enabled = v.strip().lower() in _TRUE
    if v := _env("SHIKIGAMI_CAMERA"):
        cfg.camera.backend = v
    if v := _env("SHIKIGAMI_CAMERA_FILE"):
        cfg.camera.file = v
        cfg.camera.backend = "file"

    if v := _env("SHIKIGAMI_API_KEY", "OPENAI_API_KEY"):
        cfg.llm.api_key = v
    if v := _env("LLM_BASE_URL"):
        cfg.llm.base_url = v
    if v := _env("LLM_MODEL"):
        cfg.llm.model = v

    if v := _env("STT_PROVIDER"):
        if v not in _STT_PROVIDERS:
            raise ValueError(f"STT_PROVIDER must be one of {_STT_PROVIDERS}, got {v!r}")
        cfg.stt.provider = v
    if v := _env("STT_BASE_URL"):
        cfg.stt.base_url = v
    if v := _env("STT_MODEL"):
        cfg.stt.model = v
    if cfg.stt.provider == "elevenlabs":
        if v := _env("ELEVENLABS_API_KEY", "STT_API_KEY"):
            cfg.stt.api_key = v
        if cfg.stt.model.startswith(("mistral/", "whisper", "Systran/")) or not cfg.stt.model:
            cfg.stt.model = ELEVENLABS_STT_MODEL
        if not cfg.stt.streaming and cfg.stt.model.endswith(("_live", "_realtime")):
            cfg.stt.model = ELEVENLABS_STT_FILE_MODEL
    else:
        if v := _env("STT_API_KEY", "SHIKIGAMI_API_KEY", "OPENAI_API_KEY"):
            cfg.stt.api_key = v
        if not cfg.stt.base_url:
            cfg.stt.base_url = cfg.llm.base_url

    if v := _env("TTS_PROVIDER"):
        if v not in _TTS_PROVIDERS:
            raise ValueError(f"TTS_PROVIDER must be one of {_TTS_PROVIDERS}, got {v!r}")
        cfg.tts.provider = v
    if v := _env("TTS_BASE_URL"):
        cfg.tts.base_url = v
    if v := _env("TTS_MODEL"):
        cfg.tts.model = v
    if v := _env("TTS_VOICE"):
        cfg.tts.voice = v
    if v := _env("TTS_INSTRUCTIONS"):
        cfg.tts.instructions = v
    if v := _env("TTS_SPEED"):
        cfg.tts.speed = float(v)
    if v := _env("TTS_STABILITY"):
        cfg.tts.stability = float(v)
    if v := _env("TTS_SIMILARITY_BOOST"):
        cfg.tts.similarity_boost = float(v)
    if v := _env("TTS_PIPER_VOICE"):
        cfg.tts.piper_voice = v
    if cfg.tts.provider == "elevenlabs":
        if v := _env("ELEVENLABS_API_KEY", "TTS_API_KEY"):
            cfg.tts.api_key = v
        if not cfg.tts.model.startswith("eleven_"):
            cfg.tts.model = ELEVENLABS_TTS_MODEL
        if v := _env("ELEVENLABS_VOICE_ID"):
            cfg.tts.voice = v
        elif not _looks_like_elevenlabs_voice(cfg.tts.voice):
            cfg.tts.voice = ELEVENLABS_TTS_VOICE  # "coral" etc. are OpenAI presets
        if cfg.tts.base_url.startswith("http"):
            cfg.tts.base_url = ""  # an OpenAI-style router URL; the service uses wss://
    else:
        tts_key = _env("TTS_API_KEY", "SHIKIGAMI_API_KEY", "OPENAI_API_KEY")
        if tts_key:
            cfg.tts.api_key = tts_key
        if not cfg.tts.base_url:
            cfg.tts.base_url = cfg.llm.base_url

    if (flag := _env_bool("VOICE_BARGE_IN")) is not None:
        cfg.voice.barge_in = flag
    if (flag := _env_bool("VOICE_INTERRUPT_WHILE_MOVING")) is not None:
        cfg.voice.interrupt_while_moving = flag
    if (flag := _env_bool("VOICE_SMART_TURN")) is not None:
        cfg.voice.smart_turn = flag
    if (flag := _env_bool("VOICE_ECHO_GUARD")) is not None:
        cfg.voice.echo_guard = flag
    if v := _env("VOICE_ECHO_TAIL_SECS"):
        cfg.voice.echo_tail_secs = float(v)
    if v := _env("SHIKIGAMI_VOICE_TRANSPORT"):
        if v not in _VOICE_TRANSPORTS:
            raise ValueError(
                f"SHIKIGAMI_VOICE_TRANSPORT must be one of {_VOICE_TRANSPORTS}, got {v!r}"
            )
        cfg.voice.transport = v
    ha = cfg.skills.home_assistant
    if v := _env("HA_URL"):
        ha.url = v
    if v := _env("HA_TOKEN"):
        ha.token = v
    if (flag := _env_bool("HA_ENABLED")) is not None:
        ha.enabled = flag
    if (flag := _env_bool("WEB_SEARCH")) is not None:
        cfg.skills.web_search.enabled = flag

    return cfg
