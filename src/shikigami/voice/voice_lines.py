"""Short interjections in Kogane's own voice ("Huch!", "Hm…", "Oh, hey!").

Rendered once with the configured TTS voice (``scripts/make_voice_lines.py``,
``make voice-lines`` on the robot) and stored as WAV files. At runtime they are only
read from disk: instant, no network, no cost per use.

The files sit in a folder per voice (``voice_key``: provider, model, voice and its
settings). Change the voice and the app finds no lines for it until they are made again.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import random
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from ..config import Config
from .piper_http import candidate_urls, wav_pcm

# What each moment sounds like. German, short, in Kogane's calm, warm tone. Several
# variants per moment, picked at random, so it does not repeat itself.
PHRASES: dict[str, tuple[str, ...]] = {
    "thinking": ("Hm…", "Hmm…", "Moment…", "Mal sehen…"),
    "startled": ("Huch!", "Oh!", "Hoppla!"),
    "greet_known": ("Oh!", "Ah, hey!", "Oh, hey!"),  # the LLM's greeting by name follows
    "greet_stranger": ("Oh? Hallo?", "Oh, hallo."),
    "pet": ("Ooh!", "Oh, schau mal!"),
    "yawn": ("Uaaah…", "Hmmm… uaaah."),
    "pleased": ("Hehe.", "Mmh.", "Hihi."),  # petted (touch pads, later)
    "waking": ("Hm?", "Oh… hallo.", "Mh… ja?"),  # woken from a doze
}

MANIFEST = "manifest.json"
ELEVENLABS_RATE = 24000
_ELEVENLABS_SPEED = (0.7, 1.2)


def voice_key(cfg: Config) -> str:
    """A short id of the voice: the same text in another voice is another file."""
    t = cfg.tts
    ident = {
        "provider": t.provider,
        "model": t.model,
        "voice": t.voice,
        "speed": t.speed,
        "stability": t.stability,
        "similarity_boost": t.similarity_boost,
        "instructions": t.instructions if t.provider == "openai" else "",
        "language": cfg.stt.language,
    }
    digest = hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:10]
    return f"{t.provider}-{digest}"


def _file_name(moment: str, text: str) -> str:
    return f"{moment}-{hashlib.sha1(text.encode()).hexdigest()[:8]}.wav"


# ---------------------------------------------------------------- rendering (once)


def render(cfg: Config, text: str, client: httpx.Client) -> tuple[bytes, int]:
    """One phrase as (mono int16 PCM, sample rate), with the configured TTS voice."""
    t = cfg.tts
    match t.provider:
        case "elevenlabs":
            settings: dict = {}
            if t.stability is not None:
                settings["stability"] = t.stability
            if t.similarity_boost is not None:
                settings["similarity_boost"] = t.similarity_boost
            if t.speed is not None:
                settings["speed"] = min(max(t.speed, _ELEVENLABS_SPEED[0]), _ELEVENLABS_SPEED[1])
            body: dict = {"text": text, "model_id": t.model}
            if settings:
                body["voice_settings"] = settings
            if cfg.stt.language:
                body["language_code"] = cfg.stt.language
            r = client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{t.voice}",
                params={"output_format": f"pcm_{ELEVENLABS_RATE}"},
                headers={"xi-api-key": t.api_key},
                json=body,
            )
            r.raise_for_status()
            return r.content, ELEVENLABS_RATE
        case "openai":
            body = {"model": t.model, "voice": t.voice, "input": text, "response_format": "wav"}
            if t.speed is not None:
                body["speed"] = t.speed
            if t.instructions:
                body["instructions"] = t.instructions
            base = (t.base_url or cfg.llm.base_url).rstrip("/")
            r = client.post(
                f"{base}/audio/speech",
                headers={"Authorization": f"Bearer {t.api_key or cfg.llm.api_key}"},
                json=body,
            )
            r.raise_for_status()
            return wav_pcm(r.content)
        case "piper-http":
            last: Exception | None = None
            for url in candidate_urls(t.base_url):
                try:
                    r = client.post(url, json={"text": text})
                    r.raise_for_status()
                    return wav_pcm(r.content)
                except httpx.HTTPError as exc:
                    last = exc
            raise RuntimeError(f"piper-http: no synthesis URL answered ({last})")
        case _:
            raise RuntimeError(f"voice lines need a TTS voice; tts.provider={t.provider!r}")


def make_all(
    cfg: Config, root: Path, *, force: bool = False, client: httpx.Client | None = None
) -> tuple[Path, int, int]:
    """Render every phrase missing for the current voice. Returns (folder, made, kept)."""
    folder = root / voice_key(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    own = client is None
    client = client or httpx.Client(timeout=cfg.tts.timeout_s)
    made = kept = 0
    entries: dict[str, list[dict]] = {}
    try:
        for moment, texts in PHRASES.items():
            for text in texts:
                name = _file_name(moment, text)
                path = folder / name
                if path.exists() and not force:
                    kept += 1
                else:
                    pcm, rate = render(cfg, text, client)
                    _write_wav(path, _trim(pcm), rate)
                    made += 1
                entries.setdefault(moment, []).append({"text": text, "file": name})
    finally:
        if own:
            client.close()
    manifest = {
        "voice": {"provider": cfg.tts.provider, "model": cfg.tts.model, "voice": cfg.tts.voice},
        "lines": entries,
    }
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return folder, made, kept


def _trim(pcm: bytes, threshold: int = 300) -> bytes:
    """Cut the silence TTS pads around a phrase: an interjection should start at once."""
    s = np.frombuffer(pcm, dtype=np.int16)
    loud = np.flatnonzero(np.abs(s.astype(np.int32)) > threshold)
    if not len(loud):
        return pcm
    pad = 240  # keep ~10 ms on each side
    return s[max(0, loud[0] - pad) : loud[-1] + pad].tobytes()


def _write_wav(path: Path, pcm: bytes, rate: int) -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    path.write_bytes(buf.getvalue())


# ---------------------------------------------------------------- playing (often)


@dataclass(frozen=True)
class Line:
    text: str
    pcm: bytes  # mono int16 at the output rate
    secs: float


class VoiceLines:
    """The stored lines of one voice, resampled to the speaker's rate."""

    def __init__(self, lines: dict[str, list[Line]], rng: random.Random | None = None) -> None:
        self._lines = lines
        self._rng = rng or random.Random()
        self._last: dict[str, str] = {}

    @classmethod
    def load(
        cls, cfg: Config, root: Path, out_rate: int, log: logging.Logger | None = None
    ) -> VoiceLines | None:
        log = log or logging.getLogger("shikigami.sounds")
        folder = root / voice_key(cfg)
        manifest = folder / MANIFEST
        if not manifest.exists():
            log.warning(
                "no voice lines for this voice (%s): Kogane stays silent between words. "
                "Make them once: `make voice-lines` (robot) or "
                "`uv run python scripts/make_voice_lines.py`",
                folder,
            )
            return None
        data = json.loads(manifest.read_text())
        lines: dict[str, list[Line]] = {}
        for moment, entries in data.get("lines", {}).items():
            for e in entries:
                path = folder / e["file"]
                if not path.exists():
                    continue
                pcm, rate = wav_pcm(path.read_bytes())
                pcm = resample(pcm, rate, out_rate)
                secs = len(pcm) / 2 / out_rate
                lines.setdefault(moment, []).append(Line(e["text"], pcm, secs))
        log.info(
            "voice lines: %d for %d moments (%s)",
            sum(len(v) for v in lines.values()),
            len(lines),
            folder.name,
        )
        return cls(lines)

    def moments(self) -> list[str]:
        return list(self._lines)

    def pick(self, moment: str) -> Line | None:
        """A random variant, never the same one twice in a row."""
        options = self._lines.get(moment) or []
        if not options:
            return None
        fresh = [line for line in options if line.text != self._last.get(moment)] or options
        line = self._rng.choice(fresh)
        self._last[moment] = line.text
        return line


def resample(pcm: bytes, src: int, dst: int) -> bytes:
    """Linear resampling of mono int16 (TTS at 24 kHz, the Pi's speaker at 44.1/48 kHz)."""
    if src == dst or not pcm:
        return pcm
    s = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n = max(1, int(round(len(s) * dst / src)))
    x = np.linspace(0, len(s) - 1, n)
    return np.interp(x, np.arange(len(s)), s).astype(np.int16).tobytes()
