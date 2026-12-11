"""Kogane's interjections: recorded once in its voice, played from disk, and rarely."""

import asyncio
import io
import json
import random
import wave
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from shikigami.app.sounds import SoundReactions
from shikigami.config import SoundsConfig, load_config
from shikigami.voice.voice_lines import (
    MANIFEST,
    PHRASES,
    Line,
    VoiceLines,
    make_all,
    resample,
    voice_key,
)


def tone(rate=24000, secs=0.3, pad=0.2) -> bytes:
    t = np.arange(int(rate * secs)) / rate
    s = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16)
    z = np.zeros(int(rate * pad), dtype=np.int16)  # TTS pads silence around a phrase
    return np.concatenate([z, s, z]).tobytes()


def wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def cfg_for(provider: str):
    cfg = load_config()
    cfg.tts.provider = provider
    if provider == "elevenlabs":
        cfg.tts.model, cfg.tts.voice, cfg.tts.api_key = "eleven_flash_v2_5", "VOICE123", "k"
    else:
        cfg.tts.model, cfg.tts.voice, cfg.tts.api_key = "gpt-4o-mini-tts", "coral", "k"
        cfg.tts.base_url = "https://tts.example/v1"
    return cfg


def fake_tts(requests: list):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if "elevenlabs" in request.url.host:
            return httpx.Response(200, content=tone(24000))
        return httpx.Response(200, content=wav(tone(24000), 24000))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_elevenlabs_lines_are_made_once(tmp_path):
    cfg = cfg_for("elevenlabs")
    reqs: list = []
    total = sum(len(v) for v in PHRASES.values())
    folder, made, kept = make_all(cfg, tmp_path, client=fake_tts(reqs))
    assert (made, kept) == (total, 0)
    first = reqs[0]
    assert first.url.path == "/v1/text-to-speech/VOICE123"
    assert first.url.params["output_format"] == "pcm_24000"
    assert first.headers["xi-api-key"] == "k"
    assert json.loads(first.content)["language_code"] == "de"
    # second run: nothing to pay for
    _, made2, kept2 = make_all(cfg, tmp_path, client=fake_tts(reqs))
    assert (made2, kept2) == (0, total)
    assert len(reqs) == total
    manifest = json.loads((folder / MANIFEST).read_text())
    assert set(manifest["lines"]) == set(PHRASES)


def test_openai_compatible_voice(tmp_path):
    cfg = cfg_for("openai")
    reqs: list = []
    make_all(cfg, tmp_path, client=fake_tts(reqs))
    body = json.loads(reqs[0].content)
    assert str(reqs[0].url) == "https://tts.example/v1/audio/speech"
    assert body["voice"] == "coral" and body["response_format"] == "wav"


def test_another_voice_gets_its_own_folder():
    a, b = cfg_for("elevenlabs"), cfg_for("elevenlabs")
    b.tts.voice = "OTHER"
    assert voice_key(a) != voice_key(b)


def test_lines_load_trimmed_and_at_the_speaker_rate(tmp_path):
    cfg = cfg_for("elevenlabs")
    make_all(cfg, tmp_path, client=fake_tts([]))
    lines = VoiceLines.load(cfg, tmp_path, out_rate=44100)
    assert lines is not None and set(lines.moments()) == set(PHRASES)
    line = lines.pick("startled")
    assert line.text in PHRASES["startled"]
    assert line.secs == pytest.approx(0.3, abs=0.03)  # the silence padding is gone
    s = np.frombuffer(line.pcm, dtype=np.int16)
    assert abs(int(s[0])) < 4000  # starts right at the sound, not with 200 ms of nothing


def test_no_lines_for_this_voice_is_silent_not_an_error(tmp_path):
    assert VoiceLines.load(cfg_for("elevenlabs"), tmp_path, 44100) is None


def test_pick_never_repeats_twice_in_a_row():
    lines = VoiceLines(
        {"thinking": [Line(t, b"\0\0", 0.0) for t in ("Hm…", "Hmm…", "Moment…")]},
        rng=random.Random(0),
    )
    picks = [lines.pick("thinking").text for _ in range(30)]
    assert all(a != b for a, b in zip(picks, picks[1:], strict=False))
    assert lines.pick("unknown") is None


def test_resample_keeps_the_duration():
    pcm = tone(24000, secs=1.0, pad=0)
    out = resample(pcm, 24000, 48000)
    assert len(out) == 2 * len(pcm)


# ---------------------------------------------------------------- when


class Harness:
    def __init__(self, **cfg):
        self.t = 0.0
        self.said: list[str] = []
        self.quiet = False
        texts = {m: [Line(f"{m}-{i}", m.encode(), 0.3) for i in range(2)] for m in PHRASES}
        base = {"min_gap_s": 6.0, "hm_after_s": 0.05, "hm_chance": 1.0, "hm_min_gap_s": 60.0}
        self.s = SoundReactions(
            SoundsConfig(**{**base, **cfg}),
            VoiceLines(texts, rng=random.Random(0)),
            play=self._play,
            quiet=lambda: self.quiet,
            clock=lambda: self.t,
            rng=random.Random(0),
        )

    async def _play(self, pcm: bytes) -> bool:
        self.said.append(pcm.decode())
        return True


def ev(**payload):
    return SimpleNamespace(payload=payload)


def test_known_and_unknown_faces():
    h = Harness(min_gap_s=0)

    async def run():
        await h.s.on_arrived(ev(name="Jens"))
        await h.s.on_arrived(ev(name="unknown"))
        await h.s.on_touch(ev())

    asyncio.run(run())
    assert h.said == ["greet_known", "greet_stranger", "startled"]


def test_quiet_while_anyone_speaks_and_with_a_gap():
    h = Harness()

    async def run():
        h.quiet = True
        assert not await h.s.say("startled")
        h.quiet = False
        assert await h.s.say("startled")
        h.t = 3.0
        assert not await h.s.say("startled")
        h.t = 7.0
        assert await h.s.say("startled")

    asyncio.run(run())


def test_bedtime_yawn_ignores_the_gap():
    h = Harness()

    async def run():
        assert await h.s.say("startled")
        assert await h.s.say("yawn", force=True)

    asyncio.run(run())


def test_without_recorded_lines_it_stays_silent():
    s = SoundReactions(SoundsConfig(), None, play=None, quiet=lambda: False)
    assert not asyncio.run(s.say("startled"))


async def _turn(h: Harness, answer_after: float, start: str = "listening") -> None:
    h.s.on_phase(start)
    h.s.on_phase("thinking")
    await asyncio.sleep(answer_after)
    h.s.on_phase("speaking")
    await asyncio.sleep(0.01)


def test_hm_only_when_the_answer_takes_a_while():
    h = Harness(min_gap_s=0, hm_min_gap_s=0)
    asyncio.run(_turn(h, 0.01))
    assert h.said == []
    asyncio.run(_turn(h, 0.15))
    assert h.said == ["thinking"]


def test_hm_not_mid_turn():
    h = Harness(min_gap_s=0, hm_min_gap_s=0)
    asyncio.run(_turn(h, 0.15, start="speaking"))
    assert h.said == []


def test_hm_is_rare():
    h = Harness(min_gap_s=0, hm_min_gap_s=0, hm_chance=0.3)

    async def run():
        for _ in range(40):
            await _turn(h, 0.08)

    asyncio.run(run())
    assert 5 <= len(h.said) <= 20


def test_hm_at_most_once_a_minute():
    h = Harness(min_gap_s=0, hm_min_gap_s=60)

    async def run():
        await _turn(h, 0.08)
        h.t = 30.0
        await _turn(h, 0.08)
        h.t = 61.0
        await _turn(h, 0.08)

    asyncio.run(run())
    assert len(h.said) == 2
