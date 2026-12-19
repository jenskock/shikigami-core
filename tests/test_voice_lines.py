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
    speech = [r for r in reqs if r.method == "POST"]
    body = json.loads(speech[0].content)
    assert str(speech[0].url) == "https://tts.example/v1/audio/speech"
    assert body["voice"] == "coral" and body["response_format"] == "wav"
    # a server without tiny-voca's /voices gets no mood variants
    assert all(r.url.path == "/v1/audio/speech" for r in speech)


def tiny_voca(requests: list):
    """A fake tiny-voca-de: /voices answers, /tts renders the mood variants."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/voices":
            return httpx.Response(200, json={"voices": ["DE-F", "DE-M"], "default": "DE-F"})
        return httpx.Response(200, content=wav(tone(24000), 24000))

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_mood_variants_with_tiny_voca(tmp_path):
    from shikigami.voice.voice_lines import MOODS

    cfg = cfg_for("openai")
    cfg.tts.base_url, cfg.tts.model, cfg.tts.voice = (
        "http://jesktop:8770/v1",
        "tiny-voca-de",
        "DE-F",
    )
    reqs: list = []
    folder, made, _ = make_all(cfg, tmp_path, client=tiny_voca(reqs))
    n = sum(len(v) for v in PHRASES.values())
    assert made == n * (1 + len(MOODS))
    tts = [json.loads(r.content) for r in reqs if r.url.path == "/tts"]
    assert len(tts) == n * len(MOODS)
    happy = next(b for b in tts if b["pitch_shift"] == MOODS["happy"]["pitch_shift"])
    assert happy["voice"] == "DE-F" and happy["format"] == "wav" and happy["vocos"] is False

    lines = VoiceLines.load(cfg, tmp_path, out_rate=24000)
    plain = lines.pick("hello")
    assert plain.moods is not None and set(plain.moods) == set(MOODS)
    assert lines.pick("hello", "tired").text in PHRASES["hello"]
    assert lines.pick("hello", "sad").text in PHRASES["hello"]  # unknown mood: the plain file

    # a second run makes nothing; dropping a phrase drops its variants too
    _, made_again, _ = make_all(cfg, tmp_path, client=tiny_voca([]))
    assert made_again == 0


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
        {"startled": [Line(t, b"\0\0", 0.0) for t in ("Huch!", "Oh!", "Hoppla!")]},
        rng=random.Random(0),
    )
    picks = [lines.pick("startled").text for _ in range(30)]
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
        self.mood = "neutral"
        self.engaged = True

        def line(m: str, i: int) -> Line:
            moods = {md: Line(f"{m}-{i}", f"{m}:{md}".encode(), 0.3) for md in ("happy", "tired")}
            return Line(f"{m}-{i}", m.encode(), 0.3, moods)

        texts = {m: [line(m, i) for i in range(2)] for m in PHRASES}
        base = {"min_gap_s": 6.0}
        self.s = SoundReactions(
            SoundsConfig(**{**base, **cfg}),
            VoiceLines(texts, rng=random.Random(0)),
            play=self._play,
            quiet=lambda: self.quiet,
            mood=lambda: self.mood,
            engaged=lambda: self.engaged,
            clock=lambda: self.t,
            rng=random.Random(0),
        )

    async def _play(self, pcm: bytes) -> bool:
        self.said.append(pcm.decode())
        return True


def ev(**payload):
    return SimpleNamespace(payload=payload)


def test_no_line_where_the_model_speaks_next():
    """Fillers and greetings ran into the model's answer ("Mal überlegen…")."""
    for moment in ("thinking", "looking", "greet_known", "greet_stranger", "waking"):
        assert moment not in PHRASES
    h = Harness(min_gap_s=0)
    assert not hasattr(h.s, "on_arrived") and not hasattr(h.s, "on_phase")

    async def run():
        await h.s.on_touch(ev())

    asyncio.run(run())
    assert h.said == ["startled"]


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


def test_lines_follow_the_mood():
    h = Harness(min_gap_s=0)

    async def run():
        await h.s.on_obstacle(ev(distance_cm=12))
        h.mood = "tired"
        await h.s.on_obstacle(ev(distance_cm=12))
        h.mood = "happy"
        await h.s.hello()

    asyncio.run(run())
    assert h.said == ["obstacle", "obstacle:tired", "hello:happy"]


def test_not_understood_only_with_someone_there_and_not_too_often():
    h = Harness(min_gap_s=0)

    async def run():
        h.engaged = False
        await h.s.on_trouble("not_understood")  # nobody around: a noise
        h.engaged = True
        await h.s.on_trouble("not_understood")
        h.t = 10.0
        await h.s.on_trouble("not_understood")  # too soon again
        h.t = 40.0
        await h.s.on_trouble("not_understood")

    asyncio.run(run())
    assert h.said == ["not_understood", "not_understood"]


def test_offline_ignores_the_gap_but_says_it_once_per_five_minutes():
    h = Harness()

    async def run():
        assert await h.s.say("startled")
        await h.s.on_trouble("offline")  # right after another line: still said
        h.t = 60.0
        await h.s.on_trouble("offline")
        h.t = 400.0
        await h.s.on_trouble("offline")

    asyncio.run(run())
    assert h.said == ["startled", "offline", "offline"]


def test_battery_and_goodnight_return_the_line():
    h = Harness()

    async def run():
        low = await h.s.battery(empty=False)
        empty = await h.s.battery(empty=True)
        night = await h.s.goodnight()
        return low, empty, night

    low, empty, night = asyncio.run(run())
    assert low.text.startswith("battery_low") and empty.text.startswith("battery_empty")
    assert night.secs == 0.3
    assert h.said == ["battery_low", "battery_empty", "goodnight"]


def test_without_recorded_lines_it_stays_silent():
    s = SoundReactions(SoundsConfig(), None, play=None, quiet=lambda: False)
    assert not asyncio.run(s.say("startled"))
