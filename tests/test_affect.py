"""Kogane's inner state: what moves it, how it fades, and how it shows."""

import json

import pytest

from shikigami.brain.affect import KV_KEY, Affect, AffectState
from shikigami.config import AffectConfig
from shikigami.expression.eyes import EyesEngine
from shikigami.hal.picrawler.body import BodyController, BodySettings
from shikigami.hal.picrawler.soft import SoftPicrawler


class KV(dict):
    def get_value(self, key, default=None):
        return self.get(key, default)

    def set_value(self, key, value):
        self[key] = value


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def affect(hour=12.0, kv=None, clock=None) -> Affect:
    return Affect(AffectConfig(), kv, clock=clock or Clock(), hour=lambda: hour)


def run(a: Affect, seconds: float, step: float = 10.0, clock: Clock | None = None):
    for _ in range(int(seconds / step)):
        if clock is not None:
            clock.t += step
        a.tick(step)


def test_awake_by_day_sleepy_at_night():
    day, night = affect(hour=14), affect(hour=2)
    run(day, 7200)
    run(night, 7200)
    assert day.s.energy > 0.9
    assert night.s.energy < 0.3
    assert "sleepy" in night.describe()
    assert night.eye_tired() > 0.5 and day.eye_tired() == 0.0


def test_a_low_battery_tires_it():
    a = affect(hour=14)
    a.battery_pct = 10
    run(a, 7200)
    assert a.s.energy < 0.7


def test_lonely_after_an_hour_alone_glad_when_someone_comes():
    clock = Clock()
    a = affect(clock=clock)
    run(a, 2 * 3600, clock=clock)
    assert a.s.social > 0.7
    assert "would like some company" in a.describe()
    v_before = a.s.valence
    a.on_arrived("Jens")
    assert a.s.valence > v_before + 0.2
    assert a.s.social < 0.6
    run(a, 900, clock=clock)  # Jens stays: the need fades
    assert a.s.social < 0.2


def test_talking_counts_as_company():
    clock = Clock()
    a = affect(clock=clock)
    for _ in range(30):  # a chat, a turn every 20 s
        a.on_turn()
        clock.t += 20
        a.tick(20)
    assert a.s.social < 0.1
    assert a.s.boredom < 0.3


def test_moods_fade_back():
    a = affect()
    a.on_emote("sad")
    a.on_emote("sad")
    a.on_emote("sad")
    low = a.s.valence
    assert low < 0.0
    run(a, 1800)
    assert a.s.valence > low + 0.1
    assert a.s.valence == pytest.approx(AffectConfig().resting_valence, abs=0.1)


def test_its_own_faces_pull_the_mood():
    a = affect()
    for _ in range(6):
        a.on_emote("happy")
    assert a.s.valence > 0.4
    assert "happy" in a.describe()


def test_boredom_builds_and_news_resets_it():
    a = affect(hour=14)
    run(a, 3 * 3600)
    assert "bored" in a.describe()
    a.on_pet()
    assert a.s.boredom < 0.7


def test_survives_a_restart_and_catches_up():
    kv, clock = KV(), Clock()
    a = affect(kv=kv, clock=clock, hour=14)
    a.on_emote("sad")
    a.on_emote("sad")
    a.save()
    stored = json.loads(kv[KV_KEY])
    assert stored["valence"] < 0.0
    clock.t += 3 * 3600  # off for three hours, nobody around
    b = affect(kv=kv, clock=clock, hour=14)
    b.load()
    assert b.s.valence > stored["valence"]  # the sadness faded while it was off
    assert b.s.social > stored["social"]  # ...and it missed company


def test_unreadable_state_starts_fresh():
    kv = KV({KV_KEY: "{broken"})
    a = affect(kv=kv)
    a.load()
    assert a.s == AffectState(energy=a.s.energy)


def test_tired_body_is_low_slow_and_deep_lively_is_up_and_quick():
    tired, lively = affect(hour=2), affect(hour=14)
    run(tired, 7200)
    for _ in range(8):
        lively.on_emote("happy")
        lively.on_arrived("Jens")
    t, li = tired.body_tone(), lively.body_tone()
    assert t.z < 0 and t.pitch < 0
    assert t.breath_rate < 1.0 and t.breath_depth > 1.1
    assert li.z > 0 and li.pitch > 0 and li.breath_rate > 1.0


def test_the_tone_shows_in_the_body():
    ik = SoftPicrawler()

    def solve(frame):
        angles, clamped = [], False
        for c in frame:
            a, b, g = ik.coord2polar(list(c))
            lim, j = ik.limit_angle([b, a, g])
            clamped = clamped or lim
            angles.extend(j)
        return angles, clamped

    b = BodyController(BodySettings(deadband_deg=0, breath_mm=0, breath_pitch_deg=0), solve)
    b.set_tone(z=-3.0, pitch=-3.0, breath_rate=0.8, depth=1.3)
    for _ in range(int(8 / 0.02)):
        b.step(0.02)
    assert b.pose.z == pytest.approx(-3.0, abs=0.3)
    assert b.pose.pitch == pytest.approx(-3.0, abs=0.3)


def test_tired_eyes_droop_under_any_face():
    awake, tired = EyesEngine(), EyesEngine()
    tired.set_tired(1.0)
    lids = {}
    for name, e in (("awake", awake), ("tired", tired)):
        e.set_emotion("happy")
        seen = []
        for i in range(600):
            e.update(1 / 30)
            if i >= 540:  # the last 2 s, averaged: a blink can't decide it
                seen.append(e.frame.left.top_lid_coverage)
        lids[name] = sum(seen) / len(seen)
    assert lids["tired"] > lids["awake"] + 0.2
