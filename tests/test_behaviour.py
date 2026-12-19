"""What Kogane does on its own: looking around, watching, seeking company, dozing."""

import asyncio
import random

import pytest

from shikigami.brain.affect import Affect
from shikigami.brain.behaviour import Actions, Behaviour
from shikigami.config import AffectConfig, BehaviourConfig
from shikigami.hal.picrawler.body import BodyController, BodySettings
from shikigami.hal.picrawler.soft import SoftPicrawler


class World:
    """A clock, the inner state, and a log of what the behaviour did."""

    def __init__(self, hour=14.0, **cfg):
        self.t = 10_000.0
        self.did: list[tuple] = []
        self.talking = False
        self.last_turn_t = 0.0  # no conversation yet
        self.seek_ok = True
        self.why: list[str] = []
        self.affect = Affect(AffectConfig(), None, clock=lambda: self.t, hour=lambda: hour)
        self.affect.s.energy = 1.0 if 8 <= hour < 21 else 0.2

        async def eyes(x, y):
            self.did.append(("eyes", round(x, 2), round(y, 2)))

        async def emote(name):
            self.did.append(("emote", name))

        async def seek(name, why):
            self.did.append(("seek", name))
            self.why.append(why)
            return self.seek_ok

        async def woke():
            self.did.append(("woke",))

        actions = Actions(
            glance=lambda yaw, pitch, hold: self.did.append(("glance", yaw, pitch)) or True,
            eyes=eyes,
            set_phase=lambda p: self.did.append(("phase", p)),
            emote=emote,
            gesture=lambda g: self.did.append(("gesture", g)) or True,
            seek=seek,
            woke=woke,
            conversing=lambda: self.talking,
            last_turn=lambda: self.last_turn_t,
        )
        self.b = Behaviour(
            BehaviourConfig(**cfg), self.affect, actions, clock=lambda: self.t,
            rng=random.Random(0),
        )  # fmt: skip

    def run(self, seconds: float, step: float = 0.5) -> None:
        async def go():
            for _ in range(int(seconds / step)):
                self.t += step
                self.affect.tick(step)
                await self.b.tick()

        asyncio.run(go())

    def count(self, kind: str) -> int:
        return sum(1 for d in self.did if d[0] == kind)


def test_alone_it_looks_around_mostly_up():
    w = World()
    w.run(120)
    assert w.b.activity == "looking_around"
    glances = [d for d in w.did if d[0] == "glance"]
    assert 8 <= len(glances) <= 40
    assert sum(1 for g in glances if g[2] > 0) > 0.7 * len(glances)  # faces are up there
    assert w.count("eyes") == len(glances)  # the eyes lead every glance


def test_bored_looks_around_more_tired_less():
    bored, tired = World(), World()
    bored.affect.s.boredom = tired.affect.s.boredom = 0.0
    bored.affect.s.boredom = 1.0
    tired.affect.s.energy = 0.4
    tired.affect.s.boredom = 0.0
    bored.affect.tick = tired.affect.tick = lambda dt: None  # hold the state still
    bored.run(300)
    tired.run(300)
    assert bored.count("glance") > 1.5 * tired.count("glance")


def test_watching_someone_with_a_glance_aside_now_and_then():
    w = World()
    w.affect.on_arrived("Jens")
    w.run(120)
    assert w.b.activity == "watching"
    assert 2 <= w.count("glance") <= 9  # a glance aside every 15-35 s, not constant


def test_talking_is_engaged_and_nothing_interrupts_it():
    w = World()
    w.talking = True
    w.run(60)
    assert w.b.activity == "engaged"
    assert w.count("glance") == 0


def test_lonely_with_someone_quiet_it_starts_a_chat_once():
    w = World()
    w.affect.s.social = 0.9
    w.affect.tick = lambda dt: None
    w.affect.present.add("Jens")
    w.last_turn_t = w.t  # they just talked
    w.run(100)
    assert w.count("seek") == 0  # not right after a conversation
    w.run(60)
    assert w.did.count(("seek", "Jens")) == 1
    w.run(600)
    assert w.count("seek") == 1  # cooldown: not again for 20 min
    assert w.b.activity == "watching"


def test_bored_with_someone_quiet_it_says_something():
    w = World()
    w.affect.present.add("Jens")
    w.affect.s.social = 0.0  # Jens is there: not lonely
    w.affect.s.boredom = 0.9
    w.affect.tick = lambda dt: None
    w.run(100)
    assert w.count("seek") == 0  # quiet for seek_after_s first
    w.run(60)
    assert w.did.count(("seek", "Jens")) == 1 and w.why == ["bored"]
    w.run(600)
    assert w.count("seek") == 1  # the same 20 min cooldown


def test_bored_but_tired_it_keeps_quiet():
    w = World()
    w.affect.present.add("Jens")
    w.affect.s.social, w.affect.s.boredom, w.affect.s.energy = 0.0, 0.9, 0.4
    w.affect.tick = lambda dt: None
    w.run(200)
    assert w.count("seek") == 0


def test_dozing_and_waking_are_noted():
    w = World(hour=2)
    noted: list[str] = []

    async def note(kind):
        noted.append(kind)

    w.b._a.note = note
    w.run(400)
    assert w.b.activity == "dozing" and noted == ["dozed"]
    asyncio.run(w.b.wake("face"))
    assert noted == ["dozed", "woke"]


def test_never_seeks_a_stranger():
    w = World()
    w.affect.s.social = 0.9
    w.affect.tick = lambda dt: None
    w.affect.present.add("unknown")
    w.run(400)
    assert w.count("seek") == 0


def test_tired_and_quiet_it_dozes_and_a_face_wakes_it():
    w = World(hour=2)
    w.run(200)
    assert w.b.activity != "dozing"  # not before doze_after_s without a conversation
    w.run(200)
    assert w.b.activity == "dozing"
    assert ("phase", "dozing") in w.did and ("emote", "sleepy") in w.did
    glances = w.count("glance")
    w.run(60)
    assert w.count("glance") == glances  # asleep: no looking around
    asyncio.run(w.b.wake("face"))
    assert w.b.activity in ("watching", "looking_around")
    assert ("phase", "idle") in w.did and ("woke",) in w.did and ("gesture", "perk") in w.did


def test_talking_to_it_wakes_it():
    w = World(hour=2)
    w.run(400)
    assert w.b.activity == "dozing"
    w.talking = True
    w.run(1)
    assert w.b.activity == "engaged" and ("woke",) in w.did


def test_it_wakes_up_by_itself_when_rested():
    w = World(hour=2)
    w.run(400)
    assert w.b.activity == "dozing"
    w.affect.s.energy = 0.9
    w.affect.tick = lambda dt: None
    w.run(1)
    assert w.b.activity != "dozing"


def test_a_pet_counts_as_someone_there():
    w = World()
    w.b.on_object("cat", True)
    w.run(10)
    assert w.b.activity == "watching"
    w.b.on_object("cat", False)
    w.run(1)
    assert w.b.activity == "looking_around"


# ---------------------------------------------------------------- body


def solve(frame):
    ik = SoftPicrawler()
    angles, clamped = [], False
    for c in frame:
        a, b, g = ik.coord2polar(list(c))
        lim, j = ik.limit_angle([b, a, g])
        clamped = clamped or lim
        angles.extend(j)
    return angles, clamped


def test_a_glance_wins_over_face_tracking_for_its_hold():
    b = BodyController(BodySettings(deadband_deg=0, camera_on_body=False), solve)
    b.glance(20.0, 5.0, hold_s=1.0)
    for _ in range(25):  # 0.5 s: the tracker keeps reporting a face straight ahead
        b.look(0.0, 0.0)
        b.step(0.02)
    assert b.gaze_target == pytest.approx((20.0, 5.0))
    for _ in range(50):  # after the hold, tracking takes over again
        b.look(0.0, 0.0)
        b.step(0.02)
    assert b.gaze_target == pytest.approx((0.0, 0.0))


def test_dozing_posture_is_low():
    b = BodyController(BodySettings(deadband_deg=0, breath_mm=0, breath_pitch_deg=0), solve)
    b.set_phase("dozing")
    for _ in range(100):
        b.step(0.02)
    assert b.pose.z < -3 and b.pose.pitch < -3
