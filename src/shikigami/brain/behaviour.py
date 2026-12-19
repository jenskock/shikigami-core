"""What Kogane does on its own between conversations (V2 phase 5).

Twice a second the selector picks one activity from the situation and the inner state
(``brain/affect.py``):

- **engaged**: someone is talking to it (or did a moment ago). The conversation leads;
  nothing extra.
- **dozing**: tired and nobody has talked to it for a while. It sinks down, the eyes get
  sleepy, the breathing slow and deep. A face, a voice or a touch wakes it ("Hm?").
- **seeking**: someone it knows is there, it is lonely or bored, and nobody has said
  anything for a while: it starts a little chat on its own (rarely; never when told
  quiet). Lonely: a friendly question. Bored: a remark about what it sees, a question
  about what they are doing, or something from earlier today.
- **watching**: someone (or a pet) is in view. The camera tracking follows them; now
  and then it glances aside for a moment, as people do.
- **looking around**: nobody there. It glances around and up now and then: more often
  when bored, less when tired. Looking up also finds faces from the floor.

Pure logic plus a small ``Actions`` bundle the app fills in, so it runs without a robot.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from ..config import BehaviourConfig
from .affect import Affect

ACTIVITIES = ("engaged", "dozing", "seeking", "watching", "looking_around")


@dataclass
class Actions:
    """What the behaviour may do. Every call is cheap and may refuse (returns False)."""

    glance: Callable[[float, float, float], bool]  # yaw, pitch (deg), hold (s)
    eyes: Callable[[float, float], Awaitable[None]]  # image x, y
    set_phase: Callable[[str], None]  # "dozing" / "idle" posture
    emote: Callable[[str], Awaitable[None]]
    gesture: Callable[[str], bool]
    seek: Callable[[str, str], Awaitable[bool]]  # name, "lonely"/"bored" -> line started
    woke: Callable[[], Awaitable[None]]  # after waking (the face and perk are done)
    conversing: Callable[[], bool]  # someone speaking or the robot busy with a turn
    last_turn: Callable[[], float]  # monotonic time of the last turn; 0 = none yet
    note: Callable[[str], Awaitable[object]] | None = None  # "dozed" / "woke" -> event log


class Behaviour:
    def __init__(
        self,
        cfg: BehaviourConfig,
        affect: Affect,
        actions: Actions,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self._cfg = cfg
        self._affect = affect
        self._a = actions
        self._clock = clock
        self._rng = rng or random.Random()
        self._log = log or logging.getLogger("shikigami.behaviour")
        self.activity = "looking_around"
        self._since = clock()
        self._started = clock()  # start-up counts as "just talked" for dozing and seeking
        self._next_glance = clock() + 3.0
        self._last_seek = -1e12
        self._seek_why = "lonely"
        self.pets: set[str] = set()  # kinds of animal in view (object_appeared / _gone)

    # ------------------------------------------------------------ events

    def on_object(self, label: str, present: bool) -> None:
        (self.pets.add if present else self.pets.discard)(label)

    async def wake(self, why: str) -> None:
        """Something happened (face, voice, touch): a dozing robot wakes up."""
        if self.activity != "dozing":
            return
        self._log.info("waking up (%s)", why)
        await self._note("woke")
        self._a.set_phase("idle")
        await self._a.emote("neutral")
        self._a.gesture("perk")
        await self._a.woke()
        self._switch("watching" if self._someone_here() else "looking_around")

    # ------------------------------------------------------------ choosing

    def _someone_here(self) -> bool:
        return bool(self._affect.present or self.pets)

    def _known_here(self) -> list[str]:
        return sorted(n for n in self._affect.present if n != "unknown")

    def choose(self) -> str:
        c, s, now = self._cfg, self._affect.s, self._clock()
        turn = self._a.last_turn()
        if self._a.conversing() or (turn > 0 and now - turn < c.engaged_s):
            return "engaged"
        if self.activity == "dozing":
            return "dozing"  # only wake() ends a doze: a quiet room keeps it asleep
        quiet_for = now - max(turn, self._started)
        tired = s.energy < c.doze_energy and quiet_for > c.doze_after_s
        if tired and (not self._someone_here() or s.energy < c.doze_energy - 0.1):
            return "dozing"
        if (
            self._known_here()
            and quiet_for > c.seek_after_s
            and now - self._last_seek > c.seek_cooldown_s
        ):
            if s.social > c.seek_social:
                self._seek_why = "lonely"
                return "seeking"
            if s.boredom > c.seek_boredom and s.energy >= c.doze_energy + 0.1:
                self._seek_why = "bored"
                return "seeking"
        if self._someone_here():
            return "watching"
        return "looking_around"

    async def _note(self, kind: str) -> None:
        if self._a.note is not None:
            await self._a.note(kind)

    def _switch(self, activity: str) -> None:
        if activity != self.activity:
            self._log.info("activity: %s -> %s", self.activity, activity)
            self.activity = activity
            self._since = self._clock()

    # ------------------------------------------------------------ acting

    async def tick(self) -> None:
        if self.activity == "dozing" and self._affect.s.energy > self._cfg.doze_energy + 0.25:
            await self.wake("rested")  # morning: slept enough
        nxt = self.choose()
        if nxt != self.activity:
            if self.activity == "dozing" and nxt == "engaged":
                await self.wake("voice")  # talked to while dozing
            elif nxt == "dozing":
                self._log.info("dozing off")
                await self._note("dozed")
                self._a.set_phase("dozing")
                await self._a.emote("sleepy")
            self._switch(nxt)
        match self.activity:
            case "seeking":
                await self._seek()
            case "looking_around":
                await self._look_around()
            case "watching":
                await self._glance_aside()

    async def _seek(self) -> None:
        self._last_seek = self._clock()  # one try per cooldown, said or not
        names = self._known_here()
        if names and await self._a.seek(names[0], self._seek_why):
            self._log.info("seeking company: %s (%s)", names[0], self._seek_why)
        self._switch("watching")

    async def _look_around(self) -> None:
        now = self._clock()
        if now < self._next_glance:
            return
        s, c = self._affect.s, self._cfg
        yaw = self._rng.uniform(-c.look_yaw_deg, c.look_yaw_deg)
        pitch = self._rng.uniform(-1.0, c.look_up_deg)  # mostly up: faces are up there
        await self._look(yaw, pitch, self._rng.uniform(1.5, 3.0))
        lo, hi = c.glance_every_s
        # bored = sooner; tired = later
        pace = (1.0 - 0.5 * s.boredom) * (1.0 + 1.0 * max(0.0, 0.6 - s.energy))
        self._next_glance = now + self._rng.uniform(lo, hi) * pace

    async def _glance_aside(self) -> None:
        now = self._clock()
        if now < self._next_glance:
            return
        side = self._rng.choice((-1.0, 1.0))
        await self._look(side * self._rng.uniform(8.0, 15.0), self._rng.uniform(-2.0, 3.0), 0.9)
        lo, hi = self._cfg.glance_aside_every_s
        self._next_glance = now + self._rng.uniform(lo, hi)

    async def _look(self, yaw: float, pitch: float, hold: float) -> None:
        # eyes first (they lead), then the body
        await self._a.eyes(max(-1.0, min(1.0, -yaw / 25.0)), max(-1.0, min(1.0, pitch / 7.0)))
        self._a.glance(yaw, pitch, hold)
