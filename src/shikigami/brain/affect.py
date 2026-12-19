"""Kogane's inner state (V2 phase 3): mood plus three slow drives.

- **valence** (-1 unhappy .. 1 happy) and **arousal** (0 calm .. 1 excited): the mood.
  Events nudge them; they drift back to a resting point over minutes.
- **energy** (0 .. 1): follows the time of day (awake by day, sleepy at night) and the
  battery, slowly.
- **social** (0 .. 1): the need for company. It rises while nobody is around (an hour
  or so) and falls while someone is there or talks to it.
- **boredom** (0 .. 1): rises while nothing new happens; anything new resets it.

It shows in the body (posture, breathing), the eyes (drooping lids when tired) and the
LLM prompt (a short mood line, so the words fit the body). Saved in the memory store, so
a restart does not reset it; the time it was off is caught up on load.

Pure logic: the app feeds events and the clock and reads ``body_tone`` / ``eye_tired``
/ ``describe``.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Protocol

from ..config import AffectConfig

KV_KEY = "affect"
_MAX_CATCH_UP_S = 12 * 3600  # off longer than this: as if it had been off this long

# Where the LLM's own faces pull the mood (valence, arousal): its feelings feed back.
EMOTE_VA: dict[str, tuple[float, float]] = {
    "happy": (0.6, 0.6),
    "love": (0.8, 0.4),
    "curious": (0.2, 0.6),
    "surprised": (0.1, 0.8),
    "mischievous": (0.4, 0.7),
    "focused": (0.0, 0.5),
    "neutral": (0.0, 0.4),
    "confused": (-0.1, 0.5),
    "sad": (-0.6, 0.2),
    "scared": (-0.5, 0.8),
    "angry": (-0.5, 0.7),
    "sleepy": (0.0, 0.1),
}


class KV(Protocol):
    def get_value(self, key: str, default: str | None = None) -> str | None: ...
    def set_value(self, key: str, value: str) -> None: ...


@dataclass
class AffectState:
    valence: float = 0.1
    arousal: float = 0.4
    energy: float = 0.8
    social: float = 0.3
    boredom: float = 0.2
    saved_at: float = 0.0  # wall clock


@dataclass(frozen=True)
class BodyTone:
    """What the mood does to the body (added to its posture and breathing)."""

    z: float = 0.0  # mm: higher when alert, lower when tired or sad
    pitch: float = 0.0  # deg: head up when happy and awake, down when sad or tired
    breath_rate: float = 1.0  # x the normal breathing rate
    breath_depth: float = 1.0  # x the normal breathing depth


def _approach(x: float, target: float, dt: float, tau: float) -> float:
    """First-order move towards ``target`` with time constant ``tau`` (s)."""
    if tau <= 0:
        return target
    return target + (x - target) * math.exp(-dt / tau)


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class Affect:
    def __init__(
        self,
        cfg: AffectConfig,
        kv: KV | None = None,
        *,
        clock: Callable[[], float] = time.time,
        hour: Callable[[], float] | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self._cfg = cfg
        self._kv = kv
        self._clock = clock
        self._hour = hour or _local_hour
        self._log = log or logging.getLogger("shikigami.affect")
        self.s = AffectState()
        self.present: set[str] = set()  # who is in view (person_arrived / person_left)
        self.battery_pct: int | None = None
        self._last_turn = -1e12

    # ------------------------------------------------------------ persistence

    def load(self) -> None:
        raw = self._kv.get_value(KV_KEY) if self._kv is not None else None
        if not raw:
            self.s.energy = self._energy_target()
            return
        try:
            data = json.loads(raw)
            self.s = AffectState(**{k: float(v) for k, v in data.items()})
        except (ValueError, TypeError) as exc:
            self._log.warning("affect: stored state unreadable (%s), starting fresh", exc)
            return
        off = _clip(self._clock() - self.s.saved_at, 0.0, _MAX_CATCH_UP_S)
        self._advance(off)  # nobody was around while it was off
        self._log.info("affect: back after %.0f min: %s", off / 60, self.describe())

    def save(self) -> None:
        if self._kv is None:
            return
        self.s.saved_at = self._clock()
        self._kv.set_value(KV_KEY, json.dumps(asdict(self.s)))

    # ------------------------------------------------------------ events

    def _nudge(self, dv: float = 0.0, da: float = 0.0) -> None:
        self.s.valence = _clip(self.s.valence + dv, -1.0, 1.0)
        self.s.arousal = _clip(self.s.arousal + da, 0.0, 1.0)

    def on_arrived(self, name: str) -> None:
        self.present.add(name)
        if name == "unknown":
            self._nudge(0.05, 0.25)
        else:  # someone it knows: glad
            self._nudge(0.25, 0.3)
            self.s.social = _clip(self.s.social - 0.4, 0.0, 1.0)
        self.s.boredom = _clip(self.s.boredom - 0.4, 0.0, 1.0)

    def on_left(self, name: str) -> None:
        self.present.discard(name)
        if name != "unknown":
            self._nudge(-0.05, -0.05)

    def on_turn(self) -> None:
        """Someone talked to it."""
        self._last_turn = self._clock()
        self._nudge(0.04, 0.08)
        self.s.social = _clip(self.s.social - 0.12, 0.0, 1.0)
        self.s.boredom = _clip(self.s.boredom - 0.25, 0.0, 1.0)

    def on_pet(self) -> None:
        self._nudge(0.15, 0.25)
        self.s.boredom = _clip(self.s.boredom - 0.4, 0.0, 1.0)

    def on_touch(self) -> None:
        self._nudge(0.05, 0.3)

    def on_emote(self, name: str) -> None:
        """The LLM's own face pulls the mood a little towards it."""
        va = EMOTE_VA.get(name.lower().strip())
        if va is None:
            return
        k = 0.15
        self.s.valence = _clip(self.s.valence + k * (va[0] - self.s.valence), -1.0, 1.0)
        self.s.arousal = _clip(self.s.arousal + k * (va[1] - self.s.arousal), 0.0, 1.0)

    def on_told_quiet(self) -> None:
        self._nudge(-0.1, -0.1)

    # ------------------------------------------------------------ time

    def tick(self, dt: float) -> None:
        self._advance(max(0.0, dt))

    def _advance(self, dt: float) -> None:
        if dt <= 0:
            return
        s, c = self.s, self._cfg
        company = bool(self.present) or self._clock() - self._last_turn < 120
        # mood drifts back to resting: a little positive, lower after long loneliness
        # (a lower resting point, not a running drag: stable for any dt, e.g. a restart)
        lonely = _clip((s.social - 0.6) / 0.4, 0.0, 1.0)
        resting = c.resting_valence - 0.3 * lonely
        s.valence = _approach(s.valence, resting, dt, c.mood_tau_s)
        s.arousal = _approach(s.arousal, 0.15 + 0.4 * s.energy, dt, c.mood_tau_s / 2)
        s.energy = _approach(s.energy, self._energy_target(), dt, c.energy_tau_s)
        if company:
            s.social = _approach(s.social, 0.0, dt, c.social_fall_tau_s)
        else:
            s.social = _approach(s.social, 1.0, dt, c.social_rise_tau_s)
        s.boredom = _approach(s.boredom, 1.0, dt, c.boredom_tau_s)

    def _energy_target(self) -> float:
        """Awake by day, sleepy at night, ramps around waking and bed time; low battery tires."""
        c, h = self._cfg, self._hour()
        wake, bed = c.wake_hour, c.bed_hour
        night, day = 0.2, 1.0
        if wake <= h < wake + 1.5:
            e = night + (day - night) * (h - wake) / 1.5
        elif wake + 1.5 <= h < bed - 1.5:
            e = day
        elif bed - 1.5 <= h < bed:
            e = day - (day - night) * (h - (bed - 1.5)) / 1.5
        else:
            e = night
        if self.battery_pct is not None and self.battery_pct < 30:
            e *= 0.5 + self.battery_pct / 60
        return e

    # ------------------------------------------------------------ outputs

    def body_tone(self) -> BodyTone:
        s = self.s
        tired = _clip((0.55 - s.energy) / 0.35, 0.0, 1.0)  # 0 awake .. 1 very tired
        return BodyTone(
            z=_clip(3.0 * (s.arousal - 0.4) - 3.0 * tired + 1.0 * s.valence, -4.0, 3.0),
            pitch=_clip(3.0 * s.valence - 3.0 * tired + 1.5 * (s.arousal - 0.4), -4.0, 3.0),
            breath_rate=_clip(0.75 + 0.6 * s.arousal, 0.7, 1.4),
            breath_depth=_clip(0.8 + 0.6 * tired + 0.2 * s.arousal, 0.7, 1.5),
        )

    def eye_tired(self) -> float:
        """0 awake .. 1 heavy lids."""
        return _clip((0.5 - self.s.energy) / 0.3, 0.0, 1.0)

    def voice_mood(self) -> str:
        """Which variant of a voice line fits: "tired", "happy" or "neutral"."""
        s = self.s
        if s.energy < 0.35:
            return "tired"
        if s.valence > 0.35 and s.arousal >= 0.4:
            return "happy"
        return "neutral"

    def describe(self) -> str:
        """A short English mood line for the LLM prompt and the dashboard."""
        s = self.s
        parts: list[str] = []
        if s.valence > 0.4:
            parts.append("happy")
        elif s.valence > 0.15:
            parts.append("content")
        elif s.valence < -0.35:
            parts.append("down")
        elif s.valence < -0.1:
            parts.append("a bit low")
        else:
            parts.append("calm")
        if s.energy < 0.3:
            parts.append("sleepy")
        elif s.energy < 0.5:
            parts.append("a bit tired")
        elif s.arousal > 0.7:
            parts.append("lively")
        if s.social > 0.7:
            parts.append("would like some company")
        if s.boredom > 0.75 and s.energy >= 0.5:
            parts.append("a little bored")
        return ", ".join(parts)


def _local_hour() -> float:
    now = datetime.now()
    return now.hour + now.minute / 60.0
