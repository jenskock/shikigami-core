"""When Kogane says a short stored line, and when it keeps quiet.

Local and instant (no LLM), only for moments the model doesn't talk about: "Oh, schau
mal!" for a pet, "Huch!" when touched, "Ich bin müde…" at bedtime, "Wie bitte?" when
speech wasn't understood, no network, low battery (they work offline), an obstacle,
starting up and good night. Never where the model speaks next (thinking, looking
something up, greeting, waking): those lines ran into its answer. The lines are
recorded once in its own voice (``voice/voice_lines.py``); without them it stays
silent. Each is said in the variant that fits its mood (happy / neutral / tired).

So it does not get annoying:

- never while the robot speaks or someone talks, never when told to be quiet;
- at most one line every ``min_gap_s``.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from ..config import SoundsConfig
from ..voice.voice_lines import Line, VoiceLines

NOT_UNDERSTOOD_GAP_S = 30.0  # "Wie bitte?" at most this often
OFFLINE_GAP_S = 300.0  # "mein WLAN ist weg" at most every 5 min


class SoundReactions:
    def __init__(
        self,
        cfg: SoundsConfig,
        lines: VoiceLines | None,
        *,
        play: Callable[[bytes], Awaitable[bool]],
        quiet: Callable[[], bool],
        mood: Callable[[], str] = lambda: "neutral",
        engaged: Callable[[], bool] = lambda: True,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self._cfg = cfg
        self._lines = lines
        self._play = play
        self._quiet = quiet  # robot speaking, someone talking, or told to be quiet
        self._mood = mood  # happy | neutral | tired, from the inner state
        self._engaged = engaged  # someone in view or a recent conversation
        self._last_trouble: dict[str, float] = {}
        self._clock = clock
        self._rng = rng or random.Random()
        self._log = log or logging.getLogger("shikigami.sounds")
        self._last = -1e9

    async def say(self, moment: str, *, chance: float = 1.0, force: bool = False) -> Line | None:
        """A line for ``moment`` if the gates allow it. ``force`` skips the gap (bedtime).

        Returns the line said (its ``secs`` tell how long it plays), or None."""
        why = self._why_not(moment, chance, force)
        if why is not None:
            self._log.info("no %s line: %s", moment, why)
            return None
        mood = self._mood()
        line = self._lines.pick(moment, mood) if self._lines is not None else None
        if line is None:
            self._log.info("no %s line: none recorded", moment)
            return None
        self._last = self._clock()
        ok = await self._play(_scaled(line.pcm, self._cfg.volume))
        self._log.info(
            "says: %s (%s, %s)" if ok else "could not play %s (%s, %s)", line.text, moment, mood
        )
        return line if ok else None

    def _why_not(self, moment: str, chance: float, force: bool) -> str | None:
        """None = may speak; else the reason, for the log."""
        if not self._cfg.enabled:
            return "sounds off"
        if self._lines is None:
            return "no voice lines recorded (make voice-lines)"
        if self._quiet():
            return "someone is speaking or told quiet"
        if not force and self._clock() - self._last < self._cfg.min_gap_s:
            return f"last line under {self._cfg.min_gap_s:g} s ago"
        if chance < 1.0 and self._rng.random() >= chance:
            return f"chance ({chance:.0%})"
        return None

    # ------------------------------------------------------------ triggers

    async def on_object(self, _event: Any) -> None:
        await self.say("pet", chance=0.7)

    async def on_touch(self, _event: Any) -> None:
        await self.say("startled")

    async def on_obstacle(self, _event: Any) -> None:
        await self.say("obstacle")

    async def on_trouble(self, kind: str) -> None:
        """From the voice session: "not_understood" or "offline"."""
        gap = OFFLINE_GAP_S if kind == "offline" else NOT_UNDERSTOOD_GAP_S
        since = self._clock() - self._last_trouble.get(kind, -1e9)
        if since < gap:
            self._log.info("no %s line: last one %.0f s ago", kind, since)
            return
        if kind == "not_understood" and not self._engaged():
            self._log.info("no not_understood line: nobody here, probably a noise")
            return
        if await self.say(kind, force=kind == "offline"):
            self._last_trouble[kind] = self._clock()

    async def hello(self) -> None:
        await self.say("hello", force=True)

    async def battery(self, empty: bool) -> Line | None:
        """Low or empty battery, said locally (no network needed). None: not said."""
        return await self.say("battery_empty" if empty else "battery_low", force=True)

    async def goodnight(self) -> Line | None:
        return await self.say("goodnight", force=True)


def _scaled(pcm: bytes, volume: float) -> bytes:
    if volume >= 0.999:
        return pcm
    s = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * max(0.0, volume)
    return s.astype(np.int16).tobytes()
