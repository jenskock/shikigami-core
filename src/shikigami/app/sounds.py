"""When Kogane makes a short interjection between words, and when it keeps quiet.

Local and instant (no LLM): "Oh, hey!" when someone it knows arrives, "Oh? Hallo?" for
a stranger, "Ooh!" for a pet, "Huch!" when touched, a yawn at bedtime, and now and then
a "Hm…" while it thinks about an answer. The lines are recorded once in its own voice
(``voice/voice_lines.py``); without them it stays silent.

So it does not get annoying:

- never while the robot speaks or someone talks, never when told to be quiet;
- at most one line every ``min_gap_s``;
- the "Hm…" only right after someone spoke (not mid-turn), only when the answer takes
  longer than ``hm_after_s``, only with ``hm_chance``, and at most every
  ``hm_min_gap_s``.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from ..config import SoundsConfig
from ..voice.voice_lines import VoiceLines


class SoundReactions:
    def __init__(
        self,
        cfg: SoundsConfig,
        lines: VoiceLines | None,
        *,
        play: Callable[[bytes], Awaitable[bool]],
        quiet: Callable[[], bool],
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self._cfg = cfg
        self._lines = lines
        self._play = play
        self._quiet = quiet  # robot speaking, someone talking, or told to be quiet
        self._clock = clock
        self._rng = rng or random.Random()
        self._log = log or logging.getLogger("shikigami.sounds")
        self._last = -1e9
        self._last_hm = -1e9
        self._phase = "idle"
        self._hm_task: asyncio.Task | None = None

    async def say(self, moment: str, *, chance: float = 1.0, force: bool = False) -> bool:
        """A line for ``moment`` if the gates allow it. ``force`` skips the gap (bedtime)."""
        why = self._why_not(moment, chance, force)
        if why is not None:
            self._log.info("no %s line: %s", moment, why)
            return False
        line = self._lines.pick(moment) if self._lines is not None else None
        if line is None:
            self._log.info("no %s line: none recorded", moment)
            return False
        self._last = self._clock()
        ok = await self._play(_scaled(line.pcm, self._cfg.volume))
        self._log.info("says: %s (%s)" if ok else "could not play %s (%s)", line.text, moment)
        return ok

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

    async def on_arrived(self, event: Any) -> None:
        name = str((event.payload or {}).get("name") or "unknown")
        await self.say("greet_stranger" if name == "unknown" else "greet_known")

    async def on_object(self, _event: Any) -> None:
        await self.say("pet", chance=0.7)

    async def on_wake(self) -> None:
        await self.say("waking", force=True)

    async def on_touch(self, _event: Any) -> None:
        await self.say("startled")

    def on_phase(self, phase: str) -> None:
        """Conversation phase from the voice session (sync: called inside the pipeline)."""
        before, self._phase = self._phase, phase
        if self._hm_task is not None and phase != "thinking":
            self._hm_task.cancel()
            self._hm_task = None
        if phase == "thinking" and before == "listening":  # someone just finished talking
            self._hm_task = asyncio.get_running_loop().create_task(self._maybe_hm())

    async def _maybe_hm(self) -> None:
        await asyncio.sleep(self._cfg.hm_after_s)
        if self._phase != "thinking":
            return  # the answer came quickly: no filler needed
        if self._clock() - self._last_hm < self._cfg.hm_min_gap_s:
            self._log.info("no thinking line: last one under %g s ago", self._cfg.hm_min_gap_s)
            return
        if self._rng.random() >= self._cfg.hm_chance:
            self._log.info("no thinking line: chance (%.0f%%)", 100 * self._cfg.hm_chance)
            return
        if await self.say("thinking"):
            self._last_hm = self._clock()


def _scaled(pcm: bytes, volume: float) -> bytes:
    if volume >= 0.999:
        return pcm
    s = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * max(0.0, volume)
    return s.astype(np.int16).tobytes()
