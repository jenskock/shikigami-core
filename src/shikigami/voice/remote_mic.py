"""Push-to-talk from the dashboard: the browser's mic feeds the voice pipeline.

A phone or laptop held close to the mouth, with the browser's own echo cancellation
and noise suppression, hears far better than the robot's mic next to its servos.

While the button is held, the robot's own mic is ignored; on release a short run of
silence follows, so the VAD sees the utterance end and the turn closes as usual.
The echo guard does not apply: holding the button is an explicit "I am talking now"
(and interrupts the robot like any barge-in).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable

import numpy as np

from ..hal.sim.audio import mic_level
from .resample import Downsampler, to_int16

# Silence after release: longer than the VAD stop time plus the turn's speech timeout.
TAIL_SECS = 1.0
FRAME_SECS = 0.02

Sink = Callable[[bytes], Awaitable[None]]


class RemoteMic:
    def __init__(self, *, log: logging.Logger | None = None) -> None:
        self._log = log or logging.getLogger("shikigami.voice.remote_mic")
        self._sink: Sink | None = None
        self._rate = 16000
        self._on_level: Callable[[float], None] | None = None
        self._owner: object | None = None
        self._held = False
        self._quiet_until = 0.0
        self._tail: asyncio.Task | None = None
        self._down: Downsampler | None = None

    # ------------------------------------------------------------ pipeline side

    def attach(
        self,
        sink: Sink | None,
        rate: int = 16000,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        """The mic input transport registers here while it runs (None = gone)."""
        self._sink = sink
        self._rate = rate
        self._on_level = on_level

    @property
    def available(self) -> bool:
        return self._sink is not None

    @property
    def suppressing_local(self) -> bool:
        """True while someone talks through the dashboard (and during the tail)."""
        return self._held or time.monotonic() < self._quiet_until

    # ------------------------------------------------------------- browser side

    async def press(self, owner: object) -> None:
        if self._tail is not None:
            self._tail.cancel()
            self._tail = None
        self._owner = owner
        self._down = None  # fresh filter state for each utterance
        self._held = True
        self._log.info("push-to-talk: down")

    async def audio(self, owner: object, pcm: bytes, rate: int) -> None:
        """Mono int16 PCM from the browser at ``rate``, while the button is held."""
        if not self._held or owner is not self._owner or self._sink is None:
            return
        samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16)
        if self._down is None or self._down.src != rate:
            self._down = Downsampler(rate, self._rate)
        out = to_int16(self._down(samples))
        if out.size == 0:
            return
        if self._on_level is not None:
            self._on_level(mic_level(float(np.sqrt(np.mean(out.astype(np.float32) ** 2)))))
        await self._sink(out.tobytes())

    async def release(self, owner: object) -> None:
        if owner is not self._owner or not self._held:
            return
        self._held = False
        self._quiet_until = time.monotonic() + TAIL_SECS + 0.2
        self._log.info("push-to-talk: up")
        self._tail = asyncio.create_task(self._send_tail(), name="remote-mic-tail")

    async def _send_tail(self) -> None:
        silence = bytes(int(self._rate * FRAME_SECS) * 2)
        with contextlib.suppress(asyncio.CancelledError):
            for _ in range(int(TAIL_SECS / FRAME_SECS)):
                if self._sink is None:
                    break
                await self._sink(silence)
                await asyncio.sleep(FRAME_SECS)
            if self._on_level is not None:
                self._on_level(0.0)


__all__ = ["RemoteMic"]
