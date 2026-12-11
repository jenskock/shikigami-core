"""One owner for I2C bus 1 (Robot HAT + OLED): servos first, the OLED in the gaps.

Phase 0 (docs/v2-plan.md) showed what happens when threads share the bus freely:

- every one of the 12 servo writes waited behind an OLED page, so a servo frame took
  44 ms instead of 4 (the body fell to 22 Hz);
- a battery read is two transactions (write the register, read the value); a servo
  write from another thread in between returned garbage.

Everything that talks to bus 1 goes through one ``BusArbiter``:

- **urgent** (servo frames, battery reads): runs whole, nothing in between, and goes
  ahead of any OLED write that is waiting;
- **idle** (OLED writes, one page command or page of data at a time): runs only while
  nobody urgent waits, so it fills the gaps between servo frames.

An urgent user waits for at most the one OLED write already on the wire (about 3 ms
for a 129-byte page at 400 kHz). Bus 1 is the Robot HAT's; GPIO users (ultrasonic, MCU
reset) don't need it.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

T = TypeVar("T")

STATS_S = 60.0  # how often the arbiter logs wait and hold times


class _Times:
    """Wait (for the bus) and hold (on the bus) times of one class of user, in ms."""

    def __init__(self) -> None:
        self.wait: list[float] = []
        self.hold: list[float] = []

    def line(self, name: str) -> str:
        if not self.hold:
            return f"{name} -"
        return (
            f"{name} n={len(self.hold)} wait p95 {_p95(self.wait):.1f} max {max(self.wait):.1f}"
            f" / hold p95 {_p95(self.hold):.1f} max {max(self.hold):.1f} ms"
        )


def _p95(values: list[float]) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(0.95 * len(s)))] if s else 0.0


class BusArbiter:
    def __init__(self, log: logging.Logger | None = None, clock=time.perf_counter) -> None:
        self._cv = threading.Condition()
        self._busy = False
        self._urgent_waiting = 0
        self._log = log or logging.getLogger("shikigami.i2c")
        self._clock = clock
        self._stats_t0 = clock()
        self._urgent = _Times()
        self._idle = _Times()

    @contextlib.contextmanager
    def urgent(self) -> Iterator[None]:
        t0 = self._clock()
        with self._cv:
            self._urgent_waiting += 1
            try:
                while self._busy:
                    self._cv.wait()
            finally:
                self._urgent_waiting -= 1
            self._busy = True
        t1 = self._clock()
        try:
            yield
        finally:
            self._release(self._urgent, t0, t1)

    @contextlib.contextmanager
    def idle(self) -> Iterator[None]:
        t0 = self._clock()
        with self._cv:
            while self._busy or self._urgent_waiting:
                self._cv.wait()
            self._busy = True
        t1 = self._clock()
        try:
            yield
        finally:
            self._release(self._idle, t0, t1)

    def _release(self, times: _Times, t0: float, t1: float) -> None:
        t2 = self._clock()
        with self._cv:
            self._busy = False
            self._cv.notify_all()
            times.wait.append((t1 - t0) * 1000)
            times.hold.append((t2 - t1) * 1000)
            if t2 - self._stats_t0 < STATS_S:
                return
            # hold = time on the bus, incl. any wait for the CPU / GIL inside the write
            line = f"i2c: {self._urgent.line('urgent')}; {self._idle.line('idle')}"
            self._urgent, self._idle, self._stats_t0 = _Times(), _Times(), t2
        self._log.info(line)

    def urgent_fn(self, fn: Callable[..., T]) -> Callable[..., T]:
        def wrapped(*args: Any, **kwargs: Any) -> T:
            with self.urgent():
                return fn(*args, **kwargs)

        return wrapped

    def idle_fn(self, fn: Callable[..., T]) -> Callable[..., T]:
        def wrapped(*args: Any, **kwargs: Any) -> T:
            with self.idle():
                return fn(*args, **kwargs)

        return wrapped

    def guard_crawler(self, crawler: Any) -> None:
        """Make every servo frame urgent: ``servo_move`` (clips) and the body thread both
        write through ``servo_write_all``, so wrapping it on the instance covers both."""
        crawler.servo_write_all = self.urgent_fn(crawler.servo_write_all)
