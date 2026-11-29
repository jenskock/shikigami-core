"""Ultrasonic distance on the PiCrawler: a background thread keeps the newest reading.

One ``robot_hat.Ultrasonic.read`` busy-waits for the echo (up to ~20 ms per try), so
it must never run on the asyncio loop. The reflex loop only reads ``distance_cm``.
Failed reads (the library returns -1 / -2) and out-of-range values are dropped; the
value is the median of the last few good reads, and ``None`` once they are stale.
"""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable

MIN_CM = 2.0  # closer than this the sensor cannot measure


class UltrasonicReader:
    def __init__(
        self,
        read_cm: Callable[[], float],
        *,
        hz: float = 10.0,
        max_cm: float = 300.0,
        stale_s: float = 1.0,
        window: int = 3,
        log: logging.Logger | None = None,
    ) -> None:
        self._read_cm = read_cm
        self._period = 1.0 / hz if hz > 0 else 0.1
        self._max_cm = max_cm
        self._stale_s = stale_s
        self._log = log or logging.getLogger("shikigami.ultrasonic")
        self._lock = threading.Lock()
        self._good: deque[tuple[float, float]] = deque(maxlen=max(1, window))
        self._running = False
        self._thread: threading.Thread | None = None

    def sample(self, now: float | None = None) -> bool:
        """Take one reading; True if it was usable."""
        try:
            cm = float(self._read_cm())
        except Exception:
            self._log.exception("ultrasonic read failed")
            return False
        if not MIN_CM <= cm <= self._max_cm:
            return False
        with self._lock:
            self._good.append((time.monotonic() if now is None else now, cm))
        return True

    def distance_cm(self, now: float | None = None) -> float | None:
        now = time.monotonic() if now is None else now
        with self._lock:
            fresh = [cm for t, cm in self._good if now - t <= self._stale_s]
        return statistics.median(fresh) if fresh else None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="ultrasonic", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        t, self._thread = self._thread, None
        if t is not None:
            t.join(1.0)

    def _run(self) -> None:
        misses = 0
        while self._running:
            started = time.monotonic()
            if self.sample():
                if misses >= 50:
                    self._log.info("ultrasonic: readings are back")
                misses = 0
            else:
                misses += 1
                if misses == 50:
                    self._log.warning(
                        "ultrasonic: no valid reading for a while — sensor unplugged or "
                        "nothing within range?"
                    )
            time.sleep(max(0.0, self._period - (time.monotonic() - started)))


def robot_hat_reader(trig: str, echo: str) -> Callable[[], float]:  # pragma: no cover - Pi
    """``read_cm`` backed by the Robot HAT. Imports robot_hat, so only call on the Pi."""
    from robot_hat import Pin, Ultrasonic  # type: ignore

    sensor = Ultrasonic(Pin(trig), Pin(echo))
    return lambda: sensor.read(times=2)
