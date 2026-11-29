"""PiCrawler battery: Robot HAT voltage (ADC A4), smoothed, as an estimated percentage.

The pack is 2S Li-ion (7.4 V nominal, 8.4 V full). Voltage sags while servos and the
speaker draw current, so the value is the median of the last minute of reads and the
percentage is an estimate from a resting Li-ion curve — good for "about 40 %", not
for exact numbers.
"""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable

# Resting Li-ion cell voltage -> state of charge (%), interpolated between points.
CELL_CURVE: tuple[tuple[float, float], ...] = (
    (3.30, 0.0),
    (3.50, 8.0),
    (3.60, 18.0),
    (3.70, 35.0),
    (3.80, 52.0),
    (3.90, 66.0),
    (4.00, 80.0),
    (4.10, 91.0),
    (4.20, 100.0),
)


def percent_from_voltage(volts: float, cells: int = 2) -> int:
    cell = volts / max(1, cells)
    if cell <= CELL_CURVE[0][0]:
        return 0
    for (v0, p0), (v1, p1) in zip(CELL_CURVE, CELL_CURVE[1:], strict=False):
        if cell <= v1:
            return int(round(p0 + (p1 - p0) * (cell - v0) / (v1 - v0)))
    return 100


class BatteryMonitor:
    def __init__(
        self,
        read_volts: Callable[[], float],
        *,
        cells: int = 2,
        every_s: float = 5.0,
        window: int = 12,
        log: logging.Logger | None = None,
    ) -> None:
        self._read = read_volts
        self._cells = cells
        self._every = every_s
        self._log = log or logging.getLogger("shikigami.battery")
        self._lock = threading.Lock()
        self._volts: deque[float] = deque(maxlen=max(1, window))
        self._running = False
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> bool:
        try:
            v = float(self._read())
        except Exception:
            self._log.exception("battery read failed")
            return False
        if not 1.0 <= v <= 5.0 * self._cells:  # unplugged ADC / nonsense
            return False
        with self._lock:
            self._volts.append(v)
        return True

    @property
    def volts(self) -> float | None:
        with self._lock:
            return round(statistics.median(self._volts), 2) if self._volts else None

    @property
    def percent(self) -> int | None:
        v = self.volts
        return None if v is None else percent_from_voltage(v, self._cells)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._wake.clear()
        self._thread = threading.Thread(target=self._run, name="battery", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._wake.set()
        t, self._thread = self._thread, None
        if t is not None:
            t.join(1.0)

    def _run(self) -> None:
        while self._running:
            started = time.monotonic()
            self.sample()
            self._wake.wait(max(0.0, self._every - (time.monotonic() - started)))


def robot_hat_volts() -> Callable[[], float]:  # pragma: no cover - Pi
    from robot_hat.utils import get_battery_voltage  # type: ignore

    return get_battery_voltage
