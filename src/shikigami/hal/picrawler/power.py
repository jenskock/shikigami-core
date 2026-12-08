"""Power guard: keep the PiCrawler from browning itself out.

Pi, 12 servos and the speaker share one 5 V regulator on the Robot HAT. Fast moves on
a weak battery pull it under the Pi's minimum and the Pi crashes mid-move (seen
during the dance). The guard watches two things:

- the Pi's under-voltage alarm, polled a few times a second. When it fires, moves stop
  after the current keyframe and stay off for ``dip_hold_s``;
- the battery voltage (``BatteryMonitor``, a one-minute median). Below ``min_move_v``
  heavy moves (walk, turn, dance, push-ups) are refused; below ``critical_v`` the app
  is told to lie down and power off cleanly before the battery does it.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .battery import BatteryMonitor

HWMON = Path("/sys/class/hwmon")


class PowerLow(RuntimeError):
    """A move refused or stopped because the power supply is too weak."""


class PowerGuard:
    def __init__(
        self,
        undervolt: Callable[[], bool] | None,
        battery: BatteryMonitor | None,
        *,
        min_move_v: float = 7.2,
        critical_v: float = 6.6,
        dip_hold_s: float = 30.0,
        poll_s: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
        log: logging.Logger | None = None,
    ) -> None:
        self._undervolt = undervolt
        self._battery = battery
        self._min_move_v = min_move_v
        self._critical_v = critical_v
        self._hold = dip_hold_s
        self._poll_s = poll_s
        self._clock = clock
        self._log = log or logging.getLogger("shikigami.power")
        self._dip_at = float("-inf")
        self._dipping = False
        self._critical_sent = False
        self._running = False
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        # Called from the guard thread: a fresh under-voltage dip / battery nearly empty.
        self.on_dip: Callable[[], None] | None = None
        self.on_critical: Callable[[float], None] | None = None

    def tripped(self) -> bool:
        """Under-voltage now or within the last ``dip_hold_s``: no moves."""
        return self._clock() - self._dip_at < self._hold

    def refuse_reason(self) -> str | None:
        """Why a heavy move must not start now; None = go ahead."""
        if self.tripped():
            return "power dipped too low a moment ago; resting before moving again"
        volts = self._battery.volts if self._battery is not None else None
        if volts is not None and volts < self._min_move_v:
            return f"battery too low for big moves ({volts:.1f} V); please charge me"
        return None

    def poll(self) -> None:
        """One check; the guard thread calls this every ``poll_s``."""
        if self._undervolt is not None:
            try:
                low = self._undervolt()
            except Exception:
                self._log.exception("under-voltage read failed")
                low = False
            if low:
                self._dip_at = self._clock()
                if not self._dipping:
                    self._log.warning("under-voltage: stopping moves for %.0f s", self._hold)
                    if self.on_dip is not None:
                        self.on_dip()
            self._dipping = low
        volts = self._battery.volts if self._battery is not None else None
        if volts is None:
            return
        if volts < self._critical_v and not self._critical_sent:
            self._critical_sent = True
            self._log.error("battery critical (%.2f V): powering off", volts)
            if self.on_critical is not None:
                self.on_critical(volts)
        elif volts > self._critical_v + 0.3:
            self._critical_sent = False  # charged again

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._wake.clear()
        self._thread = threading.Thread(target=self._run, name="power", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._wake.set()
        t, self._thread = self._thread, None
        if t is not None:
            t.join(1.0)

    def _run(self) -> None:
        while self._running:
            self.poll()
            self._wake.wait(self._poll_s)


def pi_undervoltage() -> Callable[[], bool] | None:  # pragma: no cover - Pi
    """The Pi's "under-voltage now" flag: hwmon ``rpi_volt``, else ``vcgencmd``."""
    for d in sorted(HWMON.glob("hwmon*")):
        try:
            name = (d / "name").read_text().strip()
        except OSError:
            continue
        alarm = d / "in0_lcrit_alarm"
        if name == "rpi_volt" and alarm.exists():
            return lambda: alarm.read_text().strip() == "1"
    if shutil.which("vcgencmd"):

        def throttled() -> bool:
            out = subprocess.run(
                ["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2
            ).stdout
            return bool(int(out.strip().split("=")[1], 16) & 0x1)  # bit 0: under-voltage now

        return throttled
    return None
