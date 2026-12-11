#!/usr/bin/env python3
"""Phase 0 spike (docs/v2-plan.md): can the PiCrawler keep its body moving all the time?

V2 drives the body continuously: a new pose over planted feet many times a second,
written straight to all 12 servos. Two things could stop that:

- the servo write rate: every servo is one I2C write to the Robot HAT, and the OLED
  shares the bus;
- power: Pi, servos and speaker share one 5 V regulator, and fast moves already
  browned the Pi out.

The script stands the robot up, then:

1. bench: times servo writes and IK while standing still;
2. baseline: holds still for a while and records the battery voltage;
3. motion: breathing, sway, tilts and glances (``--profile calm|lively|max|sweep``)
   at ``--hz`` for ``--minutes``, logging loop timing, battery voltage and the Pi's
   under-voltage flag. An under-voltage dip stops the motion (``--keep-going`` runs on);
4. rest: lowers the body and lets the servos go limp (``--stay-standing`` skips it).

A per-second CSV goes to ``logs/``; the summary at the end is for pasting back.
The Robot HAT has no current sensor, so current shows only as battery sag
(moving vs. holding still).

On the robot (stops the service first): make body-spike SPIKE_ARGS="--profile sweep"
Mac dry run (SoftPicrawler, no hardware): uv run python scripts/body_spike.py --soft --fast
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import math
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from shikigami.hal.picrawler import gaits
from shikigami.hal.picrawler.i2c_bus import BusArbiter
from shikigami.hal.picrawler.motion import PicrawlerMotion
from shikigami.hal.picrawler.power import pi_undervoltage
from shikigami.hal.picrawler.soft import SoftPicrawler
from shikigami.hal.picrawler.spike import PROFILES, IdleMotion

REPO = Path(__file__).resolve().parent.parent
FADE_S = 2.0  # motion fades in and out at both ends of every segment
BENCH_WRITES = 300
BASELINE_S = 20.0
DIP_WAIT_S = 10.0  # after a dip: hold still this long before lying down
log = logging.getLogger("body_spike")


# ---------------------------------------------------------------- Pi readings


def read_throttled() -> int | None:
    """``vcgencmd get_throttled`` bits: 0x1 under-voltage now, 0x10000 since boot."""
    if not shutil.which("vcgencmd"):
        return None
    try:
        out = subprocess.run(
            ["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2
        ).stdout
        return int(out.strip().split("=")[1], 16)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def cpu_temp_c() -> float | None:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except (OSError, ValueError):
        return None


def i2c_clock_hz() -> int | None:
    for path in Path("/proc/device-tree").glob("soc*/i2c@7e804000/clock-frequency"):
        try:
            return int.from_bytes(path.read_bytes()[:4], "big")
        except OSError:
            continue
    return None


class Watcher(threading.Thread):
    """Battery (10 Hz) and the under-voltage flag (4 Hz), off the servo loop."""

    def __init__(
        self, volts: Callable[[], float] | None, undervolt: Callable[[], bool] | None
    ) -> None:
        super().__init__(name="watcher", daemon=True)
        self._volts = volts
        self._undervolt = undervolt
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.samples: list[tuple[float, float]] = []  # (monotonic, volts)
        self.dips: list[float] = []  # monotonic times the flag was set
        self.adc_ms: list[float] = []

    def run(self) -> None:
        tick = 0
        while not self._stop.wait(0.1):
            now = time.monotonic()
            if self._volts is not None:
                t0 = time.perf_counter()
                try:
                    v = float(self._volts())
                except Exception:
                    v = math.nan
                ms = (time.perf_counter() - t0) * 1000
                with self._lock:
                    self.adc_ms.append(ms)
                    if 1.0 <= v <= 10.0:
                        self.samples.append((now, v))
            if self._undervolt is not None and tick % 2 == 0:
                try:
                    low = self._undervolt()
                except Exception:
                    low = False
                if low:
                    with self._lock:
                        self.dips.append(now)
            tick += 1

    def stop(self) -> None:
        self._stop.set()

    def volts_between(self, t0: float, t1: float) -> list[float]:
        with self._lock:
            return [v for t, v in self.samples if t0 <= t < t1]

    def dips_between(self, t0: float, t1: float) -> int:
        with self._lock:
            return sum(t0 <= t < t1 for t in self.dips)

    def dipped_since(self, t0: float) -> bool:
        with self._lock:
            return bool(self.dips) and self.dips[-1] >= t0


class OledLoad(threading.Thread):
    """Full OLED frames as fast as the bus takes them: worst-case I2C sharing."""

    def __init__(self, arbiter: BusArbiter | None, bus: int = 1, address: int = 0x3C) -> None:
        super().__init__(name="oled-load", daemon=True)
        import numpy as np

        from shikigami.hal.picrawler.oled import PAGES, WIDTH, Sh1106, open_i2c

        write, self._close = open_i2c(bus, address)
        if arbiter is not None:
            write = arbiter.idle_fn(write)
        self._oled = Sh1106(write)
        self._oled.init()
        self._frames = [
            np.full((PAGES, WIDTH), 0x55, dtype=np.uint8),
            np.full((PAGES, WIDTH), 0xAA, dtype=np.uint8),
        ]
        self._stop = threading.Event()
        self.frames = 0

    def run(self) -> None:
        while not self._stop.is_set():
            self._oled.show(self._frames[self.frames % 2])
            self.frames += 1

    def stop(self) -> None:
        self._stop.set()
        self.join(1.0)
        self._oled.off()
        self._close()


# ---------------------------------------------------------------- stats


def pct(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


@dataclass
class Segment:
    name: str
    seconds: float
    t0: float = 0.0
    t1: float = 0.0
    ticks: int = 0
    overruns: int = 0
    clamped: int = 0
    ik_ms: list[float] = field(default_factory=list)
    write_ms: list[float] = field(default_factory=list)
    loop_ms: list[float] = field(default_factory=list)
    stopped: str = ""


# ---------------------------------------------------------------- robot


class Body:
    """The crawler plus the one call the spike needs: write a frame at once."""

    def __init__(self, soft: bool, arbiter: BusArbiter | None) -> None:
        if soft:
            self.crawler = SoftPicrawler()
            self._write = None
        else:
            from picrawler import Picrawler  # type: ignore

            self.crawler = Picrawler()
            if arbiter is not None:
                arbiter.guard_crawler(self.crawler)
            self._write = self.crawler.servo_write_all
        self.motion = PicrawlerMotion(self.crawler, logging.getLogger("picrawler"))

    def angles(self, frame: gaits.Frame) -> tuple[list[float], bool]:
        out: list[float] = []
        clamped = False
        for coord in frame:
            alpha, beta, gamma = self.crawler.coord2polar(list(coord))
            limited, angles = self.crawler.limit_angle([beta, alpha, gamma])
            clamped = clamped or limited
            out.extend(angles)
        return out, clamped

    def write(self, frame: gaits.Frame, angles: list[float]) -> None:
        if self._write is not None:
            self._write(angles)
        # keep the library's idea of the pose right, so do_step/servo_move continue from here
        self.crawler.servo_positions = list(angles)
        self.crawler.current_coord = [list(c) for c in frame]
        self.crawler.coord_temp = [list(c) for c in frame]


def run(args: argparse.Namespace) -> int:
    soft = args.soft
    fast = args.fast and soft
    clock = _FakeClock() if fast else None
    now = clock.now if clock else time.monotonic
    sleep = clock.sleep if clock else time.sleep

    volts_fn: Callable[[], float] | None = None
    undervolt = None
    arbiter = BusArbiter() if args.arbiter else None
    if not soft:
        from robot_hat.utils import get_battery_voltage  # type: ignore

        volts_fn = get_battery_voltage
        undervolt = pi_undervoltage()
        v = volts_fn()
        print(f"battery: {v:.2f} V")
        if v < args.min_battery:
            print(f"battery below {args.min_battery} V: charge it first. No servo moved.")
            return 1
        if undervolt is not None and undervolt():
            print("the Pi reports under-voltage right now. No servo moved.")
            return 1
        if undervolt is None:
            print("WARN: no under-voltage sensor found; dips will not be seen")

    if arbiter is not None and volts_fn is not None:
        volts_fn = arbiter.urgent_fn(volts_fn)
    throttled_start = read_throttled()
    body = Body(soft, arbiter)
    asyncio.run(body.motion.stand())

    watcher = Watcher(volts_fn, undervolt)
    watcher.start()
    oled = OledLoad(arbiter) if args.oled and not soft else None
    if oled is not None:
        oled.start()

    names = ["calm", "lively", "max"] if args.profile == "sweep" else [args.profile]
    total_s = args.minutes * 60.0
    segments = [Segment(n, total_s / len(names)) for n in names]
    dt = 1.0 / args.hz
    csv_path = REPO / "logs" / f"body-spike-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. bench: the standing pose, written over and over
    stand = gaits.x_frame()
    bench_write: list[float] = []
    bench_ik: list[float] = []
    for _ in range(BENCH_WRITES):
        t0 = time.perf_counter()
        angles, _ = body.angles(stand)
        t1 = time.perf_counter()
        body.write(stand, angles)
        t2 = time.perf_counter()
        bench_ik.append((t1 - t0) * 1000)
        bench_write.append((t2 - t1) * 1000)
    print(
        f"bench: write p50 {pct(bench_write, 0.5):.2f} ms, p95 {pct(bench_write, 0.95):.2f} ms"
        f" -> max {1000 / max(1e-3, pct(bench_write, 0.95) + pct(bench_ik, 0.95)):.0f} Hz"
    )

    interrupted = False
    dipped = False
    base_volts: list[float] = []
    try:
        # 2. baseline: hold still
        base_t0 = now()
        if not fast:
            print(f"baseline: holding still for {BASELINE_S:.0f} s ...")
            sleep(BASELINE_S)
        base_volts = watcher.volts_between(base_t0, now())

        # 3. motion
        with csv_path.open("w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow(
                ["t_s", "profile", "hz", "loop_p95_ms", "write_p95_ms", "overruns",
                 "clamped", "volts_med", "volts_min", "dips", "cpu_c", "oled_frames"]
            )  # fmt: skip
            run_t0 = now()
            for seg in segments:
                if _run_segment(seg, body, watcher, out, oled, args, dt, now, sleep, run_t0):
                    dipped = True
                    break
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted: easing back into the stand")
        body.crawler.do_step(gaits.x_frame(), 40)

    watcher.stop()
    if oled is not None:
        oled.stop()
    throttled_end = read_throttled()

    # 4. rest
    if dipped and not fast:
        print(f"under-voltage: holding still for {DIP_WAIT_S:.0f} s before lying down")
        time.sleep(DIP_WAIT_S)
    if not args.stay_standing:
        asyncio.run(body.motion.rest())  # lowers the body, then the servos go limp

    _summary(
        args, segments, watcher, base_volts, bench_write, bench_ik,
        throttled_start, throttled_end, csv_path, interrupted, oled,
    )  # fmt: skip
    ok = not interrupted and not dipped and all(s.ticks for s in segments)
    ok = ok and all(_achieved_hz(s) >= 0.9 * args.hz for s in segments)
    return 0 if ok else 2


def _run_segment(seg, body, watcher, out, oled, args, dt, now, sleep, run_t0) -> bool:
    """Play one profile; True = stopped by an under-voltage dip."""
    print(f"motion: {seg.name} for {seg.seconds / 60:.1f} min at {args.hz:.0f} Hz")
    seg.t0 = now()
    try:
        return _play_segment(seg, body, watcher, out, oled, args, dt, now, sleep, run_t0)
    finally:
        seg.t1 = now()


def _play_segment(seg, body, watcher, out, oled, args, dt, now, sleep, run_t0) -> bool:
    idle = IdleMotion(PROFILES[seg.name], seed=args.seed)
    nxt = seg.t0
    sec_t0, sec_loop, sec_write = seg.t0, [], []
    sec_over = sec_clamp = 0
    last_oled = oled.frames if oled else 0
    last = seg.t0
    while True:
        t = now()
        ts = t - seg.t0
        if ts >= seg.seconds:
            break
        envelope = min(1.0, ts / FADE_S, (seg.seconds - ts) / FADE_S)
        p0 = time.perf_counter()
        frame = gaits.body_frame(idle.pose(ts, envelope))
        angles, clamped = body.angles(frame)
        p1 = time.perf_counter()
        body.write(frame, angles)
        p2 = time.perf_counter()

        seg.ticks += 1
        seg.ik_ms.append((p1 - p0) * 1000)
        seg.write_ms.append((p2 - p1) * 1000)
        if seg.ticks > 1:
            seg.loop_ms.append((t - last) * 1000)
            sec_loop.append((t - last) * 1000)
        last = t
        sec_write.append((p2 - p1) * 1000)
        if clamped:
            seg.clamped += 1
            sec_clamp += 1

        if t - sec_t0 >= 1.0:
            v = watcher.volts_between(sec_t0, t)
            frames = oled.frames if oled else 0
            out.writerow([
                f"{t - run_t0:.1f}", seg.name, len(sec_write), f"{pct(sec_loop, 0.95):.1f}",
                f"{pct(sec_write, 0.95):.2f}", sec_over, sec_clamp,
                f"{statistics.median(v):.2f}" if v else "", f"{min(v):.2f}" if v else "",
                watcher.dips_between(sec_t0, t), cpu_temp_c() or "", frames - last_oled,
            ])  # fmt: skip
            last_oled = frames
            sec_t0, sec_loop, sec_write = t, [], []
            sec_over = sec_clamp = 0
            if watcher.dipped_since(seg.t0) and not args.keep_going:
                seg.stopped = "under-voltage"
                print("UNDER-VOLTAGE: motion stopped, holding the pose")
                return True

        nxt += dt
        wait = nxt - now()
        if wait > 0:
            sleep(wait)
        elif wait < -dt:  # fell more than a tick behind: count it, don't catch up in a burst
            seg.overruns += 1
            sec_over += 1
            nxt = now()
    return False


def _achieved_hz(seg: Segment) -> float:
    span = seg.t1 - seg.t0
    return seg.ticks / span if span > 0 else 0.0


def _bits(v: int | None) -> str:
    if v is None:
        return "n/a"
    names = {0x1: "UV now", 0x4: "throttled now", 0x10000: "UV since boot",
             0x40000: "throttled since boot"}  # fmt: skip
    hits = [n for b, n in names.items() if v & b]
    return f"0x{v:x}" + (f" ({', '.join(hits)})" if hits else "")


def _summary(args, segments, watcher, base_volts, bench_write, bench_ik, th0, th1, csv_path,
             interrupted, oled) -> None:  # fmt: skip
    base = statistics.median(base_volts) if base_volts else None
    lines = [
        "===== body spike summary (paste this to Claude) =====",
        f"args: hz={args.hz:g} minutes={args.minutes:g} profile={args.profile}"
        f" oled={'on' if oled else 'off'} arbiter={args.arbiter} soft={args.soft}",
        f"i2c clock: {i2c_clock_hz() or 'unknown'} Hz, cpu temp now: {cpu_temp_c() or 'n/a'} C",
        f"bench write ms p50/p95/max: {pct(bench_write, 0.5):.2f}/{pct(bench_write, 0.95):.2f}/"
        f"{max(bench_write):.2f}, ik ms p95: {pct(bench_ik, 0.95):.2f}",
        f"battery ADC read ms p95: {pct(watcher.adc_ms, 0.95):.1f}",
        f"baseline (still): {base:.2f} V" if base else "baseline: n/a",
    ]
    for s in segments:
        if not s.ticks:
            lines.append(f"[{s.name}] not run")
            continue
        v = watcher.volts_between(s.t0, s.t1)
        vtxt = "volts n/a"
        if v:
            med = statistics.median(v)
            sag = f", sag {base - med:+.2f} V" if base else ""
            vtxt = f"volts med {med:.2f} min {min(v):.2f}{sag}"
        lines.append(
            f"[{s.name}] {(s.t1 - s.t0) / 60:.1f} min, {_achieved_hz(s):.1f} Hz,"
            f" loop ms p95 {pct(s.loop_ms, 0.95):.1f} max {max(s.loop_ms, default=0):.1f},"
            f" write ms p50/p95/max {pct(s.write_ms, 0.5):.2f}/{pct(s.write_ms, 0.95):.2f}/"
            f"{max(s.write_ms):.2f}, overruns {s.overruns}, clamped {s.clamped},"
            f" {vtxt}, dips {watcher.dips_between(s.t0, s.t1)}"
            + (f", STOPPED: {s.stopped}" if s.stopped else "")
        )
    lines += [
        f"throttled before: {_bits(th0)}",
        f"throttled after:  {_bits(th1)}",
        f"interrupted: {interrupted}",
        f"csv: {csv_path}",
    ]
    print("\n".join(lines))


class _FakeClock:
    """--fast: time passes only when the loop sleeps (dry runs on the Mac)."""

    def __init__(self) -> None:
        self._t = 0.0

    def now(self) -> float:
        return self._t

    def sleep(self, s: float) -> None:
        self._t += max(0.0, s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--minutes", type=float, default=30.0, help="motion time (all profiles)")
    ap.add_argument("--hz", type=float, default=50.0, help="pose updates per second")
    ap.add_argument("--profile", choices=[*PROFILES, "sweep"], default="sweep")
    ap.add_argument("--oled", action="store_true", help="also push full OLED frames (bus load)")
    ap.add_argument(
        "--arbiter", action="store_true", help="one bus owner: servos first, OLED in the gaps"
    )
    ap.add_argument("--keep-going", action="store_true", help="don't stop on under-voltage")
    ap.add_argument("--stay-standing", action="store_true", help="don't lie down at the end")
    ap.add_argument("--min-battery", type=float, default=7.4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--soft", action="store_true", help="SoftPicrawler, no hardware")
    ap.add_argument("--fast", action="store_true", help="with --soft: don't wait in real time")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
