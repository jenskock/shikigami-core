#!/usr/bin/env python3
"""Check on the robot that the coxa limit keeps the right rear leg off the mic arm.

Stands up, then asks the right rear (RR) hip for growing inward angles: up to the limit
the leg follows, beyond it the leg must stay put. Then walks and turns a few steps (gaits
swing the hips up to ~46 deg). Ends sitting, servos limp.

Stop the service first (`systemctl --user stop shikigami`). Run on the Pi:
    .venv/bin/python scripts/coxa_limit_check.py [sweep|walk|all]
"""

from __future__ import annotations

import sys
import time

from picrawler import Picrawler
from robot_hat.utils import get_battery_voltage, reset_mcu

from shikigami.config import BodyConfig
from shikigami.hal.picrawler.soft import limit_coxa

RR = 3  # leg order: RF, LF, LR, RR
SWEEP = (0.0, 20.0, 35.0, 45.0, 48.0, 52.0, 56.0, 60.0)
MIN_BATTERY_V = 7.4


def sweep(crawler: Picrawler, lim: float) -> bool:
    crawler.do_step("stand", speed=40)
    time.sleep(0.5)
    base = [list(crawler.servo_positions[i * 3 : i * 3 + 3]) for i in range(4)]
    ok = True
    for want in SWEEP:
        angles = [list(a) for a in base]
        angles[RR][2] = want
        sent = crawler.set_angle(angles, speed=30)
        got = sent[RR * 3 + 2]
        good = got <= lim + 1e-6
        ok &= good
        print(f"RR hip: asked {want:5.1f}  sent {got:5.1f}  {'ok' if good else 'OVER LIMIT'}")
        time.sleep(1.2)
    crawler.set_angle(base, speed=30)
    return ok


def walk(crawler: Picrawler, lim: float) -> bool:
    peak = -99.0
    orig = crawler.servo_move

    def spy(targets, speed=50, bpm=None):
        nonlocal peak
        peak = max(peak, max(targets[i * 3 + 2] for i in range(4)))
        return orig(targets, speed, bpm)

    crawler.servo_move = spy
    crawler.do_step("stand", speed=40)
    for action in ("forward", "backward", "turn left", "turn right"):
        print(f"{action} ...")
        crawler.do_action(action, step=2, speed=60)
    crawler.servo_move = orig
    print(f"highest hip angle sent while walking: {peak:.1f} (limit {lim:.1f})")
    return peak <= lim + 1e-6


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    v = get_battery_voltage()
    print(f"battery: {v:.2f} V")
    if v < MIN_BATTERY_V:
        print(f"battery below {MIN_BATTERY_V} V: charge first. Nothing moved.")
        return 1
    lim = BodyConfig().coxa_inward_limit_deg
    crawler = Picrawler()
    limit_coxa(crawler, lim)
    print(f"coxa inward limit: {lim:.1f} deg")
    ok = True
    try:
        if mode in ("sweep", "all"):
            ok &= sweep(crawler, lim)
        if mode in ("walk", "all"):
            ok &= walk(crawler, lim)
        crawler.do_step("sit", speed=40)
        time.sleep(0.5)
    finally:
        reset_mcu()
    print("PASS: the hip never went past the limit" if ok else "FAIL: see OVER LIMIT above")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
