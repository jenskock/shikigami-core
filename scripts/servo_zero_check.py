#!/usr/bin/env python3
"""Move the PiCrawler servos to 0° one at a time and record what moves.

The same thing the Robot HAT zeroing pin + button does, but with the legs
mounted: each servo goes to its middle position (0°, 1500 µs) on a key press,
and a small wiggle shows which joint is on that port. Compare each leg with
the manual's zero picture. Answers are summarised at the end to find
mis-mounted legs or swapped cables.

Put the robot on a box so the legs hang free: they must not touch anything.
Only the servos of the current leg are powered; others are limp.
Run on the Pi via `make servo-check` (from the Mac).
"""

from __future__ import annotations

import sys
import time

from robot_hat import Servo
from robot_hat.utils import get_battery_voltage, reset_mcu

# picrawler.Picrawler.PIN_LIST, three ports per leg, in software order
LEG_PORTS = {1: [9, 10, 11], 2: [3, 4, 5], 3: [0, 1, 2], 4: [6, 7, 8]}
MIN_BATTERY_V = 7.4
WIGGLE_DEG = 10
JOINTS = {"h": "hip (swings leg forward/back)", "u": "upper (lifts leg)", "f": "foot (bends tip)"}


def ask(prompt: str) -> str:
    return input(prompt).strip().lower()


def release(servo: Servo) -> None:
    servo.pulse_width(0)  # no pulses: servo stops holding and goes limp


def wiggle(servo: Servo) -> None:
    for a in (WIGGLE_DEG, 0, -WIGGLE_DEG, 0):
        servo.angle(a)
        time.sleep(0.4)


def main() -> int:
    v = get_battery_voltage()
    print(f"battery: {v:.2f} V")
    if v < MIN_BATTERY_V:
        print(f"battery below {MIN_BATTERY_V} V: charge it first. No servo moved.")
        return 1

    reset_mcu()  # all servos limp
    time.sleep(0.2)
    print(__doc__.split("\n\n")[1])
    print("Front of the robot = legs 1 (front right) and 2 (front left), as in the manual.")
    if ask("Robot on a box, legs hanging free? [y/N] ") != "y":
        return 1

    results: list[tuple[int, int, str]] = []
    leg_ok: dict[int, str] = {}
    for leg, ports in LEG_PORTS.items():
        print(f"\n=== leg {leg}  (ports {', '.join(f'P{p}' for p in ports)}) ===")
        active: list[Servo] = []
        for i, port in enumerate(ports, 1):
            if ask(f"leg {leg}, servo {i}/3 on P{port}: [Enter] move to 0°, [s] skip ") == "s":
                results.append((leg, port, "skipped"))
                continue
            servo = Servo(f"P{port}")
            servo.angle(0)
            active.append(servo)
            time.sleep(0.5)
            wiggle(servo)
            while True:
                j = ask("  which joint wiggled? [h]ip / [u]pper / [f]oot / [n]othing / [r]epeat ")
                if j == "r":
                    wiggle(servo)
                    continue
                if j in JOINTS or j == "n":
                    break
            moved = JOINTS.get(j, "nothing moved")
            if j != "n":
                which = ask("  on which leg (1-4)? [Enter] = this leg ")
                if which in ("1", "2", "3", "4") and int(which) != leg:
                    moved += f" ON LEG {which}"
            results.append((leg, port, moved))
        leg_ok[leg] = ask(f"leg {leg} at 0°: does it look like the manual's zero picture? [y/n] ")
        for s in active:
            release(s)
        print(f"leg {leg} released (limp).")

    print("\n===== summary (paste this to Claude) =====")
    for leg, port, moved in results:
        print(f"leg {leg}  P{port:<2}  -> {moved}")
    for leg, ok in leg_ok.items():
        print(f"leg {leg} matches manual at 0°: {ok or '?'}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except (KeyboardInterrupt, EOFError):
        print("\naborted.")
        code = 130
    finally:
        reset_mcu()
    sys.exit(code)
