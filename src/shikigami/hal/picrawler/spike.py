"""Phase 0 spike: continuous body micro-motion for the power and servo-rate test.

Every tick the body gets a new pose over planted feet (breathing, sway, slow tilts and
quick "glances"), solved by IK and written to all 12 servos at once. This is the load
the V2 BodyController will put on the robot (see docs/v2-plan.md, phase 0). Pure math;
``scripts/body_spike.py`` drives the hardware.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .gaits import BodyPose6


@dataclass(frozen=True)
class Profile:
    """Amplitudes of the idle motion. Every pose inside them stays reachable.

    The reachable set is not convex: checking only the extremes is not enough.
    """

    name: str
    z_mm: float  # breathing
    xy_mm: float  # sway
    pitch_deg: float
    roll_deg: float
    yaw_deg: float  # slow look-around
    glance_deg: float  # quick yaw jumps on top (0 = none)
    glance_every_s: float = 6.0
    glance_tau_s: float = 0.12  # how fast a glance lands (first-order lag)


PROFILES: dict[str, Profile] = {
    p.name: p
    for p in (
        Profile("calm", z_mm=3, xy_mm=2, pitch_deg=2, roll_deg=1.5, yaw_deg=3, glance_deg=0),
        Profile("lively", z_mm=5, xy_mm=4, pitch_deg=5, roll_deg=3, yaw_deg=6, glance_deg=12),
        # 6 mm / 8 deg clamped the front femur (body high + front up + forward + rolled)
        Profile("max", z_mm=6, xy_mm=5, pitch_deg=7, roll_deg=5, yaw_deg=10, glance_deg=15),
    )
}


class IdleMotion:
    """Body poses over time for one profile; ``envelope`` fades the motion in and out."""

    def __init__(self, profile: Profile, seed: int | None = None) -> None:
        self.profile = profile
        self._rng = random.Random(seed)
        self._glance = 0.0
        self._glance_target = 0.0
        self._next_glance = profile.glance_every_s
        self._last_t: float | None = None

    def pose(self, t: float, envelope: float = 1.0) -> BodyPose6:
        p = self.profile
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        if p.glance_deg > 0 and t >= self._next_glance:
            self._glance_target = self._rng.uniform(-p.glance_deg, p.glance_deg)
            self._next_glance = t + p.glance_every_s * self._rng.uniform(0.5, 1.5)
        k = 1.0 - math.exp(-dt / p.glance_tau_s)
        self._glance += (self._glance_target - self._glance) * k

        def wave(hz: float, phase: float) -> float:
            return math.sin(2 * math.pi * hz * t + phase)

        e = max(0.0, min(1.0, envelope))
        return BodyPose6(
            x=e * p.xy_mm * wave(0.13, 0.4),
            y=e * p.xy_mm * wave(0.09, 1.9),
            z=e * p.z_mm * wave(0.25, 0.0),  # ~15 breaths a minute
            roll=e * p.roll_deg * wave(0.11, 2.3),
            pitch=e * p.pitch_deg * wave(0.17, 1.1),
            yaw=e * (p.yaw_deg * wave(0.07, 0.0) + self._glance),
        )
