"""BodyController (V2 phase 1): the body over planted feet is never fully still.

Every tick the body gets a pose from layers:

- breathing: a slow rise and fall with a little pitch;
- gaze: yaw and pitch towards what the camera tracks. The eyes jump there at once
  (the tracker drives them); the body follows on critically damped springs, so it
  lags a little and never snaps.

On the robot the camera sits on the body. A face's image position is measured
relative to where the body already points, so each sighting moves the target by part
of that error (``gain``): a closed loop that settles on the face. The Mac webcam does
not move with the body (``camera_on_body=False``): there the image position maps
straight to an angle.

The reachable set of body poses is not convex (see docs/v2-plan.md, phase 0), so every
pose is solved and, if any joint would clamp, pulled back towards neutral until it fits.

Pure logic, no threads and no hardware: ``PicrawlerMotion`` runs it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from shikigami.expression.eyes.spring import Spring

from .gaits import BodyPose6, Frame, body_frame

# frame -> (12 servo angles, any joint clamped)
Solver = Callable[[Frame], tuple[list[float], bool]]

_FIT_STEPS = 8  # bisection steps when a pose has to be pulled back towards neutral


@dataclass(frozen=True)
class BodySettings:
    hz: float = 50.0
    breath_mm: float = 2.5  # body rise and fall
    breath_pitch_deg: float = 0.8
    breaths_per_min: float = 15.0
    gaze_yaw_deg: float = 25.0  # furthest the body turns towards a target
    gaze_pitch_deg: float = 7.0
    camera_on_body: bool = True
    camera_hfov_deg: float = 54.0  # Pi camera v1 (OV5647): 53.5 x 41.4 deg
    camera_vfov_deg: float = 41.0
    gain: float = 0.6  # part of the seen error corrected per sighting (camera on body)
    deadzone: float = 0.08  # image units: closer to the centre than this counts as centred
    hold_s: float = 2.5  # no sighting this long: drift back to straight ahead
    omega: float = 6.0  # gaze spring (rad/s): settles in about 0.7 s
    fade_s: float = 1.0  # breathing fades in after a clip
    deadband_deg: float = 0.25  # no servo moves less than this: skip the write


class BodyController:
    def __init__(self, settings: BodySettings, solve: Solver) -> None:
        self.s = settings
        self._solve = solve
        self._yaw = Spring(omega=settings.omega)
        self._pitch = Spring(omega=settings.omega)
        self._t = 0.0
        self._phase = 0.0
        self._fade = 0.0
        self._last_look = -math.inf
        self._written: list[float] | None = None
        self.pose = BodyPose6()  # last pose sent (after fitting)

    # ------------------------------------------------------------ inputs

    def look(self, x: float, y: float) -> None:
        """A target at image position (x right, y up, -1..1)."""
        s = self.s
        x = max(-1.0, min(1.0, float(x)))
        y = max(-1.0, min(1.0, float(y)))
        self._last_look = self._t
        if s.camera_on_body:
            # the camera points where the body points: correct part of the error
            if abs(x) >= s.deadzone:
                yaw = self._yaw.value - s.gain * x * s.camera_hfov_deg / 2
                self._yaw.set_target(_clamp(yaw, s.gaze_yaw_deg))
            if abs(y) >= s.deadzone:
                pitch = self._pitch.value + s.gain * y * s.camera_vfov_deg / 2
                self._pitch.set_target(_clamp(pitch, s.gaze_pitch_deg))
        else:
            self._yaw.set_target(-x * s.gaze_yaw_deg)  # yaw > 0 turns left
            self._pitch.set_target(y * s.gaze_pitch_deg)  # pitch > 0 lifts the front

    def reset(self) -> None:
        """The body stands in the plain X again (after a clip): continue from there."""
        self._yaw.value = self._yaw.velocity = 0.0
        self._pitch.value = self._pitch.velocity = 0.0
        self._fade = 0.0
        self._written = None
        self.pose = BodyPose6()

    @property
    def gaze_target(self) -> tuple[float, float]:
        return self._yaw.target, self._pitch.target

    # ------------------------------------------------------------ tick

    def step(self, dt: float) -> tuple[Frame, list[float]] | None:
        """Advance ``dt`` seconds; the frame and angles to write, or None (nothing moved)."""
        s = self.s
        dt = max(0.0, dt)
        self._t += dt
        if self._t - self._last_look > s.hold_s:
            self._yaw.set_target(0.0)
            self._pitch.set_target(0.0)
        yaw = self._yaw.step(dt)
        pitch = self._pitch.step(dt)
        self._fade = min(1.0, self._fade + dt / max(1e-3, s.fade_s))
        self._phase += 2 * math.pi * s.breaths_per_min / 60.0 * dt
        breath = self._fade * math.sin(self._phase)
        lag = self._fade * math.sin(self._phase - 0.6)  # the chest leads, the head follows
        pose = BodyPose6(
            z=s.breath_mm * breath,
            pitch=pitch + s.breath_pitch_deg * lag,
            yaw=yaw,
        )
        frame, angles = self._fit(pose)
        if self._written is not None and s.deadband_deg > 0:
            change = max(abs(a - b) for a, b in zip(angles, self._written, strict=True))
            if change < s.deadband_deg:
                return None
        self._written = list(angles)
        return frame, angles

    def _fit(self, pose: BodyPose6) -> tuple[Frame, list[float]]:
        frame = body_frame(pose)
        angles, clamped = self._solve(frame)
        if not clamped:
            self.pose = pose
            return frame, angles
        lo, hi = 0.0, 1.0  # largest scale towards neutral that still fits
        best = (body_frame(BodyPose6()), self._solve(body_frame(BodyPose6()))[0], BodyPose6())
        for _ in range(_FIT_STEPS):
            mid = (lo + hi) / 2
            p = _scaled(pose, mid)
            f = body_frame(p)
            a, c = self._solve(f)
            if c:
                hi = mid
            else:
                lo, best = mid, (f, a, p)
        frame, angles, self.pose = best
        return frame, angles


def _clamp(v: float, limit: float) -> float:
    return max(-limit, min(limit, v))


def _scaled(p: BodyPose6, k: float) -> BodyPose6:
    return BodyPose6(p.x * k, p.y * k, p.z * k, p.roll * k, p.pitch * k, p.yaw * k)
