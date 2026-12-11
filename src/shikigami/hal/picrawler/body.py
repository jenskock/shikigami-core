"""BodyController (V2 phases 1–2): the body over planted feet is never fully still.

Every tick the body gets a pose from layers, added up:

- breathing: a slow rise and fall with a little pitch;
- gaze: yaw and pitch towards what the camera tracks. The eyes jump there at once
  (the tracker drives them); the body follows on critically damped springs, so it
  lags a little and never snaps;
- conversation posture (``set_phase``): perked up while listening, looking away and
  tilted while thinking, moving with its own voice while speaking (``speech_level``),
  and an occasional nod while someone talks for a while;
- gestures (``gesture``): short procedural curves (nod, tilt, perk, flinch, droop,
  shake, nuzzle) on top of everything else;
- mood (``set_tone``, phase 3): a slow offset in height and head tilt, and the breathing
  rate and depth (tired = low, slow and deep; lively = higher and quicker);
- glances (``glance``, phase 5): the behaviour looks somewhere on purpose (around the
  room, briefly aside); for ``hold_s`` that wins over face tracking, then tracking and
  the drift back to straight ahead take over again.

On the robot the camera sits on the body. A face's image position is measured
relative to where the body points right now (the whole pose, posture included), so
each sighting moves the gaze target by part of that error (``gain``): a closed loop
that settles the gaze on the face while posture offsets stay on top (looking away
while thinking is not tracked away). The Mac webcam does not move with the body
(``camera_on_body=False``): there the image position maps straight to an angle.

The reachable set of body poses is not convex (see docs/v2-plan.md, phase 0), so every
pose is solved and, if any joint would clamp, pulled back towards neutral until it fits.

Pure logic, no threads and no hardware: ``PicrawlerMotion`` runs it.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from shikigami.expression.eyes.spring import Spring

from .gaits import BodyPose6, Frame, body_frame

# frame -> (12 servo angles, any joint clamped)
Solver = Callable[[Frame], tuple[list[float], bool]]

_FIT_STEPS = 8  # bisection steps when a pose has to be pulled back towards neutral

PHASES = ("idle", "listening", "thinking", "speaking", "dozing")


@dataclass(frozen=True)
class Posture:
    """Where a conversation phase holds the body (mm / deg) and how much it breathes."""

    z: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0  # signed towards the side the body looks away to (thinking)
    yaw: float = 0.0  # look-away angle (thinking); the side is picked per turn
    breath: float = 1.0


POSTURES: dict[str, Posture] = {
    "idle": Posture(),
    # perked up, looking up a little (it lives on the floor), breathing held: attentive,
    # and the servos stay quiet while the mic listens
    "listening": Posture(z=2.5, pitch=3.0, breath=0.3),
    # people look away and up while they think
    "thinking": Posture(z=1.0, pitch=4.0, roll=3.0, yaw=7.0, breath=0.8),
    "speaking": Posture(z=1.5, pitch=1.5, breath=0.5),
    # phase 5: sunk down, head low, breathing slow and deep (the mood's tone adds to it)
    "dozing": Posture(z=-4.0, pitch=-5.0, breath=1.6),
}


def _smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def _hump(u: float, attack: float = 0.5) -> float:
    """0 -> 1 -> 0 over u in 0..1; ``attack`` is the share of the rise."""
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if u < attack:
        return _smooth(u / attack)
    return _smooth((1.0 - u) / (1.0 - attack))


def _plateau(u: float, rise: float = 0.25, fall: float = 0.35) -> float:
    """Rise, hold, fall."""
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if u < rise:
        return _smooth(u / rise)
    if u > 1.0 - fall:
        return _smooth((1.0 - u) / fall)
    return 1.0


# Gestures: duration (s) and u (0..1) -> offsets. Small on purpose: they run on top of
# breathing, gaze and posture, and everything still has to fit the IK.
GestureFn = Callable[[float], BodyPose6]
GESTURES: dict[str, tuple[float, GestureFn]] = {
    "nod": (0.7, lambda u: BodyPose6(pitch=-3.0 * _hump(u, 0.45))),
    "double_nod": (
        0.9,
        lambda u: BodyPose6(pitch=-3.5 * (_hump(u * 2) if u < 0.5 else _hump(u * 2 - 1))),
    ),
    "shake": (
        0.9,
        lambda u: BodyPose6(yaw=7.0 * math.sin(2 * math.pi * 2 * u) * _plateau(u, 0.15, 0.3)),
    ),
    "tilt": (1.4, lambda u: BodyPose6(roll=6.0 * _plateau(u), pitch=2.0 * _plateau(u))),
    "perk": (0.9, lambda u: BodyPose6(z=4.0 * _hump(u, 0.15), pitch=5.0 * _hump(u, 0.15))),
    "flinch": (
        0.9,
        lambda u: BodyPose6(
            z=-4.0 * _hump(u, 0.1), y=-4.0 * _hump(u, 0.1), pitch=-4.0 * _hump(u, 0.1)
        ),
    ),
    "droop": (2.2, lambda u: BodyPose6(z=-4.0 * _plateau(u), pitch=-6.0 * _plateau(u))),
    "nuzzle": (
        1.8,
        lambda u: BodyPose6(
            roll=5.0 * _plateau(u) * math.sin(2 * math.pi * u),
            pitch=3.0 * _plateau(u),
            z=1.5 * _plateau(u),
        ),
    ),
}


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
    # conversation (phase 2)
    conversation: bool = True  # posture per phase, nods, speech wobble
    posture_omega: float = 8.0  # how fast it changes posture (rad/s): ~0.2 s to 63 %
    nod_after_s: float = 2.0  # someone talks this long: nod now and then
    nod_max_s: float = 20.0  # ...but not beyond this: a phase stuck on "listening" never tics
    nod_every_s: tuple[float, float] = (2.5, 4.5)
    wobble_pitch_deg: float = 2.5  # speech: tilt up with the voice's loudness
    wobble_roll_deg: float = 1.5
    wobble_yaw_deg: float = 1.5
    seed: int | None = None
    postures: dict[str, Posture] = field(default_factory=lambda: dict(POSTURES))


@dataclass
class _Running:
    name: str
    t0: float
    dur: float
    fn: GestureFn
    gain: float


class BodyController:
    def __init__(self, settings: BodySettings, solve: Solver) -> None:
        self.s = settings
        self._solve = solve
        self._rng = random.Random(settings.seed)
        self._yaw = Spring(omega=settings.omega)
        self._pitch = Spring(omega=settings.omega)
        po = settings.posture_omega
        self._pz = Spring(omega=po)
        self._ppitch = Spring(omega=po)
        self._proll = Spring(omega=po)
        self._pyaw = Spring(omega=po)
        self._pbreath = Spring(value=1.0, target=1.0, omega=po)
        self._level = Spring(omega=18.0)  # speech loudness, smoothed
        self._tz = Spring(omega=1.0)  # mood: slow, over seconds
        self._tpitch = Spring(omega=1.0)
        self._breath_rate = 1.0
        self._breath_depth = 1.0
        self._tone_rate = 1.0
        self._tone_depth = 1.0
        self._t = 0.0
        self._phase_t0 = 0.0
        self._breath_phase = 0.0
        self._fade = 0.0
        self._last_look = -math.inf
        self._written: list[float] | None = None
        self._gestures: list[_Running] = []
        self._next_nod = math.inf
        self._glance_until = -math.inf
        self.phase = "idle"
        self.speech_level: Callable[[], float] | None = None
        self.pose = BodyPose6()  # last pose sent (after fitting)

    # ------------------------------------------------------------ inputs

    def look(self, x: float, y: float) -> None:
        """A target at image position (x right, y up, -1..1)."""
        s = self.s
        if self._t < self._glance_until:
            return  # looking somewhere on purpose right now
        x = max(-1.0, min(1.0, float(x)))
        y = max(-1.0, min(1.0, float(y)))
        self._last_look = self._t
        if s.camera_on_body:
            # where the target is = where the camera points (the whole pose) + the error
            if abs(x) >= s.deadzone:
                seen = self.pose.yaw - x * s.camera_hfov_deg / 2
                yaw = self._yaw.value + s.gain * (seen - self._yaw.value)
                self._yaw.set_target(_clamp(yaw, s.gaze_yaw_deg))
            if abs(y) >= s.deadzone:
                seen = self.pose.pitch + y * s.camera_vfov_deg / 2
                pitch = self._pitch.value + s.gain * (seen - self._pitch.value)
                self._pitch.set_target(_clamp(pitch, s.gaze_pitch_deg))
        else:
            self._yaw.set_target(-x * s.gaze_yaw_deg)  # yaw > 0 turns left
            self._pitch.set_target(y * s.gaze_pitch_deg)  # pitch > 0 lifts the front

    def glance(self, yaw: float, pitch: float, hold_s: float = 1.5) -> None:
        """Look at (yaw, pitch) degrees on purpose; face tracking waits ``hold_s``."""
        s = self.s
        self._yaw.set_target(_clamp(yaw, s.gaze_yaw_deg))
        self._pitch.set_target(_clamp(pitch, s.gaze_pitch_deg))
        self._glance_until = self._t + max(0.0, hold_s)
        self._last_look = self._t + max(0.0, hold_s)  # the drift back waits for the glance

    def set_phase(self, phase: str) -> None:
        """Conversation phase: idle | listening | thinking | speaking."""
        if phase not in PHASES or phase == self.phase:
            return
        self.phase = phase
        self._phase_t0 = self._t
        p = self.s.postures.get(phase, POSTURES["idle"]) if self.s.conversation else Posture()
        side = 1.0 if self._rng.random() < 0.5 else -1.0  # look away left or right
        self._pz.set_target(p.z)
        self._ppitch.set_target(p.pitch)
        self._proll.set_target(-side * p.roll)  # roll > 0 lowers the right side
        self._pyaw.set_target(side * p.yaw)
        self._pbreath.set_target(p.breath)
        self._next_nod = (
            self._t + self.s.nod_after_s
            if phase == "listening" and self.s.conversation
            else math.inf
        )

    def set_tone(
        self, z: float = 0.0, pitch: float = 0.0, breath_rate: float = 1.0, depth: float = 1.0
    ) -> None:
        """The mood's share of the posture (mm / deg) and breathing (factors)."""
        self._tz.set_target(max(-5.0, min(5.0, z)))
        self._tpitch.set_target(max(-5.0, min(5.0, pitch)))
        self._tone_rate = max(0.5, min(2.0, breath_rate))
        self._tone_depth = max(0.5, min(2.0, depth))

    def gesture(self, name: str, intensity: float = 1.0) -> bool:
        """Start a gesture on top of everything else. False for an unknown name."""
        spec = GESTURES.get(name)
        if spec is None:
            return False
        dur, fn = spec
        self._gestures = [g for g in self._gestures if g.name != name]  # restart, not stack
        self._gestures.append(_Running(name, self._t, dur, fn, max(0.0, min(1.5, intensity))))
        return True

    def reset(self) -> None:
        """The body stands in the plain X again (after a clip): continue from there."""
        for sp in (self._yaw, self._pitch, self._pz, self._ppitch, self._proll, self._pyaw):
            sp.value = sp.velocity = 0.0
        for sp in (self._tz, self._tpitch):  # the mood stays; it eases back in from the X
            sp.value = sp.velocity = 0.0
        self._fade = 0.0
        self._gestures.clear()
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
        pz, ppitch, proll, pyaw = (
            self._pz.step(dt),
            self._ppitch.step(dt),
            self._proll.step(dt),
            self._pyaw.step(dt),
        )
        breath_gain = max(0.0, self._pbreath.step(dt))
        tz, tpitch = self._tz.step(dt), self._tpitch.step(dt)
        k = 1.0 - math.exp(-dt / 3.0)  # breathing changes rate over a few breaths, no jump
        self._breath_rate += (self._tone_rate - self._breath_rate) * k
        self._breath_depth += (self._tone_depth - self._breath_depth) * k

        self._fade = min(1.0, self._fade + dt / max(1e-3, s.fade_s))
        self._breath_phase += 2 * math.pi * s.breaths_per_min * self._breath_rate / 60.0 * dt
        amp = self._fade * breath_gain * self._breath_depth
        breath = amp * math.sin(self._breath_phase)
        lag = amp * math.sin(self._breath_phase - 0.6)  # the chest leads, the head follows

        # speech: the body moves with the loudness of its own voice
        level = 0.0
        if s.conversation and self.speech_level is not None:
            self._level.set_target(max(0.0, min(1.0, float(self.speech_level()))))
            level = max(0.0, self._level.step(dt))
        wob_pitch = s.wobble_pitch_deg * level
        wob_roll = s.wobble_roll_deg * level * math.sin(2 * math.pi * 1.3 * self._t)
        wob_yaw = s.wobble_yaw_deg * level * math.sin(2 * math.pi * 0.7 * self._t + 1.0)

        # nods while someone talks
        if (
            self.phase == "listening"
            and self._t >= self._next_nod
            and self._t - self._phase_t0 < s.nod_max_s
        ):
            self.gesture("nod", 0.7 + 0.3 * self._rng.random())
            lo, hi = s.nod_every_s
            self._next_nod = self._t + self._rng.uniform(lo, hi)

        gx = gy = gz = groll = gpitch = gyaw = 0.0
        alive: list[_Running] = []
        for g in self._gestures:
            u = (self._t - g.t0) / g.dur
            if u >= 1.0:
                continue
            alive.append(g)
            d = g.fn(u)
            gx += g.gain * d.x
            gy += g.gain * d.y
            gz += g.gain * d.z
            groll += g.gain * d.roll
            gpitch += g.gain * d.pitch
            gyaw += g.gain * d.yaw
        self._gestures = alive

        pose = BodyPose6(
            x=gx,
            y=gy,
            z=s.breath_mm * breath + pz + gz + tz,
            roll=proll + wob_roll + groll,
            pitch=pitch + s.breath_pitch_deg * lag + ppitch + wob_pitch + gpitch + tpitch,
            yaw=yaw + pyaw + wob_yaw + gyaw,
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
        lo = 0.0  # largest scale towards neutral that still fits
        hi = 1.0
        neutral = body_frame(BodyPose6())
        best = (neutral, self._solve(neutral)[0], BodyPose6())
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
