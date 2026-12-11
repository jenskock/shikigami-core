"""Our own PiCrawler moves: every one starts and ends with the feet in the X stand.

SunFounder's gaits and gestures all start from an uneven stand (two legs sideways, two
at 45°). These keyframes never use it. Feet are tracked on the floor (world frame)
and the body moves between them:

- walk / turn: a creep gait. The body sways sideways so its centre sits inside the
  triangle of the three feet that stay down, then the two legs of the other side step,
  one at a time; then it sways back for the other side and recentres.
- wave: the body leans away from the front-right leg, which then waves.
- look, sit, lie, push up: body-only moves, the feet stay planted in the X.

Frames are SunFounder leg-local ``[x, y, z]`` lists in RF, LF, LR, RR order, ready
for ``Picrawler.do_step``. Pure math, no hardware.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

from .kinematics import HIP_XY, LOCAL_SIGN, rotate_yaw_xy

Frame = list[list[float]]

X_LOCAL = 45.0  # every foot at local (45, 45): the X stand
STAND_Z = -50.0
SIT_Z = -35.0
LIE_Z = -25.0  # lowest the femur servos reach with the feet in the X
STEP_LIFT_Z = -30.0  # foot height while a leg is carried to its new spot

STRIDE_MM = 60.0  # body travel per walk cycle
TURN_DEG = 20.0  # body yaw per turn cycle
MARGIN_MM = 20.0  # body centre at least this far inside the three planted feet
LEAN_MAX_MM = 36  # largest body shift searched for that
LOOK_YAW_DEG = 20.0
LOOK_PITCH_MM = 12.0  # front feet this much lower/higher than the rear ones
WAVE_LEAN_MM = 20.0
PUSH_UP_Z = (-35.0, -60.0)  # front feet: body low, front pushed up

RF, LF, LR, RR = range(4)


@dataclass(frozen=True)
class Pose:
    """The body on the floor: centre (mm) and heading (deg, counter-clockwise)."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def to_world(self, bx: float, by: float) -> tuple[float, float]:
        wx, wy = rotate_yaw_xy(bx, by, self.yaw)
        return self.x + wx, self.y + wy

    def to_body(self, wx: float, wy: float) -> tuple[float, float]:
        return rotate_yaw_xy(wx - self.x, wy - self.y, -self.yaw)

    def moved(self, side_mm: float = 0.0, fwd_mm: float = 0.0) -> Pose:
        """This pose shifted in its own frame (x right, y forward)."""
        x, y = self.to_world(side_mm, fwd_mm)
        return Pose(x, y, self.yaw)


def _lerp(a: Pose, b: Pose, t: float) -> Pose:
    return Pose(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.yaw + (b.yaw - a.yaw) * t)


def x_body(leg: int) -> tuple[float, float]:
    """Body-frame foot of ``leg`` in the X stand."""
    (hx, hy), (sx, sy) = HIP_XY[leg], LOCAL_SIGN[leg]
    return hx + sx * X_LOCAL, hy + sy * X_LOCAL


def x_frame(z: float = STAND_Z) -> Frame:
    return [[X_LOCAL, X_LOCAL, z] for _ in range(4)]


def home(leg: int, pose: Pose) -> tuple[float, float]:
    """Where ``leg``'s foot stands on the floor in the X with the body at ``pose``."""
    return pose.to_world(*x_body(leg))


def local(leg: int, foot: tuple[float, float], pose: Pose, z: float) -> list[float]:
    """A floor point as ``leg``'s local SunFounder coordinate, body at ``pose``."""
    bx, by = pose.to_body(*foot)
    (hx, hy), (sx, sy) = HIP_XY[leg], LOCAL_SIGN[leg]
    return [(bx - hx) * sx, (by - hy) * sy, z]


def frame(
    feet: list[tuple[float, float]], pose: Pose, z: float = STAND_Z, lifted: int | None = None
) -> Frame:
    return [local(i, foot, pose, STEP_LIFT_Z if i == lifted else z) for i, foot in enumerate(feet)]


def stability_margin(support: list[tuple[float, float]], pose: Pose) -> float:
    """How far (mm) the body centre lies inside the triangle of three planted feet.

    Negative = outside: lifting the fourth leg would tip the robot over.
    """
    pts = [pose.to_body(*p) for p in support]
    out = math.inf
    for i in range(3):
        (ax, ay), (bx, by), (cx, cy) = pts[i], pts[(i + 1) % 3], pts[(i + 2) % 3]
        ex, ey = bx - ax, by - ay
        length = math.hypot(ex, ey)
        inside = 1.0 if ex * (cy - ay) - ey * (cx - ax) > 0 else -1.0
        out = min(out, inside * (ex * (0.0 - ay) - ey * (0.0 - ax)) / length)
    return out


def _lean(base: Pose, feet: list[tuple[float, float]], side: tuple[int, int], end: Pose) -> Pose:
    """The smallest body shift from ``base`` that keeps both swings of ``side`` stable."""
    after_first = list(feet)
    after_first[side[0]] = home(side[0], end)
    supports = [
        [f for i, f in enumerate(feet) if i != side[0]],
        [f for i, f in enumerate(after_first) if i != side[1]],
    ]
    best, best_score = base, -math.inf
    for dx in range(-LEAN_MAX_MM, LEAN_MAX_MM + 1, 2):
        for dy in range(-LEAN_MAX_MM, LEAN_MAX_MM + 1, 2):
            pose = base.moved(dx, dy)
            margin = min(stability_margin(s, pose) for s in supports)
            score = min(margin, MARGIN_MM) - 0.01 * math.hypot(dx, dy)
            if score > best_score:
                best, best_score = pose, score
    return best


def _cycle(end: Pose, order: tuple[tuple[int, int], tuple[int, int]]) -> list[Frame]:
    """One creep cycle from the X at the origin to the X at ``end``.

    ``order``: the two legs of the first side, then of the second, trailing leg first.
    """
    return [[list(leg) for leg in f] for f in _cycle_cached(end, order)]


@functools.cache
def _cycle_cached(
    end: Pose, order: tuple[tuple[int, int], tuple[int, int]]
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    start = Pose()
    mid = _lerp(start, end, 0.5)
    feet = [home(i, start) for i in range(4)]
    out: list[Frame] = []
    for k, side in enumerate(order):
        pose = _lean(mid if k == 0 else end, feet, side, end)
        out.append(frame(feet, pose))
        for leg in side:
            target = home(leg, end)
            a, b = feet[leg], target
            feet[leg] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            out.append(frame(feet, pose, lifted=leg))
            feet[leg] = target
            out.append(frame(feet, pose))
    out.append(x_frame())  # all feet home again: exactly the X
    return tuple(tuple(tuple(leg) for leg in f) for f in out)


def walk_cycle(direction: str = "forward") -> list[Frame]:
    if direction in ("back", "backward"):
        return _cycle(Pose(0.0, -STRIDE_MM), ((RF, RR), (LF, LR)))
    return _cycle(Pose(0.0, STRIDE_MM), ((RR, RF), (LR, LF)))


def turn_cycle(direction: str = "left", deg: float = TURN_DEG) -> list[Frame]:
    """One turn cycle; left = counter-clockwise."""
    yaw = abs(deg) if direction == "left" else -abs(deg)
    return _cycle(Pose(0.0, 0.0, yaw), ((RR, RF), (LR, LF)))


def look(direction: str) -> Frame:
    """Body turned or tilted towards ``direction`` with the feet planted (held pose)."""
    feet = [home(i, Pose()) for i in range(4)]
    if direction in ("left", "right"):
        yaw = LOOK_YAW_DEG if direction == "left" else -LOOK_YAW_DEG
        return frame(feet, Pose(yaw=yaw))
    up = direction == "up"
    front = STAND_Z - LOOK_PITCH_MM if up else STAND_Z + LOOK_PITCH_MM
    rear = STAND_Z + LOOK_PITCH_MM if up else STAND_Z - LOOK_PITCH_MM
    out = frame(feet, Pose())
    for leg in (RF, LF):
        out[leg][2] = front
    for leg in (LR, RR):
        out[leg][2] = rear
    return out


def wave(times: int = 2) -> list[Frame]:
    """Lean back-left, wave the front-right leg ``times`` times, put it down, recentre."""
    feet = [home(i, Pose()) for i in range(4)]
    lean = Pose(-WAVE_LEAN_MM, -WAVE_LEAN_MM)
    rest = frame(feet, lean)
    out = [rest]
    for _ in range(max(1, times)):
        for z in (60.0, 20.0):
            f = [list(leg) for leg in rest]
            f[RF] = [0.0, 120.0, z]
            out.append(f)
    out.append(frame(feet, lean, lifted=RF))
    out.append(rest)
    out.append(x_frame())
    return out


@dataclass(frozen=True)
class BodyPose6:
    """The body over planted feet: shift (mm) and tilt (deg) from the X stand.

    x right, y forward, z up. ``pitch > 0`` lifts the front, ``roll > 0`` lowers the
    right side, ``yaw > 0`` turns left (counter-clockwise), as in ``Pose``.
    """

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


def body_frame(pose: BodyPose6, z: float = STAND_Z) -> Frame:
    """The X stand with every foot where it is and the body moved to ``pose``.

    Each foot is a fixed floor point; the body frame is turned by yaw, pitch, roll
    (in that order) and shifted, and the foot is expressed in the new frame.
    """
    cy, sy = math.cos(math.radians(pose.yaw)), math.sin(math.radians(pose.yaw))
    cp, sp = math.cos(math.radians(pose.pitch)), math.sin(math.radians(pose.pitch))
    cr, sr = math.cos(math.radians(pose.roll)), math.sin(math.radians(pose.roll))
    # R = Rz(yaw) @ Rx(pitch) @ Ry(roll); a foot in the body frame is R^T (foot - shift).
    r = (
        (cy * cr - sy * sp * sr, -sy * cp, cy * sr + sy * sp * cr),
        (sy * cr + cy * sp * sr, cy * cp, sy * sr - cy * sp * cr),
        (-cp * sr, sp, cp * cr),
    )
    out: Frame = []
    for leg in range(4):
        fx, fy = x_body(leg)
        d = (fx - pose.x, fy - pose.y, z - pose.z)
        px = r[0][0] * d[0] + r[1][0] * d[1] + r[2][0] * d[2]
        py = r[0][1] * d[0] + r[1][1] * d[1] + r[2][1] * d[2]
        pz = r[0][2] * d[0] + r[1][2] * d[1] + r[2][2] * d[2]
        (hx, hy), (sx, sy_) = HIP_XY[leg], LOCAL_SIGN[leg]
        out.append([(px - hx) * sx, (py - hy) * sy_, pz])
    return out


def push_up(times: int = 2) -> list[Frame]:
    low, high = PUSH_UP_Z
    out = [x_frame(SIT_Z)]
    for _ in range(max(1, times)):
        for z in (high, low):
            f = x_frame(SIT_Z)
            f[RF][2] = f[LF][2] = z
            out.append(f)
    out.append(x_frame())
    return out


def yaw_steps(angle_deg: float) -> list[float]:
    """Split a turn into cycles of at most ``TURN_DEG``."""
    n = max(1, math.ceil(abs(angle_deg) / TURN_DEG))
    return [abs(angle_deg) / n] * n
