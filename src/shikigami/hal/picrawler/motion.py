"""HAL Motion adapter for Picrawler / SoftPicrawler.

Crawler calls run one at a time behind a lock, in a worker thread.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, Protocol

from ..interfaces import Motion
from ..sim.state import SimState
from .kinematics import (
    BodyPose,
    Leveler,
    feet_world,
    keyframe_secs,
    stance_odometry,
    support_plane,
)
from .soft import SERVO_LABELS, MoveList, SoftPicrawler


class _CrawlerLike(Protocol):
    stand_position: int
    current_coord: list
    servo_positions: list[float]
    max_dps: float

    def do_action(self, motion_name: str, step: int = 1, speed: int = 50) -> None: ...
    def do_step(self, _step: str | list, speed: int = 50, israise: bool = False) -> None: ...
    def current_step_all_leg_angle(self) -> list[float]: ...
    def current_step_all_leg_value(self) -> list[list[float]]: ...
    def coord2polar(self, coord: list[float]) -> list[float]: ...
    def limit_angle(self, angles: list[float]) -> tuple[bool, list[float]]: ...


_LIE_STEP = [
    [45.0, 45.0, -20.0],
    [45.0, 0.0, -20.0],
    [45.0, 0.0, -20.0],
    [45.0, 45.0, -20.0],
]


def hal_speed_to_sdk(speed: float) -> int:
    return int(max(0.0, min(1.0, float(speed))) * 100)


# SunFounder's gaits and gestures start from one of these two uneven shapes (two legs
# sideways, two at 45°), picked by ``stand_position``.
_STAND_SHAPES = (
    [[45.0, 45.0, -50.0], [45.0, 0.0, -50.0], [45.0, 0.0, -50.0], [45.0, 45.0, -50.0]],
    [[45.0, 0.0, -50.0], [45.0, 45.0, -50.0], [45.0, 45.0, -50.0], [45.0, 0.0, -50.0]],
)
# Idle stand: all four legs at 45° (every coxa at 0°). Before an SDK move the legs are
# stepped into the gait shape, and back into this X afterwards.
_IDLE_STAND = [[45.0, 45.0, -50.0] for _ in range(4)]
_STAND_Z = -50.0
_STEP_LIFT_Z = -30.0  # foot height while a leg is carried to its new spot
_STEP_SPEED = 60
_REST_HEIGHT_MM = 30.0  # rest pose: feet this far below the hips (standing = 50)
_REST_SPEED = 20

_GAIT_FRAMES = {"forward": 7, "backward": 7, "turn left": 6, "turn right": 6}
# The dance has 871 keyframes: at speed 50 it takes seven minutes.
_ACTION_SPEED = {"dance": 100}
# Flat-out joint speed during the dance browned the Pi out.
_ACTION_MAX_DPS = {"dance": 200.0}
# Slower gestures are quieter under speech and draw less current (~650 ms per keyframe).
_GESTURE_SPEED = 35

# Standing up with all 12 servos at once browned the Pi out (shared 5 V), so from
# rest the legs are placed one at a time, then the body is lifted slowly.
_STAND_CROUCH = 0.35
_STAND_LEG_SPEED = 40
_STAND_LIFT_SPEED = 10
_STAND_NEAR_DEG = 30.0  # summed joint error below which the robot already stands

# The body turns only after a face stays off-centre for a while, and turns back once it is gone.
_FOLLOW_ENTER = 0.4
_FOLLOW_DWELL_S = 1.2
_FOLLOW_RELEASE_S = 2.0


def cycle_secs(gait: str, speed: float) -> float:
    frames = _GAIT_FRAMES.get(gait, 7)
    return frames * keyframe_secs(1.0, hal_speed_to_sdk(speed))


def steps_for_duration(
    duration_s: float | None,
    *,
    default: int = 1,
    gait: str = "forward",
    speed: float = 0.5,
) -> int:
    if duration_s is None or duration_s <= 0:
        return default
    return max(1, int(round(float(duration_s) / cycle_secs(gait, speed))))


class PicrawlerMotion(Motion):
    def __init__(
        self,
        crawler: _CrawlerLike,
        log: logging.Logger,
        state: SimState | None = None,
        rest_height_mm: float = _REST_HEIGHT_MM,
    ) -> None:
        self._c = crawler
        self._rest_z = -float(rest_height_mm)
        self._log = log
        self._state = state
        self._moving = False
        self._heading: str | None = None
        self._abort = threading.Event()  # stop() asks a running walk/turn to end early
        # After rest() the servos are limp for power-off; any later move (face
        # following, a gesture) would stiffen them in a half pose, so all are dropped.
        self._resting = False
        self._lock = asyncio.Lock()
        self._prev_level: list[tuple[float, float, float]] | None = None
        self._prev_contact: tuple[bool, ...] = ()
        self._follow_side: str | None = None
        self._pending_side: str | None = None
        self._pending_since = 0.0
        self._last_offcentre = 0.0
        self._follow_task: asyncio.Task | None = None

    @property
    def moving(self) -> bool:
        return self._moving

    @property
    def heading(self) -> str | None:
        """forward | backward | turn while walking/turning; None for poses and gestures."""
        return self._heading if self._moving else None

    def cycle_secs(self, speed: float, gait: str = "forward") -> float:
        return cycle_secs(gait, speed)

    def _publish(self, label: str | None = None) -> None:
        if self._state is None:
            return
        if label is not None:
            self._state.last_motion = label
        angles = [float(a) for a in self._c.current_step_all_leg_angle()]
        coords = [tuple(float(x) for x in leg[:3]) for leg in self._c.current_step_all_leg_value()]
        swing = tuple(getattr(self._c, "swing", [False] * 4))
        clamped = tuple(getattr(self._c, "clamped", [False] * 4))

        feet = feet_world(coords)
        support = support_plane(feet)
        level = Leveler.for_support(support)
        level_feet = [level.apply(f) for f in feet]
        x, y, yaw = self._state.body_x, self._state.body_y, self._state.body_yaw_deg
        if self._prev_level is not None and len(self._prev_contact) == len(feet):
            stance = [
                support.contact[i] and self._prev_contact[i] and not (i < len(swing) and swing[i])
                for i in range(len(feet))
            ]
            x, y, yaw = stance_odometry(self._prev_level, level_feet, stance, x, y, yaw)
        self._prev_level = level_feet
        self._prev_contact = support.contact

        st = self._state
        st.servo_angles = angles
        st.leg_coords = [list(c) for c in coords]
        st.servo_labels = list(SERVO_LABELS)
        st.body_x, st.body_y, st.body_yaw_deg = x, y, yaw
        st.body_pose = BodyPose(
            servo_angles=tuple(angles),
            leg_coords=tuple(coords),  # type: ignore[arg-type]
            body_x=x,
            body_y=y,
            body_yaw_deg=yaw,
            swing=swing,
            clamped=clamped,
        )

    async def _run(
        self, label: str, fn: Any, *args: Any, heading: str | None = None, **kwargs: Any
    ) -> None:
        async with self._lock:
            if self._resting:
                self._log.info("[picrawler] %s skipped: resting for power-off", label)
                return
            self._log.info("[picrawler] %s", label)
            self._abort.clear()
            self._heading = heading
            self._moving = True
            prev_cb = getattr(self._c, "on_pose", None)
            soft = isinstance(self._c, SoftPicrawler)
            if soft:
                self._c.on_pose = lambda: self._publish(label)  # type: ignore[union-attr]
            try:
                await asyncio.to_thread(fn, *args, **kwargs)
                self._publish(label)
            finally:
                if soft:
                    self._c.on_pose = prev_cb  # type: ignore[union-attr]
                self._moving = False
                self._heading = None
                if not label.startswith("look"):
                    self._follow_side = None

    async def walk(
        self, direction: str = "forward", speed: float = 0.5, duration_s: float | None = None
    ) -> None:
        name = "backward" if direction in ("back", "backward") else "forward"
        steps = steps_for_duration(duration_s, gait=name, speed=speed)
        await self._run(
            f"walk {direction} x{steps} speed={speed:.2f}",
            self._stepped,
            name,
            steps,
            hal_speed_to_sdk(speed),
            heading=name,
        )

    def _standing(self) -> bool:
        coords = self._c.current_step_all_leg_value()
        return len(coords) == 4 and all(abs(leg[2] - _STAND_Z) < 3.0 for leg in coords)

    def _place_legs(self, target: list[list[float]], speed: int = _STEP_SPEED) -> None:
        """While standing, carry each leg whose foot is elsewhere to ``target``, one at a time.

        The foot is lifted for the move, so nothing drags. Does nothing unless standing.
        """
        if not self._standing():
            return
        current = [list(leg) for leg in self._c.current_step_all_leg_value()]
        for i, (leg, goal) in enumerate(zip(current, target, strict=True)):
            if abs(leg[0] - goal[0]) < 1.0 and abs(leg[1] - goal[1]) < 1.0:
                continue
            current[i] = [goal[0], goal[1], _STEP_LIFT_Z]
            self._c.do_step([list(c) for c in current], speed)
            current[i] = list(goal)
            self._c.do_step([list(c) for c in current], speed)

    def _sdk_move(self, fn: Any, *args: Any, back: bool = True) -> None:
        """Run an SDK action from the gait's start shape; ``back`` returns to the X stand.

        Held poses (look up, face follow) pass ``back=False``; settle()/stand() end them.
        """
        self._place_legs(_STAND_SHAPES[self._c.stand_position & 1])
        try:
            fn(*args)
        finally:
            if back:
                self._place_legs(_IDLE_STAND)

    def _stepped(self, name: str, steps: int, sdk_speed: Any) -> None:
        """``do_action`` one step at a time so ``stop()`` can end it between steps."""

        def run() -> None:
            for _ in range(steps):
                if self._abort.is_set():
                    self._log.info("[picrawler] %s interrupted", name)
                    return
                self._c.do_action(name, 1, sdk_speed)

        self._sdk_move(run)

    async def turn(
        self,
        direction: str = "left",
        angle_deg: float | None = None,
        speed: float = 0.5,
        duration_s: float | None = None,
    ) -> None:
        if angle_deg is not None:
            name = "turn left angle" if direction == "left" else "turn right angle"
        else:
            name = "turn left" if direction == "left" else "turn right"
        steps = steps_for_duration(duration_s, gait=name.replace(" angle", ""), speed=speed)
        label = f"turn {direction} x{steps}"
        if angle_deg is not None:
            label += f" {angle_deg:.0f}deg"
        label += f" speed={speed:.2f}"
        await self._run(label, self._stepped, name, steps, hal_speed_to_sdk(speed), heading="turn")

    async def sit(self) -> None:
        await self._run("sit", self._c.do_step, "sit", 40)

    def _stand_up(self) -> None:
        """SDK stand-up when not standing, then the legs into the X."""
        if not self._standing():
            self._c.do_step("stand", 40)
        self._place_legs(_IDLE_STAND)

    async def stand(self) -> None:
        if isinstance(self._c, SoftPicrawler):
            await self._run("stand", self._stand_up)
            return
        target = [list(leg) for leg in _IDLE_STAND]
        stand_angles = self._joint_angles(target)
        current = list(self._c.servo_positions)
        near = sum(abs(a - b) for a, b in zip(current, stand_angles, strict=False))
        if near < _STAND_NEAR_DEG or self._standing():
            await self._run("stand", self._stand_up)
            return
        crouch = [[x, y, z * _STAND_CROUCH] for x, y, z in target]
        crouch_angles = self._joint_angles(crouch)
        angles = list(current)
        for leg in range(4):
            angles[leg * 3 : leg * 3 + 3] = crouch_angles[leg * 3 : leg * 3 + 3]
            await self._run(
                f"stand: place leg {leg + 1}",
                self._c.servo_move,
                list(angles),
                _STAND_LEG_SPEED,
            )
        await self._run("stand: lift", self._c.do_step, target, _STAND_LIFT_SPEED)

    def _joint_angles(self, coords: list[list[float]]) -> list[float]:
        angles: list[float] = []
        for coord in coords:
            alpha, beta, gamma = self._c.coord2polar(list(coord))
            _flag, limited = self._c.limit_angle([beta, alpha, gamma])
            angles.extend(limited)
        return angles

    async def lie(self) -> None:
        await self._run("lie", self._c.do_step, _LIE_STEP, 40)

    async def rest(self) -> None:
        """The X stand, slowly lowered towards the floor, then limp for power-off."""
        self._follow_side = None
        if self._follow_task is not None:
            self._follow_task.cancel()
        lowered = [[x, y, self._rest_z] for x, y, _z in _IDLE_STAND]

        def run() -> None:
            self._place_legs(_IDLE_STAND)  # feet stay put; only the body goes down
            self._c.do_step(lowered, _REST_SPEED)

        await self._run("rest pose", run)
        if isinstance(self._c, SoftPicrawler):
            return
        self._resting = True
        try:
            from robot_hat.utils import reset_mcu

            await asyncio.to_thread(reset_mcu)
            self._log.info("[picrawler] servos released (limp)")
        except Exception as exc:  # pragma: no cover - Pi hardware
            self._log.warning("could not release the servos: %s", exc)

    def wake(self) -> None:
        """Allow moves again after rest() (the power-off did not happen)."""
        self._resting = False

    async def wag(self, duration_s: float | None = None) -> None:
        frames = len(MoveList().wave)
        steps = 1
        if duration_s is not None and duration_s > 0:
            steps = max(1, int(round(duration_s / (frames * keyframe_secs(1.0, 50)))))
        await self._run("wag/wave", self._sdk_move, self._c.do_action, "wave", steps, 50)

    async def look_at(self, x: float, y: float) -> None:
        """Point the eyes at (x, y). Never blocks: called from the reflex loop."""
        x = max(-1.0, min(1.0, float(x)))
        y = max(-1.0, min(1.0, float(y)))
        if self._state is not None:
            self._state.gaze_x = x
            self._state.gaze_y = y
        now = time.monotonic()
        side = "right" if x > _FOLLOW_ENTER else "left" if x < -_FOLLOW_ENTER else None
        if side is None:
            self._pending_side = None
            return
        self._last_offcentre = now
        if side == self._follow_side:
            return
        if side != self._pending_side:
            self._pending_side, self._pending_since = side, now
            return
        busy = self._moving or self._lock.locked()
        running = self._follow_task is not None and not self._follow_task.done()
        if now - self._pending_since < _FOLLOW_DWELL_S or busy or running:
            return
        self._pending_side = None
        self._follow_task = asyncio.create_task(self._follow(side), name=f"look-{side}")

    async def _follow(self, side: str) -> None:
        try:
            await self._run(
                f"look {side} (face)",
                self._sdk_move,
                self._c.do_action,
                f"look {side}",
                1,
                _GESTURE_SPEED,
                back=False,
            )
            self._follow_side = side
            while self._follow_side == side:
                await asyncio.sleep(0.25)
                idle = time.monotonic() - self._last_offcentre
                if idle >= _FOLLOW_RELEASE_S and not self._lock.locked():
                    await self.settle()
                    break
        except Exception as exc:
            self._log.warning("face follow failed: %s", exc)
        finally:
            if self._follow_side == side:
                self._follow_side = None

    async def settle(self) -> None:
        """Back to the nearest standing shape, then into the X (``stand`` crouches first)."""
        current = self._c.current_step_all_leg_value()

        def gap(shape: list[list[float]]) -> float:
            return sum(
                abs(a - b)
                for leg, target in zip(current, shape, strict=False)
                for a, b in zip(leg, target, strict=False)
            )

        shape = min((*_STAND_SHAPES, _IDLE_STAND), key=gap)

        def run() -> None:
            self._c.do_step([list(leg) for leg in shape], _GESTURE_SPEED)
            self._place_legs(_IDLE_STAND)

        await self._run("settle", run)

    async def stop(self) -> None:
        self._abort.set()  # a running walk/turn ends after its current step
        await self._run("stop", self._stand_up)

    async def play_action(self, name: str) -> None:
        motion = name.replace("_", " ").strip()
        speed = _ACTION_SPEED.get(motion, _GESTURE_SPEED)
        cap = _ACTION_MAX_DPS.get(motion)
        if cap is None:
            await self._run(
                f"action: {motion}", self._sdk_move, self._c.do_action, motion, 1, speed, back=False
            )
            return
        crawler = self._c

        def capped() -> None:
            previous = crawler.max_dps
            crawler.max_dps = min(previous, cap)
            try:
                crawler.do_action(motion, 1, speed)
            finally:
                crawler.max_dps = previous

        await self._run(f"action: {motion} (max {cap:.0f} °/s)", self._sdk_move, capped, back=False)
