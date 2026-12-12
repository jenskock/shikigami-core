"""HAL Motion adapter for Picrawler / SoftPicrawler.

Crawler calls ("clips": walk, turn, gestures, poses) run one at a time behind a lock,
in a worker thread. With a ``BodyController`` a body thread moves the body between
clips (breathing, gaze) while the robot stands in the X; a clip takes the servos over
and the body continues from the X once it ends.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import math
import threading
import time
from collections.abc import Iterator
from typing import Any, Protocol

from ..interfaces import Motion
from ..sim.state import SimState
from . import gaits
from .body import BodyController, BodySettings
from .kinematics import (
    BodyPose,
    Leveler,
    feet_world,
    keyframe_secs,
    stance_odometry,
    support_plane,
)
from .power import PowerGuard, PowerLow
from .soft import SERVO_LABELS, MoveList, SoftPicrawler


class _CrawlerLike(Protocol):
    current_coord: list
    servo_positions: list[float]
    max_dps: float

    def do_step(self, _step: str | list, speed: int = 50, israise: bool = False) -> None: ...
    def servo_write_all(self, angles: list[float]) -> None: ...
    def current_step_all_leg_angle(self) -> list[float]: ...
    def current_step_all_leg_value(self) -> list[list[float]]: ...
    def coord2polar(self, coord: list[float]) -> list[float]: ...
    def limit_angle(self, angles: list[float]) -> tuple[bool, list[float]]: ...


def hal_speed_to_sdk(speed: float) -> int:
    return int(max(0.0, min(1.0, float(speed))) * 100)


_STEP_SPEED = 60  # carrying a stray leg back into the X
_REST_HEIGHT_MM = 30.0  # rest pose: feet this far below the hips (standing = 50)
_REST_SPEED = 20
_POSE_SPEED = 40  # sit, lie, stand, settle

# The dance has 871 keyframes: at speed 50 it takes seven minutes.
_DANCE_SPEED = 100
# Flat-out joint speed browned the Pi out (dance); walking and turning at speed 1 too.
_MAX_DPS = 200.0
# Slower gestures are quieter under speech and draw less current (~650 ms per keyframe).
_GESTURE_SPEED = 35
_LOOKS = {"look up": "up", "look down": "down", "look left": "left", "look right": "right"}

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


_BODY_STATS_S = 60.0  # how often the body thread logs its rate and write time


class _BodyStats:
    """Body thread numbers for the log: are we keeping the rate, how long do writes take."""

    def __init__(self, now: float) -> None:
        self.reset(now)

    def reset(self, now: float) -> None:
        self.t0 = now
        self.ticks = 0  # ticks the body was live
        self.late = 0  # ticks that fell more than one period behind
        self.write_ms: list[float] = []
        self.wake_ms: list[float] = []  # how late the thread woke up: CPU / GIL contention

    def maybe_log(self, now: float, log: logging.Logger) -> None:
        span = now - self.t0
        if span < _BODY_STATS_S:
            return
        if self.ticks:
            w = sorted(self.write_ms)
            k = sorted(self.wake_ms)
            log.info(
                "[picrawler] body: %.1f Hz live, %d writes (%.0f %% skipped by the deadband),"
                " write p95 %.1f ms, max %.1f ms, %d late ticks, woke late p95 %.1f ms max %.1f",
                self.ticks / span,
                len(w),
                100.0 * (1 - len(w) / self.ticks),
                _p95(w),
                w[-1] if w else 0.0,
                self.late,
                _p95(k),
                k[-1] if k else 0.0,
            )
        self.reset(now)


def _p95(sorted_values: list[float]) -> float:
    s = sorted_values
    return s[min(len(s) - 1, int(0.95 * len(s)))] if s else 0.0


def cycle_secs(gait: str, speed: float) -> float:
    """How long one walk or turn cycle takes, with the joint-speed cap gaits run under."""
    return _cycle_secs("turn" if gait.startswith("turn") else "walk", hal_speed_to_sdk(speed))


@functools.cache
def _cycle_secs(gait: str, sdk_speed: int) -> float:
    frames = gaits.turn_cycle() if gait == "turn" else gaits.walk_cycle()
    ik = SoftPicrawler()
    total = 0.0
    prev = [a for leg in gaits.x_frame() for a in ik.coord2polar(list(leg))]
    for frame in frames:
        angles = [a for leg in frame for a in ik.coord2polar(list(leg))]
        delta = max(abs(a - b) for a, b in zip(angles, prev, strict=True))
        total += keyframe_secs(delta, sdk_speed, _MAX_DPS)
        prev = angles
    return total


def steps_for_duration(
    duration_s: float | None,
    *,
    default: int = 1,
    gait: str = "forward",
    speed: float = 1.0,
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
        power: PowerGuard | None = None,
        body: BodySettings | None = None,
    ) -> None:
        self._c = crawler
        self._rest_z = -float(rest_height_mm)
        self._power = power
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
        # Body thread: one owner of the servos at a time (body tick or clip).
        self.body = BodyController(body, self._solve) if body is not None else None
        self._servo_lock = threading.Lock()
        self._clip = False  # a clip owns the servos
        self._body_live = False  # standing in the plain X: the body may move
        self._body_stop = threading.Event()
        self._body_thread: threading.Thread | None = None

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
            self._clip = True  # the body thread lets go before its next tick
            prev_cb = getattr(self._c, "on_pose", None)
            soft = isinstance(self._c, SoftPicrawler)
            if soft:
                self._c.on_pose = lambda: self._publish(label)  # type: ignore[union-attr]

            def owned() -> None:
                with self._servo_lock:  # waits for a body tick in progress (a few ms)
                    fn(*args, **kwargs)

            try:
                await asyncio.to_thread(owned)
                self._publish(label)
            finally:
                if soft:
                    self._c.on_pose = prev_cb  # type: ignore[union-attr]
                self._moving = False
                self._heading = None
                if not label.startswith("look"):
                    self._follow_side = None
                self._after_clip()
                self._clip = False

    # ------------------------------------------------------------ body thread

    def _solve(self, frame: gaits.Frame) -> tuple[list[float], bool]:
        angles: list[float] = []
        clamped = False
        for coord in frame:
            alpha, beta, gamma = self._c.coord2polar(list(coord))
            limited, joint = self._c.limit_angle([beta, alpha, gamma])
            clamped = clamped or limited
            angles.extend(joint)
        return angles, clamped

    def _at_x(self) -> bool:
        current = self._c.current_step_all_leg_value()
        target = gaits.x_frame()
        return len(current) == 4 and all(
            math.dist(a, b) < 0.5 for a, b in zip(current, target, strict=True)
        )

    def _after_clip(self) -> None:
        """A clip ended: the body moves again only from the plain X (not sat, lying, looking)."""
        if self.body is None:
            return
        self._body_live = not self._resting and self._at_x()
        if self._body_live:
            self.body.reset()

    def set_phase(self, phase: str) -> None:
        if self.body is not None:
            self._log.debug("[picrawler] conversation phase: %s", phase)
            self.body.set_phase(phase)

    def set_tone(self, z: float, pitch: float, breath_rate: float, depth: float) -> None:
        if self.body is not None:
            self.body.set_tone(z, pitch, breath_rate, depth)

    def set_speech_level(self, level) -> None:
        if self.body is not None:
            self.body.speech_level = level

    def glance(self, yaw: float, pitch: float, hold_s: float = 1.5) -> bool:
        """Look somewhere on purpose (deg); only while the body controller moves the body."""
        if self.body is None or not self._body_live or self._clip or self._resting:
            return False
        self.body.glance(yaw, pitch, hold_s)
        return True

    def gesture(self, name: str, intensity: float = 1.0) -> bool:
        """Only while the body controller moves the body (standing in the X, no clip)."""
        if self.body is None or not self._body_live or self._clip or self._resting:
            return False
        return self.body.gesture(name, intensity)

    def start_body(self) -> None:
        """Start the body thread (no-op without a BodyController)."""
        if self.body is None or self._body_thread is not None:
            return
        self._body_live = not self._resting and self._at_x()
        self.body.reset()
        self._body_stop.clear()
        self._body_thread = threading.Thread(target=self._body_loop, name="body", daemon=True)
        self._body_thread.start()
        self._log.info("[picrawler] body controller on @ %.0f Hz", self.body.s.hz)

    def stop_body(self) -> None:
        self._body_stop.set()
        t, self._body_thread = self._body_thread, None
        if t is not None:
            t.join(1.0)

    def _body_loop(self) -> None:
        assert self.body is not None
        dt = 1.0 / max(1.0, self.body.s.hz)
        last = nxt = time.monotonic()
        stats = _BodyStats(time.monotonic())
        while not self._body_stop.wait(max(0.0, nxt - time.monotonic())):
            now = time.monotonic()
            stats.wake_ms.append(max(0.0, now - nxt) * 1000)
            nxt += dt
            if now - nxt > dt:  # fell behind (a slow write): don't catch up in a burst
                nxt = now + dt
                stats.late += 1
            step, last = now - last, now
            stats.maybe_log(now, self._log)
            if not self._body_live or self._clip or self._resting:
                continue
            if self._power is not None and self._power.tripped():
                continue
            if not self._servo_lock.acquire(blocking=False):
                continue
            try:
                if self._clip or not self._body_live:
                    continue
                stats.ticks += 1
                out = self.body.step(step)
                if out is not None:
                    t0 = time.perf_counter()
                    self._write(*out)
                    stats.write_ms.append((time.perf_counter() - t0) * 1000)
            except Exception:
                self._log.exception("[picrawler] body tick failed; body controller paused")
                self._body_live = False
            finally:
                self._servo_lock.release()

    def _write(self, frame: gaits.Frame, angles: list[float]) -> None:
        """All 12 servos at once (no interpolation): the body controller's springs smooth it."""
        self._c.servo_write_all(angles)
        # keep the library's idea of the pose right: the next clip starts from here
        self._c.servo_positions = list(angles)
        self._c.current_coord = [list(c) for c in frame]
        self._c.coord_temp = [list(c) for c in frame]
        self._publish()

    async def walk(
        self, direction: str = "forward", speed: float = 1.0, duration_s: float | None = None
    ) -> None:
        self._check_power()
        name = "backward" if direction in ("back", "backward") else "forward"
        steps = steps_for_duration(duration_s, gait=name, speed=speed)
        cycle = gaits.walk_cycle(name)
        await self._run(
            f"walk {direction} x{steps} speed={speed:.2f}",
            self._cycles,
            name,
            [cycle] * steps,
            hal_speed_to_sdk(speed),
            heading=name,
        )

    async def turn(
        self,
        direction: str = "left",
        angle_deg: float | None = None,
        speed: float = 1.0,
        duration_s: float | None = None,
    ) -> None:
        self._check_power()
        if angle_deg is not None:
            cycles = [gaits.turn_cycle(direction, deg) for deg in gaits.yaw_steps(angle_deg)]
        else:
            steps = steps_for_duration(duration_s, gait="turn", speed=speed)
            cycles = [gaits.turn_cycle(direction)] * steps
        label = f"turn {direction} x{len(cycles)}"
        if angle_deg is not None:
            label += f" {angle_deg:.0f}deg"
        label += f" speed={speed:.2f}"
        await self._run(
            label, self._cycles, "turn", cycles, hal_speed_to_sdk(speed), heading="turn"
        )

    def _check_power(self) -> None:
        """Refuse a heavy move (walk, turn, dance, push-ups) on a weak supply."""
        reason = self._power.refuse_reason() if self._power is not None else None
        if reason is not None:
            self._log.warning("[picrawler] move refused: %s", reason)
            raise PowerLow(reason)

    def _play(self, frames: list[gaits.Frame], speed: int) -> None:
        for frame in frames:
            if self._power is not None and self._power.tripped():
                self._feet_down()
                raise PowerLow("power dipped too low while moving; stopped and holding still")
            self._c.do_step(frame, speed)

    def _feet_down(self) -> None:
        """Put a lifted foot down where it is, so the body rests on all four."""
        coords = [list(leg) for leg in self._c.current_step_all_leg_value()]
        ground = min(leg[2] for leg in coords)
        if any(leg[2] > ground + 3.0 for leg in coords):
            self._c.do_step([[x, y, ground] for x, y, _z in coords], _POSE_SPEED)

    def _cycles(self, name: str, cycles: list[list[gaits.Frame]], speed: int) -> None:
        """Gait cycles from the X; ``stop()`` ends them between cycles, back in the X."""
        self._to_idle()
        with self._capped_dps():
            for cycle in cycles:
                if self._abort.is_set():
                    self._log.info("[picrawler] %s interrupted", name)
                    return
                self._play(cycle, speed)

    def _standing(self) -> bool:
        coords = self._c.current_step_all_leg_value()
        return len(coords) == 4 and all(abs(leg[2] - gaits.STAND_Z) < 3.0 for leg in coords)

    def _on_x_footprint(self) -> bool:
        """The feet stand where the X puts them; only the body may be shifted, turned or lowered."""
        feet = feet_world(self._c.current_step_all_leg_value())
        if len(feet) != 4:
            return False
        home = [gaits.x_body(i) for i in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                now = math.dist(feet[i][:2], feet[j][:2])
                if abs(now - math.dist(home[i], home[j])) > 4.0:
                    return False
        return True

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
            current[i] = [goal[0], goal[1], gaits.STEP_LIFT_Z]
            self._c.do_step([list(c) for c in current], speed)
            current[i] = list(goal)
            self._c.do_step([list(c) for c in current], speed)

    def _to_idle(self, speed: int = _POSE_SPEED) -> None:
        """Into the X stand from wherever the body is.

        Feet already in the X footprint (look, sit, lie, rest): the body moves back over
        them. Otherwise (start-up, an unknown pose) stand up, then carry each stray leg.
        """
        current = self._c.current_step_all_leg_value()
        target = gaits.x_frame()
        if all(math.dist(a, b) < 0.5 for a, b in zip(current, target, strict=False)):
            return
        if self._on_x_footprint():
            self._c.do_step(target, speed)
            return
        if not self._standing():
            self._c.do_step("stand", speed)
        self._place_legs(target)

    def _pose(self, z: float, speed: int = _POSE_SPEED) -> None:
        """The X with the body at height ``z`` (sit, lie, rest): the feet stay put."""
        if not self._on_x_footprint():
            self._to_idle()
        self._c.do_step(gaits.x_frame(z), speed)

    async def sit(self) -> None:
        await self._run("sit", self._pose, gaits.SIT_Z)

    async def stand(self) -> None:
        if isinstance(self._c, SoftPicrawler):
            await self._run("stand", self._to_idle)
            return
        target = gaits.x_frame()
        stand_angles = self._joint_angles(target)
        current = list(self._c.servo_positions)
        near = sum(abs(a - b) for a, b in zip(current, stand_angles, strict=False))
        if near < _STAND_NEAR_DEG or self._standing() or self._on_x_footprint():
            await self._run("stand", self._to_idle)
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
        await self._run("lie", self._pose, gaits.LIE_Z)

    async def rest(self) -> None:
        """The X stand, slowly lowered towards the floor, then limp for power-off."""
        self._follow_side = None
        if self._follow_task is not None:
            self._follow_task.cancel()
        await self._run("rest pose", self._pose, self._rest_z, _REST_SPEED)
        if isinstance(self._c, SoftPicrawler):
            return
        self._resting = True
        try:
            from robot_hat.utils import reset_mcu

            await asyncio.to_thread(reset_mcu)
            self._log.info("[picrawler] servos released (limp)")
        except Exception as exc:  # pragma: no cover - Pi hardware
            self._log.warning("could not release the servos: %s", exc)

    @property
    def resting(self) -> bool:
        return self._resting

    def assume_rest_pose(self) -> None:
        """Tell the library the body lies in the rest pose, without moving a servo.

        The service rests the body before it exits, so at start-up the robot lies there
        limp; the first move then starts from this pose instead of snapping from 0°.
        """
        frame = gaits.x_frame(self._rest_z)
        self._c.servo_positions = self._joint_angles(frame)
        self._c.current_coord = [list(c) for c in frame]
        self._c.coord_temp = [list(c) for c in frame]

    def wake(self) -> None:
        """Allow moves again after rest() (the power-off did not happen)."""
        self._resting = False

    async def wag(self, duration_s: float | None = None) -> None:
        times = 2
        if duration_s is not None and duration_s > 0:
            per_wave = 2 * keyframe_secs(1.0, _GESTURE_SPEED)
            times = max(1, int(round(duration_s / per_wave)))
        await self._run("wag/wave", self._gesture, gaits.wave(times), _GESTURE_SPEED)

    def _gesture(self, frames: list[gaits.Frame], speed: int, *, back: bool = True) -> None:
        """A gesture from the X; ``back`` ends it in the X, else it is held until settle()."""
        self._to_idle()
        self._play(frames, speed)
        if back:
            self._to_idle()

    async def look_at(self, x: float, y: float) -> None:
        """Point the eyes at (x, y). Never blocks: called from the reflex loop."""
        x = max(-1.0, min(1.0, float(x)))
        y = max(-1.0, min(1.0, float(y)))
        if self._state is not None:
            self._state.gaze_x = x
            self._state.gaze_y = y
        if self.body is not None:
            self.body.look(x, y)  # the body follows on its springs, no held look pose
            return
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
                self._gesture,
                [gaits.look(side)],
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
        """Back into the X stand, e.g. after a held look."""
        await self._run("settle", self._to_idle, _GESTURE_SPEED)

    async def stop(self) -> None:
        self._abort.set()  # a running walk/turn ends after its current cycle
        await self._run("stop", self._to_idle)

    async def play_action(self, name: str) -> None:
        motion = name.replace("_", " ").strip()
        if motion in _LOOKS:  # held until settle()/stand()
            frames = [gaits.look(_LOOKS[motion])]
            await self._run(f"action: {motion}", self._gesture, frames, _GESTURE_SPEED, back=False)
        elif motion == "wave":
            await self._run("action: wave", self._gesture, gaits.wave(), _GESTURE_SPEED)
        elif motion == "push up":
            self._check_power()
            await self._run("action: push up", self._gesture, gaits.push_up(), _GESTURE_SPEED)
        elif motion == "dance":
            self._check_power()
            await self._run(f"action: dance (max {_MAX_DPS:.0f} °/s)", self._dance)
        else:
            raise ValueError(f"unknown picrawler action: {name!r}")

    def _dance(self) -> None:
        """SunFounder's dance without its opening sit: every frame already keeps the X."""
        with self._capped_dps():
            self._gesture(MoveList().dance, _DANCE_SPEED)

    @contextlib.contextmanager
    def _capped_dps(self) -> Iterator[None]:
        """Joint speed limited to ``_MAX_DPS`` for fast, all-legs moves."""
        previous = self._c.max_dps
        self._c.max_dps = min(previous, _MAX_DPS)
        try:
            yield
        finally:
            self._c.max_dps = previous
