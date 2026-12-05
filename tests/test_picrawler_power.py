"""Motions that load the shared 5 V supply hardest are softened on the real robot."""

import asyncio
import logging

from shikigami.hal.picrawler.motion import (
    _IDLE_STAND,
    _STAND_LIFT_SPEED,
    _STAND_SHAPES,
    _STEP_LIFT_Z,
    PicrawlerMotion,
)


class _Crawler:
    """Just enough of picrawler.Picrawler / robot_hat.Robot for the motion adapter."""

    def __init__(self, positions: list[float] | None = None) -> None:
        self.max_dps = 428.0
        self.servo_positions = list(positions or [0.0] * 12)
        self.calls: list[tuple] = []
        self.current_coord = [[60.0, 0.0, -30.0]] * 4
        self.stand_position = 0

    # simple, invertible stand-in for the inverse kinematics
    def coord2polar(self, coord):
        x, y, z = coord
        return [z, x, y]  # alpha, beta, gamma

    def limit_angle(self, angles):
        return False, list(angles)

    def servo_move(self, targets, speed=50):
        self.calls.append(("servo_move", list(targets), speed))
        self.servo_positions = list(targets)

    def do_step(self, step, speed=50, israise=False):
        self.calls.append(("do_step", step, speed))
        if isinstance(step, list):
            self.current_coord = [list(leg) for leg in step]

    def do_action(self, name, step=1, speed=50):
        self.calls.append(("do_action", name, speed, self.max_dps))

    def current_step_all_leg_value(self):
        return [list(c) for c in self.current_coord]


def _motion(crawler: _Crawler) -> PicrawlerMotion:
    return PicrawlerMotion(crawler, logging.getLogger("test"), state=None)


def test_dance_caps_joint_speed_and_restores_it():
    crawler = _Crawler()
    asyncio.run(_motion(crawler).play_action("dance"))
    assert crawler.calls == [("do_action", "dance", 100, 200.0)]
    assert crawler.max_dps == 428.0  # back to normal for every other motion


def test_other_actions_keep_full_joint_speed():
    crawler = _Crawler()
    asyncio.run(_motion(crawler).play_action("look up"))
    assert crawler.calls[0][3] == 428.0


def test_stand_from_rest_places_legs_one_by_one_then_lifts_slowly():
    crawler = _Crawler()  # all joints at 0°: resting after start-up
    asyncio.run(_motion(crawler).stand())
    moves = [c for c in crawler.calls if c[0] == "servo_move"]
    assert len(moves) == 4
    previous = [0.0] * 12
    for leg, (_kind, targets, _speed) in enumerate(moves):
        changed = {i for i, (a, b) in enumerate(zip(previous, targets, strict=True)) if a != b}
        assert changed <= set(range(leg * 3, leg * 3 + 3))  # only this leg moved
        previous = targets
    assert crawler.calls[-1] == (
        "do_step",
        [list(leg) for leg in _IDLE_STAND],
        _STAND_LIFT_SPEED,
    )


def test_stand_when_already_standing_is_one_step():
    crawler = _Crawler()
    motion = _motion(crawler)
    crawler.servo_positions = motion._joint_angles([list(leg) for leg in _IDLE_STAND])
    asyncio.run(motion.stand())
    assert crawler.calls == [("do_step", "stand", 40)]


def test_real_robot_stands_up_once_awake():
    from types import SimpleNamespace

    from shikigami.hal.picrawler.backend import PicrawlerHAL

    calls: list[str] = []

    async def noop() -> None:
        return None

    async def stand() -> None:
        calls.append("stand")

    hal = object.__new__(PicrawlerHAL)  # the real path needs SunFounder's library
    hal.backend = "picrawler"
    hal.motion = SimpleNamespace(stand=stand)
    hal.camera = SimpleNamespace(start=noop, stop=noop)
    hal.expression = SimpleNamespace(start=noop, stop=noop)
    hal.audio = hal.sensors = None
    hal._stand_on_start = True
    hal._log = logging.getLogger("test")
    asyncio.run(hal.start())
    assert calls == ["stand"]


def test_rest_holds_still_until_power_off():
    """Face following right after rest stiffened the limp legs in a half pose."""
    crawler = _Crawler([10.0] * 12)
    motion = _motion(crawler)

    async def go():
        await motion.rest()
        crawler.calls.clear()
        await motion.play_action("look left")
        await motion.stand()
        assert crawler.calls == []  # nothing moves once resting
        motion.wake()  # power-off did not happen
        await motion.play_action("look left")
        assert crawler.calls != []

    asyncio.run(go())


def _standing_in(shape) -> _Crawler:
    crawler = _Crawler()
    crawler.current_coord = [list(leg) for leg in shape]
    return crawler


def _lifted_legs(calls) -> list[int]:
    """Which leg each lifting keyframe carries."""
    lifted = []
    for kind, step, _speed in calls:
        if kind == "do_step" and isinstance(step, list):
            lifted += [i for i, leg in enumerate(step) if leg[2] == _STEP_LIFT_Z]
    return lifted


def test_stand_steps_the_uneven_legs_into_the_x_one_at_a_time():
    crawler = _standing_in(_STAND_SHAPES[0])
    asyncio.run(_motion(crawler).stand())
    assert _lifted_legs(crawler.calls) == [1, 2]  # LF and LR were sideways
    assert crawler.current_coord == _IDLE_STAND
    assert ("do_step", "stand", 40) not in crawler.calls  # no SDK stand dragging the feet


def test_walk_starts_from_the_gait_shape_and_ends_in_the_x():
    crawler = _standing_in(_IDLE_STAND)
    crawler.stand_position = 1
    asyncio.run(_motion(crawler).walk("forward", 0.5, None))
    names = [c[0] for c in crawler.calls]
    walk_at = names.index("do_action")
    before = crawler.calls[:walk_at]
    assert _lifted_legs(before) == [0, 3]  # into _STAND_SHAPES[1]: RF, RR sideways
    assert before[-1][1] == _STAND_SHAPES[1]
    assert crawler.current_coord == _IDLE_STAND  # carried back afterwards


def test_held_gesture_stays_until_settle():
    crawler = _standing_in(_IDLE_STAND)
    motion = _motion(crawler)
    asyncio.run(motion.play_action("look up"))
    assert crawler.current_coord == _STAND_SHAPES[0]  # look up is held; no step back yet
    asyncio.run(motion.settle())
    assert crawler.current_coord == _IDLE_STAND


def test_rest_lowers_the_x_stand_towards_the_floor():
    crawler = _standing_in(_STAND_SHAPES[0])
    motion = PicrawlerMotion(crawler, logging.getLogger("test"), state=None, rest_height_mm=35)
    asyncio.run(motion.rest())
    assert _lifted_legs(crawler.calls) == [1, 2]  # first into the X, feet lifted
    assert crawler.current_coord == [[45.0, 45.0, -35.0]] * 4  # then only the body goes down
