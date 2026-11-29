"""Motions that load the shared 5 V supply hardest are softened on the real robot."""

import asyncio
import logging

from shikigami.hal.picrawler.motion import _STAND_LIFT_SPEED, _STAND_SHAPES, PicrawlerMotion


class _Crawler:
    """Just enough of picrawler.Picrawler / robot_hat.Robot for the motion adapter."""

    def __init__(self, positions: list[float] | None = None) -> None:
        self.max_dps = 428.0
        self.servo_positions = list(positions or [0.0] * 12)
        self.calls: list[tuple] = []
        self.current_coord = [[60.0, 0.0, -30.0]] * 4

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
        [list(leg) for leg in _STAND_SHAPES[0]],
        _STAND_LIFT_SPEED,
    )


def test_stand_when_already_standing_is_one_step():
    crawler = _Crawler()
    motion = _motion(crawler)
    crawler.servo_positions = motion._joint_angles([list(leg) for leg in _STAND_SHAPES[0]])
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
