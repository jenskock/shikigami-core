"""PiCrawler motion adapter: every move starts and ends in the X stand, gently on the 5 V supply."""

import asyncio
import logging

from shikigami.hal.picrawler import gaits
from shikigami.hal.picrawler.motion import _STAND_LIFT_SPEED, PicrawlerMotion

X = gaits.x_frame()
UNEVEN = [[45.0, 45.0, -50.0], [45.0, 0.0, -50.0], [45.0, 0.0, -50.0], [45.0, 45.0, -50.0]]


class _Crawler:
    """Just enough of picrawler.Picrawler / robot_hat.Robot for the motion adapter.

    No ``do_action``: SunFounder's own moves must never run.
    """

    def __init__(self, positions: list[float] | None = None, coords=None) -> None:
        self.max_dps = 428.0
        self.servo_positions = list(positions or [0.0] * 12)
        self.calls: list[tuple] = []
        self.current_coord = [list(leg) for leg in coords or [[60.0, 0.0, -30.0]] * 4]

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
        self.calls.append(("do_step", step, speed, self.max_dps))
        if isinstance(step, list):
            self.current_coord = [list(leg) for leg in step]

    def current_step_all_leg_value(self):
        return [list(c) for c in self.current_coord]


def _motion(crawler: _Crawler, **kw) -> PicrawlerMotion:
    return PicrawlerMotion(crawler, logging.getLogger("test"), state=None, **kw)


def _frames(crawler: _Crawler) -> list:
    return [c[1] for c in crawler.calls if c[0] == "do_step" and isinstance(c[1], list)]


def _uneven(frame) -> bool:
    """Feet in SunFounder's stand: some legs sideways (y≈0) while others are at 45°."""
    ys = [round(leg[1]) for leg in frame]
    return 0 in ys and 45 in ys and all(leg[2] == frame[0][2] for leg in frame)


def test_dance_caps_joint_speed_and_restores_it():
    crawler = _Crawler(coords=X)
    asyncio.run(_motion(crawler).play_action("dance"))
    dance = [c for c in crawler.calls if c[2] == 100]
    assert len(dance) > 800 and all(c[3] == 200.0 for c in dance)
    assert crawler.max_dps == 428.0  # back to normal for every other motion
    assert crawler.current_coord == X


def test_other_actions_keep_full_joint_speed():
    crawler = _Crawler(coords=X)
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
    assert crawler.calls[-1][:3] == ("do_step", X, _STAND_LIFT_SPEED)


def test_stand_in_the_x_does_nothing():
    crawler = _Crawler(coords=X)
    motion = _motion(crawler)
    crawler.servo_positions = motion._joint_angles(X)
    asyncio.run(motion.stand())
    assert crawler.calls == []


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
    crawler = _Crawler([10.0] * 12, coords=X)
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


def test_stand_carries_stray_legs_into_the_x_one_at_a_time():
    crawler = _Crawler(coords=UNEVEN)
    asyncio.run(_motion(crawler).stand())
    lifted = [i for f in _frames(crawler) for i, leg in enumerate(f) if leg[2] == gaits.STEP_LIFT_Z]
    assert lifted == [1, 2]  # LF and LR were sideways
    assert crawler.current_coord == X


def test_walk_and_turn_never_pass_through_the_uneven_stand():
    for move in (
        lambda m: m.walk("forward", 0.5, None),
        lambda m: m.walk("backward", 0.5, None),
        lambda m: m.turn("left"),
        lambda m: m.turn("right", angle_deg=45),
    ):
        crawler = _Crawler(coords=X)
        asyncio.run(move(_motion(crawler)))
        frames = _frames(crawler)
        assert frames and not any(_uneven(f) for f in frames)
        assert crawler.current_coord == X


def test_turn_by_angle_splits_into_small_cycles():
    crawler = _Crawler(coords=X)
    asyncio.run(_motion(crawler).turn("left", angle_deg=45))
    assert len(_frames(crawler)) == 3 * len(gaits.turn_cycle())


def test_look_is_held_until_settle():
    crawler = _Crawler(coords=X)
    motion = _motion(crawler)
    asyncio.run(motion.play_action("look up"))
    assert crawler.current_coord == gaits.look("up")
    crawler.calls.clear()
    asyncio.run(motion.settle())
    assert _frames(crawler) == [X]  # the body moves back over the planted feet


def test_wave_and_push_up_end_in_the_x():
    for name in ("wave", "push_up"):
        crawler = _Crawler(coords=X)
        asyncio.run(_motion(crawler).play_action(name))
        assert not any(_uneven(f) for f in _frames(crawler))
        assert crawler.current_coord == X


def test_sit_lie_and_rest_only_lower_the_body():
    for call, z in (
        (lambda m: m.sit(), gaits.SIT_Z),
        (lambda m: m.lie(), gaits.LIE_Z),
        (lambda m: m.rest(), -35.0),
    ):
        crawler = _Crawler(coords=X)
        asyncio.run(call(_motion(crawler, rest_height_mm=35)))
        assert _frames(crawler) == [gaits.x_frame(z)]


def test_rest_from_the_uneven_stand_steps_into_the_x_first():
    crawler = _Crawler(coords=UNEVEN)
    asyncio.run(_motion(crawler, rest_height_mm=35).rest())
    assert crawler.current_coord == gaits.x_frame(-35.0)
    assert len(_frames(crawler)) == 5  # two legs carried (2 frames each), then lowered
