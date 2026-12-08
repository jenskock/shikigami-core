"""Brownout guard: stop on a Pi under-voltage dip, refuse big moves on a weak battery."""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from shikigami.hal.picrawler import gaits
from shikigami.hal.picrawler.motion import PicrawlerMotion
from shikigami.hal.picrawler.power import PowerGuard, PowerLow


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def _guard(volts=7.8, low=False, **kw):
    state = SimpleNamespace(low=low)
    battery = SimpleNamespace(volts=volts)
    clock = _Clock()
    guard = PowerGuard(lambda: state.low, battery, clock=clock, dip_hold_s=30.0, **kw)
    return guard, state, battery, clock


def test_dip_trips_the_guard_and_holds_it_for_a_while():
    guard, sensor, _battery, clock = _guard()
    dips = []
    guard.on_dip = lambda: dips.append(clock.t)
    guard.poll()
    assert not guard.tripped() and guard.refuse_reason() is None
    sensor.low = True
    guard.poll()
    guard.poll()  # still low: one dip, not two
    assert guard.tripped() and dips == [100.0]
    sensor.low = False
    clock.t += 29.0
    guard.poll()
    assert guard.tripped()
    clock.t += 2.0
    assert not guard.tripped()


def test_low_battery_refuses_big_moves():
    guard, _sensor, battery, _clock = _guard(volts=7.0, min_move_v=7.2)
    assert "battery" in guard.refuse_reason()
    battery.volts = None  # no reading yet: don't block
    assert guard.refuse_reason() is None


def test_critical_battery_fires_once_until_charged():
    guard, _sensor, battery, _clock = _guard(volts=6.5, critical_v=6.6)
    seen = []
    guard.on_critical = seen.append
    guard.poll()
    guard.poll()
    assert seen == [6.5]
    battery.volts = 7.6  # charged
    guard.poll()
    battery.volts = 6.4
    guard.poll()
    assert seen == [6.5, 6.4]


class _Crawler:
    def __init__(self) -> None:
        self.max_dps = 428.0
        self.servo_positions = [0.0] * 12
        self.steps: list = []
        self.current_coord = gaits.x_frame()
        self.on_step = None

    def coord2polar(self, coord):
        x, y, z = coord
        return [z, x, y]

    def limit_angle(self, angles):
        return False, list(angles)

    def do_step(self, step, speed=50, israise=False):
        self.steps.append(step)
        if isinstance(step, list):
            self.current_coord = [list(leg) for leg in step]
        if self.on_step is not None:
            self.on_step(len(self.steps))

    def current_step_all_leg_value(self):
        return [list(leg) for leg in self.current_coord]


def test_dip_mid_walk_stops_and_puts_the_lifted_foot_down():
    guard, sensor, _battery, _clock = _guard()
    crawler = _Crawler()
    motion = PicrawlerMotion(crawler, logging.getLogger("test"), power=guard)

    def maybe_dip(n: int) -> None:
        if n == 2:  # the first leg is in the air now
            sensor.low = True
            guard.poll()

    crawler.on_step = maybe_dip
    with pytest.raises(PowerLow):
        asyncio.run(motion.walk("forward", duration_s=60))
    assert len(crawler.steps) == 3  # two gait frames, then the foot goes down
    feet_z = {leg[2] for leg in crawler.current_coord}
    assert feet_z == {gaits.STAND_Z}
    assert crawler.max_dps == 428.0


def test_big_moves_refused_while_tripped_but_rest_still_works():
    guard, sensor, _battery, _clock = _guard(low=True)
    guard.poll()
    crawler = _Crawler()
    motion = PicrawlerMotion(crawler, logging.getLogger("test"), power=guard)
    for move in (motion.walk(), motion.turn("left"), motion.play_action("dance")):
        with pytest.raises(PowerLow):
            asyncio.run(move)
    assert crawler.steps == []
    asyncio.run(motion.sit())  # lowering the body is gentle and always allowed
    assert crawler.current_coord == gaits.x_frame(gaits.SIT_Z)
