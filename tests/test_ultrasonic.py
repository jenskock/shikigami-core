"""Ultrasonic distance: filtered background reader, abortable walks, forward-only stop."""

import asyncio
import logging
import time
from types import SimpleNamespace

from shikigami.app.bus import EventBus
from shikigami.config import Config, ReflexConfig
from shikigami.hal.interfaces import Motion, SensorReading
from shikigami.hal.picrawler import gaits
from shikigami.hal.picrawler.backend import PicrawlerSensors
from shikigami.hal.picrawler.motion import PicrawlerMotion
from shikigami.hal.picrawler.ultrasonic import UltrasonicReader
from shikigami.reflexes.loop import ReflexLoop

LOG = logging.getLogger("test")


def _reader(values, **kw):
    it = iter(values)
    return UltrasonicReader(lambda: next(it), **kw)


def test_config_defaults_match_picrawler_wiring():
    u = Config().ultrasonic
    assert (u.enabled, u.trig, u.echo) == (True, "D2", "D3")


def test_drops_failed_and_out_of_range_reads():
    r = _reader([-1, -2, 0.5, 900, 40.0], max_cm=300)
    assert [r.sample(now=1.0) for _ in range(5)] == [False, False, False, False, True]
    assert r.distance_cm(now=1.0) == 40.0


def test_median_of_recent_reads_ignores_a_spike():
    r = _reader([40.0, 8.0, 41.0])
    for t in (1.0, 1.1, 1.2):
        r.sample(now=t)
    assert r.distance_cm(now=1.2) == 40.0


def test_stale_reads_mean_unknown():
    r = _reader([40.0], stale_s=1.0)
    r.sample(now=1.0)
    assert r.distance_cm(now=1.5) == 40.0
    assert r.distance_cm(now=2.5) is None


def test_read_errors_do_not_kill_the_reader():
    def boom():
        raise OSError("gpio busy")

    r = UltrasonicReader(boom, log=LOG)
    assert r.sample() is False
    assert r.distance_cm() is None


def test_background_thread_feeds_sensor_reading():
    r = UltrasonicReader(lambda: 33.0, hz=100)
    sensors = PicrawlerSensors(ultrasonic=r)
    r.start()
    try:
        deadline = time.monotonic() + 2.0
        reading = SensorReading()
        while reading.distance_cm is None and time.monotonic() < deadline:
            reading = asyncio.run(sensors.read())
            time.sleep(0.01)
    finally:
        r.stop()
    assert reading.distance_cm == 33.0


class FakeCrawler:
    """Every keyframe takes 5 ms; records what ran."""

    def __init__(self) -> None:
        self.steps: list = []
        self.max_dps = 428.0
        self.current_coord = gaits.x_frame()

    def current_step_all_leg_value(self):
        return [list(leg) for leg in self.current_coord]

    def do_step(self, step, speed=50):
        time.sleep(0.005)
        self.steps.append(step)
        if isinstance(step, list):
            self.current_coord = [list(leg) for leg in step]


def test_stop_interrupts_a_long_walk_between_cycles():
    crawler = FakeCrawler()
    motion = PicrawlerMotion(crawler, LOG)

    async def go():
        walk = asyncio.create_task(motion.walk("forward", duration_s=60))
        await asyncio.sleep(0.12)
        assert motion.heading == "forward"
        t0 = time.monotonic()
        await motion.stop()
        await walk
        assert time.monotonic() - t0 < 0.5
        assert not motion.moving and motion.heading is None

    asyncio.run(go())
    cycle = len(gaits.walk_cycle())
    assert 1 <= len(crawler.steps) // cycle <= 5
    assert crawler.current_coord == gaits.x_frame()  # stopped back in the X


def test_heading_backward_and_turn():
    crawler = FakeCrawler()
    motion = PicrawlerMotion(crawler, LOG)
    seen = []

    async def go():
        for coro in (motion.walk("backward", duration_s=0.1), motion.turn("left", duration_s=0.1)):
            task = asyncio.create_task(coro)
            await asyncio.sleep(0.01)
            seen.append(motion.heading)
            await task

    asyncio.run(go())
    assert seen == ["backward", "turn"]


class StubMotion(Motion):
    def __init__(self, heading):
        self._h = heading
        self.stopped = 0

    @property
    def moving(self):
        return self._h is not None

    @property
    def heading(self):
        return self._h

    async def stop(self):
        self.stopped += 1
        self._h = None

    async def walk(self, *a, **k): ...
    async def turn(self, *a, **k): ...
    async def sit(self): ...
    async def stand(self): ...
    async def lie(self): ...
    async def wag(self, *a, **k): ...
    async def look_at(self, x, y): ...
    async def play_action(self, name): ...


def _tick(heading, distance):
    motion = StubMotion(heading)

    async def read():
        return SensorReading(distance_cm=distance)

    async def noop(*a, **k):
        return None

    hal = SimpleNamespace(
        sensors=SimpleNamespace(read=read),
        motion=motion,
        expression=SimpleNamespace(update=noop, emote=noop),
        camera=SimpleNamespace(preview_frame=noop),
    )
    bus = EventBus()
    events = []

    async def go():
        async def on(event):
            events.append(event.payload)

        bus.subscribe("obstacle", on)
        loop = ReflexLoop(hal, bus, ReflexConfig(hz=100, obstacle_cm=25), log=LOG)
        task = asyncio.create_task(loop.run())
        await asyncio.sleep(0.05)
        loop.stop()
        await task

    asyncio.run(go())
    return motion.stopped, events


def test_obstacle_stops_forward_walk_only():
    stopped, events = _tick("forward", 12.0)
    assert stopped == 1 and events and events[0]["distance_cm"] == 12.0
    assert _tick("backward", 12.0)[0] == 0  # backing away from the wall is fine
    assert _tick("turn", 12.0)[0] == 0
    assert _tick(None, 12.0)[0] == 0  # gestures, poses
    assert _tick("forward", 60.0)[0] == 0
    assert _tick("forward", None)[0] == 0  # no reading = no stop


# Battery (same background-reader shape as the ultrasonic sensor)

from shikigami.hal.picrawler.battery import BatteryMonitor, percent_from_voltage  # noqa: E402


def test_battery_percent_curve_for_2s_pack():
    assert percent_from_voltage(8.4) == 100
    assert percent_from_voltage(9.0) == 100
    assert percent_from_voltage(6.6) == 0
    assert percent_from_voltage(7.4) == 35
    assert 35 < percent_from_voltage(7.47) < 45
    vals = [percent_from_voltage(6.6 + i * 0.05) for i in range(37)]
    assert vals == sorted(vals)  # never goes down as voltage rises


def test_battery_monitor_median_drops_sag_and_nonsense():
    it = iter([7.5, 6.9, 7.5, 0.0, 7.4])
    b = BatteryMonitor(lambda: next(it))
    assert b.volts is None and b.percent is None
    for _ in range(5):
        b.sample()
    assert b.volts == 7.45  # median of 7.5, 6.9, 7.5, 7.4; the 0 V read is dropped
    assert b.percent == percent_from_voltage(7.45)


def test_picrawler_sensors_report_battery():
    b = BatteryMonitor(lambda: 8.4)
    b.sample()
    r = asyncio.run(PicrawlerSensors(battery=b).read())
    assert (r.battery_v, r.battery_pct, r.distance_cm) == (8.4, 100, None)
