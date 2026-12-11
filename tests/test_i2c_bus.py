"""One owner for I2C bus 1: urgent users run whole and go first, the OLED fills the gaps."""

import contextlib
import threading
import time

from shikigami.hal.picrawler.i2c_bus import BusArbiter


def test_urgent_pairs_are_never_split_by_idle_writes():
    """A battery read (two transactions) must not get an OLED write in between."""
    bus = BusArbiter()
    log: list[str] = []
    stop = threading.Event()

    def oled() -> None:
        write = bus.idle_fn(lambda: (log.append("oled"), time.sleep(0.0005)))
        while not stop.is_set():
            write()

    t = threading.Thread(target=oled)
    t.start()
    try:
        for _ in range(50):
            with bus.urgent():
                log.append("reg")
                time.sleep(0.0005)  # give another thread every chance to cut in
                log.append("value")
            time.sleep(0.001)
    finally:
        stop.set()
        t.join()
    assert log.count("reg") == 50
    for i, op in enumerate(log):
        if op == "reg":
            assert log[i + 1] == "value"
    assert log.count("oled") > 0  # the OLED still got the gaps


def test_urgent_goes_ahead_of_a_waiting_idle_write():
    bus = BusArbiter()
    order: list[str] = []
    holding = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with bus.urgent():
            holding.set()
            release.wait()

    def idle() -> None:
        with bus.idle():
            order.append("oled")

    def urgent() -> None:
        with bus.urgent():
            order.append("servos")

    threads = [threading.Thread(target=holder)]
    threads[0].start()
    holding.wait()
    for fn in (idle, urgent):  # the OLED asked first ...
        th = threading.Thread(target=fn)
        th.start()
        threads.append(th)
        time.sleep(0.02)
    release.set()
    for th in threads:
        th.join(1.0)
    assert order == ["servos", "oled"]  # ... the servos still went first


def test_guard_crawler_covers_clips_and_the_body_thread():
    bus = BusArbiter()
    seen: list[bool] = []

    class Crawler:
        def servo_write_all(self, angles):
            seen.append(bus._busy)

        def servo_move(self, targets, speed=50):  # robot_hat: steps through servo_write_all
            for _ in range(3):
                self.servo_write_all(targets)

    c = Crawler()
    bus.guard_crawler(c)
    c.servo_move([0.0] * 12)  # a clip
    c.servo_write_all([0.0] * 12)  # a body tick
    assert seen == [True] * 4
    assert not bus._busy


def test_wait_and_hold_are_logged_separately(caplog):
    t = [0.0]
    bus = BusArbiter(clock=lambda: t[0])
    with bus.urgent():
        t[0] += 0.004  # 4 ms on the bus
    with bus.idle():
        t[0] += 0.003
    t[0] += 61.0
    with caplog.at_level("INFO", logger="shikigami.i2c"), bus.urgent():
        t[0] += 0.004
    line = caplog.messages[-1]
    assert line.startswith("i2c: urgent n=2 wait p95 0.0")
    assert "hold p95 4.0" in line
    assert "idle n=1" in line


def test_an_exception_releases_the_bus():
    bus = BusArbiter()

    def boom():
        raise OSError(121, "Remote I/O error")

    with contextlib.suppress(OSError):
        bus.urgent_fn(boom)()
    with bus.idle():  # would hang if the bus stayed taken
        pass
