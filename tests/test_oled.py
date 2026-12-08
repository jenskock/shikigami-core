"""SH1106 OLED eyes: page packing, partial updates, expression wiring (no hardware)."""

from __future__ import annotations

import asyncio

import numpy as np

from shikigami.hal.picrawler.oled import HEIGHT, PAGES, WIDTH, OledExpression, Sh1106, pack_pages


class FakeBus:
    def __init__(self, fail: bool = False) -> None:
        self.writes: list[bytes] = []
        self.fail = fail

    def __call__(self, data: bytes) -> None:
        if self.fail:
            raise OSError(121, "Remote I/O error")
        self.writes.append(data)

    @property
    def data_writes(self) -> list[bytes]:
        return [w for w in self.writes if w[0] == 0x40]


def test_pack_pages_bit_k_is_row_k_of_page():
    img = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    img[0, 0] = 255  # page 0, bit 0
    img[7, 1] = 255  # page 0, bit 7
    img[9, 5] = 255  # page 1, bit 1
    pages = pack_pages(img, threshold=128)
    assert pages.shape == (PAGES, WIDTH)
    assert pages[0, 0] == 0x01
    assert pages[0, 1] == 0x80
    assert pages[1, 5] == 0x02
    assert int(pages.astype(int).sum()) == 0x01 + 0x80 + 0x02


def test_pack_pages_thresholds_rgb_by_brightest_channel():
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    img[0, 0] = (0, 0, 200)  # blue eye pixel lights up
    img[0, 1] = (25, 22, 5)  # dark pupil stays off
    pages = pack_pages(img, threshold=90)
    assert pages[0, 0] == 1 and pages[0, 1] == 0


def test_sh1106_sends_only_changed_pages_with_column_offset():
    bus = FakeBus()
    d = Sh1106(bus)
    d.init()
    assert bus.writes[0] == b"\x00\xae" and bus.writes[-1] == b"\x00\xaf"
    assert len(bus.data_writes) == PAGES  # cleared every page once
    bus.writes.clear()

    pages = np.zeros((PAGES, WIDTH), dtype=np.uint8)
    pages[3, 10] = 0xFF
    assert d.show(pages) == 1
    assert bus.writes[0] == bytes((0x00, 0xB3, 0x02, 0x10))  # page 3, column 2
    assert len(bus.data_writes[0]) == 1 + WIDTH
    assert d.show(pages) == 0  # nothing changed, nothing sent


def test_sh1106_rotation_flips_segment_and_com_order():
    bus = FakeBus()
    Sh1106(bus, rotate_180=True).init()
    assert b"\x00\xa0\xc0" in bus.writes
    bus = FakeBus()
    Sh1106(bus).init()
    assert b"\x00\xa1\xc8" in bus.writes


def test_oled_expression_draws_eyes_and_turns_off_on_stop():
    async def run() -> tuple[FakeBus, OledExpression, np.ndarray]:
        bus = FakeBus()
        closed: list[bool] = []
        ex = OledExpression(Sh1106(bus), threaded=False, close=lambda: closed.append(True))
        await ex.start()
        await ex.emote("happy")
        for _ in range(10):
            await ex.update(0.05)
        frame = ex.render()
        await ex.stop()
        assert closed == [True]
        return bus, ex, frame

    bus, ex, frame = asyncio.run(run())
    lit = np.unpackbits(frame).sum()
    assert 200 < lit < WIDTH * HEIGHT // 2  # two eyes visible, screen not flooded
    assert ex.current_emotion == "happy"
    assert bus.writes[-1] == b"\x00\xae"  # display off


def test_oled_expression_survives_i2c_errors():
    async def run() -> None:
        bus = FakeBus()
        ex = OledExpression(Sh1106(bus), threaded=False)
        await ex.start()
        bus.fail = True
        await ex.update(0.05)
        await ex.update(0.05)  # no second exception, no crash
        await ex.emote("sad")
        bus.fail = False
        await ex.stop()

    asyncio.run(run())


def test_oled_expression_threaded_writer_delivers_frames():
    async def run() -> FakeBus:
        bus = FakeBus()
        ex = OledExpression(Sh1106(bus))
        await ex.start()
        n0 = len(bus.data_writes)
        for _ in range(5):
            await ex.update(0.05)
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert len(bus.data_writes) > n0
        await ex.stop()
        return bus

    asyncio.run(run())
