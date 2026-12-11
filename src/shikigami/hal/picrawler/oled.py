"""1.3" SH1106 I2C OLED (128x64, mono) behind the PiCrawler visor: the eyes.

Talks to ``/dev/i2c-N`` directly (ioctl I2C_SLAVE + write), so no smbus package
is needed. The eyes are drawn in RGB by the shared numpy painter, thresholded
to 1 bit, packed into the SH1106's 8 pages, and only changed pages are sent.

A background thread does the I2C writes and always sends the newest frame, so a
slow bus (100 kHz: ~90 ms for a full frame) drops frames instead of stalling the
reflex loop.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable

import numpy as np

from shikigami.expression.eyes import EMOTION_NAMES, EyesEngine
from shikigami.expression.eyes.render.numpy_draw import draw_frame_rgb
from shikigami.expression.eyes.state import EyesConfig

from ..interfaces import Expression

WIDTH, HEIGHT = 128, 64
PAGES = HEIGHT // 8
_I2C_SLAVE = 0x0703
_COLUMN_OFFSET = 2  # SH1106 RAM is 132 wide; the 128 visible columns start at 2
STATS_S = 60.0  # how often the writer logs its frame rate
GAZE_HOLD_S = 2.5  # no look_at this long: the eyes look straight ahead again (as body.hold_s)


def pack_pages(img: np.ndarray, threshold: int) -> np.ndarray:
    """RGB (64,128,3) or gray (64,128) -> (8,128) uint8, bit k = row 8*page+k."""
    gray = img if img.ndim == 2 else img.max(axis=2)
    bits = (gray >= threshold).astype(np.uint8).reshape(PAGES, 8, WIDTH)
    return np.packbits(bits, axis=1, bitorder="little")[:, 0, :]


class Sh1106:
    """Minimal SH1106 driver over a raw I2C write function."""

    def __init__(
        self,
        write: Callable[[bytes], None],
        *,
        rotate_180: bool = False,
        contrast: int = 0xCF,
    ) -> None:
        self._write = write
        self._rotate = rotate_180
        self._contrast = max(0, min(255, int(contrast)))
        self._shown: np.ndarray | None = None

    def _cmd(self, *cmds: int) -> None:
        self._write(bytes((0x00, *cmds)))

    def init(self) -> None:
        seg, com = (0xA0, 0xC0) if self._rotate else (0xA1, 0xC8)
        self._cmd(0xAE)  # display off
        self._cmd(0xD5, 0x80)  # clock divide
        self._cmd(0xA8, 0x3F)  # multiplex 64
        self._cmd(0xD3, 0x00)  # display offset
        self._cmd(0x40)  # start line 0
        self._cmd(0xAD, 0x8B)  # DC-DC on
        self._cmd(seg, com)  # orientation
        self._cmd(0xDA, 0x12)  # COM pins
        self._cmd(0x81, self._contrast)
        self._cmd(0xD9, 0x22)  # pre-charge
        self._cmd(0xDB, 0x40)  # VCOM detect
        self._cmd(0xA4, 0xA6)  # show RAM, not inverted
        self.show(np.zeros((PAGES, WIDTH), dtype=np.uint8), force=True)
        self._cmd(0xAF)  # display on

    def show(self, pages: np.ndarray, *, force: bool = False) -> int:
        """Send pages that differ from what is on screen; returns how many were sent."""
        sent = 0
        for p in range(PAGES):
            row = pages[p]
            if not force and self._shown is not None and np.array_equal(self._shown[p], row):
                continue
            self._cmd(0xB0 | p, _COLUMN_OFFSET & 0x0F, 0x10 | (_COLUMN_OFFSET >> 4))
            self._write(b"\x40" + row.tobytes())
            sent += 1
        self._shown = pages.copy()
        return sent

    def off(self) -> None:
        self.show(np.zeros((PAGES, WIDTH), dtype=np.uint8))
        self._cmd(0xAE)


def open_i2c(  # pragma: no cover - Pi hardware
    bus: int, address: int
) -> tuple[Callable[[bytes], None], Callable[[], None]]:
    """Open ``/dev/i2c-<bus>`` for ``address``; returns (write, close)."""
    import fcntl

    fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
    try:
        fcntl.ioctl(fd, _I2C_SLAVE, address)
    except OSError:
        os.close(fd)
        raise

    def write(data: bytes) -> None:
        os.write(fd, data)

    return write, lambda: os.close(fd)


class OledExpression(Expression):
    """Procedural eyes on the SH1106. Frames are rendered in ``update`` (reflex loop)."""

    def __init__(
        self,
        display: Sh1106,
        *,
        eyes_cfg: EyesConfig | None = None,
        eye_size: float = 2.2,
        threshold: int = 90,
        log: logging.Logger | None = None,
        close: Callable[[], None] | None = None,
        threaded: bool = True,
    ) -> None:
        self._display = display
        self._log = log or logging.getLogger("shikigami.oled")
        self._close = close
        self._eyes = EyesEngine(eyes_cfg or EyesConfig())
        self._base = HEIGHT * eye_size
        self._threshold = threshold
        self._rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self._emotion = "neutral"
        self._speaking = False
        self._threaded = threaded
        self._latest: np.ndarray | None = None
        self._cv = threading.Condition()
        self._running = False
        self._thread: threading.Thread | None = None
        self._failed = False
        self._gaze_t = 0.0
        self._gazing = False

    @property
    def current_emotion(self) -> str:
        return self._emotion

    async def start(self) -> None:
        self._display.init()
        self._running = True
        if self._threaded:
            self._thread = threading.Thread(target=self._writer, name="oled", daemon=True)
            self._thread.start()
        self._log.info("oled: eyes on")

    def render(self) -> np.ndarray:
        rgb = draw_frame_rgb(self._eyes.frame, WIDTH, HEIGHT, out=self._rgb, base=self._base)
        return pack_pages(rgb, self._threshold)

    async def update(self, dt_s: float) -> None:
        if self._gazing and time.monotonic() - self._gaze_t > GAZE_HOLD_S:
            self._eyes.look_at(0.0, 0.0)  # nothing tracked any more: look ahead again
            self._gazing = False
        self._eyes.set_speaking(self._speaking)
        self._eyes.update(dt_s)
        if not self._running or self._failed:
            return
        pages = self.render()
        if not self._threaded:
            self._send(pages)
            return
        with self._cv:
            self._latest = pages
            self._cv.notify()

    def _send(self, pages: np.ndarray) -> int:
        """Changed pages to the display; how many went out."""
        try:
            return self._display.show(pages)
        except OSError as exc:
            # Loose jumper or bus glitch: say it once, keep the robot running.
            self._failed = True
            self._log.warning("oled: i2c write failed, eyes off: %s", exc)
            return 0

    def _writer(self) -> None:
        t0 = time.monotonic()
        frames = sent = 0
        while True:
            with self._cv:
                while self._running and self._latest is None:
                    self._cv.wait()
                if not self._running:
                    return
                pages, self._latest = self._latest, None
            sent += self._send(pages)
            frames += 1
            now = time.monotonic()
            if now - t0 >= STATS_S:
                self._log.info(
                    "oled: %.1f frames/s, %.1f pages/s sent", frames / (now - t0), sent / (now - t0)
                )
                t0, frames, sent = now, 0, 0

    async def emote(self, name: str) -> None:
        key = name.lower().strip()
        if key == "talking":
            self._speaking = True
            self._emotion = "talking"
            return
        self._emotion = key if key in EMOTION_NAMES else "neutral"
        self._eyes.set_emotion(self._emotion)
        self._log.info("[oled] face: %s", self._emotion)

    async def set_mood(self, mood: str) -> None:
        return None

    async def speak_visual(self, active: bool) -> None:
        self._speaking = active
        self._eyes.set_speaking(active)

    def set_tired(self, amount: float) -> None:
        self._eyes.set_tired(amount)

    async def look_at(self, x: float, y: float) -> None:
        """Eyes jump to the target at once; the body follows on its own springs."""
        self._eyes.look_at(x, y)
        self._gaze_t = time.monotonic()
        self._gazing = True

    async def stop(self) -> None:
        with self._cv:
            self._running = False
            self._cv.notify()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with contextlib.suppress(OSError):
            self._display.off()
        if self._close is not None:
            self._close()
