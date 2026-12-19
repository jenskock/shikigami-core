"""Mic audio from the device rate to the pipeline rate, without aliasing.

Plain interpolation from 44.1/48 kHz to 16 kHz folds everything above 8 kHz (servo
whine, hiss) back into the speech band. ``Downsampler`` low-passes first (windowed
sinc), then picks the output samples. State carries across blocks, so the device's
20 ms blocks join without clicks.
"""

from __future__ import annotations

import numpy as np

TAPS = 127  # ~0.13 ms per 20 ms block in numpy; stopband well below speech noise


class Downsampler:
    """Stateful rate change for mono blocks: float or int16 in, float64 out."""

    def __init__(self, src: int, dst: int, taps: int = TAPS) -> None:
        self.src = int(src)
        self.dst = int(dst)
        self._h: np.ndarray | None = None
        if self.src == self.dst:
            return
        # Cut a bit below the lower Nyquist so the transition band ends before it.
        cutoff = 0.45 * min(self.src, self.dst)
        n = np.arange(taps) - (taps - 1) / 2
        h = np.sinc(2.0 * cutoff / self.src * n) * np.kaiser(taps, 8.0)
        self._h = h / h.sum()
        self._hist = np.zeros(taps - 1)
        self._ratio = self.src / self.dst
        self._pos = 0.0  # where the next output sample falls, in this block's samples
        self._prev = 0.0  # last filtered sample of the previous block

    def __call__(self, block) -> np.ndarray:
        x = np.asarray(block, dtype=np.float64).ravel()
        if self._h is None or x.size == 0:
            return x
        buf = np.concatenate([self._hist, x])
        y = np.convolve(buf, self._h, mode="valid")  # one filtered sample per input sample
        self._hist = buf[-(self._h.size - 1) :]
        last = y.size - 1
        if self._pos > last:
            self._pos -= y.size
            self._prev = float(y[-1])
            return np.zeros(0)
        t = np.arange(self._pos, last + 1e-9, self._ratio)
        # index -1 is the previous block's last sample, so positions just below 0 work
        out = np.interp(t, np.arange(-1, y.size), np.concatenate([[self._prev], y]))
        self._pos = float(t[-1] + self._ratio - y.size)
        self._prev = float(y[-1])
        return out


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


__all__ = ["Downsampler", "to_int16"]
