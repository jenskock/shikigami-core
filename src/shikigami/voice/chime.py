"""Short synthesized chimes (no sound files): "I'm up and listening"."""

from __future__ import annotations

import numpy as np

# Two rising bell notes, E5 then B5: friendly, not an alarm.
READY_NOTES: tuple[tuple[float, float], ...] = ((659.25, 0.0), (987.77, 0.13))
_LENGTH_S = 0.75
_ATTACK_S = 0.008  # soft start: no click
_DECAY_S = 0.18  # bell-like exponential fade


def ready_chime(rate: int, volume: float = 0.35) -> bytes:
    """Mono int16 PCM at ``rate``."""
    t = np.arange(int(rate * _LENGTH_S)) / rate
    out = np.zeros_like(t)
    for freq, start in READY_NOTES:
        s = t - start
        on = s >= 0
        env = np.where(on, np.minimum(1.0, s / _ATTACK_S) * np.exp(-s / _DECAY_S), 0.0)
        # a quiet octave on top makes it a bell, not a beep
        tone = np.sin(2 * np.pi * freq * s) + 0.25 * np.sin(2 * np.pi * 2 * freq * s)
        out += np.where(on, env * tone, 0.0)
    peak = float(np.abs(out).max()) or 1.0
    pcm = out / peak * max(0.0, min(1.0, volume)) * 32767
    return pcm.astype(np.int16).tobytes()
