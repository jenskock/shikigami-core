"""Save each heard turn as a WAV, exactly as the STT got it (``voice.turn_audio_dir``).

For judging what the mic picks up on the robot: servo hum, distance, the echo guard.
The recorder sits right after the mic input and keeps the last ``keep_s`` seconds; the
voice session marks a turn's start and end, and the end writes that span to disk.
"""

from __future__ import annotations

import collections
import re
import time
import wave
from pathlib import Path

import numpy as np
from pipecat.frames.frames import Frame, InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

_PRE_ROLL_S = 0.6  # the VAD fires a little after the first syllable
_MAX_FILES = 200
# The high-pass after the gain shifts clipped plateaus a little off the rail,
# so "near full scale" counts as clipped.
_CLIP_LEVEL = 32000


def pcm_levels(pcm: bytes) -> str:
    """Peak, RMS and share of (near-)clipped samples of int16 PCM, for the log."""
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return "empty"
    peak = int(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples**2)))
    clipped = float(np.mean(np.abs(samples) >= _CLIP_LEVEL)) * 100
    return f"peak {peak}, rms {rms:.0f}, clipped {clipped:.2f}%"


class TurnAudioRecorder(FrameProcessor):
    def __init__(self, folder: Path, keep_s: float = 30.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self._folder = Path(folder)
        self._keep_s = keep_s
        self._chunks: collections.deque[tuple[float, bytes]] = collections.deque()
        self._rate = 16000
        self._started: float | None = None
        self.last_levels = ""  # pcm_levels() of the last written turn

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            now = time.monotonic()
            self._rate = frame.sample_rate
            self._chunks.append((now, frame.audio))
            while self._chunks and now - self._chunks[0][0] > self._keep_s:
                self._chunks.popleft()
        await self.push_frame(frame, direction)

    def turn_started(self) -> None:
        self._started = time.monotonic()

    def turn_stopped(self, text: str) -> Path | None:
        """Write the turn; returns the file, or None when no start was seen."""
        if self._started is None:
            return None
        start = self._started - _PRE_ROLL_S
        self._started = None
        pcm = b"".join(chunk for t, chunk in self._chunks if t >= start)
        if not pcm:
            return None
        self._folder.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^\w]+", "_", text.lower()).strip("_")[:50] or "no_transcript"
        path = self._folder / f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}.wav"
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(self._rate)
            f.writeframes(pcm)
        self.last_levels = pcm_levels(pcm)
        for old in sorted(self._folder.glob("*.wav"))[:-_MAX_FILES]:
            old.unlink(missing_ok=True)
        return path
