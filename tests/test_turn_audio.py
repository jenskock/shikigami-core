import asyncio
import wave

import numpy as np
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection

from shikigami.voice.turn_audio import TurnAudioRecorder, pcm_levels


def _feed(rec: TurnAudioRecorder, n: int) -> None:
    async def run() -> None:
        for _ in range(n):
            frame = InputAudioRawFrame(audio=b"\x01\x00" * 320, sample_rate=16000, num_channels=1)
            await rec.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def push(frame, direction=FrameDirection.DOWNSTREAM) -> None:
        return None

    rec.push_frame = push  # no pipeline around it
    asyncio.run(run())


def test_turn_is_written_with_transcript_name(tmp_path):
    rec = TurnAudioRecorder(tmp_path)
    rec.turn_started()
    _feed(rec, 10)
    path = rec.turn_stopped("Kannst du springen?")
    assert path is not None and path.name.endswith("_kannst_du_springen.wav")
    with wave.open(str(path)) as f:
        assert f.getframerate() == 16000
        assert f.getnframes() == 3200
    assert rec.last_levels == "peak 1, rms 1, clipped 0.00%"


def test_levels_count_clipped_samples():
    pcm = np.array([32767, -32768, 100, -100], dtype=np.int16).tobytes()
    assert pcm_levels(pcm) == "peak 32768, rms 23170, clipped 50.00%"
    assert pcm_levels(b"") == "empty"


def test_no_start_no_file(tmp_path):
    rec = TurnAudioRecorder(tmp_path)
    _feed(rec, 3)
    assert rec.turn_stopped("hallo") is None
    assert not list(tmp_path.glob("*.wav"))
