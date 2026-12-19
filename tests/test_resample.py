"""Mic audio path: anti-aliased rate change, and filter before gain."""

from types import SimpleNamespace

import numpy as np
from pipecat.transports.base_transport import TransportParams

from shikigami.voice.mute import MicMute
from shikigami.voice.resample import Downsampler
from shikigami.voice.transport import _capture_rate, _SoundInput


def _tone(freq: float, rate: int, secs: float = 1.0, amp: float = 8000.0) -> np.ndarray:
    t = np.arange(int(rate * secs)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.int16)


def _in_blocks(down: Downsampler, x: np.ndarray, block: int) -> np.ndarray:
    return np.concatenate([down(x[i : i + block]) for i in range(0, x.size, block)])


def _gain(x: np.ndarray, y: np.ndarray) -> float:
    half = slice(y.size // 4, None)  # skip the filter's start-up
    return float(np.std(y[half]) / np.std(x.astype(float)))


def test_downsampler_drops_what_would_alias_and_keeps_speech():
    for src, block in ((48000, 960), (44100, 882)):
        speech = _tone(1000, src)
        whine = _tone(12000, src)  # would fold to 4 kHz with plain interpolation
        assert _gain(speech, _in_blocks(Downsampler(src, 16000), speech, block)) > 0.97
        assert _gain(whine, _in_blocks(Downsampler(src, 16000), whine, block)) < 0.01


def test_downsampler_keeps_time_across_blocks():
    for src, block in ((48000, 960), (44100, 882), (48000, 128)):
        x = _tone(440, src, secs=2.0)
        y = _in_blocks(Downsampler(src, 16000), x, block)
        assert abs(y.size - 32000) <= 1
        # a clean 440 Hz tone, no clicks at block joints: compare with the ideal tone
        delay = (127 - 1) / 2 / src
        t = np.arange(y.size) / 16000 - delay
        ideal = 8000 * np.sin(2 * np.pi * 440 * t)
        err = np.abs(y - ideal)[4000:]
        assert err.max() < 40, (src, block, err.max())


def test_downsampler_is_a_no_op_at_the_same_rate():
    x = _tone(440, 16000, secs=0.02)
    assert np.array_equal(Downsampler(16000, 16000)(x), x)


def _mic(native: int, gain: float, highpass_hz: float) -> _SoundInput:
    return _SoundInput(
        TransportParams(audio_in_enabled=True, audio_in_sample_rate=16000),
        device=0,
        native_rate=native,
        gain=gain,
        mute=MicMute(),
        on_level=None,
        log=SimpleNamespace(debug=lambda *_a, **_k: None),  # type: ignore[arg-type]
        highpass_hz=highpass_hz,
    )


def test_gain_comes_after_the_rumble_filter_so_rumble_cannot_clip_speech():
    rate = 48000
    rumble = _tone(40, rate, amp=12000)  # servo rumble, loud
    speech = _tone(1000, rate, amp=2000)
    mic = _mic(rate, gain=6.0, highpass_hz=100)
    x = (rumble.astype(np.int32) + speech).astype(np.int16)
    out = np.concatenate([mic.capture(x[i : i + 960], 16000)[0] for i in range(0, x.size, 960)])
    tail = out[out.size // 2 :].astype(float)
    # boosting first would have clipped (12000 + 2000) * 6; now the rumble is gone first
    assert np.abs(tail).max() < 32767
    # the speech tone comes through at 6x, undistorted (its own frequency bin)
    t = np.arange(tail.size) / 16000
    amp_1k = 2 * abs(np.mean(tail * np.exp(-2j * np.pi * 1000 * t)))
    assert abs(amp_1k / 12000 - 1) < 0.03, amp_1k

    # the old order (gain, clip, then filter) flattened it: show the test can tell
    clipped = np.clip(x.astype(float) * 6, -32768, 32767)
    assert np.mean(np.abs(clipped) >= 32767) > 0.2


def test_capture_rate_prefers_a_whole_multiple_of_the_pipeline_rate():
    class FakeSd:
        def __init__(self, ok):
            self.ok = ok

        def check_input_settings(self, device, samplerate, channels, dtype):
            if samplerate not in self.ok:
                raise ValueError("unsupported")

    assert _capture_rate(FakeSd({44100, 48000}), 2, 44100, 16000) == 48000
    assert _capture_rate(FakeSd({44100}), 2, 44100, 16000) == 44100  # falls back
    assert _capture_rate(FakeSd(set()), 0, 48000, 16000) == 48000  # already fine
