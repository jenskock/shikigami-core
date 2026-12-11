"""V2 phase 2: the body takes part in the conversation (posture, nods, speech, gestures)."""

import asyncio
import logging

import numpy as np
import pytest

from shikigami.hal.picrawler import gaits
from shikigami.hal.picrawler.body import GESTURES, POSTURES, BodyController, BodySettings
from shikigami.hal.picrawler.motion import PicrawlerMotion
from shikigami.hal.picrawler.soft import SoftPicrawler
from shikigami.voice.transport import speech_level

IK = SoftPicrawler()
DT = 1 / 50


def solve(frame):
    angles, clamped = [], False
    for coord in frame:
        alpha, beta, gamma = IK.coord2polar(list(coord))
        limited, joint = IK.limit_angle([beta, alpha, gamma])
        clamped = clamped or limited
        angles.extend(joint)
    return angles, clamped


def body(**kw) -> BodyController:
    # no breathing: the posture shows plainly
    base = {"deadband_deg": 0.0, "breath_mm": 0.0, "breath_pitch_deg": 0.0, "seed": 1}
    return BodyController(BodySettings(**{**base, **kw}), solve)


def run(b: BodyController, seconds: float, each=None) -> list:
    poses = []
    for i in range(int(round(seconds / DT))):
        if each is not None:
            each(b, i * DT)
        b.step(DT)
        poses.append(b.pose)
    return poses


def test_listening_perks_up_within_a_quarter_second():
    b = body()
    run(b, 0.5)
    b.set_phase("listening")
    run(b, 0.25)
    want = POSTURES["listening"]
    assert b.pose.z > 0.5 * want.z
    assert b.pose.pitch > 0.5 * want.pitch


def test_thinking_looks_away_and_back():
    b = body()
    b.set_phase("thinking")
    run(b, 1.5)
    away = POSTURES["thinking"].yaw
    assert abs(b.pose.yaw) == pytest.approx(away, abs=0.5)
    assert abs(b.pose.roll) == pytest.approx(POSTURES["thinking"].roll, abs=0.5)
    b.set_phase("idle")
    run(b, 1.5)
    assert abs(b.pose.yaw) < 0.5 and abs(b.pose.roll) < 0.5


def test_tracking_a_face_does_not_cancel_the_look_away():
    """Camera on the body: the gaze settles on the face, the posture stays on top."""
    b = body(camera_on_body=True)
    face = 0.0  # straight ahead

    def sight(bb, t):
        if int(t / 0.1) != int((t - DT) / 0.1):  # 10 Hz detector
            x = -(face - bb.pose.yaw) / (bb.s.camera_hfov_deg / 2)
            bb.look(x, 0.0)

    run(b, 1.0, sight)
    b.set_phase("thinking")
    run(b, 3.0, sight)
    assert abs(b.pose.yaw) == pytest.approx(POSTURES["thinking"].yaw, abs=1.5)


def test_speech_moves_the_body_with_the_voice():
    loud = body()
    loud.speech_level = lambda: 1.0
    quiet = body()
    quiet.speech_level = lambda: 0.0
    for b in (loud, quiet):
        b.set_phase("speaking")
    lp = run(loud, 2.0)
    qp = run(quiet, 2.0)
    assert lp[-1].pitch > qp[-1].pitch + 1.5
    assert max(p.roll for p in lp) - min(p.roll for p in lp) > 1.0


def test_nods_while_someone_talks_for_a_while():
    b = body()
    nods = []
    real = b.gesture
    b.gesture = lambda name, intensity=1.0: (nods.append(name), real(name, intensity))[1]
    b.set_phase("listening")
    run(b, 1.5)
    assert nods == []  # not right away
    run(b, 8.0)
    assert 2 <= nods.count("nod") <= 4
    b.set_phase("thinking")
    n = len(nods)
    run(b, 5.0)
    assert len(nods) == n  # no nodding while it thinks


@pytest.mark.parametrize("name", GESTURES)
def test_every_gesture_moves_and_returns(name):
    b = body()
    run(b, 0.2)
    assert b.gesture(name)
    dur = GESTURES[name][0]
    poses = run(b, dur + 0.1)
    moved = max(max(abs(p.z), abs(p.pitch), abs(p.roll), abs(p.yaw)) for p in poses)
    assert moved > 1.0
    last = poses[-1]
    assert max(abs(last.z), abs(last.pitch), abs(last.roll), abs(last.yaw)) < 0.1


@pytest.mark.parametrize("name", GESTURES)
def test_gestures_fit_on_top_of_the_widest_gaze_and_posture(name):
    b = BodyController(BodySettings(deadband_deg=0.0, camera_on_body=False, seed=2), solve)
    b.speech_level = lambda: 1.0
    b.set_phase("listening")
    for _ in range(int(3 / DT)):
        b.look(1.0, 1.0)
        b.step(DT)
    b.gesture(name, 1.5)
    for _ in range(int(GESTURES[name][0] / DT)):
        b.look(1.0, 1.0)
        frame, _ = b.step(DT)
        assert not solve(frame)[1]


def test_unknown_gesture_and_conversation_off():
    b = body(conversation=False)
    assert not b.gesture("backflip")
    b.set_phase("listening")
    run(b, 1.0)
    assert abs(b.pose.z) < 0.01 and abs(b.pose.pitch) < 0.01


def test_speech_level_from_pcm():
    assert speech_level(np.zeros(480, dtype=np.int16)) == 0.0
    loud = (np.sin(np.arange(480) / 3) * 12000).astype(np.int16)
    assert speech_level(loud) == 1.0
    soft = (np.sin(np.arange(480) / 3) * 1500).astype(np.int16)
    assert 0.1 < speech_level(soft) < 0.3


def test_motion_gestures_only_while_the_body_moves_freely():
    crawler = SoftPicrawler()
    crawler.do_step(gaits.x_frame(), 80)
    motion = PicrawlerMotion(
        crawler, logging.getLogger("test"), body=BodySettings(camera_on_body=False)
    )
    motion.start_body()
    try:
        assert motion.gesture("nod")
        asyncio.run(motion.sit())
        assert not motion.gesture("nod")  # sitting: the body controller is off
    finally:
        motion.stop_body()


def test_a_phase_stuck_on_listening_never_tics():
    """A noise without a transcript left "listening" on: it nodded every few seconds."""
    b = body()
    nods = []
    real = b.gesture
    b.gesture = lambda name, intensity=1.0: (nods.append(name), real(name, intensity))[1]
    b.set_phase("listening")
    run(b, 120.0)
    assert 1 <= len(nods) <= 8  # only in the first nod_max_s
