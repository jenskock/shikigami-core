"""V2 body controller: breathing and gaze over planted feet, handed over to clips and back."""

import asyncio
import logging
import time

import pytest

from shikigami.hal.picrawler import gaits
from shikigami.hal.picrawler.body import BodyController, BodySettings
from shikigami.hal.picrawler.motion import PicrawlerMotion
from shikigami.hal.picrawler.soft import SoftPicrawler
from shikigami.hal.sim.state import SimState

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


def controller(**kw) -> BodyController:
    return BodyController(BodySettings(**{"deadband_deg": 0.0, **kw}), solve)


def run(body: BodyController, seconds: float, look=None):
    poses = []
    for i in range(int(seconds / DT)):
        if look is not None:
            look(body, i * DT)
        body.step(DT)
        poses.append(body.pose)
    return poses


# ---------------------------------------------------------------- controller


def test_never_fully_still():
    poses = run(controller(), 8.0)
    zs = [p.z for p in poses[50:]]  # after the fade-in
    assert max(zs) - min(zs) > 4.0  # breathing: about +-2.5 mm
    assert all(abs(p.yaw) < 1e-6 for p in poses)  # nothing to look at: no turning


def test_breathing_fades_in_after_a_clip():
    body = controller()
    run(body, 3.0)
    body.reset()
    body.step(DT)
    assert abs(body.pose.z) < 0.1  # continues from the plain X, no jump


def test_fixed_camera_maps_the_image_to_an_angle():
    body = controller(camera_on_body=False)
    poses = run(body, 2.0, look=lambda b, t: b.look(0.5, 0.0))  # face right of centre
    assert poses[-1].yaw == pytest.approx(-0.5 * body.s.gaze_yaw_deg, abs=0.5)
    assert poses[5].yaw > poses[-1].yaw  # it gets there gradually, no snap


def test_camera_on_body_settles_on_the_face():
    """Closed loop: the face's image position shrinks as the body turns towards it."""
    s = BodySettings(deadband_deg=0.0)
    body = BodyController(s, solve)
    face_deg = -18.0  # the face is 18 deg to the right (yaw > 0 = left)
    sighted = []

    def look(b, t):
        if int(t / 0.1) != int((t - DT) / 0.1):  # 10 Hz detector
            x = -(face_deg - b.pose.yaw) / (s.camera_hfov_deg / 2)
            sighted.append(x)
            b.look(x, 0.0)

    poses = run(body, 4.0, look)
    assert poses[-1].yaw == pytest.approx(face_deg, abs=s.camera_hfov_deg / 2 * s.deadzone + 0.5)
    overshoot = min(p.yaw for p in poses) - face_deg
    assert overshoot > -3.0  # no swinging past the face
    assert abs(sighted[-1]) < s.deadzone + 0.02


def test_gaze_is_limited_and_released():
    s = BodySettings(deadband_deg=0.0, camera_on_body=False, hold_s=1.0)
    body = BodyController(s, solve)
    run(body, 2.0, look=lambda b, t: b.look(-1.0, 1.0))  # far left, up
    assert body.pose.yaw == pytest.approx(s.gaze_yaw_deg, abs=0.5)
    run(body, 3.0)  # nothing to look at any more
    assert abs(body.pose.yaw) < 1.0
    assert abs(body.pose.pitch) < s.breath_pitch_deg + 0.5


@pytest.mark.parametrize("x,y", [(-1, 1), (1, 1), (-1, -1), (1, -1), (0, 1), (1, 0)])
def test_every_gaze_extreme_with_breathing_is_reachable(x, y):
    body = controller(camera_on_body=False)
    for _ in range(int(6 / DT)):
        body.look(x, y)
        frame, _angles = body.step(DT)
        assert not solve(frame)[1]
    # nothing had to be pulled back: the full target was reached
    assert body.pose.yaw == pytest.approx(-x * body.s.gaze_yaw_deg, abs=0.5)


def test_unreachable_poses_are_pulled_back_not_clamped():
    body = BodyController(
        BodySettings(deadband_deg=0.0, camera_on_body=False, gaze_yaw_deg=60, gaze_pitch_deg=30),
        solve,
    )
    for _ in range(int(3 / DT)):
        body.look(1.0, 1.0)
        frame, _ = body.step(DT)
        assert not solve(frame)[1]
    assert 0 > body.pose.yaw > -60  # as far as it fits


def test_deadband_skips_tiny_changes():
    body = BodyController(BodySettings(breath_mm=0.0, breath_pitch_deg=0.0), solve)
    assert body.step(DT) is not None  # the first write always goes out
    assert body.step(DT) is None  # nothing changed


# ---------------------------------------------------------------- in PicrawlerMotion


def soft_motion(**kw) -> tuple[PicrawlerMotion, SoftPicrawler]:
    crawler = SoftPicrawler()
    crawler.do_step(gaits.x_frame(), 80)
    motion = PicrawlerMotion(
        crawler,
        logging.getLogger("test"),
        state=SimState(backend="picrawler"),
        body=BodySettings(camera_on_body=False, **kw),
    )
    return motion, crawler


def wait_for(cond, timeout=2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_body_thread_breathes_while_standing():
    motion, crawler = soft_motion()
    motion.start_body()
    try:
        start = list(crawler.servo_positions)
        assert wait_for(lambda: crawler.servo_positions != start)
        assert not motion.moving  # breathing is not a move: barge-in and obstacles ignore it
    finally:
        motion.stop_body()


def test_look_at_turns_the_body_without_a_held_pose():
    motion, crawler = soft_motion()
    motion.start_body()
    try:
        asyncio.run(motion.look_at(0.8, 0.0))
        assert wait_for(lambda: motion.body.pose.yaw < -10)
        assert motion._follow_task is None  # the V1 dwell-and-snap follow is off
    finally:
        motion.stop_body()


def test_a_clip_takes_over_and_the_body_continues_from_the_x():
    motion, crawler = soft_motion()
    motion.start_body()
    try:
        asyncio.run(motion.look_at(0.8, 0.0))
        assert wait_for(lambda: motion.body.pose.yaw < -5)
        asyncio.run(motion.wag())  # wave: starts from the X, ends in the X
        assert motion._body_live
        assert abs(motion.body.pose.yaw) < 5  # reset to the X, then turning again
    finally:
        motion.stop_body()


def test_sitting_and_resting_keep_the_body_still():
    motion, crawler = soft_motion()
    motion.start_body()
    try:
        asyncio.run(motion.sit())
        assert not motion._body_live
        sat = list(crawler.servo_positions)
        time.sleep(0.2)
        assert crawler.servo_positions == sat
        asyncio.run(motion.stand())
        assert motion._body_live
        asyncio.run(motion.rest())
        assert not motion._body_live
    finally:
        motion.stop_body()


def test_without_body_settings_v1_behaviour_stays():
    crawler = SoftPicrawler()
    crawler.do_step(gaits.x_frame(), 80)
    motion = PicrawlerMotion(crawler, logging.getLogger("test"))
    motion.start_body()  # no-op
    assert motion.body is None and motion._body_thread is None
