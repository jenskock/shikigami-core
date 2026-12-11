"""Body pose over planted feet (V2 phase 0): IK frames and the spike's idle motion."""

import itertools
import random

import pytest

from shikigami.hal.picrawler import gaits
from shikigami.hal.picrawler.gaits import BodyPose6, body_frame
from shikigami.hal.picrawler.kinematics import feet_world
from shikigami.hal.picrawler.soft import SoftPicrawler
from shikigami.hal.picrawler.spike import PROFILES, IdleMotion

IK = SoftPicrawler()


def reachable(frame) -> bool:
    for leg in frame:
        alpha, beta, gamma = IK.coord2polar(list(leg))
        clamped, _ = IK.limit_angle([beta, alpha, gamma])
        if clamped:
            return False
    return True


def test_neutral_pose_is_the_x_stand():
    assert body_frame(BodyPose6()) == gaits.x_frame()


def flat(frame) -> list[float]:
    return [v for leg in frame for v in leg]


def test_yaw_matches_the_look_pose():
    got = body_frame(BodyPose6(yaw=gaits.LOOK_YAW_DEG))
    assert flat(got) == pytest.approx(flat(gaits.look("left")))


def test_shift_and_yaw_match_the_floor_pose():
    feet = [gaits.home(i, gaits.Pose()) for i in range(4)]
    want = gaits.frame(feet, gaits.Pose(5.0, -3.0, 7.0))
    got = body_frame(BodyPose6(x=5.0, y=-3.0, yaw=7.0))
    assert flat(got) == pytest.approx(flat(want))


def test_tilts_raise_the_expected_side():
    up = body_frame(BodyPose6(pitch=8))  # front up: front feet further below the hips
    assert up[gaits.RF][2] < up[gaits.RR][2]
    assert up[gaits.LF][2] < up[gaits.LR][2]
    right_down = body_frame(BodyPose6(roll=5))  # right side down: right feet closer
    assert right_down[gaits.RF][2] > right_down[gaits.LF][2]
    higher = body_frame(BodyPose6(z=6))
    assert all(leg[2] == pytest.approx(gaits.STAND_Z - 6) for leg in higher)


def test_feet_stay_planted():
    pose = BodyPose6(x=4, y=-2, z=3, roll=3, pitch=-5, yaw=10)
    neutral = feet_world(gaits.x_frame())
    moved = feet_world(body_frame(pose))
    # distances between feet are a rigid-body invariant of the footprint
    for i, j in itertools.combinations(range(4), 2):
        d0 = sum((a - b) ** 2 for a, b in zip(neutral[i], neutral[j], strict=True)) ** 0.5
        d1 = sum((a - b) ** 2 for a, b in zip(moved[i], moved[j], strict=True)) ** 0.5
        assert d1 == pytest.approx(d0, abs=0.5)


@pytest.mark.parametrize("name", PROFILES)
def test_every_pose_inside_a_profile_is_reachable(name):
    # The reachable set is not convex, so the corners alone prove nothing:
    # sample the whole box (the old "max" passed every corner and still clamped).
    p = PROFILES[name]
    yaw = p.yaw_deg + p.glance_deg
    rng = random.Random(0)

    def u(m: float) -> float:
        return rng.uniform(-m, m)

    for _ in range(5000):
        pose = BodyPose6(u(p.xy_mm), u(p.xy_mm), u(p.z_mm), u(p.roll_deg), u(p.pitch_deg), u(yaw))
        assert reachable(body_frame(pose)), (name, pose)


@pytest.mark.parametrize("name", PROFILES)
def test_ten_minutes_of_idle_motion_never_clamps(name):
    idle = IdleMotion(PROFILES[name], seed=1)  # the spike's default seed
    for i in range(50 * 600):
        assert reachable(body_frame(idle.pose(i / 50))), (name, i / 50)


def test_idle_motion_fades_and_moves():
    idle = IdleMotion(PROFILES["lively"], seed=3)
    assert idle.pose(0.0, envelope=0.0) == BodyPose6()
    poses = [idle.pose(i / 50) for i in range(1, 50 * 20)]
    assert max(abs(p.z) for p in poses) > 2.0
    assert max(abs(p.yaw) for p in poses) > 3.0
    # small steps between ticks: no jumps at 50 Hz
    for a, b in itertools.pairwise(poses):
        assert abs(a.yaw - b.yaw) < 2.0
        assert abs(a.z - b.z) < 0.5
