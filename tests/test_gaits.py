"""Our own PiCrawler keyframes: reachable, statically stable, and anchored in the X stand."""

import pytest

from shikigami.hal.picrawler import gaits
from shikigami.hal.picrawler.kinematics import feet_world
from shikigami.hal.picrawler.soft import SoftPicrawler

IK = SoftPicrawler()

MOVES = {
    "walk forward": gaits.walk_cycle("forward"),
    "walk backward": gaits.walk_cycle("backward"),
    "turn left": gaits.turn_cycle("left"),
    "turn right": gaits.turn_cycle("right"),
    "wave": gaits.wave(),
    "push up": gaits.push_up(),
    **{f"look {d}": [gaits.look(d)] for d in ("up", "down", "left", "right")},
}


@pytest.mark.parametrize("name", MOVES)
def test_every_keyframe_is_reachable(name):
    for frame in MOVES[name]:
        for leg in frame:
            alpha, beta, gamma = IK.coord2polar(list(leg))
            clamped, _ = IK.limit_angle([beta, alpha, gamma])
            assert not clamped, (name, leg)


@pytest.mark.parametrize("name", ["walk forward", "walk backward", "turn left", "turn right"])
def test_gait_cycles_start_and_end_in_the_x(name):
    frames = MOVES[name]
    assert frames[-1] == gaits.x_frame()
    for frame in frames:
        assert sum(leg[2] == gaits.STEP_LIFT_Z for leg in frame) <= 1  # one leg up at a time


@pytest.mark.parametrize(
    "name", ["walk forward", "walk backward", "turn left", "turn right", "wave"]
)
def test_body_centre_stays_inside_the_planted_feet(name):
    for frame in MOVES[name]:
        lowest = min(leg[2] for leg in frame)
        down = [i for i, leg in enumerate(frame) if leg[2] <= lowest + 3]
        if len(down) == 4:
            continue
        assert len(down) == 3
        feet = feet_world(frame)
        support = [feet[i][:2] for i in down]
        assert gaits.stability_margin(support, gaits.Pose()) >= 15.0, (name, frame)


def test_walk_cycle_carries_the_body_one_stride():
    start = gaits.Pose()
    end = gaits.Pose(0.0, gaits.STRIDE_MM)
    for leg in range(4):
        before, after = gaits.home(leg, start), gaits.home(leg, end)
        assert after[1] - before[1] == pytest.approx(gaits.STRIDE_MM)


def test_yaw_steps_split_large_turns():
    assert gaits.yaw_steps(45) == pytest.approx([15.0, 15.0, 15.0])
    assert gaits.yaw_steps(10) == [10.0]
