"""COCO objects: NanoDet decoding, debounced presence, events, in_view, head follow."""

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shikigami.config import PerceptionConfig
from shikigami.hal.interfaces import Frame
from shikigami.perception.detectors import NANODET_FILE, Detection, build_object_detector
from shikigami.perception.objects import ObjectsView, ObjectWatcher
from shikigami.perception.pipeline import Perception, PerceptionResult, describe_view
from shikigami.perception.tracker import FaceTracker

MODELS = Path(__file__).resolve().parents[1] / "data" / "models"


class _Cam:
    def latest(self):
        return None


class _Det:
    name = "fake"

    def __init__(self, dets=()):
        self.dets = list(dets)

    def detect(self, bgr):
        return list(self.dets)


def _frame(seq, t=0.0):
    return Frame(main=np.zeros((960, 1280, 3), np.uint8), lores=None, seq=seq, t=t)


CAT = Detection("cat", 0.6, 0.5, 0.2, 0.2, score=0.8)
CUP = Detection("cup", 0.1, 0.7, 0.05, 0.08, score=0.6)
PERSON = Detection("person", 0.2, 0.1, 0.3, 0.8, score=0.9)
FACE = Detection("face", 0.4, 0.2, 0.1, 0.12)


def test_presence_needs_a_streak_and_lingers_before_gone():
    det = _Det([CAT, CUP])
    w = ObjectWatcher(_Cam(), det, appear_frames=2, gone_after_s=5.0)
    assert w.process(_frame(1), now=0.0).present == ()
    view = w.process(_frame(2), now=0.5)
    assert view.present == (("cat", 1), ("cup", 1))
    assert w.drain_events() == [("object_appeared", {"label": "cat", "count": 1})]  # no cup
    det.dets = []
    assert w.process(_frame(3), now=3.0).count("cat") == 1  # brief miss: still there
    assert w.drain_events() == []
    assert w.process(_frame(4), now=5.6).present == ()
    assert w.drain_events() == [("object_gone", {"label": "cat"})]


def test_a_single_flicker_never_counts():
    det = _Det([CAT])
    w = ObjectWatcher(_Cam(), det, appear_frames=2)
    w.process(_frame(1), now=0.0)
    det.dets = []
    w.process(_frame(2), now=0.5)
    det.dets = [CAT]
    assert w.process(_frame(3), now=1.0).present == ()
    assert w.drain_events() == []


def _res(*faces, objects=None, t=0.0):
    return PerceptionResult(seq=1, t=t, detections=tuple(faces), objects=objects)


def _view(*dets, t=0.0):
    counts = {}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    return ObjectsView(seq=1, t=t, detections=dets, present=tuple(sorted(counts.items())))


def test_in_view_lists_hidden_people_cats_and_things():
    v = _view(PERSON, CAT, CUP, Detection("cup", 0.3, 0.7, 0.05, 0.08, score=0.5))
    assert describe_view(_res(objects=v), 0.0) == (
        "1 person without a visible face, 1 cat; things: 2x cup"
    )
    # The face covers the one person the body detector sees.
    assert describe_view(_res(FACE, objects=_view(PERSON, CUP)), 0.0) == (
        "1 face, who: unknown; things: cup"
    )
    assert describe_view(_res(objects=_view(CUP)), 0.0) == "things: cup"


def test_stale_objects_fall_back_to_faces_only():
    v = _view(CAT, CUP, t=0.0)
    assert describe_view(_res(FACE, objects=v, t=9.5), 10.0) == "1 face, who: unknown"


def test_perception_carries_objects_view_and_merges_events():
    w = ObjectWatcher(_Cam(), _Det([CAT]), appear_frames=1)
    w.process(_frame(1), now=0.0)
    p = Perception(_Cam(), _Det(), objects=w)
    res = p.process(_frame(2), now=0.1)
    assert res.objects is w.latest() and res.objects.count("cat") == 1
    assert CAT in res.preview_detections()
    assert p.drain_events() == [("object_appeared", {"label": "cat", "count": 1})]


def _tracker(res):
    looks = []

    async def look_at(x, y):
        looks.append((round(x, 2), round(y, 2)))

    async def noop(*a, **k):
        return None

    tr = FaceTracker(
        SimpleNamespace(latest=lambda: res),
        SimpleNamespace(look_at=look_at),
        SimpleNamespace(emote=noop, look_at=noop),
        noop,
        PerceptionConfig(track_faces=True, face_cooldown_s=0.0),
    )
    return tr, looks


def test_head_follows_a_body_when_no_face_is_visible():
    now = time.monotonic()
    tr, looks = _tracker(_res(objects=_view(CAT, PERSON, t=now), t=now))
    tr._cfg.follow_after_s = 0.0
    asyncio.run(tr.poll())
    # person beats cat; aim at the top fifth of the body: x=0.35, y=0.1+0.16
    assert looks == [(-0.3, 0.48)]


def test_face_wins_over_bodies():
    now = time.monotonic()
    tr, looks = _tracker(_res(FACE, objects=_view(PERSON, t=now), t=now))
    asyncio.run(tr.poll())
    assert looks == [(-0.1, 0.48)]  # the face, not the body at x=-0.3


def test_brief_face_dropout_or_old_body_box_does_not_turn_the_head():
    now = time.monotonic()
    tr, looks = _tracker(_res(FACE, t=now))
    asyncio.run(tr.poll())
    assert len(looks) == 1
    # Face drops out for a moment: the body box is ignored (default follow_after_s).
    tr.perception.latest = lambda: _res(objects=_view(PERSON, t=now), t=now + 0.1)
    asyncio.run(tr.poll())
    assert len(looks) == 1
    # Long without a face, but the body box is old: still no turn.
    tr._last_face_t = now - 10
    tr.perception.latest = lambda: _res(objects=_view(PERSON, t=now - 2), t=now)
    asyncio.run(tr.poll())
    assert len(looks) == 1


def test_missing_model_turns_objects_off(tmp_path):
    cfg = PerceptionConfig(objects=True, models_dir=str(tmp_path))
    assert build_object_detector(cfg, Path("/")) is None  # model missing -> off


@pytest.mark.skipif(not (MODELS / NANODET_FILE).is_file(), reason="make setup-vision")
def test_nanodet_finds_a_drawn_scene_without_crashing_and_respects_labels():
    cfg = PerceptionConfig(objects=True, objects_labels=["cat", "not-a-class"])
    det = build_object_detector(cfg, MODELS.parents[1])
    assert det is not None
    out = det.detect(np.full((240, 320, 3), 127, np.uint8))
    assert all(d.label == "cat" for d in out)
    for d in out:
        assert 0 <= d.x <= 1 and 0 <= d.y <= 1 and d.w > 0 and d.h > 0
