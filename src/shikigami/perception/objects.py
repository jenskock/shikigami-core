"""Objects: the COCO detector in its own thread, slower than faces, with stable presence.

NanoDet costs ~20 ms on a Mac and several times that on the Pi, so it must not share
the face thread (that would stall tracking). It reads ``Camera.latest()`` like the face
pipeline, at ``objects_hz``, on the main stream (small things vanish in the 320x240
lores). The face cycle copies ``latest()`` into each ``PerceptionResult``; the reflex
loop and the LLM state only ever read that.

Presence is debounced per label: seen ``appear_frames`` cycles in a row -> present;
unseen for ``gone_after_s`` -> gone. For labels in ``events`` (pets by default) that
publishes ``object_appeared`` / ``object_gone``; everything else only shows in
``in_view``, so a cup coming and going never wakes the brain.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ..hal.interfaces import Camera, Frame
from .detectors import Detection, Detector

STALE_S = 3.0  # an objects view older than this says nothing about now


@dataclass(frozen=True)
class ObjectsView:
    seq: int
    t: float
    detections: tuple[Detection, ...] = field(default_factory=tuple)  # this cycle, raw
    present: tuple[tuple[str, int], ...] = field(default_factory=tuple)  # stable (label, n)
    detect_ms: float = 0.0

    def count(self, label: str) -> int:
        return dict(self.present).get(label, 0)

    def of(self, label: str) -> list[Detection]:
        """This cycle's boxes of ``label`` if the label is stably present."""
        if not self.count(label):
            return []
        return [d for d in self.detections if d.label == label]


@dataclass
class _Presence:
    streak: int = 0
    last_seen: float = float("-inf")
    count: int = 0
    present: bool = False


class ObjectWatcher:
    def __init__(
        self,
        camera: Camera,
        detector: Detector,
        hz: float = 2.0,
        appear_frames: int = 2,
        gone_after_s: float = 5.0,
        events: Iterable[str] = ("cat", "dog"),
        log: logging.Logger | None = None,
    ) -> None:
        self._camera = camera
        self.detector = detector
        self._period = 1.0 / hz if hz > 0 else 0.0
        self._appear = max(1, appear_frames)
        self._gone_after = gone_after_s
        self._event_labels = frozenset(events)
        self._log = log or logging.getLogger("shikigami.objects")
        self._state: dict[str, _Presence] = {}
        self._lock = threading.Lock()
        self._latest: ObjectsView | None = None
        self._events: collections.deque[tuple[str, dict]] = collections.deque(maxlen=50)
        self._thread: threading.Thread | None = None
        self._running = False
        self.stats = {"frames": 0, "detect_ms_avg": 0.0}

    def process(self, frame: Frame, now: float | None = None) -> ObjectsView:
        now = time.monotonic() if now is None else now
        image = frame.main if frame.main is not None else frame.lores
        t0 = time.perf_counter()
        dets = list(self.detector.detect(image))
        ms = (time.perf_counter() - t0) * 1000
        counts = collections.Counter(d.label for d in dets)
        events: list[tuple[str, dict]] = []
        for label in set(counts) | set(self._state):
            st = self._state.setdefault(label, _Presence())
            n = counts.get(label, 0)
            if n:
                st.streak += 1
                st.last_seen = now
                st.count = n
                if not st.present and st.streak >= self._appear:
                    st.present = True
                    if label in self._event_labels:
                        events.append(("object_appeared", {"label": label, "count": n}))
            else:
                st.streak = 0
                if st.present and now - st.last_seen >= self._gone_after:
                    st.present = False
                    if label in self._event_labels:
                        events.append(("object_gone", {"label": label}))
                if not st.present:
                    del self._state[label]
        present = tuple(sorted(((lb, st.count) for lb, st in self._state.items() if st.present)))
        view = ObjectsView(
            seq=frame.seq, t=frame.t, detections=tuple(dets), present=present, detect_ms=ms
        )
        with self._lock:
            self._latest = view
            self._events.extend(events)
        n = self.stats["frames"] = self.stats["frames"] + 1
        avg = self.stats["detect_ms_avg"]
        self.stats["detect_ms_avg"] = avg + (ms - avg) / min(n, 50)
        return view

    def latest(self) -> ObjectsView | None:
        with self._lock:
            return self._latest

    def drain_events(self) -> list[tuple[str, dict]]:
        with self._lock:
            out = list(self._events)
            self._events.clear()
        return out

    def start(self) -> None:
        if self._thread is not None:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="objects", daemon=True)
        self._thread.start()
        self._log.info(
            "objects: %s @ %.1f Hz", getattr(self.detector, "name", "?"), 1 / self._period
        )

    def stop(self) -> None:
        self._running = False
        t = self._thread
        if t is not None:
            t.join(1.0)
        self._thread = None

    def _run(self) -> None:
        last_seq = -1
        next_at = time.monotonic()
        last_report = next_at
        while self._running:
            now = time.monotonic()
            if now < next_at:
                time.sleep(min(next_at - now, 0.05))
                continue
            frame: Any = self._camera.latest()
            if frame is None or frame.seq == last_seq:
                time.sleep(0.02)
                continue
            last_seq = frame.seq
            try:
                self.process(frame)
            except Exception:
                self._log.exception("object detection failed")
            next_at = max(next_at + self._period, now)
            if now - last_report > 60:
                last_report = now
                self._log.debug(
                    "objects: %d frames, detect %.1f ms avg",
                    self.stats["frames"],
                    self.stats["detect_ms_avg"],
                )
