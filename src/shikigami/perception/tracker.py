"""Face tracking: newest perception result -> look_at + face_seen / face_lost events.

Faces win. Only after no face for ``follow_after_s`` does the head follow the largest
stable body from the object detector (``perception.follow``: a person facing away, a
cat, a dog), aiming near the top of the box, where a head would be. Faces drop out for
a frame or two all the time; following the wide, 2 Hz body box in those gaps turned
the robot back and forth. The body box must also be newer than ``FOLLOW_MAX_AGE_S``:
an older one was taken before the last turn and points the wrong way.

Runs in the reflex loop; it only reads results, the detectors run in their own threads."""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol

from ..config import PerceptionConfig
from ..hal.interfaces import Expression, Motion
from .detectors import Detection
from .pipeline import STALE_S, PerceptionResult

FOLLOW_MAX_AGE_S = 1.0  # body boxes older than this point where the robot used to look

__all__ = ["STALE_S", "FaceTracker"]  # STALE_S: no fresh result this long = "no face"


class Publisher(Protocol):
    async def publish(self, topic: str, payload: dict | None = None) -> Any: ...


class ResultSource(Protocol):
    def latest(self) -> PerceptionResult | None: ...


class FaceTracker:
    def __init__(
        self,
        perception: ResultSource,
        motion: Motion,
        expression: Expression,
        publish: Publisher,
        cfg: PerceptionConfig,
        log: logging.Logger | None = None,
    ) -> None:
        self.perception = perception
        self._motion = motion
        self._expression = expression
        self._publish = publish
        self._cfg = cfg
        self._log = log or logging.getLogger("shikigami.tracker")
        self._last_act = 0.0
        self._last_seq = -1
        self._face_present = False
        self._last_face_t = float("-inf")

    async def poll(self) -> None:
        drain = getattr(self.perception, "drain_events", None)
        if drain is not None:  # person_arrived / person_left from the perception thread
            for topic, payload in drain():
                self._log.info("%s %s", topic, payload)
                await self._publish(topic, payload)
        if not self._cfg.track_faces:
            return
        res = self.perception.latest()
        now = time.monotonic()
        stale = res is None or now - res.t > STALE_S
        if not stale and res.seq == self._last_seq:
            return  # nothing new since the last tick
        faces = [] if stale else res.of("face")
        if res is not None:
            self._last_seq = res.seq
        if not faces:
            if self._face_present:
                self._face_present = False
                await self._publish("face_lost", {})
            absent = now - self._last_face_t >= self._cfg.follow_after_s
            body = None if stale or not absent else self._follow_target(res, now)
            if body is not None:
                bx, by = body.center[0], body.y + body.h * 0.2
                await self._look(bx * 2 - 1, -(by * 2 - 1))
            return
        self._last_face_t = now
        face = max(faces, key=lambda d: d.area)
        fx, fy = face.center
        cx = fx * 2 - 1
        cy = -(fy * 2 - 1)
        await self._look(cx, cy)
        if now - self._last_act < self._cfg.face_cooldown_s:
            return
        self._last_act = now
        if not self._face_present:
            self._face_present = True
            await self._publish(
                "face_seen", {"x": round(cx, 2), "y": round(cy, 2), "faces": len(faces)}
            )
            await self._expression.emote("curious")
            self._log.info("face seen at (%.2f, %.2f) — looking", cx, cy)

    async def _look(self, x: float, y: float) -> None:
        """Eyes first (they jump), then the body (it follows on its springs)."""
        await self._expression.look_at(x, y)
        await self._motion.look_at(x, y)

    def _follow_target(self, res: PerceptionResult, now: float) -> Detection | None:
        objs = res.objects
        if objs is None or now - objs.t > FOLLOW_MAX_AGE_S:
            return None
        for label in self._cfg.follow:  # in priority order
            boxes = objs.of(label)
            if boxes:
                return max(boxes, key=lambda d: d.area)
        return None
