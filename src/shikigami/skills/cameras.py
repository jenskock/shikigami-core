"""look_camera: what a Home Assistant camera shows right now, described by the vision model.

HA's Assist (and so its MCP server) doesn't expose cameras, but its REST API serves a
snapshot of every camera at ``/api/camera_proxy/<entity>`` with the same token. The
snapshot is shrunk and goes to the same vision model as ``look``, with a prompt for a
fixed house camera; the answer is spoken directly in Kogane's voice (like ``look``: a
second voice-LLM completion would only retell it).

Cameras are grouped by place: "Parkplatz Live-Ansicht" and "Parkplatz Letzte Aufnahme"
are both "Parkplatz", and the live one is tried first.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

# "Parkplatz Live-Ansicht" -> "Parkplatz"; live views are tried before recordings
_SUFFIX = re.compile(
    r"\s*[-–:]?\s*(live[- ]?ansicht|live[- ]?view|letzte aufnahme|last recording|"
    r"snapshot|live|kamera|camera|cam)\s*$",
    re.IGNORECASE,
)
_LIVE = re.compile(r"live", re.IGNORECASE)

Vision = Callable[[bytes, str, str], Awaitable[str]]  # jpeg, question, camera -> answer

DESCRIPTION = (
    "Look through one of the house's cameras right now and say what is there (cars, "
    "people, animals, deliveries, weather, light). Call it when asked what a camera "
    "shows or what is going on outside / at a place with a camera. Cameras: {names}. "
    'Say something tiny first ("Ich schau mal."); the answer is spoken for you.'
)
PROPERTIES: dict[str, Any] = {
    "camera": {"type": "string", "description": "Camera name from the list."},
    "question": {
        "type": "string",
        "description": "What to look for, e.g. 'is there a parcel?'. Optional.",
    },
}


def place_name(friendly: str) -> str:
    """The camera's place: its name without "Live-Ansicht", "Letzte Aufnahme", ..."""
    name = friendly.strip()
    while True:
        shorter = _SUFFIX.sub("", name).strip()
        if shorter == name or not shorter:
            return name
        name = shorter


class HomeCameras:
    def __init__(
        self,
        http: httpx.AsyncClient,
        vision: Vision | None,
        *,
        max_side: int = 768,
        timeout_s: float = 10.0,
        log: logging.Logger | None = None,
    ) -> None:
        self._http = http
        self._vision = vision
        self._max_side = max_side
        self._timeout_s = timeout_s
        self._log = log or logging.getLogger("shikigami.skills.cameras")
        self.places: dict[str, list[str]] = {}  # place -> entity ids, live first

    def set_states(self, states: list[dict[str, Any]]) -> None:
        places: dict[str, list[tuple[bool, str]]] = {}
        for s in states:
            entity_id = str(s.get("entity_id") or "")
            if not entity_id.startswith("camera."):
                continue
            friendly = str((s.get("attributes") or {}).get("friendly_name") or entity_id)
            live = bool(_LIVE.search(friendly) or _LIVE.search(entity_id))
            places.setdefault(place_name(friendly), []).append((not live, entity_id))
        self.places = {p: [e for _, e in sorted(ids)] for p, ids in sorted(places.items())}

    def find(self, name: str) -> str | None:
        """The place meant by ``name``: equal, or one contains the other (case-insensitive)."""
        want = place_name(name).lower()
        if not want:
            return None
        for place in self.places:
            if place.lower() == want:
                return place
        for place in self.places:
            p = place.lower()
            if want in p or p in want:
                return place
        return None

    async def snapshot(self, entity_id: str) -> bytes | None:
        try:
            r = await self._http.get(f"/api/camera_proxy/{entity_id}", timeout=self._timeout_s)
        except httpx.HTTPError as exc:
            self._log.info("camera %s: %s", entity_id, exc)
            return None
        if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
            self._log.info("camera %s: HTTP %s", entity_id, r.status_code)
            return None
        return await asyncio.to_thread(shrink_jpeg, r.content, self._max_side)

    async def look(self, args: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("camera") or "").strip()
        place = self.find(name)
        if place is None:
            known = ", ".join(self.places) or "none"
            return {"ok": False, "error": f"no camera {name!r}; cameras: {known}", "run_llm": True}
        if self._vision is None:
            return {"ok": False, "error": "looking is not available", "run_llm": True}
        t0 = time.monotonic()
        jpeg = None
        for entity_id in self.places[place]:
            jpeg = await self.snapshot(entity_id)
            if jpeg:
                break
        if not jpeg:
            return {
                "ok": False,
                "error": f"the {place} camera gives no picture right now",
                "run_llm": True,
            }
        t1 = time.monotonic()
        try:
            text = await self._vision(jpeg, str(args.get("question") or ""), place)
        except Exception as exc:
            self._log.warning("camera %s: vision failed: %s", place, exc)
            return {"ok": False, "error": f"looking failed ({type(exc).__name__})", "run_llm": True}
        self._log.info(
            "camera %s: snapshot %.1f s, vision %.1f s, %d KB: %s",
            place,
            t1 - t0,
            time.monotonic() - t1,
            len(jpeg) // 1024,
            text,
        )
        if not text:
            return {"ok": False, "error": "the picture could not be described", "run_llm": True}
        return {"ok": True, "saw": text, "say": text, "run_llm": False}


def shrink_jpeg(data: bytes, max_side: int) -> bytes | None:
    """Decode, shrink to ``max_side`` and re-encode (a 4K camera frame is ~1 MB)."""
    import cv2
    import numpy as np

    from ..hal.camera_base import encode_jpeg

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return encode_jpeg(img, max_side)
