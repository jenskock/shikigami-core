#!/usr/bin/env python3
"""Capture sim dashboard screenshots for the README.

Builds the real Qt dashboard, procedural eyes and SoftPicrawler body (no LLM,
mic or webcam), stages a few scenes and grabs the window offscreen.
The CAMERA panel gets a synthetic frame so no real webcam image lands in docs.

Usage:
    uv run python scripts/capture_sim_screenshots.py
    # writes docs/sim_*.png
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shikigami.brain.actions import (  # noqa: E402
    EmoteAction,
    MoveAction,
    RememberAction,
    SayAction,
    format_tool_call,
)
from shikigami.expression.eyes.state import EyesConfig  # noqa: E402
from shikigami.hal.camera_base import draw_preview  # noqa: E402
from shikigami.hal.picrawler.motion import PicrawlerMotion  # noqa: E402
from shikigami.hal.picrawler.soft import SoftPicrawler  # noqa: E402
from shikigami.hal.sim.dashboard import SimDashboard  # noqa: E402
from shikigami.hal.sim.expression import SimExpression  # noqa: E402
from shikigami.hal.sim.state import SimState  # noqa: E402

OUT = ROOT / "docs"
DT = 1 / 60


def synthetic_room(w: int = 640, h: int = 360) -> np.ndarray:
    """A simple living-room-ish backdrop: wall, floor, sofa, lamp."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    wall = np.linspace(70, 45, h)[:, None]
    img[:] = np.dstack([wall * 0.9, wall * 0.95, wall * 1.1]).astype(np.uint8)
    floor_y = int(h * 0.72)
    img[floor_y:] = (38, 52, 70)
    cv2.rectangle(img, (60, 170), (330, 270), (92, 74, 60), -1)  # sofa body
    cv2.rectangle(img, (60, 140), (330, 185), (104, 84, 68), -1)  # backrest
    cv2.line(img, (520, 80), (520, floor_y), (150, 150, 150), 4)  # lamp
    cv2.circle(img, (520, 80), 28, (120, 200, 235), -1)
    cv2.rectangle(img, (420, 60), (480, 140), (60, 90, 110), -1)  # picture frame
    return img


def add_person(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    cv2.ellipse(out, (370, 290), (80, 120), 0, 0, 360, (140, 90, 60), -1)  # torso
    cv2.circle(out, (370, 115), 36, (140, 170, 210), -1)  # head
    cv2.ellipse(out, (370, 92), (38, 22), 0, 180, 360, (40, 50, 70), -1)  # hair
    return out


def add_cat(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    c = (60, 110, 190)  # ginger (BGR)
    cv2.ellipse(out, (165, 200), (55, 22), 0, 0, 360, c, -1)
    cv2.circle(out, (222, 186), 19, c, -1)
    for pts in (((207, 176), (212, 156), (222, 170)), ((224, 170), (234, 156), (238, 177))):
        cv2.fillPoly(out, [np.array(pts, dtype=np.int32)], c)
    cv2.ellipse(out, (110, 190), (8, 26), -30, 0, 360, c, -1)  # tail
    return out


def det(label: str, x: float, y: float, w: float, h: float) -> SimpleNamespace:
    return SimpleNamespace(label=label, x=x, y=y, w=w, h=h)


async def tick(expr: SimExpression, dash: SimDashboard, secs: float) -> None:
    for _ in range(int(secs / DT)):
        await expr.update(DT)
    dash.show()
    dash.pump()


def grab(dash: SimDashboard, name: str) -> None:
    dash.show()
    dash._app.processEvents()  # noqa: SLF001
    path = OUT / name
    dash._win.grab().save(str(path))  # noqa: SLF001
    print(f"wrote {path}")


async def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    log = logging.getLogger("capture")
    OUT.mkdir(exist_ok=True)

    state = SimState(backend="picrawler (soft)")
    dash = SimDashboard(enabled=True, log=log)
    dash.state = state
    expr = SimExpression(True, state, dash, log, eyes_cfg=EyesConfig(seed=7, personality="curious"))
    await expr.start()
    if not dash.active:
        print("dashboard could not open (PySide6 missing?)", file=sys.stderr)
        return 1

    motion = PicrawlerMotion(SoftPicrawler(realtime=False), log, state=state)
    room = synthetic_room()

    # Scene 1: someone walks in, buddy greets them.
    await motion.stand()
    state.mood = "cheerful"
    state.mic = "listening"
    state.mic_level = 0.42
    state.status = "speaking"
    state.last_heard = "Hallo Kogane, wie geht's dir?"
    state.last_latency = "ttfa=640ms"
    state.append_tool("── turn · Hallo Kogane, wie geht's dir? ──")
    for a in (
        EmoteAction(name="happy"),
        SayAction(text="Hallo! Mir geht's super — schön, dass du da bist."),
        MoveAction(motion="wave"),
    ):
        state.append_tool(format_tool_call(a))
    state.gaze_x, state.gaze_y = 0.35, -0.1
    await expr.emote("happy")
    await motion.wag()
    draw_preview(add_person(room), dash.cam_buf, [det("Alex", 0.51, 0.19, 0.135, 0.26)])
    dash._cam_dirty = True  # noqa: SLF001
    await tick(expr, dash, 1.2)
    grab(dash, "sim_dashboard.png")

    # Scene 2: the cat shows up, buddy gets curious and walks over.
    state.append_tool("── turn · Schau mal, die Katze! ──")
    for a in (
        EmoteAction(name="curious"),
        MoveAction(motion="walk", direction="forward", steps=2),
        RememberAction(key="cat", value="Mochi schläft gern auf dem Sofa"),
        SayAction(text="Oh, Mochi! Ich schleich mich mal an…"),
    ):
        state.append_tool(format_tool_call(a))
    state.last_heard = "Schau mal, die Katze!"
    state.last_latency = "ttfa=710ms"
    state.status = "thinking"
    state.mic_level = 0.08
    state.gaze_x, state.gaze_y = -0.5, 0.25
    await expr.emote("curious")
    await motion.walk(direction="forward", speed=0.5, duration_s=None)
    draw_preview(add_cat(room), dash.cam_buf, [det("cat", 0.15, 0.41, 0.24, 0.2)])
    dash._cam_dirty = True  # noqa: SLF001
    await tick(expr, dash, 1.2)
    grab(dash, "sim_curious.png")

    await expr.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
