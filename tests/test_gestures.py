"""A small body gesture goes with each face, and never fights a requested move."""

import asyncio
import logging
from types import SimpleNamespace

from shikigami.app.bus import EventBus
from shikigami.app.loop import EMOTE_GESTURES, App
from shikigami.brain.actions import TOOL_SCHEMAS, EmoteAction, MoveAction
from shikigami.config import load_config
from shikigami.memory.store import MemoryStore


class _Motion:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.moving = False

    async def _do(self, name: str) -> None:
        self.moving = True
        self.calls.append(name)
        await asyncio.sleep(0.01)
        self.moving = False

    async def play_action(self, name: str) -> None:
        await self._do(name)

    async def stand(self) -> None:
        await self._do("stand")

    async def settle(self) -> None:
        await self._do("settle")

    async def lie(self) -> None:
        await self._do("lie")

    async def walk(self, direction, speed, duration_s) -> None:
        await self._do(f"walk {direction}")


def _app(tmp_path) -> tuple[App, _Motion]:
    cfg = load_config()
    cfg.memory.path = str(tmp_path / "m.db")
    cfg.reflexes.gesture_cooldown_s = 0.0  # cooldown has its own test
    motion = _Motion()
    faces: list[str] = []

    async def emote(name: str) -> None:
        faces.append(name)

    hal = SimpleNamespace(
        audio=SimpleNamespace(set_muted=lambda *_a, **_k: None),
        expression=SimpleNamespace(emote=emote),
        motion=motion,
        camera=None,
        backend="sim",
    )
    app = App(
        cfg,
        hal,
        brain=None,
        memory=MemoryStore(cfg.memory.path),
        bus=EventBus(),
        log=logging.getLogger("test"),
        use_voice=False,
    )
    return app, motion


async def _settle(app: App) -> None:
    while app._gestures:
        await asyncio.gather(*list(app._gestures))


def test_gestures_never_walk_or_turn():
    emotes = next(s for s in TOOL_SCHEMAS if s["function"]["name"] == "emote")
    known = set(emotes["function"]["parameters"]["properties"]["name"]["enum"])
    assert set(EMOTE_GESTURES) <= known
    for steps in EMOTE_GESTURES.values():
        assert not any(word in step for step in steps for word in ("forward", "backward", "turn"))


def test_emote_plays_its_gesture_without_holding_the_turn(tmp_path):
    app, motion = _app(tmp_path)

    async def run() -> None:
        await app.execute(EmoteAction(name="surprised"))
        assert motion.calls == []  # the tool call returned before the body moved
        await _settle(app)

    asyncio.run(run())
    assert motion.calls == ["look up", "settle"]


def test_everyday_faces_keep_the_body_still(tmp_path):
    """The LLM emotes every turn; only strong faces move the body."""
    app, motion = _app(tmp_path)

    async def run() -> None:
        for face in ("neutral", "curious", "confused", "mischievous"):
            await app.execute(EmoteAction(name=face))
        await _settle(app)

    asyncio.run(run())
    assert motion.calls == []


def test_gesture_cooldown(tmp_path):
    app, motion = _app(tmp_path)
    app.cfg.reflexes.gesture_cooldown_s = 60.0

    async def run() -> None:
        await app.execute(EmoteAction(name="surprised"))
        await _settle(app)
        await app.execute(EmoteAction(name="sad"))  # different face, but too soon
        await _settle(app)

    asyncio.run(run())
    assert motion.calls == ["look up", "settle"]


def test_same_face_twice_gestures_once(tmp_path):
    app, motion = _app(tmp_path)

    async def run() -> None:
        await app.execute(EmoteAction(name="surprised"))
        await _settle(app)
        await app.execute(EmoteAction(name="surprised"))
        await _settle(app)
        await app.execute(EmoteAction(name="sad"))
        await _settle(app)

    asyncio.run(run())
    assert motion.calls == ["look up", "settle", "look down", "settle"]


def test_neutral_and_disabled_gestures_keep_the_body_still(tmp_path):
    app, motion = _app(tmp_path)

    async def run() -> None:
        await app.execute(EmoteAction(name="neutral"))
        app.cfg.reflexes.emote_gestures = False
        await app.execute(EmoteAction(name="happy"))
        await _settle(app)

    asyncio.run(run())
    assert motion.calls == []


def test_gesture_yields_to_a_requested_move(tmp_path):
    app, motion = _app(tmp_path)

    async def run() -> None:
        # Move first: the face that follows adds nothing to the body.
        move = asyncio.create_task(app.execute(MoveAction(motion="walk")))
        await asyncio.sleep(0)
        await app.execute(EmoteAction(name="happy"))
        await move
        await _settle(app)
        assert motion.calls == ["walk forward"]

        # Face first: the gesture finishes, then the move runs.
        motion.calls.clear()
        await app.execute(EmoteAction(name="surprised"))
        await asyncio.sleep(0)
        await app.execute(MoveAction(motion="walk"))
        await _settle(app)
        assert motion.calls == ["look up", "settle", "walk forward"]

    asyncio.run(run())


def test_no_gesture_while_lying_down(tmp_path):
    app, motion = _app(tmp_path)

    async def run() -> None:
        await app.execute(MoveAction(motion="lie"))
        await app.execute(EmoteAction(name="happy"))
        await _settle(app)
        assert motion.calls == ["lie"]  # a wave would stand the robot back up
        await app.execute(MoveAction(motion="stand"))
        await app.execute(EmoteAction(name="happy"))
        await _settle(app)
        assert motion.calls == ["lie", "stand", "wave"]

    asyncio.run(run())


class _BodyMotion(_Motion):
    """A motion with a running body controller: procedural gestures work."""

    def __init__(self) -> None:
        super().__init__()
        self.gestures: list[tuple[str, float]] = []

    def gesture(self, name: str, intensity: float = 1.0) -> bool:
        self.gestures.append((name, intensity))
        return True


def test_llm_gestures_exist_on_the_body():
    from shikigami.brain.actions import LLM_GESTURES
    from shikigami.hal.picrawler.body import GESTURES

    assert set(LLM_GESTURES) <= set(GESTURES)
    schema = next(s for s in TOOL_SCHEMAS if s["function"]["name"] == "gesture")
    assert schema["function"]["parameters"]["properties"]["name"]["enum"] == list(LLM_GESTURES)


def test_gesture_tool_nods_and_blocks_the_faces_gesture(tmp_path):
    from shikigami.brain.actions import GestureAction, parse_tool_call

    app, _ = _app(tmp_path)
    app.cfg.reflexes.gesture_cooldown_s = 60.0
    motion = _BodyMotion()
    app.hal.motion = motion

    async def run() -> None:
        await app.execute(parse_tool_call("gesture", '{"name": "nod", "intensity": 3}'))
        await app.execute(EmoteAction(name="love"))  # its nuzzle comes too soon after
        await app.execute(GestureAction(name="flinch"))  # not offered to the LLM
        await _settle(app)

    asyncio.run(run())
    assert motion.gestures == [("nod", 1.5)]
    assert motion.calls == []


def test_gesture_tool_needs_the_robot_standing_still(tmp_path):
    from shikigami.brain.actions import GestureAction

    app, _ = _app(tmp_path)
    motion = _BodyMotion()
    app.hal.motion = motion

    async def run() -> None:
        await app.execute(MoveAction(motion="lie"))
        await app.execute(GestureAction(name="tilt"))
        motion.moving = True
        await app.execute(MoveAction(motion="stand"))
        motion.moving = True
        await app.execute(GestureAction(name="tilt"))
        motion.moving = False
        await app.execute(GestureAction(name="tilt"))

    asyncio.run(run())
    assert motion.gestures == [("tilt", 1.0)]
