"""Asyncio main loop: wires HAL + reflexes + perception + brain + memory + voice."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, assert_never

from ..brain.actions import (
    HOUSEHOLD,
    LLM_GESTURES,
    Action,
    EmoteAction,
    GestureAction,
    IdleAction,
    MoveAction,
    QuietAction,
    RememberAction,
    SayAction,
    SleepAction,
    format_tool_call,
)
from ..brain.affect import Affect
from ..brain.agent import Brain
from ..brain.attention import AttentionPolicy
from ..brain.behaviour import Actions, Behaviour
from ..config import REPO_ROOT, Config
from ..hal.interfaces import HAL
from ..hal.sim.state import SimState
from ..memory.store import MemoryStore
from ..perception import Detection, FaceTracker, Perception, build_detector
from ..perception.detectors import build_object_detector
from ..perception.look import Looker, persona_from
from ..perception.objects import ObjectWatcher
from ..perception.people import PeopleSettings, PeopleTracker
from ..perception.pipeline import describe_view, known_in_view
from ..perception.recognition import MAX_PER_NAME, FaceGallery, build_recognizer
from ..reflexes.loop import ReflexLoop
from ..skills import DataTool, Skills
from ..skills.home import is_read_tool
from ..voice.pipeline import VoiceSession
from ..voice.remote_mic import RemoteMic
from ..voice.voice_lines import VoiceLines
from .bus import EventBus
from .latency import LatencyTracker
from .sounds import SoundReactions
from .stdin_lines import StdinLines
from .webcam import CameraWebServer

_SECS_PER_STEP = 0.4


def _repo_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _duration_for_move(action: MoveAction, motion=None) -> float | None:
    """Steps win over duration_s, converted with the backend's own cycle length."""
    if action.steps is not None and action.steps > 0:
        cycle = getattr(motion, "cycle_secs", None)
        secs = cycle(action.speed) if callable(cycle) else _SECS_PER_STEP
        return float(action.steps) * secs
    return action.duration_s


# Sleep powers the robot off. The LLM judges the intent ("geh ins Bett", "schalt dich
# aus", "fahr runter", ...); this broad word net is only the safety gate that the
# human's own last words were about sleeping / switching off at all.
BEDTIME_WORDS = re.compile(
    r"schl[aä]f"  # schlafen, Schlafenszeit, schlaf gut, einschlafen
    r"|\bbett"  # ins Bett, Bettzeit
    r"|\bgute?\s+nacht|nacht\s*ruhe|feierabend"
    r"|(?:aus|ab)schalt|ausmach|ausknips"  # ausschalten, abschalten, ausmachen
    r"|\b(?:schalt|mach|knips|stell)\w*\b.{0,25}?\b(?:aus|ab)\b"  # schalt dich (mal) aus
    r"|(?:her)?unterfahr|\bfahr\w*\b.{0,25}?\b(?:her|r)unter\b"  # herunterfahren, fahr dich runter
    r"|\bruntergefahren|\bshut\s*down|\bpower\s*off|\bturn\b.{0,20}?\boff\b"
    r"|\bgo\s+to\s+(?:bed|sleep)|\bgood\s*night",
    re.IGNORECASE,
)
_SLEEP_START_DELAY_S = 1.0
_SLEEP_SPEECH_WAIT_S = 15.0
_POWER_NOTE_GAP_S = 120.0  # at most one "battery weak" line this often


# Strong faces only: the LLM emotes every turn, and constant gestures read as fidgeting.
EMOTE_GESTURES: dict[str, tuple[str, ...]] = {
    "happy": ("wave",),
    "love": ("look up", "settle"),
    "surprised": ("look up", "settle"),
    "scared": ("look down", "settle"),
    "sad": ("look down", "settle"),
    "sleepy": ("look down", "settle"),
    "angry": ("push up", "stand"),
}

# With a continuous body controller the same faces get short procedural gestures:
# no clip, no held pose, the body keeps breathing and following the face.
BODY_GESTURES: dict[str, str] = {
    "love": "nuzzle",
    "surprised": "perk",
    "scared": "flinch",
    "sad": "droop",
    "sleepy": "droop",
    "angry": "shake",
}


def skill_outcome(result: dict[str, Any]) -> str:
    """One short line for the tools panel: what a skill call came back with."""
    if refused := result.get("refused"):
        return f"refused: {refused}"
    if not result.get("ok"):
        return f"failed: {result.get('error', '?')}"
    if "results" in result:
        return f"{len(result['results'])} results"
    text = " ".join(str(result.get("saw") or result.get("result", "ok")).split())
    return text if len(text) <= 60 else text[:59] + "…"


class App:
    def __init__(
        self,
        cfg: Config,
        hal: HAL,
        brain: Brain,
        memory: MemoryStore,
        bus: EventBus,
        log: logging.Logger | None = None,
        *,
        use_voice: bool = True,
    ) -> None:
        self.cfg = cfg
        self.hal = hal
        self.brain = brain
        self.memory = memory
        self.bus = bus
        self.log = log or logging.getLogger("shikigami.app")
        # Backends with a dashboard share their SimState; on the others (pidog) the app
        # owns one so status/heard/latency/mic still reach the camera web page.
        self._ui_state: SimState = getattr(hal, "state", None) or SimState(backend=hal.backend)
        self._dashboard = getattr(hal, "dashboard", None)
        self._reflex: ReflexLoop | None = None
        self.perception: Perception | None = None
        self.faces = FaceGallery()
        self.looker: Looker | None = None
        self._vision_tools: tuple[str, ...] = ()
        self.attention: AttentionPolicy | None = None
        self.sounds: SoundReactions | None = None
        self.affect: Affect | None = None
        self._affect_task: asyncio.Task | None = None
        self.behaviour: Behaviour | None = None
        self._behaviour_task: asyncio.Task | None = None
        self._mood_line = ""
        self._reflex_task: asyncio.Task | None = None
        self._turn_lock = asyncio.Lock()
        self._body_lock = asyncio.Lock()
        self._posture = "stand"  # stand | sit | lie
        self._gestures: set[asyncio.Task] = set()
        self._last_gesture: tuple[str, float] | None = None
        self._last_heard = ""
        self._sleep_task: asyncio.Task | None = None
        self._last_power_note = float("-inf")
        self._notes: set[asyncio.Task] = set()  # spoken power warnings in flight
        self._stop_event = asyncio.Event()
        self.voice: VoiceSession | None = None
        self._use_voice = use_voice
        self.webcam: CameraWebServer | None = None
        self.skills: Skills | None = None
        self.remote_mic: RemoteMic | None = (
            RemoteMic() if cfg.webcam.enabled and cfg.webcam.push_to_talk else None
        )

    async def start(self) -> None:
        await self.hal.start()
        self._watch_power()
        if self._dashboard is not None:
            dash = self._dashboard
            dash.on_submit = lambda line: asyncio.create_task(self._submit_text(line))
            dash.on_close = self.request_stop
            dash.on_mute_toggle = self.toggle_mic_mute
        if self.cfg.perception.track_faces or self.cfg.sim.camera_preview:
            self._start_perception()
        await self._start_webcam()
        if self._use_voice and self.brain is not None:
            self.skills = await Skills.start(
                self.cfg,
                log=logging.getLogger("shikigami.skills"),
                persona=persona_from(getattr(self.brain, "_personality", None)),
            )
            self.brain.skill_notes = list(self.skills.prompt_notes)
            self.voice = VoiceSession(
                self.cfg,
                self.brain,
                self.memory,
                execute=self.execute,
                expression=self.hal.expression,
                moving=lambda: self.hal.motion.moving,
                on_level=self._on_mic_level,
                state=self._state_dict,
                # turns are in the chat, heard is the same words, sound is noise
                events=lambda: self.memory.recent_events(8, skip=("turn", "heard", "sound")),
                note_tool_line=self._note_tool,
                on_ui=self._set_sim_state,
                on_heard=self._on_voice_heard,
                on_phase=self._on_phase,
                vision_tool=self.vision_tool if self._vision_tools else None,
                remote_mic=self.remote_mic,
                on_trouble=self._on_voice_trouble,
                vision_tools=self._vision_tools,
                skill_tools=[self._wrap_skill(t) for t in self.skills.tools],
                log=logging.getLogger("shikigami.voice"),
            )
            await self.voice.start()
            set_level = getattr(self.hal.motion, "set_speech_level", None)
            if set_level is not None:
                set_level(self.voice.speech_level)
            if self.voice.listening:
                self._set_sim_state(status="idle", mic="idle")
        self._start_attention()
        self._start_sounds()
        tracker = None
        if self.cfg.perception.track_faces and self.perception is not None:
            tracker = FaceTracker(
                self.perception,
                self.hal.motion,
                self.hal.expression,
                self.bus.publish,
                self.cfg.perception,
            )
        self._reflex = ReflexLoop(
            self.hal,
            self.bus,
            self.cfg.reflexes,
            tracker=tracker,
            perception=self.perception,
        )
        self._reflex_task = asyncio.create_task(self._reflex.run())
        self._start_affect()
        self._start_behaviour()
        listening = self.voice.listening if self.voice is not None else False
        self.log.info(
            "app started (backend=%s, input=%s, voice=%s)",
            self.hal.backend,
            self.cfg.sim.input,
            "listening" if listening else "text",
        )
        if self.brain is not None:
            await self.brain.warmup()
        if self.voice is not None and self.cfg.voice.ready_chime and await self.voice.chime():
            self.log.info("ready chime played")
        if self.sounds is not None:
            await self.sounds.hello()

    def _start_affect(self) -> None:
        """The inner state: fed by events, shown in body, eyes and the LLM's mood line."""
        if not self.cfg.affect.enabled:
            return
        affect = Affect(self.cfg.affect, self.memory)
        affect.load()
        self.affect = affect

        async def arrived(event) -> None:
            affect.on_arrived(str((event.payload or {}).get("name") or "unknown"))

        async def left(event) -> None:
            affect.on_left(str((event.payload or {}).get("name") or "unknown"))

        async def pet(_event) -> None:
            affect.on_pet()

        async def touch(_event) -> None:
            affect.on_touch()

        async def heard(_event) -> None:
            affect.on_turn()

        self.bus.subscribe("person_arrived", arrived)
        self.bus.subscribe("person_left", left)
        self.bus.subscribe("object_appeared", pet)
        self.bus.subscribe("touch", touch)
        self.bus.subscribe("heard", heard)
        self._affect_task = asyncio.create_task(self._affect_loop(), name="affect")

    async def _affect_loop(self) -> None:
        affect = self.affect
        assert affect is not None
        motion, face = self.hal.motion, self.hal.expression
        set_tone = getattr(motion, "set_tone", None)
        set_tired = getattr(face, "set_tired", None)
        last = last_save = time.monotonic()
        while True:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            try:
                reading = await self.hal.sensors.read()
                affect.battery_pct = reading.battery_pct
                affect.tick(now - last)
                tone = affect.body_tone()
                if set_tone is not None:
                    set_tone(tone.z, tone.pitch, tone.breath_rate, tone.breath_depth)
                if set_tired is not None:
                    set_tired(affect.eye_tired())
                behaviour = self.behaviour
                self._set_sim_state(  # dashboard bars and activity row, like the web page
                    affect=self._affect_status(),
                    activity=behaviour.activity.replace("_", " ") if behaviour else "",
                )
                line = affect.describe()
                if line != self._mood_line:
                    self._mood_line = line
                    self.memory.set_mood(line)  # the LLM's "Current mood"
                    self._set_sim_state(mood=line)  # web page and dashboard
                    await face.set_mood(line)
                    self.log.info("mood: %s", line)
                if now - last_save >= self.cfg.affect.save_every_s:
                    affect.save()
                    last_save = now
            except asyncio.CancelledError:
                raise
            except Exception:
                self.log.exception("affect tick failed")
            last = now

    def _start_behaviour(self) -> None:
        """What it does on its own between conversations (needs the inner state)."""
        if not self.cfg.behaviour.enabled or self.affect is None:
            return
        voice, motion, face = self.voice, self.hal.motion, self.hal.expression

        async def seek(name: str, why: str) -> bool:
            return self.attention is not None and await self.attention.seek_company(name, why)

        async def woke() -> None:
            pass  # no "Ja?": a conversation usually follows, and the face says it

        def conversing() -> bool:
            return voice is not None and (
                not voice.idle or voice.user_speaking or voice.bot_speaking
            )

        def no_op(*_a, **_k) -> bool:
            return False

        actions = Actions(
            glance=getattr(motion, "glance", no_op),
            eyes=face.look_at,
            set_phase=getattr(motion, "set_phase", no_op),
            emote=face.emote,
            gesture=getattr(motion, "gesture", no_op),
            seek=seek,
            woke=woke,
            conversing=conversing,
            last_turn=lambda: voice.last_turn_t if voice is not None else 0.0,
            note=lambda kind: self.bus.publish(kind, {}),
        )
        behaviour = Behaviour(self.cfg.behaviour, self.affect, actions)
        self.behaviour = behaviour

        async def arrived(_event) -> None:
            await behaviour.wake("face")

        async def touch(_event) -> None:
            await behaviour.wake("touch")

        async def pet(event) -> None:
            behaviour.on_object(str((event.payload or {}).get("label") or ""), True)
            await behaviour.wake("pet")

        async def pet_gone(event) -> None:
            behaviour.on_object(str((event.payload or {}).get("label") or ""), False)

        self.bus.subscribe("person_arrived", arrived)
        self.bus.subscribe("touch", touch)
        self.bus.subscribe("object_appeared", pet)
        self.bus.subscribe("object_gone", pet_gone)
        self._behaviour_task = asyncio.create_task(self._behaviour_loop(), name="behaviour")

    async def _behaviour_loop(self) -> None:
        behaviour = self.behaviour
        assert behaviour is not None
        period = 1.0 / self.cfg.behaviour.hz
        while True:
            await asyncio.sleep(period)
            try:
                await behaviour.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                self.log.exception("behaviour tick failed")

    def _affect_status(self) -> dict[str, float] | None:
        """The inner state's numbers for the web page (None = no inner state)."""
        if self.affect is None:
            return None
        s = self.affect.s
        return {
            "valence": round(s.valence, 3),
            "arousal": round(s.arousal, 3),
            "energy": round(s.energy, 3),
            "social": round(s.social, 3),
            "boredom": round(s.boredom, 3),
        }

    def _on_phase(self, phase: str) -> None:
        """Conversation phase from the voice session: the body's posture."""
        set_phase = getattr(self.hal.motion, "set_phase", None)
        if set_phase is not None:
            set_phase(phase)

    def _start_sounds(self) -> None:
        voice = self.voice
        if voice is None or not self.cfg.sounds.enabled:
            return
        attention = self.attention

        def quiet() -> bool:
            told = attention is not None and attention.quiet
            return voice.bot_speaking or voice.user_speaking or told

        root = Path(self.cfg.sounds.lines_dir)
        if not root.is_absolute():
            root = REPO_ROOT / root
        lines = VoiceLines.load(self.cfg, root, voice.output_rate)

        def mood() -> str:
            return self.affect.voice_mood() if self.affect is not None else "neutral"

        def engaged() -> bool:
            """Someone to answer: a face in view, or a conversation in the last minute."""
            if voice.last_turn_t and time.monotonic() - voice.last_turn_t < 60.0:
                return True
            latest = self.perception.latest() if self.perception is not None else None
            return latest is not None and bool(latest.people or latest.of("face"))

        self.sounds = SoundReactions(
            self.cfg.sounds, lines, play=voice.play_pcm, quiet=quiet, mood=mood, engaged=engaged
        )
        self.bus.subscribe("object_appeared", self.sounds.on_object)
        self.bus.subscribe("touch", self.sounds.on_touch)
        self.bus.subscribe("obstacle", self.sounds.on_obstacle)

    def _start_attention(self) -> None:
        voice = self.voice

        async def notice(note: str) -> bool:
            if voice is None or not await voice.notice(note):
                return False
            self._note_tool_marker(f"── noticed · {note[:40]} ──")
            return True

        self.attention = AttentionPolicy(
            self.cfg.attention,
            self.memory,
            notice=notice,
            can_speak=lambda: voice is not None and voice.can_speak_up,
            last_turn=lambda: voice.last_turn_t if voice is not None else 0.0,
            emote=self.hal.expression.emote,
            log=logging.getLogger("shikigami.attention"),
        )
        self.bus.subscribe("person_arrived", self.attention.on_event)
        self.bus.subscribe("person_left", self.attention.on_event)
        self.bus.subscribe("object_appeared", self.attention.on_object)

    async def _start_webcam(self) -> None:
        wcfg = self.cfg.webcam
        if not wcfg.enabled:
            return

        def detections() -> list[Detection] | None:
            res = self.perception.latest() if self.perception is not None else None
            return res.preview_detections() if res is not None else None

        server = CameraWebServer(
            self.hal.camera,
            host=wcfg.host,
            port=wcfg.port,
            fps=wcfg.fps,
            max_side=wcfg.max_side,
            quality=wcfg.quality,
            detections=detections,
            view=lambda: self._state_dict()["in_view"],
            ui_state=self._ui_status,
            affect=self._affect_status,
            tools=lambda: list(self._ui_state.tool_log[-14:]) if self._ui_state else [],
            sensors=self.hal.sensors.read,
            on_sleep=lambda: self._start_sleep(check_words=False),
            remote_mic=self.remote_mic,
            tls_dir=_repo_path(wcfg.tls_dir) if wcfg.tls else None,
            log=logging.getLogger("shikigami.webcam"),
        )
        try:
            await server.start()
        except OSError as exc:  # port taken: the robot still runs, just without the page
            self.log.warning("camera stream off: %s:%d — %s", wcfg.host, wcfg.port, exc)
            return
        self.webcam = server

    def _start_perception(self) -> None:
        pcfg = self.cfg.perception
        plog = logging.getLogger("shikigami.perception")
        if pcfg.cv_threads > 0:
            import cv2

            # On the Pi, OpenCV's pool spun all 4 cores for ~25 % faster NanoDet and
            # starved the servo timing: walking went slow-motion.
            cv2.setNumThreads(pcfg.cv_threads)
        self.faces = FaceGallery.from_rows(self.memory.faces())
        recognizer = build_recognizer(pcfg, REPO_ROOT, plog)
        if recognizer is not None:
            plog.info("face recognition: sface, known: %s", ", ".join(self.faces.names()) or "-")
        object_detector = build_object_detector(pcfg, REPO_ROOT, plog)
        objects = None
        if object_detector is not None:
            objects = ObjectWatcher(
                self.hal.camera,
                object_detector,
                hz=pcfg.objects_hz,
                appear_frames=pcfg.objects_appear_frames,
                gone_after_s=pcfg.objects_gone_after_s,
                events=pcfg.objects_events,
                log=logging.getLogger("shikigami.objects"),
            )
        self.perception = Perception(
            self.hal.camera,
            # Whole-body cats from NanoDet beat Haar cat faces; Haar only as fallback.
            build_detector(pcfg, REPO_ROOT, plog, haar_cats=pcfg.cats and objects is None),
            detect_hz=pcfg.detect_hz,
            log=plog,
            people=PeopleTracker(recognizer, self.faces, PeopleSettings.from_config(pcfg)),
            objects=objects,
        )
        self.perception.start()
        tools: list[str] = []
        if pcfg.look and not self.cfg.llm.mock:
            self.looker = Looker(
                self.hal.camera,
                self.cfg.llm,
                pcfg,
                self.cfg.camera,
                view=lambda: self._state_dict()["in_view"],
                persona=persona_from(getattr(self.brain, "_personality", None)),
                save_to=REPO_ROOT / "data" / "last-look.jpg",
                log=logging.getLogger("shikigami.look"),
            )
            tools.append("look")
        if recognizer is not None:
            tools += ["remember_face", "forget_face"]
        self._vision_tools = tuple(tools)

    def _wrap_skill(self, tool: DataTool) -> DataTool:
        """A skill call on every level, not only for the LLM: the tools panel (dashboard
        and web page), a face and "Ich schau mal…" while it searches or reads, a nod or a
        head shake after a change in the house, and an event for the day's memory."""
        change = tool.name != "web_search" and not is_read_tool(tool.name)

        async def call(args: dict[str, Any]) -> dict[str, Any]:
            shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
            self.log.info("tool %s(%s)", tool.name, shown)
            self._note_tool_marker(f"{tool.name}({shown})")
            if not change:  # looking something up takes a moment: show it
                await self.hal.expression.emote(
                    "curious" if tool.name == "web_search" else "focused"
                )
            result = await tool.call(args)
            self._note_tool_marker(f"  → {skill_outcome(result)}")
            if tool.name == "web_search":
                await self.bus.publish(
                    "searched", {"query": args.get("query", ""), "ok": bool(result.get("ok"))}
                )
            elif change:
                target = args.get("name") or args.get("area") or args.get("floor") or ""
                payload = {"tool": tool.name, "target": target, "ok": bool(result.get("ok"))}
                if refused := result.get("refused"):
                    payload["refused"] = refused
                await self.bus.publish("home", payload)
                self._play_gesture("nod" if result.get("ok") else "shake", 0.7)
            return result

        return dataclasses.replace(tool, call=call)

    async def vision_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "look":
            if self.looker is None:
                return {"ok": False, "error": "looking is not available"}
            question = str(args.get("question") or "")
            self.log.info("tool look(question=%r)", question)
            self._note_tool_marker(f"look(question={question!r})")
            await self.hal.expression.emote("curious")
            result = await self.looker.look(question)
            await self.bus.publish("looked", {"saw": result.get("saw", result.get("error"))})
            if result.get("ok"):
                return {**result, "say": result["saw"], "run_llm": False}
            return {**result, "run_llm": True}
        person = str(args.get("name") or "").strip()
        if not person:
            return {"ok": False, "error": "no name given"}
        if self.perception is None:
            return {"ok": False, "error": "camera is off"}
        if name == "remember_face":
            self.log.info("tool remember_face(name=%r) — look at the camera", person)
            await self.hal.expression.emote("focused")
            req = await self.perception.enroll(self.cfg.perception.enroll_samples)
            if not req.ok:
                self.log.info("remember_face %r failed: %s", person, req.reason)
                return {"ok": False, "error": req.reason or "no clear face"}
            for emb in req.embeddings:
                self.memory.add_face(person, emb.astype("float32").tobytes())
            self.memory.prune_faces(person, MAX_PER_NAME)
            self.faces.add(person, req.embeddings)
            if req.track_id is not None:
                self.perception.name_track(req.track_id, person)
            await self.bus.publish("face_learned", {"name": person})
            self.log.info("learned face of %s (%d samples)", person, len(req.embeddings))
            return {"ok": True, "name": person}
        if name == "forget_face":
            removed = self.memory.forget_face(person)
            self.faces.forget(person)
            self.perception.forget(person)
            if not removed:
                return {"ok": False, "error": f"no face stored for {person}"}
            await self.bus.publish("face_forgotten", {"name": person})
            self.log.info("forgot face of %s", person)
            return {"ok": True, "name": person}
        return {"ok": False, "error": f"unknown tool {name}"}

    def request_stop(self) -> None:
        self._stop_event.set()

    def toggle_mic_mute(self) -> None:
        if self._ui_state is None:
            return
        muted = not self._ui_state.mic_muted
        self._ui_state.mic_muted = muted
        self.hal.audio.set_muted(muted)
        if self.voice is not None:
            self.voice.set_muted(muted)
        self._set_sim_state(mic="muted" if muted else "idle", mic_level=0.0)
        self.log.info("mic %s", "muted" if muted else "unmuted")

    def _on_mic_level(self, level: float) -> None:
        self._set_sim_state(mic_level=level)

    async def _race_stop(self, coro):
        """Await coro, but return None as soon as the stop event fires (cancelling coro)."""
        task = asyncio.ensure_future(coro)
        stop = asyncio.ensure_future(self._stop_event.wait())
        done, _ = await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
        stop.cancel()
        if task in done:
            return task.result()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return None

    async def stop(self) -> None:
        if self._behaviour_task is not None:
            self._behaviour_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._behaviour_task
        if self._affect_task is not None:
            self._affect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._affect_task
        if self.affect is not None:
            self.affect.save()
        if self.voice is not None:
            await self.voice.stop()
        if self.skills is not None:
            await self.skills.stop()  # SearXNG, the Home Assistant connection
        if self._reflex:
            self._reflex.stop()
        if self._reflex_task:
            self._reflex_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reflex_task
        if self.webcam is not None:
            await self.webcam.stop()
        if self.perception is not None:
            await asyncio.to_thread(self.perception.stop)
        await self.hal.stop()
        self.memory.close()

    def _ui_status(self) -> dict[str, str]:
        """The sim dashboard's status rows (mood/face/motion/...), for the web page."""
        st = self._ui_state
        return {
            "mood": st.mood or "—",
            "activity": (self.behaviour.activity.replace("_", " ") if self.behaviour else "—"),
            "face": self.hal.expression.current_emotion or "—",
            "motion": st.last_motion or "—",
            "status": st.status or "—",
            "heard": (st.last_heard or "—")[:48],
            "latency": (st.last_latency or "—")[:48],
            "mic": "muted" if st.mic_muted else (st.mic or "—"),
        }

    def _state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "backend": self.hal.backend,
            "mood": self.memory.get_mood(),
            "moving": self.hal.motion.moving,
        }
        if self._ui_state is not None:
            state["last_motion"] = self._ui_state.last_motion
        # The only vision fact the LLM gets; the prompt forbids claiming more.
        perception = self.perception
        latest = perception.latest() if perception is not None else None
        now = time.monotonic()
        state["in_view"] = describe_view(latest, now, camera_on=perception is not None)
        if names := known_in_view(latest, now):
            state["people_in_view"] = names
        power = getattr(self.hal, "power", None)
        if power is not None and (reason := power.refuse_reason()):
            state["power"] = reason
        return state

    def _memory_person(self, person: str | None) -> str | None:
        """Who a remembered fact belongs to: the named person, else the one known face in view."""
        person = (person or "").strip()
        if person.lower() in {HOUSEHOLD, "alle", "everyone", "general"}:
            return None
        if person:
            return person
        perception = self.perception
        names = known_in_view(
            perception.latest() if perception is not None else None, time.monotonic()
        )
        return names[0] if len(names) == 1 else None

    def _set_sim_state(self, **kw: Any) -> None:
        if self._ui_state is not None:
            for key, value in kw.items():
                setattr(self._ui_state, key, value)

    def _note_tool(self, action: Action) -> None:
        line = format_tool_call(action)
        self.log.info("tool %s", line)
        if self._ui_state is not None:
            self._ui_state.append_tool(line)

    def _note_tool_marker(self, line: str) -> None:
        if self._ui_state is not None:
            self._ui_state.append_tool(line)

    async def _on_voice_heard(self, text: str) -> None:
        self._last_heard = text
        heard = text if len(text) <= 48 else text[:47] + "…"
        self._note_tool_marker(f"── turn · {heard} ──")
        await self.bus.publish("heard", {"text": text})

    async def _submit_text(self, text: str) -> None:
        try:
            await self.handle_text(text)
        except Exception as exc:
            self.log.exception("dashboard turn failed: %s", exc)

    async def handle_text(self, text: str) -> None:
        async with self._turn_lock:
            await self._handle_text_locked(text)

    async def _handle_text_locked(self, text: str) -> None:
        self._last_heard = text
        self._set_sim_state(last_heard=text, status="thinking")
        heard = text if len(text) <= 48 else text[:47] + "…"
        self._note_tool_marker(f"── turn · {heard} ──")
        await self.bus.publish("heard", {"text": text})
        if self.voice is None:
            self._set_sim_state(status="idle")
            return
        await self.voice.submit_text(text)
        self._set_sim_state(status="idle", last_latency=self.voice.last_summary)

    async def execute(self, action, tracker: LatencyTracker | None = None) -> None:
        tracker = tracker or LatencyTracker(self.log)
        if isinstance(action, MoveAction):
            with tracker.stage("exec:move"):
                await self._exec_move(action)
        elif isinstance(action, SayAction):
            self.log.info("say: %s", action.text)
        elif isinstance(action, EmoteAction):
            with tracker.stage("exec:emote"):
                await self.hal.expression.emote(action.name)
            self._start_gesture(action.name)
            if self.affect is not None:
                self.affect.on_emote(action.name)
        elif isinstance(action, GestureAction):
            self._play_gesture(action.name, action.intensity)
        elif isinstance(action, RememberAction):
            with tracker.stage("exec:remember"):
                person = self._memory_person(action.person)
                self.memory.remember(action.key, action.value, person=person, days=action.days)
                self.log.info(
                    "remembered %s=%s (%s)", action.key, action.value, person or HOUSEHOLD
                )
        elif isinstance(action, IdleAction):
            with tracker.stage("exec:idle"):
                await asyncio.sleep(min(action.seconds, 30.0))
        elif isinstance(action, QuietAction):
            if self.attention is not None:
                self.attention.set_quiet(action.minutes)
            if self.affect is not None and action.minutes != 0:
                self.affect.on_told_quiet()
        elif isinstance(action, SleepAction):
            self._start_sleep()
        else:
            assert_never(action)

    def _watch_power(self) -> None:
        """Brownout guard events (guard thread) -> a spoken line, and bed when nearly empty."""
        power = getattr(self.hal, "power", None)
        if power is None:
            return
        loop = asyncio.get_running_loop()
        power.on_dip = lambda: loop.call_soon_threadsafe(self._on_power_dip)
        power.on_critical = lambda v: loop.call_soon_threadsafe(self._on_battery_critical, v)

    def _on_power_dip(self) -> None:
        now = time.monotonic()
        if now - self._last_power_note < _POWER_NOTE_GAP_S:
            return
        self._last_power_note = now
        self._say_soon(
            "Your power just dipped too low, so you stopped moving to stay safe. "
            "Say in one short sentence that your battery is weak and you need a short break.",
            empty=False,
        )

    def _on_battery_critical(self, volts: float) -> None:
        self._say_soon(
            f"Your battery is almost empty ({volts:.1f} V). Say in one short sentence "
            "that you have to lie down and switch off now, and ask to be charged.",
            empty=True,
        )
        self._start_sleep(check_words=False)

    def _say_soon(self, note: str, *, empty: bool) -> None:
        """A battery warning: the stored line (works offline), else the LLM says it."""

        async def say() -> None:
            if self.sounds is not None and await self.sounds.battery(empty):
                return
            if self.voice is not None:
                await self.voice.notice(note)

        task = asyncio.create_task(say(), name="power-note")
        self._notes.add(task)
        task.add_done_callback(self._notes.discard)

    def _on_voice_trouble(self, kind: str) -> None:
        """Speech without a transcript, or no network: say so (stored lines, offline)."""
        if self.sounds is None:
            return
        task = asyncio.create_task(self.sounds.on_trouble(kind), name=f"trouble-{kind}")
        self._notes.add(task)
        task.add_done_callback(self._notes.discard)

    def _start_sleep(self, *, check_words: bool = True) -> None:
        """Rest and power off. Voice needs the human's words; the web button doesn't."""
        if check_words and not BEDTIME_WORDS.search(self._last_heard):
            self.log.warning(
                "sleep ignored: last words %r say nothing about sleeping", self._last_heard
            )
            return
        if self._sleep_task is not None and not self._sleep_task.done():
            return
        self._sleep_task = asyncio.create_task(self._go_to_sleep(), name="sleep")

    async def _go_to_sleep(self) -> None:
        await asyncio.sleep(_SLEEP_START_DELAY_S)
        deadline = time.monotonic() + _SLEEP_SPEECH_WAIT_S
        while self.voice is not None and self.voice.bot_speaking and time.monotonic() < deadline:
            await asyncio.sleep(0.2)
        if self.sounds is not None:
            await self.sounds.say("yawn", force=True)
        motion = self.hal.motion
        try:
            async with self._body_lock:
                await motion.rest()
            self._posture = "lie"
        except Exception as exc:
            self.log.warning("bedtime rest failed: %s", exc)
        if not self.cfg.power.allow_shutdown:
            self.log.info("bedtime: body resting; power.allow_shutdown is off, staying on")
            self._wake_body()
            return
        if self.sounds is not None and (line := await self.sounds.goodnight()):
            await asyncio.sleep(line.secs + 0.5)  # let it finish before the power goes
        self.log.warning("bedtime: shutting the machine down")
        try:
            proc = await asyncio.create_subprocess_exec(
                "sudo",
                "-n",
                "/usr/sbin/shutdown",
                "-h",
                "now",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _out, err = await proc.communicate()
        except OSError as exc:
            self.log.error("bedtime: shutdown failed to start: %s", exc)
            self._wake_body()
            return
        if proc.returncode != 0:
            self._wake_body()
            self.log.error(
                "bedtime: shutdown refused (%s): %s — run `make setup-pi` for the sudoers rule",
                proc.returncode,
                err.decode(errors="replace").strip(),
            )

    def _wake_body(self) -> None:
        self.hal.motion.wake()

    def _start_gesture(self, emote: str) -> None:
        """Play the face's body gesture in the background, only while the body is idle."""
        name = emote.lower().strip()
        steps = EMOTE_GESTURES.get(name)
        body = BODY_GESTURES.get(name)
        if (
            not (steps or body)
            or not self.cfg.reflexes.emote_gestures
            or self._posture != "stand"
            or self.hal.motion.moving
            or self._body_lock.locked()
        ):
            return
        now = time.monotonic()
        if self._last_gesture is not None:
            last_name, last_at = self._last_gesture
            if last_name == name or now - last_at < self.cfg.reflexes.gesture_cooldown_s:
                return
        gesture = getattr(self.hal.motion, "gesture", None)
        if body is not None and gesture is not None and gesture(body):
            self._last_gesture = (name, now)
            self.log.info("gesture %s (%s)", body, name)
            return
        if not steps:
            return
        self._last_gesture = (name, now)
        task = asyncio.create_task(self._run_gesture(steps), name=f"gesture-{emote}")
        self._gestures.add(task)
        task.add_done_callback(self._gestures.discard)

    def _play_gesture(self, name: str, intensity: float) -> bool:
        """The LLM's own gesture (nod, tilt, ...): on the body controller only, while
        standing still. No cooldown, but the face's gesture right after is skipped."""
        if (
            name not in LLM_GESTURES
            or not self.cfg.reflexes.emote_gestures
            or self._posture != "stand"
            or self.hal.motion.moving
            or self._body_lock.locked()
        ):
            self.log.info("no gesture %s: not standing still", name)
            return False
        gesture = getattr(self.hal.motion, "gesture", None)
        if gesture is None or not gesture(name, max(0.3, min(1.5, intensity))):
            self.log.info("no gesture %s: body controller not running", name)
            return False
        self._last_gesture = (name, time.monotonic())
        self.log.info("gesture %s (asked, %.1f)", name, intensity)
        return True

    async def _run_gesture(self, steps: tuple[str, ...]) -> None:
        motion = self.hal.motion
        try:
            async with self._body_lock:
                for step in steps:
                    if step == "stand":
                        await motion.stand()
                    elif step == "settle":
                        settle = getattr(motion, "settle", None)
                        await (settle() if settle is not None else motion.stand())
                    else:
                        await motion.play_action(step)
        except Exception as exc:
            self.log.warning("gesture %s failed: %s", "/".join(steps), exc)

    async def _exec_move(self, action: MoveAction) -> None:
        # A gesture in flight finishes first; it is short and ends standing.
        async with self._body_lock:
            await self._exec_move_locked(action)
        if action.motion in ("sit", "lie"):
            self._posture = action.motion
        elif action.motion != "look_at":
            self._posture = "stand"

    async def _exec_move_locked(self, action: MoveAction) -> None:
        motion = self.hal.motion
        duration_s = _duration_for_move(action, motion)
        match action.motion:
            case "walk" | "forward" | "backward":
                direction = (
                    "backward"
                    if action.motion == "backward" or action.direction in ("back", "backward")
                    else "forward"
                )
                await motion.walk(direction, action.speed, duration_s)
            case "turn" | "turn_left" | "turn_right":
                direction = (
                    "left"
                    if action.motion == "turn_left"
                    else "right"
                    if action.motion == "turn_right"
                    else action.direction
                )
                await motion.turn(direction, action.angle_deg, action.speed, duration_s)
            case "sit":
                await motion.sit()
            case "stand":
                await motion.stand()
            case "lie":
                await motion.lie()
            case "wag":
                await motion.wag(duration_s)
            case "look_at":
                await motion.look_at(0.0, 0.0)
            case "stop":
                await motion.stop()
            case other:
                await motion.play_action(other)

    async def run(self) -> None:
        listening = self.voice is not None and self.voice.listening
        if self.cfg.sim.input == "mic" and not listening:
            self.log.warning("sim.input=mic but the voice pipeline is not listening — text input")
            print("shikigami — type a line + Enter (Ctrl-D to quit, Quit/Esc in the dashboard).")
        elif listening:
            print(
                "shikigami — listening (Ctrl-C to quit). "
                "Mute with the dashboard button or Ctrl+M. Type in the chat field or here."
            )
        else:
            print("shikigami — type a line + Enter (Ctrl-D to quit, Quit/Esc in the dashboard).")
            print("note: you can also type in the dashboard chat field (Enter submits).")
        await self._run_text()

    async def _run_text(self) -> None:
        try:
            lines = StdinLines(sys.stdin.fileno())
        except (OSError, ValueError):
            # Under systemd stdin is /dev/null, which epoll refuses.
            self.log.info("no interactive stdin (running as a service?) — typed input off")
            await self._stop_event.wait()
            return
        print("you> ", end="", flush=True)
        try:
            while True:
                try:
                    line = await self._race_stop(lines.__anext__())
                except StopAsyncIteration:
                    break
                if line is None:
                    break
                if line.strip():
                    await self.handle_text(line.strip())
                    print("you> ", end="", flush=True)
        finally:
            lines.close()
