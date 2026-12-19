"""Pipecat voice session: mic or text in, body tools and speech out."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import aiohttp
from openai import BadRequestError, DefaultAsyncHttpxClient
from openai import Timeout as OpenAITimeout
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService, ElevenLabsSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OPENAI_SAMPLE_RATE
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_start.transcription_user_turn_start_strategy import (
    TranscriptionUserTurnStartStrategy,
)
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.errors import ErrorCategory
from pipecat.workers.runner import WorkerRunner

from ..brain.actions import Action, SayAction
from ..brain.agent import Brain
from ..brain.prompts import format_earlier_turns
from ..config import REPO_ROOT, Config
from ..memory.store import MemoryStore
from .barge_in import MotionAwareVADUserTurnStartStrategy
from .chime import ready_chime
from .mute import ManualMuteStrategy, MicMute
from .openai_compat_tts import FreeTextVoiceOpenAITTSService
from .piper_http import PiperHttpTTSService
from .remote_mic import RemoteMic
from .tools import ToolHooks, build_tool_schemas
from .transport import FakeAudioTransport, SounddeviceTransport
from .turn_audio import TurnAudioRecorder

# Errors that mean "no network" (Wi-Fi gone, DNS, router), not a bad request.
_NETWORK_ERROR = re.compile(
    r"cannot connect|name resolution|name or service not known|nodename nor servname|"
    r"network is unreachable|connection (refused|reset|error)"
    r"|connecterror|connecttimeout|apiconnectionerror|timed out|no route to host",
    re.IGNORECASE,
)
# A tool's follow-up that hasn't started this long after speaking ended: push it.
FOLLOWUP_GRACE_S = 2.0
# A turn this long without a transcript was probably speech that got lost, not a noise.
_UNHEARD_MIN_SECS = 0.8
_OFFLINE_RECENT_S = 30.0


def is_network_error(error: object) -> bool:
    return bool(_NETWORK_ERROR.search(str(error)))


_LANG_ALIASES = {
    "german": "de",
    "deutsch": "de",
    "english": "en",
    "french": "fr",
    "spanish": "es",
    "japanese": "ja",
}


ELEVENLABS_SAMPLE_RATE = 24000
ELEVENLABS_SPEED_MIN = 0.7  # the websocket API rejects speeds outside 0.7..1.2
ELEVENLABS_SPEED_MAX = 1.2

_DIALOGUE_ROLES = frozenset({"user", "assistant", "tool"})


def context_has_dialogue(messages: list) -> bool:
    """True when a message other than system/developer has content.

    Local OpenAI-compatible servers reject system-only requests, and Pipecat
    then marks the LLM service unusable for the rest of the process.
    """
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in _DIALOGUE_ROLES:
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return True
        if message.get("tool_calls"):
            return True
    return False


def context_already_answered(messages: list) -> bool:
    """True when the last message is a finished assistant reply: nothing new to answer.

    A run on such a context is stale (a queued turn that an earlier run already
    answered). Claude rejects it as assistant prefill with a 400.
    """
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        return message.get("role") == "assistant" and not message.get("tool_calls")
    return False


def empty_dialogue_rejection(exception: BaseException) -> bool:
    """The 400 from a completion that had no user, assistant, or tool content."""
    text = str(exception)
    return "non-system message" in text and "content" in text


def stt_language(name: str) -> Language:
    key = name.strip().lower().replace("_", "-")
    key = _LANG_ALIASES.get(key, key)
    if not key:
        return Language.EN
    try:
        return Language(key)
    except ValueError:
        short = key.split("-", 1)[0]
        try:
            return Language(short)
        except ValueError:
            return Language.EN


class SituationProcessor(FrameProcessor):
    """Refresh the system message on the context the LLM is about to see.

    ``on_user_turn_stopped`` fires after that context has already been pushed,
    so the refresh has to happen on the frame itself.
    """

    def __init__(self, session: VoiceSession, **kwargs) -> None:
        super().__init__(**kwargs)
        self._session = session

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self._session.prepare_context(frame.context)
            if not context_has_dialogue(frame.context.messages):
                roles = [
                    message.get("role", "?")
                    for message in frame.context.messages
                    if isinstance(message, dict)
                ]
                self._session.drop_undialogued_turn(roles)
                return
            if context_already_answered(frame.context.messages):
                self._session.drop_answered_turn()
                return
        await self.push_frame(frame, direction)


class TurnGate(FrameProcessor):
    """Run one LLM context at a time so a typed turn cannot overlap a spoken one.

    An interruption drops the waiting contexts: the utterance that cut in
    resends the conversation with its own words added.
    """

    def __init__(self, session: VoiceSession, **kwargs) -> None:
        super().__init__(**kwargs)
        self._session = session
        self._queue: asyncio.Queue[LLMContextFrame] = asyncio.Queue()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            self._queue.put_nowait(frame)
            return
        if isinstance(frame, InterruptionFrame):
            while not self._queue.empty():
                self._queue.get_nowait()
                self._queue.task_done()
        await self.push_frame(frame, direction)

    async def pump(self) -> None:
        while True:
            frame = await self._queue.get()
            # Turns that queued up while busy share one context: a single run answers them all.
            while not self._queue.empty():
                frame = self._queue.get_nowait()
                self._queue.task_done()
            try:
                self._session.mark_busy()
                await self.push_frame(frame)
                await self._session.wait_idle()
            finally:
                self._queue.task_done()


class SpeakVisualProcessor(FrameProcessor):
    """Drive ``expression.speak_visual`` from the output transport's speaking frames."""

    def __init__(self, session: VoiceSession, expression, **kwargs) -> None:
        super().__init__(**kwargs)
        self._session = session
        self._expression = expression
        self._on = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._session.note_bot_started()
            if not self._on:
                self._on = True
                await self._expression.speak_visual(True)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._session.note_bot_stopped()
            if self._on:
                self._on = False
                await self._expression.speak_visual(False)
        await self.push_frame(frame, direction)


class LlmTurnProcessor(FrameProcessor):
    def __init__(self, session: VoiceSession, **kwargs) -> None:
        super().__init__(**kwargs)
        self._session = session

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            # The interruption flushes this processor's queue, and with it the
            # LLMFullResponseEndFrame of the response it cancelled.
            self._session.note_interrupted()
        elif direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMFullResponseStartFrame):
                self._session.note_llm_started()
            elif isinstance(frame, LLMTextFrame):
                self._session.append_reply_text(frame.text)
            elif isinstance(frame, LLMFullResponseEndFrame):
                self._session.note_llm_finished()
        await self.push_frame(frame, direction)


def _http_client(timeout_s: float) -> DefaultAsyncHttpxClient:
    """OpenAI 3.x needs its own ``Timeout``: an ``httpx.Timeout`` fails mid-request."""
    return DefaultAsyncHttpxClient(timeout=OpenAITimeout(timeout_s))


def stt_keyterms(configured: list[str], names: list[str]) -> list[str]:
    """Words the recognizer should favour: the configured ones plus the learned faces'
    names (so "Ella" isn't heard as "Elle"), each once, configured first."""
    out: list[str] = []
    for word in [*configured, *names]:
        word = word.strip()
        if word and word.lower() not in {w.lower() for w in out}:
            out.append(word)
    return out


def build_stt(
    cfg: Config,
    session: aiohttp.ClientSession | None = None,
    names: list[str] | None = None,
) -> FrameProcessor:
    """Speech-to-text for the mic: OpenAI-compatible upload, or ElevenLabs Scribe.

    ElevenLabs streams (realtime websocket) or, with ``stt.streaming: false``, uploads
    each turn when it ends; that needs ``session``.
    """
    stt = cfg.stt
    if stt.provider == "elevenlabs":
        if not stt.api_key:
            raise ValueError("stt.provider=elevenlabs needs ELEVENLABS_API_KEY (or STT_API_KEY)")
        language = stt_language(stt.language).value if stt.language else None
        keyterms = stt_keyterms(list(stt.keyterms), names or []) or None
        if not stt.streaming:
            if session is None:
                raise ValueError("stt.streaming=false needs an aiohttp session")
            return ElevenLabsSTTService(
                api_key=stt.api_key,
                aiohttp_session=session,
                base_url=stt.base_url or "https://api.elevenlabs.io",
                settings=ElevenLabsSTTService.Settings(
                    model=stt.model, language=language, keyterms=keyterms
                ),
            )
        # Manual commit: Silero/Smart Turn end the turn, Scribe transcribes as audio streams.
        return ElevenLabsRealtimeSTTService(
            api_key=stt.api_key,
            base_url=stt.base_url or "api.elevenlabs.io",
            settings=ElevenLabsRealtimeSTTService.Settings(
                model=stt.model, language=language, keyterms=keyterms
            ),
        )
    return OpenAISTTService(
        api_key=stt.api_key or "not-needed",
        base_url=stt.base_url or None,
        http_client=_http_client(stt.timeout_s),
        ttfs_p99_latency=stt.timeout_s,
        settings=OpenAISTTService.Settings(
            model=stt.model,
            language=stt_language(stt.language),
        ),
    )


def build_tts(
    cfg: Config,
    *,
    session: aiohttp.ClientSession | None,
) -> TTSService | None:
    if not cfg.tts.enabled:
        return None
    provider = cfg.tts.provider
    match provider:
        case "none":
            return None
        case "piper":
            raise RuntimeError(
                "tts.provider=piper would import in-process Piper (GPL-3.0). "
                "Use piper-http and start the server with `make setup-piper`."
            )
        case "piper-http":
            if session is None:
                raise RuntimeError("piper-http needs an aiohttp session")
            return PiperHttpTTSService(
                base_url=cfg.tts.base_url,
                aiohttp_session=session,
                timeout_s=cfg.tts.timeout_s,
            )
        case "openai":
            return FreeTextVoiceOpenAITTSService(
                api_key=cfg.tts.api_key or "not-needed",
                base_url=cfg.tts.base_url or None,
                http_client=_http_client(cfg.tts.timeout_s),
                sample_rate=OPENAI_SAMPLE_RATE,
                settings=FreeTextVoiceOpenAITTSService.Settings(
                    model=cfg.tts.model,
                    voice=cfg.tts.voice,
                    instructions=cfg.tts.instructions or None,
                    speed=cfg.tts.speed,
                ),
            )
        case "elevenlabs":
            if not cfg.tts.api_key:
                raise RuntimeError("tts.provider=elevenlabs needs ELEVENLABS_API_KEY")
            # Websocket stream stays open across sentences: no per-sentence handshake.
            speed = None
            if cfg.tts.speed is not None:
                speed = min(max(cfg.tts.speed, ELEVENLABS_SPEED_MIN), ELEVENLABS_SPEED_MAX)
            return ElevenLabsTTSService(
                api_key=cfg.tts.api_key,
                url=cfg.tts.base_url or "wss://api.elevenlabs.io",
                sample_rate=ELEVENLABS_SAMPLE_RATE,
                settings=ElevenLabsTTSService.Settings(
                    model=cfg.tts.model,
                    voice=cfg.tts.voice,
                    language=stt_language(cfg.stt.language) if cfg.stt.language else None,
                    speed=speed,
                    stability=cfg.tts.stability,
                    similarity_boost=cfg.tts.similarity_boost,
                ),
            )
        case _:
            raise RuntimeError(f"unknown tts.provider {provider!r}")


def _user_params(
    cfg: Config,
    *,
    audio_in: bool,
    mute: MicMute,
    moving: Callable[[], bool],
) -> LLMUserAggregatorParams:
    # Empty strategy lists get defaults that load the Smart Turn ONNX model.
    if audio_in:
        vad = SileroVADAnalyzer(
            params=VADParams(
                confidence=cfg.voice.vad_confidence,
                stop_secs=cfg.voice.vad_stop_secs,
            )
        )
        start = [
            MotionAwareVADUserTurnStartStrategy(
                barge_in=cfg.voice.barge_in,
                interrupt_while_moving=cfg.voice.interrupt_while_moving,
                moving=moving,
            ),
            TranscriptionUserTurnStartStrategy(enable_interruptions=False),
        ]
        if cfg.voice.smart_turn:
            stop = [
                TurnAnalyzerUserTurnStopStrategy(
                    turn_analyzer=LocalSmartTurnAnalyzerV3(
                        params=SmartTurnParams(stop_secs=cfg.sim.vad_silence_s)
                    )
                )
            ]
        else:
            stop = [
                SpeechTimeoutUserTurnStopStrategy(
                    user_speech_timeout=cfg.sim.vad_silence_s,
                    wait_for_transcript=True,
                )
            ]
    else:
        vad = None
        start = [TranscriptionUserTurnStartStrategy()]
        stop = [SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=cfg.sim.vad_silence_s)]
    return LLMUserAggregatorParams(
        vad_analyzer=vad,
        user_mute_strategies=[ManualMuteStrategy(mute)],
        user_turn_strategies=UserTurnStrategies(start=start, stop=stop),
        user_idle_timeout=0,
        user_turn_stop_timeout=cfg.stt.timeout_s,
        empty_user_turn=None,
    )


_BACKGROUND_PREFIX = "[Background update, not said by the user] "


def portable_messages(messages: list) -> list:
    """Rewrite system/developer messages after the first as user messages (Claude rejects them)."""
    out: list = []
    for index, message in enumerate(messages):
        if (
            index > 0
            and isinstance(message, dict)
            and message.get("role") in {"developer", "system"}
        ):
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            message = {"role": "user", "content": f"{_BACKGROUND_PREFIX}{content or ''}"}
        out.append(message)
    return out


class CompatibleLLMService(OpenAILLMService):
    """Chat completions for servers that are not OpenAI's own API."""

    supports_developer_role = False
    response_text = ""  # read by voice.tools to spot tool-only responses

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if isinstance(frame, LLMFullResponseStartFrame):
            self.response_text = ""
        elif isinstance(frame, LLMTextFrame):
            self.response_text += frame.text
        await super().push_frame(frame, direction)

    def build_chat_completion_params(self, params_from_context):
        params = super().build_chat_completion_params(params_from_context)
        messages = params.get("messages")
        if isinstance(messages, list):
            params["messages"] = portable_messages(messages)
        return params

    def _classify_error(self, exception: Exception) -> ErrorCategory | None:
        if isinstance(exception, BadRequestError) and empty_dialogue_rejection(exception):
            return ErrorCategory.APPLICATION
        return super()._classify_error(exception)


class VoiceSession(ToolHooks):
    def __init__(
        self,
        cfg: Config,
        brain: Brain,
        memory: MemoryStore,
        *,
        execute: Callable[[Action], Awaitable[None]],
        expression,
        moving: Callable[[], bool],
        on_level: Callable[[float], None] | None,
        state: Callable[[], dict],
        events: Callable[[], list],
        note_tool_line: Callable[[Action], None],
        on_ui: Callable[..., None] | None = None,
        on_heard: Callable[[str], Awaitable[None]] | None = None,
        on_phase: Callable[[str], None] | None = None,
        vision_tool: Callable[[str, dict], Awaitable[dict]] | None = None,
        vision_tools: tuple[str, ...] = (),
        skill_tools: Sequence[Any] = (),
        log: logging.Logger | None = None,
        transport: BaseTransport | None = None,
        tts_service: TTSService | None = None,
        remote_mic: RemoteMic | None = None,
        on_trouble: Callable[[str], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._remote_mic = remote_mic
        # "not_understood" (speech without a transcript) or "offline" (no network)
        self._on_trouble = on_trouble
        self._turn_t0 = 0.0
        self._network_error_t = float("-inf")
        self._brain = brain
        self._memory = memory
        self._execute_action = execute
        self._expression = expression
        self._moving = moving
        self._on_level = on_level
        self._state = state
        self._events = events
        self._note_tool_line = note_tool_line
        self._on_ui = on_ui
        self._on_heard = on_heard
        self._on_phase = on_phase
        self._earlier = ""  # the conversation before the last restart (system prompt)
        self._phase = "idle"
        self.vision_tool = vision_tool
        self.vision_tools = vision_tools  # empty = all
        self.skill_tools = list(skill_tools)  # web search, Home Assistant (skills/)
        # Deferred skill tools the model loaded with find_tools (kept for the session).
        self._loaded_tools: set[str] = set()
        self._schemas: list[Any] = []  # every tool schema, offered or not
        self._context: LLMContext | None = None
        self._log = log or logging.getLogger("shikigami.voice")
        self._transport_override = transport
        self._tts_override = tts_service
        self._mute = MicMute()
        self._audio_in = cfg.sim.input == "mic" and cfg.stt.enabled
        self.listening = False
        self._idle = asyncio.Event()
        self._idle.set()
        self._tools = 0
        # Counts turns, so a body tool that outlives its turn cannot close the next.
        self._turn = 0
        self._bot_speaking = False
        self._user_speaking = False
        self.last_turn_t = 0.0
        self._user_msgs = 0
        self._nudged_at = -1  # _user_msgs at the last nudge_for_words
        # A tool's run_llm follow-up bypasses the TurnGate, so the turn stays open for it.
        self._followup_pending = False
        self._llm_done = True
        self._reply = ""
        self._input = ""
        self._action_types: list[str] = []
        self._ttfa_t0: float | None = None
        self._ttfa_ms: float | None = None
        self._timeout_task: asyncio.Task | None = None
        # A tool asked for a follow-up (its result must be spoken): if Pipecat keeps it
        # owed (it waits while "the user speaks", and a noise counts), push it ourselves.
        self._followup_task: asyncio.Task | None = None
        self._assistant: Any = None  # the assistant aggregator, to push its context
        self._pump_task: asyncio.Task | None = None
        self._runner_task: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._worker: PipelineWorker | None = None
        self._runner: WorkerRunner | None = None
        self._http: aiohttp.ClientSession | None = None
        self._gate: TurnGate | None = None
        self._llm: CompatibleLLMService | None = None
        self._transport: BaseTransport | None = transport
        self.last_summary = ""

    @property
    def idle(self) -> bool:
        return self._idle.is_set()

    @property
    def tts_enabled(self) -> bool:
        return self._cfg.tts.enabled and self._cfg.tts.provider != "none"

    @property
    def transport(self) -> BaseTransport | None:
        return self._transport

    @property
    def output_rate(self) -> int:
        return int(getattr(self._transport, "output_rate", self._cfg.sim.sample_rate))

    @property
    def user_speaking(self) -> bool:
        return self._user_speaking

    async def play_pcm(self, pcm: bytes) -> bool:
        """A sound that is not speech (mono int16 at ``output_rate``) through the speech
        queue, so the echo guard covers it. False without a speaker."""
        play = getattr(self._transport, "play_pcm", None)
        return bool(play is not None and await play(pcm))

    async def chime(self) -> bool:
        """The "ready" chime on the speaker. False without a speaker."""
        return await self.play_pcm(ready_chime(self.output_rate))

    @property
    def replied(self) -> bool:
        """The model already said something in the current turn."""
        return bool(self._reply.strip())

    def set_muted(self, muted: bool) -> None:
        self._mute.set_muted(muted)

    def _trouble(self, kind: str) -> None:
        if self._on_trouble is not None:
            self._on_trouble(kind)

    def _network_trouble(self) -> None:
        self._network_error_t = time.monotonic()
        self._trouble("offline")

    def note_tool(self, action: Action) -> None:
        self._action_types.append(action.type.value)
        self._note_tool_line(action)

    async def execute(self, action: Action) -> None:
        await self._execute_action(action)

    def nudge_for_words(self) -> bool:
        """A response was only tool calls: run the LLM once more, at most once per user message."""
        if self._nudged_at == self._user_msgs:
            return False
        self._nudged_at = self._user_msgs
        self._log.info("response had only tool calls — asking the model for words")
        self.expect_followup()
        return True

    def _offered_schemas(self, *, rebuild: bool = False) -> list[Any]:
        """Every tool schema but the deferred ones not loaded yet."""
        if rebuild or not self._schemas:
            self._schemas = build_tool_schemas(self)
            self._loaded_tools.clear()
        hidden = {t.name for t in self.skill_tools if t.deferred} - self._loaded_tools
        return [s for s in self._schemas if s.name not in hidden]

    def load_tools(self, args: dict[str, Any]) -> dict[str, Any]:
        """find_tools: add the deferred tools asked for to the context, so the
        follow-up completion can call them (Pipecat registers their handlers)."""
        from ..skills import find_tools

        names = args.get("names") or []
        if isinstance(names, str):
            names = [names]
        query = str(args.get("query") or "")
        deferred = [t for t in self.skill_tools if t.deferred]
        found = find_tools(deferred, list(names), query)
        if not found:
            return {
                "ok": False,
                "error": "no tool matches; use a name from the list",
                "run_llm": True,
            }
        new = [t.name for t in found if t.name not in self._loaded_tools]
        self._loaded_tools.update(t.name for t in found)
        if self._context is not None:
            self._context.set_tools(self._offered_schemas())
        self._log.info("tools loaded: %s", ", ".join(t.name for t in found))
        return {
            "ok": True,
            "loaded": [t.name for t in found],
            "new": new,
            "note": "Call them now if they fit.",
            "run_llm": True,
        }

    def expect_followup(self) -> None:
        self._followup_pending = True
        self._watch_followup()

    def _watch_followup(self) -> None:
        self._stop_followup_watch()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # no event loop (unit tests): nothing to watch
            return
        self._followup_task = loop.create_task(self._followup_watchdog())

    def _stop_followup_watch(self) -> None:
        task = getattr(self, "_followup_task", None)
        if task is not None:
            task.cancel()
        self._followup_task = None

    async def _followup_watchdog(self, after_s: float = FOLLOWUP_GRACE_S) -> None:
        """The follow-up a tool asked for hasn't started: run it (the answer would
        otherwise only come with the user's next sentence)."""
        while True:
            await asyncio.sleep(after_s)
            if not self._followup_pending or self.idle:
                return
            if not self._bot_speaking:
                break  # still speaking the words before the tool: wait for the end
        assistant = getattr(self, "_assistant", None)
        if assistant is None:
            return
        self._log.warning(
            "tool result not answered %.0f s after speaking ended "
            "(Pipecat thinks the user speaks: a noise?) - running the model now",
            after_s,
        )
        await assistant.push_context_frame(FrameDirection.UPSTREAM)

    def tool_enter(self) -> int:
        self._tools += 1
        return self._turn

    def tool_exit(self, turn: int | None = None) -> None:
        if turn is not None and turn != self._turn:
            return
        if self._tools <= 0:
            return
        self._tools -= 1
        self._check_done()

    @property
    def bot_speaking(self) -> bool:
        return self._bot_speaking

    def note_bot_started(self) -> None:
        self._bot_speaking = True
        self._note_ttfa()
        self._ui(status="speaking")

    def note_bot_stopped(self) -> None:
        self._bot_speaking = False
        if self._followup_pending:
            self._watch_followup()  # the grace time counts from the end of speech
        self._ui(status="thinking" if not self.idle else "idle")

    def on_assistant_text(self, text: str) -> None:
        if text.strip():
            self._reply = text.strip()

    def append_reply_text(self, text: str) -> None:
        if text:
            # a second completion (after a tool) starts a new sentence: keep them apart
            if self._reply and self._reply[-1] in ".!?…" and not text[0].isspace():
                text = " " + text
            self._reply += text

    def note_llm_started(self) -> None:
        self._llm_done = False
        self._followup_pending = False
        self._stop_followup_watch()
        self._ui(status="thinking")

    def note_llm_finished(self) -> None:
        self._llm_done = True
        self._check_done()

    def note_interrupted(self) -> None:
        """The user cut in: end the turn. Running body tools no longer hold it."""
        if self.idle:
            return
        self._llm_done = True
        self.finish_turn()

    def prepare_context(self, context: LLMContext) -> None:
        messages = context.messages
        content = self._brain.system_content(self._state(), self._events(), self._earlier)
        if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
            messages[0]["content"] = content
        else:
            messages.insert(0, {"role": "system", "content": content})
        self._user_msgs = sum(
            1 for m in messages if isinstance(m, dict) and m.get("role") == "user"
        )
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") == "user":
                text = message.get("content")
                if isinstance(text, str):
                    self._input = text
                break

    def drop_undialogued_turn(self, roles: list[str]) -> None:
        self._log.warning(
            "not sending this turn to the model (no user text; roles=%s)",
            ",".join(roles) or "none",
        )
        self.finish_turn()

    def drop_answered_turn(self) -> None:
        self._log.info("not sending this turn to the model (already answered)")
        self.finish_turn()

    def mark_busy(self) -> None:
        self._turn += 1
        self._tools = 0
        self._followup_pending = False
        self._bot_speaking = False
        self._llm_done = False
        self._reply = ""
        self._action_types = []
        self._ttfa_t0 = time.perf_counter()
        self._ttfa_ms = None
        self._idle.clear()
        self._ui(status="thinking")
        if self._timeout_task is not None:
            self._timeout_task.cancel()
        self._timeout_task = asyncio.create_task(self._turn_timeout())

    async def wait_idle(self) -> None:
        await self._idle.wait()

    def finish_turn(self) -> None:
        if self._idle.is_set():
            return
        if self._timeout_task is not None:
            self._timeout_task.cancel()
            self._timeout_task = None
        self._bot_speaking = False
        if self._reply.strip():
            self._note_tool_line(SayAction(text=self._reply))
            self._log.info("say: %s", self._reply)
        self._memory.log_event(
            "turn",
            {
                "input": self._input,
                "reply": self._reply,
                "actions": list(self._action_types),
            },
        )
        summary = self._latency_summary()
        self.last_summary = summary
        self._log.info("turn done — %s", summary)
        self._ui(status="idle", last_latency=summary)
        self.last_turn_t = time.monotonic()
        self._idle.set()

    async def start(self) -> None:
        if self._cfg.llm.mock:
            self._log.info("voice: mock LLM, Pipecat pipeline not started")
            return
        try:
            await self._start_pipeline()
        except Exception:
            self.listening = False
            self._log.exception("voice pipeline failed to start; typed text will not reach the LLM")

    async def stop(self) -> None:
        if self._pump_task is not None:
            self._pump_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._pump_task
        if self._runner is not None:
            await self._runner.cancel()
        if self._runner_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._runner_task
        if self._http is not None:
            await self._http.close()
            self._http = None
        self.finish_turn()

    async def submit_text(self, text: str) -> str:
        self._input = text
        if self._cfg.llm.mock or self._worker is None:
            if self._worker is None and not self._cfg.llm.mock:
                self._log.error("voice pipeline is not running")
                return ""
            return await self._mock_turn(text)
        await self.wait_idle()
        self.mark_busy()
        await self._worker.queue_frame(
            LLMMessagesAppendFrame([{"role": "user", "content": text}], run_llm=True)
        )
        await self.wait_idle()
        return self._reply

    @property
    def can_speak_up(self) -> bool:
        return (
            self._worker is not None
            and not self._cfg.llm.mock
            and self.idle
            and not self._bot_speaking
            and not self._user_speaking
        )

    async def notice(self, note: str) -> bool:
        """Start a turn the robot begins itself. Returns False if now is not a good moment."""
        if not self.can_speak_up:
            return False
        assert self._worker is not None
        text = f"(Nobody said this. You noticed it yourself: {note})"
        self._input = text
        self.mark_busy()
        await self._worker.queue_frame(
            LLMMessagesAppendFrame([{"role": "user", "content": text}], run_llm=True)
        )
        return True

    async def _mock_turn(self, text: str) -> str:
        self.mark_busy()
        result = await self._brain.respond(text, self._events(), self._state())
        for action in result.actions:
            self.note_tool(action)
            await self.execute(action)
        self._reply = result.reply
        self.finish_turn()
        return result.reply

    def _load_earlier(self) -> str:
        """The last turns before this start; later ones are in the live context anyway."""
        m = self._cfg.memory
        if m.history_turns <= 0:
            return ""
        since = time.time() - m.history_max_age_h * 3600
        turns = self._memory.recent_turns(m.history_turns, since)
        if turns:
            self._log.info("earlier conversation: %d turns back in the prompt", len(turns))
        return format_earlier_turns(turns)

    async def _start_pipeline(self) -> None:
        self._earlier = self._load_earlier()
        self._http = aiohttp.ClientSession()
        tts = (
            self._tts_override
            if self._tts_override is not None
            else build_tts(self._cfg, session=self._http)
        )
        audio_out = tts is not None
        transport, output_rate = self._open_transport(audio_out)
        self._transport = transport
        stt = self._build_stt() if self._audio_in else None
        llm = CompatibleLLMService(
            api_key=self._cfg.llm.api_key or "not-needed",
            base_url=self._cfg.llm.base_url,
            settings=CompatibleLLMService.Settings(
                model=self._cfg.llm.model,
                temperature=self._cfg.llm.temperature,
                max_tokens=self._cfg.llm.max_tokens,
            ),
        )
        self._llm = llm

        @llm.event_handler("on_error")
        async def on_llm_error(service, error) -> None:
            if is_network_error(error.error):
                self._network_trouble()
            if error.category is ErrorCategory.INVALID_REQUEST:
                self._log.warning("voice LLM request rejected, continuing: %s", error.error)
                await service.set_usable(True)
            self.finish_turn()

        context = LLMContext(
            messages=[
                {
                    "role": "system",
                    "content": self._brain.system_content(
                        self._state(), self._events(), self._earlier
                    ),
                }
            ],
            tools=self._offered_schemas(rebuild=True),
        )
        self._context = context
        pair = LLMContextAggregatorPair(
            context,
            user_params=_user_params(
                self._cfg,
                audio_in=self._audio_in,
                mute=self._mute,
                moving=self._moving,
            ),
        )

        self._assistant = pair.assistant()
        recorder = self._turn_recorder()

        @pair.user().event_handler("on_user_turn_started")
        async def _listening(_aggregator, _strategy) -> None:
            self._user_speaking = True
            self._turn_t0 = time.monotonic()
            if recorder is not None:
                recorder.turn_started()
            if self.idle:
                self._ui(status="listening")

        @pair.user().event_handler("on_user_turn_stopped")
        async def _heard(_aggregator, _strategy, message) -> None:
            self._user_speaking = False
            text = (message.content or "").strip()
            if recorder is not None:
                path = recorder.turn_stopped(text)
                if path is not None:
                    self._log.info("turn audio: %s (%s)", path, recorder.last_levels)
            if text:
                self._log.info("heard: %s", text)
                self._ui(last_heard=text, status="thinking")
                if self._on_heard is not None:
                    await self._on_heard(text)
            else:
                self._log.warning("user turn ended with no transcript")
                if self.idle:  # a noise, not a turn: don't stay "listening" (the body nods)
                    self._ui(status="idle")
                now = time.monotonic()
                if now - self._network_error_t < _OFFLINE_RECENT_S:
                    self._trouble("offline")
                elif now - self._turn_t0 >= _UNHEARD_MIN_SECS:
                    self._trouble("not_understood")

        @pair.assistant().event_handler("on_assistant_turn_stopped")
        async def _on_assistant(_aggregator, message) -> None:
            self.on_assistant_text(message.content or "")

        situation = SituationProcessor(self)
        gate = TurnGate(self)
        self._gate = gate
        llm_turn = LlmTurnProcessor(self)
        speak = SpeakVisualProcessor(self, self._expression)
        processors: list[FrameProcessor] = [transport.input()]
        if recorder is not None:
            processors.append(recorder)
        if stt is not None:
            processors.append(stt)
        processors.append(pair.user())
        processors.append(gate)
        processors.append(situation)
        processors.append(llm)
        processors.append(llm_turn)
        if tts is not None:
            processors.append(tts)
        processors.append(transport.output())
        processors.append(speak)
        processors.append(pair.assistant())

        worker = PipelineWorker(
            Pipeline(processors),
            params=PipelineParams(
                audio_in_sample_rate=self._cfg.sim.sample_rate,
                audio_out_sample_rate=output_rate,
            ),
            enable_rtvi=False,
            idle_timeout_secs=None,
        )
        self._worker = worker

        @worker.event_handler("on_pipeline_started")
        async def _started(_worker, _frame) -> None:
            self._ready.set()

        @worker.event_handler("on_pipeline_error")
        async def _error(_worker, frame) -> None:
            self._log.warning("pipeline error: %s", getattr(frame, "error", frame))
            if is_network_error(getattr(frame, "error", frame)):
                self._network_trouble()
            self.finish_turn()

        runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
        self._runner = runner
        await runner.add_workers(worker)
        self._pump_task = asyncio.create_task(gate.pump(), name="shikigami-turn-gate")
        self._runner_task = asyncio.create_task(runner.run(auto_end=True), name="shikigami-voice")
        await asyncio.wait_for(self._ready.wait(), timeout=self._cfg.llm.timeout_s)
        self.listening = self._audio_in
        self._log.info(
            "voice pipeline up (transport=%s, stt=%s, tts=%s, barge_in=%s, echo_guard=%s)",
            type(transport).__name__,
            "on" if stt is not None else "off",
            self._cfg.tts.provider if tts is not None else "off",
            self._cfg.voice.barge_in,
            getattr(transport, "echo_guard", False),
        )
        if self._audio_in and audio_out and not getattr(transport, "echo_guard", False):
            self._log.warning(
                "echo guard is off: the mic stays open while the speaker plays. "
                "Without headphones the robot will hear and answer itself."
            )

    def _turn_recorder(self) -> TurnAudioRecorder | None:
        folder = self._cfg.voice.turn_audio_dir
        if not folder or not self._audio_in:
            return None
        path = Path(folder)
        return TurnAudioRecorder(path if path.is_absolute() else REPO_ROOT / path)

    def _open_transport(self, audio_out: bool) -> tuple[BaseTransport, int]:
        if self._transport_override is not None:
            rate = getattr(self._transport_override, "output_rate", self._cfg.sim.sample_rate)
            return self._transport_override, int(rate)
        if self._cfg.voice.transport == "fake":
            fake = FakeAudioTransport(output_rate=self._cfg.sim.sample_rate)
            return fake, fake.output_rate

        def open_live(audio_in: bool) -> SounddeviceTransport:
            return SounddeviceTransport(
                mic_device=self._cfg.sim.mic_device,
                speaker_device=self._cfg.sim.speaker_device,
                pipeline_rate=self._cfg.sim.sample_rate,
                gain=self._cfg.sim.mic_gain,
                mute=self._mute,
                on_level=self._on_level,
                audio_in=audio_in,
                audio_out=audio_out,
                log=self._log,
                echo_guard=self._cfg.voice.echo_guard,
                echo_tail_secs=self._cfg.voice.echo_tail_secs,
                speaker_volume=self._cfg.sim.speaker_volume,
                highpass_hz=self._cfg.sim.mic_highpass_hz,
                remote_mic=self._remote_mic,
            )

        try:
            live = open_live(self._audio_in)
            return live, live.output_rate
        except Exception as exc:
            if self._audio_in and audio_out:
                # A missing mic must not take the speaker down with it.
                try:
                    live = open_live(False)
                except Exception:
                    pass
                else:
                    self._log.warning("no usable mic (%s) — speaker only, typed input", exc)
                    self._audio_in = False
                    return live, live.output_rate
            self._log.warning(
                "sounddevice unavailable (%s) — continuing without a mic or speaker",
                exc,
            )
            fake = FakeAudioTransport(output_rate=self._cfg.sim.sample_rate)
            self._audio_in = False
            return fake, fake.output_rate

    def _build_stt(self) -> FrameProcessor:
        try:
            names = self._memory.face_names()
        except Exception:
            names = []
        return build_stt(self._cfg, session=self._http, names=names)

    def _check_done(self) -> None:
        if not self._llm_done or self._tools > 0 or self._followup_pending:
            return
        if self._input.strip() and not self._reply.strip() and not self._action_types:
            self._log.warning(
                "the model said nothing for %r — if this repeats, raise llm.max_tokens",
                self._input,
            )
        self.finish_turn()

    def _ui(self, **fields: object) -> None:
        status = fields.get("status")
        if isinstance(status, str) and status != getattr(self, "_phase", None):
            self._phase = status
            if getattr(self, "_on_phase", None) is not None:
                try:
                    self._on_phase(status)  # the body's conversation posture
                except Exception:
                    self._log.exception("on_phase(%s) failed", status)
        if self._on_ui is not None:
            self._on_ui(**fields)

    def speech_level(self) -> float:
        """Loudness of what the speaker plays right now, 0..1 (0 without a speaker)."""
        speaker = getattr(self._transport, "speaker", None)
        return float(getattr(speaker, "level", 0.0)) if speaker is not None else 0.0

    def _note_ttfa(self) -> None:
        if self._ttfa_t0 is None or self._ttfa_ms is not None:
            return
        self._ttfa_ms = (time.perf_counter() - self._ttfa_t0) * 1000
        self._log.info("ttfa %.0f ms", self._ttfa_ms)
        self._ttfa_t0 = None

    def _latency_summary(self) -> str:
        if self._ttfa_ms is None:
            return "ttfa=n/a"
        return f"ttfa={self._ttfa_ms:.0f}ms"

    async def _turn_timeout(self) -> None:
        try:
            await asyncio.sleep(self._cfg.llm.timeout_s + self._cfg.tts.timeout_s)
        except asyncio.CancelledError:
            return
        self._log.warning(
            "voice turn timed out after %.0fs",
            self._cfg.llm.timeout_s + self._cfg.tts.timeout_s,
        )
        self.finish_turn()
