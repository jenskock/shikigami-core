"""Structured actions the LLM can request via tool/function calling, and their parsing."""

from __future__ import annotations

import json
from enum import StrEnum
from types import SimpleNamespace
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, Field, TypeAdapter


class _ToolFunction(Protocol):
    name: str
    arguments: str | dict[str, Any]


class _ToolCall(Protocol):
    function: _ToolFunction


class ChatMessage(Protocol):
    tool_calls: list[_ToolCall] | None
    content: str | None


class ActionType(StrEnum):
    MOVE = "move"
    SAY = "say"
    EMOTE = "emote"
    GESTURE = "gesture"
    REMEMBER = "remember"
    IDLE = "idle"
    QUIET = "quiet"
    SLEEP = "sleep"


class MoveAction(BaseModel):
    type: Literal[ActionType.MOVE] = ActionType.MOVE
    motion: str = "walk"  # walk|turn|sit|stand|lie|wag|look_at|stop|dance|wave|…
    direction: str = "forward"  # forward|back|left|right
    speed: float = 1.0
    duration_s: float | None = None
    steps: int | None = None  # gait cycles for walk/turn (e.g. "3 Schritte" → 3)
    angle_deg: float | None = None


class SayAction(BaseModel):
    type: Literal[ActionType.SAY] = ActionType.SAY
    text: str


class EmoteAction(BaseModel):
    type: Literal[ActionType.EMOTE] = ActionType.EMOTE
    name: str = "neutral"


# Conversational body gestures the LLM may pick (hal/picrawler/body.py GESTURES).
# flinch and droop stay tied to the scared / sad faces.
LLM_GESTURES = ("nod", "double_nod", "shake", "tilt", "perk", "nuzzle")


class GestureAction(BaseModel):
    type: Literal[ActionType.GESTURE] = ActionType.GESTURE
    name: str = "nod"
    intensity: float = 1.0  # 0.3 subtle .. 1.5 big


class RememberAction(BaseModel):
    type: Literal[ActionType.REMEMBER] = ActionType.REMEMBER
    key: str
    value: str
    person: str | None = None  # None = the one known person in view, else general
    days: float | None = None  # short-lived: forgotten after this many days


class IdleAction(BaseModel):
    type: Literal[ActionType.IDLE] = ActionType.IDLE
    seconds: float = 5.0


class QuietAction(BaseModel):
    type: Literal[ActionType.QUIET] = ActionType.QUIET
    minutes: float | None = None  # None = default; 0 = may speak up again


class SleepAction(BaseModel):
    """Lie down, let the servos go limp and power the robot off (guarded in the app)."""

    type: Literal[ActionType.SLEEP] = ActionType.SLEEP


Action = Annotated[
    MoveAction
    | SayAction
    | EmoteAction
    | GestureAction
    | RememberAction
    | IdleAction
    | QuietAction
    | SleepAction,
    Field(discriminator="type"),
]
ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)

TOOL_NAMES = {a.value for a in ActionType}
HOUSEHOLD = "household"  # remember(person=...) for facts that belong to no one person

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "move",
            "description": (
                "Actually move the robot body. Required whenever the human asks "
                "for a physical action (walk/laufen, turn/drehen, dance/tanzen, "
                "sit, stand, wave, …). Speech alone does nothing — call this tool."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "motion": {
                        "type": "string",
                        "enum": [
                            "walk",
                            "turn",
                            "sit",
                            "stand",
                            "lie",
                            "wag",
                            "look_at",
                            "stop",
                            "dance",
                            "wave",
                            "push_up",
                            "forward",
                            "backward",
                            "turn_left",
                            "turn_right",
                        ],
                        "description": (
                            "Body verb. Use dance for tanzen/dance (never walk). "
                            "Use walk/forward/backward for walking. "
                            "Use turn_left/turn_right or turn+direction for turning."
                        ),
                    },
                    "direction": {"type": "string", "enum": ["forward", "back", "left", "right"]},
                    "speed": {"type": "number", "minimum": 0, "maximum": 1},
                    "duration_s": {
                        "type": "number",
                        "minimum": 0,
                        "description": "Optional seconds. Prefer steps for counted strides.",
                    },
                    "steps": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Gait cycles for walk/turn. '3 Schritte' / 'three steps' → steps=3."
                        ),
                    },
                    "angle_deg": {"type": "number"},
                },
                "required": ["motion"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emote",
            "description": (
                "Set the face. Pick the one that fits this exact moment, not a favourite. "
                "neutral: plain facts, listening, nothing special. happy: really pleased, "
                "praised, greeted. love: affection, being petted, thanked. curious: a "
                "question, something new, being asked to look. surprised: unexpected news. "
                "scared: danger, being startled or asked to be scared. sad: bad news, "
                "sorry, left alone. angry: told off, annoyed, playfully grumpy. sleepy: "
                "tired, bedtime, lying down. confused: did not understand. focused: "
                "concentrating on a task, walking, counting. mischievous: joking, teasing, "
                "tricks, dancing. Defaults to neutral."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "enum": [
                            "neutral",
                            "happy",
                            "sad",
                            "angry",
                            "surprised",
                            "sleepy",
                            "curious",
                            "love",
                            "confused",
                            "scared",
                            "focused",
                            "mischievous",
                        ],
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gesture",
            "description": (
                "A small body gesture while you talk, like a person's head: nod when you "
                "agree or say yes, double_nod for an eager yes, shake for no or "
                "disagreeing (not angry), tilt when puzzled or wondering, perk when "
                "something catches your interest, nuzzle for affection. Optional: at most "
                "one per turn, only when it fits; most turns need none."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": list(LLM_GESTURES)},
                    "intensity": {
                        "type": "number",
                        "minimum": 0.3,
                        "maximum": 1.5,
                        "description": "0.5 subtle, 1 normal, 1.5 big. Default 1.",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": (
                "Store something worth knowing later in long-term memory: likes, family, "
                "friends, pets, hobbies, school, plans, what happened. Same key again "
                "updates the fact. Things that pass (a cough, a cold, an exam on Friday, "
                "a trip next week) with days, so you can ask about them later."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "Short topic, e.g. lieblingsfarbe, haustier, geburtstag.",
                    },
                    "value": {
                        "type": "string",
                        "description": "The fact in a few words, e.g. 'Türkis und Blau'.",
                    },
                    "person": {
                        "type": "string",
                        "description": (
                            "Name of the person it is about. Leave it out to attach it to "
                            "the one person you recognize in view right now. "
                            f"'{HOUSEHOLD}' for things about the home, pets or everyone."
                        ),
                    },
                    "days": {
                        "type": "number",
                        "description": (
                            "Only for things that pass: forget it after this many days "
                            "(cough: 7, exam on Friday: until the day after)."
                        ),
                    },
                },
                "required": ["key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "idle",
            "description": "Do nothing for a while (breathe/idle animation).",
            "parameters": {
                "type": "object",
                "properties": {"seconds": {"type": "number", "minimum": 0}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "quiet",
            "description": (
                "Stop speaking up on your own (greetings, questions) for a while, when "
                'the human asks you to be quiet ("sei mal still", "lass mich in Ruhe"). '
                "minutes=0 when they say you may talk again. You still answer when spoken to."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "minutes": {
                        "type": "number",
                        "minimum": 0,
                        "description": "How long. Omit for the default; 0 = talk again.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sleep",
            "description": (
                "Go to sleep: your body rests and you switch yourself off. Call it when "
                "the human tells you to go to sleep or switch off, in any wording, e.g. "
                '"Zeit zu schlafen", "geh ins Bett", "schalt dich aus", "fahr runter", '
                '"gute Nacht, Kogane", "mach Feierabend". Never when they only talk about '
                "sleep, say they are tired themselves, or want you quiet (that is quiet). "
                "Say a short good night first."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def parse_tool_call(name: str, arguments: str | dict[str, Any]) -> Action:
    """Parse one tool call (name + JSON arguments) into a validated Action."""
    if name not in TOOL_NAMES:
        raise ValueError(f"unknown tool {name!r}; expected one of {sorted(TOOL_NAMES)}")
    args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
    if not isinstance(args, dict):
        raise ValueError(f"tool arguments for {name!r} must be an object, got {type(args)}")
    return ACTION_ADAPTER.validate_python({"type": name, **args})


def format_tool_call(action: Action, *, max_text: int = 80) -> str:
    """Human-readable `name(arg=…)` line for logs / dashboard transparency."""
    data = action.model_dump(exclude={"type"}, exclude_none=True)
    parts: list[str] = []
    for key, value in data.items():
        if isinstance(value, str):
            text = value if len(value) <= max_text else value[: max_text - 1] + "…"
            parts.append(f"{key}={text!r}")
        else:
            parts.append(f"{key}={value!r}")
    return f"{action.type.value}({', '.join(parts)})"


def parse_message(message: ChatMessage) -> list[Action]:
    """Parse a chat-completion message (object with .tool_calls / .content) into actions.

    Plain text content with no tool calls becomes a single SayAction.
    """
    actions: list[Action] = []
    for tc in message.tool_calls or []:
        actions.append(parse_tool_call(tc.function.name, tc.function.arguments))
    if not actions:
        content = (message.content or "").strip()
        if content:
            actions.append(SayAction(text=content))
    return actions


def fake_message(tool_calls: list[tuple[str, dict[str, Any]]], content: str = "") -> ChatMessage:
    """Build a SimpleNamespace shaped like a chat completion message (tests/mock)."""
    return SimpleNamespace(
        tool_calls=[
            SimpleNamespace(function=SimpleNamespace(name=n, arguments=json.dumps(a)))
            for n, a in tool_calls
        ],
        content=content,
    )
