"""look(): one camera snapshot -> a cloud vision model -> the robot's spoken answer.

The voice LLM calls ``look`` when it is asked what it sees. The vision model answers
the question directly in the robot's voice, and the tool handler speaks that answer
itself. There is no second voice-LLM completion to retell it: in tests that second
completion often emitted only an emote and stayed silent, and it cost another round
trip. The answer also goes into the tool result, so the conversation knows what was
seen. Same code on Mac and Pi: the snapshot is the camera's ``main`` frame.
"""

from __future__ import annotations

import base64
import logging
import re
import time
from pathlib import Path
from typing import Any

VISION_PROMPT = """You are a small robot, and the image is what you see with your own \
eyes right now. Answer the human out loud about it.

You live on the floor, so you see the world from low down: tables, chairs and people \
tower over you, and that is just how you see things. It is your view, not a photo.

Seeing rules:
- Only what is clearly visible. If something is unclear or too small, say so simply \
instead of guessing.
- Do not guess anyone's identity, age, mood, health or private details.
- {names}

Speaking rules:
- {persona}
- Talk to the human directly ("du"); the person talking to you is usually the \
closest face.
- Say what you see in the first person ("Ich sehe…", "Vor mir…"). Never talk about \
an image, picture, photo, camera, angle, perspective or "from below", and never \
describe yourself or the scene from the outside: you are not looking at a picture, \
you are looking around.
- One or two short, simple sentences, the most important thing first. Plain spoken \
words only: no lists, no markdown, no emoji, no stage directions.
"""

CAMERA_PROMPT = """The image is a live snapshot from the house's "{camera}" camera, \
a fixed camera at that place. You are a small robot in the house who just looked \
through it. Answer the human out loud.

Seeing rules:
- Only what is clearly visible right now: cars, people, animals, parcels, open or \
closed things, weather, light. If it's dark, blurry or empty, say so simply.
- Do not guess anyone's identity, age, mood, health or private details. Never \
name anyone.

Speaking rules:
- {persona}
- Talk to the human directly ("du"). Start with the place ("Am Parkplatz…", \
"Im Garten…"); you may say "die Kamera" when it helps.
- One or two short, simple sentences, the most important thing first. Plain spoken \
words only: no lists, no markdown, no emoji, no stage directions.
"""

NAMES_KNOWN = (
    "Face recognition says: {view}. Use exactly these names for those people (the "
    "largest/closest face first). Never name anyone else. If you can't tell which "
    "person is who, just don't use names."
)
NAMES_NONE = "Never name anyone; you do not know who people are."
DEFAULT_PERSONA = "Speak in English, friendly and simple."

_SENTENCE_END = re.compile(r"(?s)^(.*[.!?…])")


def has_names(view: str) -> bool:
    """True if in_view names someone ("who: Jens", "who: Jens + 1 unknown")."""
    if "who:" not in view:
        return False
    who = view.split("who:", 1)[1]
    return any(not part.strip().endswith("unknown") for part in who.split("+"))


def persona_from(personality: Any) -> str:
    """The robot's voice and language, from ``Personality``, for the vision prompt."""
    if personality is None:
        return DEFAULT_PERSONA
    voice = getattr(personality, "voice", "") or ""
    return (
        f"You are {personality.name}. Always answer in {personality.language}. "
        f'Say "ich" about yourself. Voice: {voice}'
    ).strip()


def build_messages(
    jpeg: bytes, question: str, view: str, persona: str = DEFAULT_PERSONA
) -> list[dict]:
    names = NAMES_KNOWN.format(view=view) if has_names(view) else NAMES_NONE
    system = VISION_PROMPT.format(names=names, persona=persona)
    question = question.strip()
    ask = f"The human asked: {question!r}" if question else "What do you see?"
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": ask},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        },
    ]


def build_camera_messages(
    jpeg: bytes, question: str, camera: str, persona: str = DEFAULT_PERSONA
) -> list[dict]:
    """A house camera's snapshot (skills/cameras.py), not the robot's own eyes."""
    system = CAMERA_PROMPT.format(camera=camera, persona=persona)
    question = question.strip()
    ask = f"The human asked: {question!r}" if question else f"What is at the {camera} now?"
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": ask},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        },
    ]


async def ask_vision(client: Any, model: str, messages: list[dict], max_tokens: int) -> str:
    """One vision completion; a reply cut off by the token limit keeps whole sentences."""
    resp = await client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, temperature=0.2
    )
    choice = resp.choices[0]
    text = (choice.message.content or "").strip()
    if getattr(choice, "finish_reason", None) == "length":
        text = trim_to_sentence(text)
    return text


def camera_vision(llm_cfg, perception_cfg, persona: str = DEFAULT_PERSONA):
    """``vision(jpeg, question, camera) -> answer`` for skills/cameras.py."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=llm_cfg.base_url,
        api_key=llm_cfg.api_key or "not-needed",
        timeout=perception_cfg.look_timeout_s,
    )
    model = perception_cfg.vision_model or llm_cfg.model

    async def vision(jpeg: bytes, question: str, camera: str) -> str:
        messages = build_camera_messages(jpeg, question, camera, persona)
        for _attempt in range(2):  # one retry for an empty / fully cut-off answer
            text = await ask_vision(client, model, messages, perception_cfg.look_max_tokens)
            if text:
                return text
        return ""

    return vision


def trim_to_sentence(text: str) -> str:
    """A reply cut off by the token limit: keep the complete sentences only."""
    m = _SENTENCE_END.match(text.strip())
    return m.group(1).strip() if m else ""


class Looker:
    """Takes snapshots and asks the vision model. One instance per app."""

    def __init__(
        self,
        camera: Any,
        llm_cfg,
        perception_cfg,
        camera_cfg,
        view: Any = None,
        persona: str = DEFAULT_PERSONA,
        save_to: Path | None = None,
        client: Any = None,
        log: logging.Logger | None = None,
    ) -> None:
        self._camera = camera
        self._llm = llm_cfg
        self._pcfg = perception_cfg
        self._ccfg = camera_cfg
        self._view = view or (lambda: "unknown")
        self._persona = persona
        self._save_to = save_to
        self._client = client
        self._log = log or logging.getLogger("shikigami.look")

    @property
    def model(self) -> str:
        return self._pcfg.vision_model or self._llm.model

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self._llm.base_url,
                api_key=self._llm.api_key or "not-needed",
                timeout=self._pcfg.look_timeout_s,
            )
        return self._client

    async def _ask(self, messages: list[dict]) -> str:
        return await ask_vision(
            self._get_client(), self.model, messages, self._pcfg.look_max_tokens
        )

    async def look(self, question: str = "") -> dict[str, Any]:
        """Tool result: {"ok": True, "saw": "..."} or {"ok": False, "error": "..."}.

        ``saw`` is already the spoken answer, in the robot's voice.
        """
        jpeg = await self._camera.snapshot_jpeg(max_side=self._ccfg.snapshot_max_side)
        if not jpeg:
            return {"ok": False, "error": "the camera has no picture right now"}
        view = self._view()
        if self._save_to is not None:
            try:
                self._save_to.parent.mkdir(parents=True, exist_ok=True)
                self._save_to.write_bytes(jpeg)
            except OSError:
                pass
        messages = build_messages(jpeg, question, view, self._persona)
        t0 = time.perf_counter()
        text = ""
        try:
            for _attempt in range(2):  # one retry for an empty / fully cut-off answer
                text = await self._ask(messages)
                if text:
                    break
        except Exception as exc:
            self._log.warning("look failed: %s", exc)
            return {"ok": False, "error": f"looking failed ({type(exc).__name__})"}
        ms = (time.perf_counter() - t0) * 1000
        self._log.info("look (%s, %.0f ms, %d KB): %s", self.model, ms, len(jpeg) // 1024, text)
        if not text:
            return {"ok": False, "error": "the picture could not be described"}
        return {"ok": True, "saw": text}
