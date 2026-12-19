"""Attention: when Kogane speaks up on its own because of what the camera saw.

Listens to ``person_arrived`` / ``person_left`` (and ``object_appeared`` for pets) and
decides between a spoken line (the LLM writes it, so it stays in character) and a
silent reaction (eyes/body).
Speaking needs every gate to pass:

- proactive talk is on and Kogane is not told to be quiet;
- the voice pipeline can speak up now (idle, nobody talking);
- no conversation turn just happened (``busy_window_s``) — then they are already
  talking, and a greeting would butt in;
- at least ``min_gap_s`` since the last proactive line;
- per person: no greeting within ``greet_cooldown_h`` (stored, survives restarts);
  unknown faces are asked who they are at most every ``unknown_ask_cooldown_min``;
  a cat or dog gets a line at most every ``pet_cooldown_min`` per kind.

A greeting skipped because we are already talking counts as done: they are here
and interacting, so there is nothing to make up for later.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from ..config import AttentionConfig

UNKNOWN = "unknown"


class KV(Protocol):
    def get_value(self, key: str, default: str | None = None) -> str | None: ...
    def set_value(self, key: str, value: str) -> None: ...


class AttentionPolicy:
    def __init__(
        self,
        cfg: AttentionConfig,
        kv: KV,
        *,
        notice: Callable[[str], Awaitable[bool]],
        can_speak: Callable[[], bool],
        last_turn: Callable[[], float],
        emote: Callable[[str], Awaitable[None]],
        clock: Callable[[], float] = time.time,  # wall clock: cooldowns survive restarts
        mono: Callable[[], float] = time.monotonic,
        log: logging.Logger | None = None,
    ) -> None:
        self._cfg = cfg
        self._kv = kv
        self._notice = notice
        self._can_speak = can_speak
        self._last_turn = last_turn
        self._emote = emote
        self._clock = clock
        self._mono = mono
        self._log = log or logging.getLogger("shikigami.attention")
        self.quiet_until = 0.0  # wall clock
        self._last_line = -1e9

    def set_quiet(self, minutes: float | None) -> None:
        """Be quiet for ``minutes`` (None = default); 0 = talk again."""
        if minutes is None:
            minutes = self._cfg.quiet_default_min
        self.quiet_until = self._clock() + max(0.0, minutes) * 60 if minutes > 0 else 0.0
        self._log.info("proactive speech %s", f"off for {minutes:g} min" if minutes else "on")

    @property
    def quiet(self) -> bool:
        return self._clock() < self.quiet_until

    async def on_event(self, event: Any) -> None:
        """Bus handler for person_arrived / person_left."""
        name = str((event.payload or {}).get("name") or UNKNOWN)
        if event.kind == "person_arrived":
            if name == UNKNOWN:
                await self._unknown_arrived()
            else:
                await self._known_arrived(name)

    async def _known_arrived(self, name: str) -> None:
        key = f"greeted:{name.lower()}"
        last = float(self._kv.get_value(key) or 0)
        now = self._clock()
        if now - last < self._cfg.greet_cooldown_h * 3600:
            await self._emote("happy")
            return
        why = self._why_not_speak()
        if why == "talking":
            self._kv.set_value(key, str(now))
            await self._emote("happy")
            return
        if why is None and await self._say(
            f"{name} just came into view. Greet {name} warmly by name, in one short sentence."
        ):
            self._kv.set_value(key, str(now))
            self._log.info("greeting %s", name)
            return
        await self._emote("happy")

    async def _unknown_arrived(self) -> None:
        await self._emote("curious")
        if not self._cfg.ask_unknown:
            return
        last = float(self._kv.get_value("asked:unknown") or 0)
        now = self._clock()
        if now - last < self._cfg.unknown_ask_cooldown_min * 60:
            return
        if self._why_not_speak() is None and await self._say(
            "Someone you don't recognize came into view. Say hello and ask, once and "
            "briefly, who they are."
        ):
            self._kv.set_value("asked:unknown", str(now))
            self._log.info("asking an unknown face who they are")

    async def on_object(self, event: Any) -> None:
        """Bus handler for object_appeared: a pet shows up -> happy eyes, maybe a line."""
        label = str((event.payload or {}).get("label") or "")
        if not label:
            return
        await self._emote("happy")
        if not self._cfg.notice_pets:
            return
        key = f"noticed:{label}"
        now = self._clock()
        if now - float(self._kv.get_value(key) or 0) < self._cfg.pet_cooldown_min * 60:
            return
        n = int((event.payload or {}).get("count") or 1)
        what = f"A {label}" if n == 1 else f"{n} {label}s"
        if self._why_not_speak() is None and await self._say(
            f"{what} just came into view (your camera's object detector). "
            "React in one short, playful sentence."
        ):
            self._kv.set_value(key, str(now))
            self._log.info("noticed a %s", label)

    async def seek_company(self, name: str, why: str = "lonely") -> bool:
        """Lonely or bored and ``name`` is here but quiet: start a little chat (phase 5/7).

        The usual gates apply (proactive on, not told quiet, idle, no recent turn, the gap
        between proactive lines); the behaviour adds its own, longer cooldown.
        """
        blocked = self._why_not_speak()
        if blocked is not None:
            self._log.info("not seeking company: %s", blocked)
            return False
        if why == "bored":
            return await self._say(
                f"{name} is here but nobody has said anything for a while, and you are a "
                "bit bored. Say one short, curious sentence: something about what you can "
                "see right now (state.in_view, nothing more), a question about what "
                f"{name} is doing, or something from earlier today if there is anything. "
                "Don't say that you are bored, and don't repeat what you said before."
            )
        return await self._say(
            f"{name} is here but nobody has said anything for a while, and you would like "
            "some company. Start a little chat in one short sentence: a friendly question "
            "or a small observation. Don't say that you are lonely."
        )

    def _why_not_speak(self) -> str | None:
        """None = may speak now; else the reason (for logs and the 'talking' case)."""
        if not self._cfg.proactive:
            return "proactive off"
        if self.quiet:
            return "quiet"
        mono = self._mono()
        last_turn = self._last_turn()
        if last_turn and mono - last_turn < self._cfg.busy_window_s:
            return "talking"
        if not self._can_speak():
            # Not "talking": that would mark them greeted without a word at startup.
            return "busy"
        if mono - self._last_line < self._cfg.min_gap_s:
            return "too soon"
        return None

    async def _say(self, note: str) -> bool:
        if not await self._notice(note):
            return False
        self._last_line = self._mono()
        return True
