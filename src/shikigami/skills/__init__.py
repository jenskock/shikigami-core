"""Real-world skills: web search (SearXNG) and Home Assistant (MCP).

``Skills.start`` brings up what the config enables and returns the tools for the
voice session; anything that fails to start is left out with a log line, so the
robot runs without it.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..config import Config
from .home import PROMPT_NOTE as PROMPT_NOTE_HOME

DataCall = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]

# Weather comes only from Home Assistant's weather entity. Without it: say so.
NO_WEATHER_NOTE = (
    "You have no weather source right now. If asked about the weather, say briefly that "
    "you can't check it at the moment; never guess, and don't search the web for it."
)


@dataclass
class DataTool:
    """A tool whose result goes back to the LLM to be spoken (search, home)."""

    name: str
    description: str
    properties: dict[str, Any]
    required: list[str]
    call: DataCall
    # Only listed by name; the model loads it with find_tools when it needs it.
    deferred: bool = False


@dataclass
class Skills:
    tools: list[DataTool] = field(default_factory=list)
    prompt_notes: list[str] = field(default_factory=list)
    _stops: list[Callable[[], Awaitable[None]]] = field(default_factory=list)

    @classmethod
    async def start(
        cls, cfg: Config, log: logging.Logger | None = None, persona: str = ""
    ) -> Skills:
        log = log or logging.getLogger("shikigami.skills")
        skills = cls()
        ws = cfg.skills.web_search
        if ws.enabled:
            from .searxng import DESCRIPTION, PROPERTIES, SearxngServer, WebSearch

            url = ws.url
            if not url:
                server = SearxngServer(ws)
                if await server.start():
                    url = server.url
                    skills._stops.append(server.stop)
            if url:
                search = WebSearch(ws, url)
                skills._stops.append(search.close)
                skills.tools.append(
                    DataTool("web_search", DESCRIPTION, PROPERTIES, ["query"], search)
                )
                skills.prompt_notes.append(
                    "web_search: you can look things up on the web. Use it for current or "
                    "factual questions you can't answer for sure, instead of guessing."
                )
        ha = cfg.skills.home_assistant
        if ha.enabled:
            from .home import HomeAssistant

            home = HomeAssistant(ha)
            if ha.cameras and cfg.perception.look and not cfg.llm.mock:
                from ..perception.look import DEFAULT_PERSONA, camera_vision
                from .cameras import HomeCameras

                home.cameras = HomeCameras(
                    home._http,
                    camera_vision(cfg.llm, cfg.perception, persona or DEFAULT_PERSONA),
                    max_side=cfg.camera.snapshot_max_side,
                    timeout_s=ha.timeout_s,
                )
            if await home.start():
                skills._stops.append(home.stop)
                skills.prompt_notes.append(PROMPT_NOTE_HOME)
                for t in home.tools:
                    skills.tools.append(
                        DataTool(
                            t["name"],
                            t["description"],
                            t["properties"],
                            t["required"],
                            _bind(home.call, t["name"]),
                            deferred=t["deferred"],
                        )
                    )
                if home.cameras is not None and home.cameras.places:
                    from .cameras import DESCRIPTION as CAM_DESCRIPTION
                    from .cameras import PROPERTIES as CAM_PROPERTIES

                    names = ", ".join(home.cameras.places)
                    skills.tools.append(
                        DataTool(
                            "look_camera",
                            CAM_DESCRIPTION.format(names=names),
                            CAM_PROPERTIES,
                            ["camera"],
                            home.cameras.look,
                        )
                    )
                    log.info("home cameras: %s", names)
            else:
                await home.stop()
        if not any(n == PROMPT_NOTE_HOME for n in skills.prompt_notes):
            skills.prompt_notes.append(NO_WEATHER_NOTE)
        if skills.tools:
            log.info("skills: %s", ", ".join(t.name for t in skills.tools))
        return skills

    async def stop(self) -> None:
        for stop in reversed(self._stops):
            try:
                await stop()
            except Exception:
                logging.getLogger("shikigami.skills").exception("skill stop failed")
        self._stops.clear()


FIND_TOOLS_NAME = "find_tools"
FIND_TOOLS_LIMIT = 5


def find_tools_description(names: list[str]) -> str:
    return (
        "Load more home tools before you use them. Only their names are known so far: "
        + ", ".join(names)
        + ". Pass the names you need (or English keywords as query, e.g. 'timer', "
        "'cover position', 'vacuum'); they can be called right after."
    )


FIND_TOOLS_PROPERTIES: dict[str, Any] = {
    "names": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Tool names from the list.",
    },
    "query": {"type": "string", "description": "English keywords, if no name fits."},
}


def _words(text: str) -> set[str]:
    """Lower-case words, CamelCase and snake_case split: HassTimerStart -> hass timer start."""
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return {w for w in re.split(r"[^a-z0-9äöüß]+", text.lower()) if len(w) >= 3}


def find_tools(
    tools: list[DataTool], names: list[str], query: str, limit: int = FIND_TOOLS_LIMIT
) -> list[DataTool]:
    """The tools asked for by name (case-insensitive, also HA's full name), then the
    best keyword matches on name and description."""
    by_name = {t.name.lower(): t for t in tools}
    found: list[DataTool] = []
    for n in names:
        key = str(n).strip().lower()
        t = by_name.get(key) or by_name.get(key.rsplit("__", 1)[-1])
        if t is not None and t not in found:
            found.append(t)
    wanted = _words(query) - {"hass", "the", "and", "for", "tool", "tools"}
    if wanted:
        scored = []
        for t in tools:
            if t in found:
                continue
            in_name = len(wanted & _words(t.name))
            in_desc = len(wanted & _words(t.description))
            if in_name or in_desc:
                scored.append((-(3 * in_name + in_desc), t.name, t))
        found += [t for *_, t in sorted(scored)]
    return found[: max(limit, len(names))]


def _bind(call: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]], name: str) -> DataCall:
    async def bound(args: dict[str, Any]) -> dict[str, Any]:
        return await call(name, args)

    return bound
