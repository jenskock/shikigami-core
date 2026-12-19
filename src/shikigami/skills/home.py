"""Home Assistant through its MCP server, with a guard that keeps the doors shut.

Home Assistant's "Model Context Protocol Server" integration offers its tools at
``<ha>/api/mcp``: the Assist ones (``GetLiveContext``, ``HassTurnOn``, ...) and, depending
on its setup, many more (``call_action``, ``config__*``, ...). All are offered
(``home_assistant.tools``: ``["*"]``, or a list to trim them: every tool costs prompt
tokens on every turn).

The one rule (``DoorGuard``): Kogane never unlocks or opens a door. A call is refused
when it would

- unlock: ``HassTurnOff`` on a lock (HA's meaning), ``lock.unlock`` / ``lock.open``, or
  turning off / toggling a lock any other way;
- open or trigger something door-like: ``HassTurnOn``, ``HassSetPosition``,
  ``cover.open_cover``, ``button.press``, ``switch.turn_on``, ... on it.

Door-like: every lock, every cover of device class door / garage / gate, and every
switch, button, script, cover or valve with an opener word in its name (Öffner,
Summer, open) or a door as its last word (Haustür, Garagentor, Tor, Gate). Locking
and closing stay allowed. For a whole area or floor the guard knows where each
door-like thing is (HA's template API) and refuses only when the call could reach one
there. Read from HA's REST API at start and every
10 min; if that fails, calls that could open anything are refused (fail closed).
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..config import HomeAssistantConfig
from .cameras import HomeCameras

DOORS_REFRESH_S = 600.0
# Domains whose "on" / "press" can open something, when the entity is door-like.
OPENER_DOMAINS = ("lock", "cover", "switch", "button", "input_button", "script", "valve")
# Services that open, trigger or unlock (call_action / HassTurnOn semantics).
OPENING_SERVICES = {
    "turn_on",
    "toggle",
    "press",
    "open",
    "open_cover",
    "set_cover_position",
    "unlock",
    "open_valve",
    "set_valve_position",
    "trigger",
}
# Tools that change things and take name / area / floor / domain arguments.
_ON_TOOLS = {"hassturnon", "hasssetposition", "hasstoggle"}
_OFF_TOOLS = {"hassturnoff"}

PROMPT_NOTE = (
    "Home tools (Home Assistant): read states with GetLiveContext before you answer "
    "questions about the house (lights, temperatures, what is on). Always filter it by "
    "domain (light, sensor, climate, media_player, weather, calendar) and/or area; "
    "unfiltered it is long and slow. Room temperatures are in two places: temperature "
    "sensors and thermostats (domain climate, current_temperature); ask for both: domain "
    "['sensor', 'climate'] with the area. Weather: a weather entity if there is one, "
    "else only an outdoor temperature sensor (a name or area like Garten, Außen, "
    "Terrasse), and say it's that sensor; no forecast without a weather entity. Change "
    "things only when someone asks you to. You never unlock or open doors, gates or the "
    "garage: if asked, say you can't do that; locking and closing are fine. After a "
    "change, confirm in a few words; never claim something happened unless the tool "
    'said so. If you already said it before the tool ran ("Kommt auf die Liste."), '
    "don't say it again after. When asked about something the house might know "
    "(calendar, lists, devices, temperatures), check with the tools first; say you "
    "can't only after they found nothing."
)


def base_name(name: str) -> str:
    """HA's MCP tool name without its "domain__" prefix: intent__HassTurnOn -> HassTurnOn."""
    return name.rsplit("__", 1)[-1]


def is_read_tool(name: str) -> bool:
    """Tools that only read (GetLiveContext, GetDateTime, list_..., get_..., search)."""
    n = base_name(name).lower()
    return (
        n.startswith(("get", "hassget", "list", "search", "look"))
        or "_get_" in n
        or n.endswith("_get")
    )


@dataclass
class Verdict:
    ok: bool
    args: dict[str, Any]
    why: str = ""


@dataclass
class Door:
    entity_id: str
    name: str  # friendly name, lower case
    area: str = ""  # lower case, "" = none
    floor: str = ""

    @property
    def domain(self) -> str:
        return self.entity_id.split(".", 1)[0]


@dataclass
class DoorGuard:
    """Refuses every call that would unlock or open something door-like (module doc)."""

    cfg: HomeAssistantConfig
    doors: list[Door] | None = None  # None = not loaded: refuse what could open
    domains: set[str] = field(default_factory=set)  # every domain in the house
    loaded_at: float = 0.0

    def is_door(self, entity_id: str, name: str, device_class: str | None) -> bool:
        domain = entity_id.split(".", 1)[0]
        if domain == "lock":
            return True
        if domain == "cover" and device_class in self.cfg.door_device_classes:
            return True
        if domain not in OPENER_DOMAINS:
            return False  # a light called "Fluter Garage" opens nothing
        cfg = self.cfg
        for text in (name.lower(), entity_id.split(".", 1)[-1].replace("_", " ")):
            words = re.findall(r"[\wäöüß]+", text)
            if not words:
                continue
            if any(w in text for w in cfg.opener_words):
                return True
            last = words[-1]
            if last in cfg.door_last_words or last.endswith(tuple(cfg.door_endings)):
                return True
        return False

    def set_states(
        self,
        states: list[dict[str, Any]],
        where: dict[str, tuple[str, str]] | None = None,
        now: float | None = None,
    ) -> None:
        """Door-like entities from HA's /api/states; ``where``: entity -> (area, floor)."""
        doors: list[Door] = []
        self.domains = set()
        for s in states:
            entity_id = str(s.get("entity_id") or "")
            attrs = s.get("attributes") or {}
            self.domains.add(entity_id.split(".", 1)[0])
            name = str(attrs.get("friendly_name") or "").strip()
            if self.is_door(entity_id, name, attrs.get("device_class")):
                area, floor = (where or {}).get(entity_id, ("", ""))
                doors.append(Door(entity_id, name.lower(), area.lower(), floor.lower()))
        self.doors = doors
        self.loaded_at = time.monotonic() if now is None else now

    # ------------------------------------------------------------ checking

    def check(self, tool: str, args: dict[str, Any], params: dict[str, Any]) -> Verdict:
        """``params``: the tool's schema properties (to know if it takes a domain)."""
        args = dict(args)
        if is_read_tool(tool):
            return Verdict(True, args)
        if not self.cfg.allow_control:
            return Verdict(False, args, "I may only read states, not change anything")
        short = base_name(tool).lower()
        if short == "call_action":
            return self._check_action(args)
        if short in _ON_TOOLS or short in _OFF_TOOLS:
            return self._check_intent(short, args, params)
        return Verdict(True, args)  # lights, media, lists, timers, config, ...

    def _opens(self, door: Door, turning_off: bool) -> bool:
        """Turning off only opens a lock (HA: off = unlock); on/position opens all."""
        return door.domain == "lock" if turning_off else door.domain != "lock"

    def _check_intent(self, short: str, args: dict[str, Any], params: dict[str, Any]) -> Verdict:
        if self.doors is None:
            return Verdict(False, args, "the door list could not be loaded")
        off = short in _OFF_TOOLS
        domains = {d.lower() for d in _as_list(args.get("domain"))}
        classes = {c.lower() for c in _as_list(args.get("device_class"))}
        if off and "lock" in domains:
            return Verdict(False, args, "I never unlock doors")
        if not off and classes & set(self.cfg.door_device_classes):
            return Verdict(False, args, "I never open doors, gates or the garage")
        name = str(args.get("name") or "").strip().lower()
        if name:
            for door in self.doors:
                if _same_thing(name, door) and self._opens(door, off):
                    why = "I never unlock doors" if off else "I never open doors"
                    return Verdict(False, args, f"{why} ({door.name or door.entity_id})")
            return Verdict(True, args)
        # A whole area / floor / the house: only if no door there could be opened.
        area = str(args.get("area") or "").strip().lower()
        floor = str(args.get("floor") or "").strip().lower()
        reach = [
            d
            for d in self.doors
            if self._opens(d, off)
            and (not domains or d.domain in domains)
            and (not area or d.area == area or not d.area)
            and (not floor or d.floor == floor or not d.floor)
        ]
        if not reach:
            return Verdict(True, args)
        if "domain" in params and not domains:
            # Keep the call, leave out the door domains: "alles im Flur aus" stays.
            safe = sorted(self.domains - {d.domain for d in reach})
            if safe:
                args["domain"] = safe
                return Verdict(True, args)
        names = ", ".join(sorted({d.name or d.entity_id for d in reach})[:3])
        return Verdict(False, args, f"that could open a door ({names}); name the device")

    def _check_action(self, args: dict[str, Any]) -> Verdict:
        action = str(args.get("action") or "").strip().lower()
        domain, _, service = action.partition(".")
        if domain == "lock" and service in ("unlock", "open"):
            return Verdict(False, args, "I never unlock doors")
        if service not in OPENING_SERVICES and not (
            domain == "script" and service not in ("turn_off", "reload")
        ):
            return Verdict(True, args)  # turn_off, close, set_temperature, ...
        if self.doors is None:
            return Verdict(False, args, "the door list could not be loaded")
        target = _target(args)
        if target["other"]:
            return Verdict(False, args, f"{action} on areas or devices: name the entities")
        ids = set(target["entity_id"])
        if domain == "script" and service not in OPENING_SERVICES:
            ids.add(action)  # script.oeffne_tor called by its own name
        turning_off = service in ("unlock", "toggle") and domain in ("lock", "homeassistant")
        for door in self.doors:
            if door.entity_id in ids and (self._opens(door, False) or turning_off):
                return Verdict(False, args, f"I never open doors ({door.name or door.entity_id})")
        if service == "toggle" and any(i.startswith("lock.") for i in ids):
            return Verdict(False, args, "I never unlock doors")
        return Verdict(True, args)


def _same_thing(name: str, door: Door) -> bool:
    """The name the LLM gave means this door: equal, or one contains the other."""
    for known in (door.name, door.entity_id, door.entity_id.split(".", 1)[-1].replace("_", " ")):
        # one way only: "Flur" (a light) must not hit "Flurtür"
        if known and (known == name or (len(known) >= 4 and known in name)):
            return True
    return False


def _target(args: dict[str, Any]) -> dict[str, list[str]]:
    """call_action's target: entity ids, and whether it also names areas / devices."""
    raw = args.get("target") or {}
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            raw = json.loads(raw)
    if not isinstance(raw, dict):
        raw = {}
    data = args.get("data") or {}
    ids = _as_list(raw.get("entity_id")) + (
        _as_list(data.get("entity_id")) if isinstance(data, dict) else []
    )
    other = [k for k in ("area_id", "device_id", "floor_id", "label_id") if raw.get(k)]
    return {"entity_id": [i.lower() for i in ids], "other": other}


def _as_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


class HomeAssistant:
    """MCP connection to Home Assistant, its tools for the LLM, all behind the guard."""

    def __init__(self, cfg: HomeAssistantConfig, log: logging.Logger | None = None) -> None:
        self._cfg = cfg
        self._log = log or logging.getLogger("shikigami.skills.home")
        self.guard = DoorGuard(cfg)
        self._mcp: Any = None
        self.root = cfg.url.rstrip("/").removesuffix("/api/mcp")
        self._http = httpx.AsyncClient(
            base_url=self.root,
            headers={"Authorization": f"Bearer {cfg.token}"},
            timeout=cfg.timeout_s,
        )
        self.tools: list[dict[str, Any]] = []  # name, description, properties, required
        self.cameras: HomeCameras | None = None  # set by Skills when cameras are on
        self._full: dict[str, str] = {}  # short name the LLM sees -> HA's tool name

    async def start(self) -> bool:
        """Connect and list the tools. False (and no home tools) when it fails."""
        if not self._cfg.url or not self._cfg.token:
            self._log.info("home assistant off: set HA_URL and HA_TOKEN in .env")
            return False
        from mcp.client.session_group import StreamableHttpParameters
        from pipecat.services.mcp_service import MCPClient

        url = f"{self.root}/api/mcp"
        self._mcp = MCPClient(
            StreamableHttpParameters(
                url=url,
                headers={"Authorization": f"Bearer {self._cfg.token}"},
                timeout=self._cfg.timeout_s,
            )
        )
        try:
            schema = await self._mcp.tools()
        except Exception as exc:
            self._log.warning("home assistant: cannot connect to %s (%s)", url, exc)
            self._mcp = None
            return False
        core = {t.lower() for t in self._cfg.tools}
        on_demand = {t.lower() for t in self._cfg.on_demand}
        excluded = {t.lower() for t in self._cfg.exclude_tools}
        self.tools, self._full = [], {}
        skipped = 0
        for f in schema.standard_tools:
            short = base_name(f.name)
            if short in self._full:  # same short name twice: keep HA's full name
                short = f.name
            key = short.lower()
            deferred = key not in core and "*" not in core
            if key in excluded or (deferred and "*" not in on_demand and key not in on_demand):
                skipped += 1
                continue
            self._full[short] = f.name
            self.tools.append(
                {
                    "name": short,
                    "description": f.description,
                    "properties": f.properties,
                    "required": list(f.required),
                    "deferred": deferred,
                }
            )
        await self._refresh_doors()
        core_tools = [t for t in self.tools if not t["deferred"]]
        chars = sum(
            len(json.dumps({k: v for k, v in t.items() if k != "deferred"})) for t in core_tools
        )
        doors = self.guard.doors
        self._log.info(
            "home assistant: %d tools always offered (~%d prompt tokens per turn: %s), "
            "%d on demand, %d not offered; %s door-like devices guarded (%s), control %s",
            len(core_tools),
            chars // 4,
            ", ".join(t["name"] for t in core_tools),
            len(self.tools) - len(core_tools),
            skipped,
            "?" if doors is None else len(doors),
            ", ".join(d.name or d.entity_id for d in doors or [])[:200],
            "on" if self._cfg.allow_control else "off",
        )
        return True

    async def _refresh_doors(self) -> None:
        """Door-like entities and where they are (for area-wide calls)."""
        try:
            r = await self._http.get("/api/states")
            r.raise_for_status()
            states = r.json()
            probe = DoorGuard(self._cfg)
            probe.set_states(states)
            ids = [d.entity_id for d in probe.doors or []]
            where: dict[str, tuple[str, str]] = {}
            if ids:
                template = (
                    "{% for e in " + json.dumps(ids) + " %}"
                    "{{ e }}\t{{ area_name(e) or '' }}\t{{ floor_name(e) or '' }}\n"
                    "{% endfor %}"
                )
                t = await self._http.post("/api/template", json={"template": template})
                t.raise_for_status()
                for line in t.text.splitlines():
                    parts = line.split("\t")
                    if len(parts) == 3:
                        where[parts[0].strip()] = (parts[1].strip(), parts[2].strip())
            self.guard.set_states(states, where)
            if self.cameras is not None:
                self.cameras.set_states(states)
        except (httpx.HTTPError, ValueError) as exc:
            self._log.warning("home assistant: cannot read the doors for the guard (%s)", exc)

    async def stop(self) -> None:
        if self._mcp is not None:
            with contextlib.suppress(Exception):
                await self._mcp.close()
            self._mcp = None
        await self._http.aclose()

    async def call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """One tool call through the guard. The result goes back to the LLM to speak."""
        spec = next((t for t in self.tools if t["name"] == tool), None)
        if spec is None or self._mcp is None:
            return {"ok": False, "error": f"no home tool {tool}", "run_llm": True}
        if not is_read_tool(tool) and (
            self.guard.doors is None or time.monotonic() - self.guard.loaded_at > DOORS_REFRESH_S
        ):
            await self._refresh_doors()
        verdict = self.guard.check(tool, args, spec["properties"])
        if not verdict.ok:
            self._log.warning("home: refused %s(%s): %s", tool, args, verdict.why)
            return {"ok": False, "refused": verdict.why, "run_llm": True}
        self._log.info("home: %s(%s)", tool, verdict.args)
        # Pipecat's MCPClient keeps the session; its text call (pinned pipecat 1.16).
        t0 = time.monotonic()
        text = await self._mcp._call_tool_text(self._full[tool], verdict.args)
        self._log.info("home: %s answered in %.2f s", tool, time.monotonic() - t0)
        limit = self._cfg.max_result_chars
        if len(text) > limit:
            text = text[: limit - 1] + "…"
        return {"ok": True, "result": text, "run_llm": True}
