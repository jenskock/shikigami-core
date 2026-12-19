"""Real-world skills: web search through SearXNG, Home Assistant behind the guard."""

import asyncio

import httpx

from shikigami.config import HomeAssistantConfig, WebSearchConfig
from shikigami.skills import DataTool, find_tools
from shikigami.skills.home import DoorGuard, is_read_tool
from shikigami.skills.searxng import WebSearch

STATES = [
    {"entity_id": "light.wohnzimmer", "attributes": {"friendly_name": "Wohnzimmer Licht"}},
    {"entity_id": "light.flur", "attributes": {"friendly_name": "Flur"}},
    {"entity_id": "lock.haustuer", "attributes": {"friendly_name": "Haustür"}},
    {
        "entity_id": "cover.garage",
        "attributes": {"friendly_name": "Garagentor", "device_class": "garage"},
    },
    {
        "entity_id": "cover.rollo_kueche",
        "attributes": {"friendly_name": "Rollo Küche", "device_class": "shutter"},
    },
    {"entity_id": "switch.tueroeffner", "attributes": {"friendly_name": "Flur Türöffner"}},
    {"entity_id": "alarm_control_panel.haus", "attributes": {"friendly_name": "Alarmanlage"}},
    {"entity_id": "script.alles_aus", "attributes": {"friendly_name": "Alles aus"}},
    {"entity_id": "siren.garten", "attributes": {"friendly_name": "Garten Sirene"}},
]
WHERE = {
    "lock.haustuer": ("Flur", "EG"),
    "cover.garage": ("Garage", "EG"),
    "switch.tueroeffner": ("Flur", "EG"),
}
TURN_ON = {"name": {}, "area": {}, "floor": {}, "domain": {}, "device_class": {}}


def guard(**cfg) -> DoorGuard:
    g = DoorGuard(HomeAssistantConfig(**cfg))
    g.set_states(STATES, WHERE)
    return g


def test_reading_is_always_allowed():
    g = DoorGuard(HomeAssistantConfig(allow_control=False))  # and no door list yet
    assert g.check("GetLiveContext", {}, {}).ok
    assert g.check("GetDateTime", {}, {}).ok
    assert g.check("HassGetWeather", {}, {}).ok
    assert is_read_tool("todo_get_items") and not is_read_tool("HassTurnOn")


def test_door_like_things():
    g = guard()
    assert {d.entity_id for d in g.doors} == {"lock.haustuer", "cover.garage", "switch.tueroeffner"}


def test_door_names():
    g = DoorGuard(HomeAssistantConfig())
    yes = ["Haustür", "Garagentor", "Hof Tor", "Flur Türöffner", "Türsummer", "Gate"]
    no = ["Haustür Klingel", "Pool Motor", "Garage Sensor aktiviert", "Moe locked", "Monitor"]
    for name in yes:
        assert g.is_door("switch.x", name, None), name
    for name in no:
        assert not g.is_door("switch.x", name, None), name
    assert not g.is_door("light.haustuer", "Haustür", None)  # a light opens nothing
    assert g.is_door("lock.keba", "Wallbox", None)  # every lock


def test_everything_but_doors_is_allowed():
    g = guard()
    for tool, args in (
        ("HassTurnOff", {"name": "Wohnzimmer Licht"}),
        ("HassTurnOn", {"name": "Flur"}),  # the light, not the Türöffner
        ("HassSetPosition", {"name": "Rollo Küche", "position": 50}),
        ("HassTurnOn", {"name": "Alarmanlage"}),  # loose: only doors are refused
        ("HassTurnOn", {"name": "Garten Sirene"}),
        ("HassTurnOn", {"name": "Alles aus"}),
        ("HassTurnOn", {"name": "Haustür"}),  # on = lock it
        ("HassTurnOff", {"name": "Garagentor"}),  # off = close it
        ("HassTimerStart", {"minutes": 5}),
    ):
        assert g.check(tool, args, TURN_ON).ok, (tool, args)


def test_opening_doors_is_refused():
    g = guard()
    for tool, args in (
        ("HassTurnOff", {"name": "Haustür"}),  # HA: off = unlock
        ("HassTurnOff", {"name": "die haustür"}),
        ("HassTurnOff", {"name": "lock.haustuer"}),
        ("HassTurnOn", {"name": "Garagentor"}),
        ("HassSetPosition", {"name": "Garagentor", "position": 100}),
        ("HassTurnOn", {"name": "Flur Türöffner"}),
        ("HassTurnOff", {"area": "Flur", "domain": ["lock"]}),
        ("HassTurnOn", {"area": "Garage", "device_class": ["garage"]}),
    ):
        v = g.check(tool, args, TURN_ON)
        assert not v.ok, (tool, args)
        assert "never" in v.why


def test_area_wide_calls_leave_the_doors_out():
    g = guard()
    v = g.check("HassTurnOn", {"area": "Flur"}, TURN_ON)
    assert v.ok and "switch" not in v.args["domain"] and "light" in v.args["domain"]
    assert g.check("HassTurnOn", {"area": "Wohnzimmer"}, TURN_ON).args.get("domain") is None
    assert g.check("HassTurnOff", {"area": "Flur", "domain": ["light"]}, TURN_ON).ok
    assert not g.check("HassTurnOn", {"area": "Garage", "domain": ["cover"]}, TURN_ON).ok
    # a tool without a domain filter can't be limited: name the device
    assert not g.check("HassSetPosition", {"area": "Garage"}, {"name": {}, "area": {}}).ok


def test_call_action_cannot_open_doors():
    g = guard()
    act = "call_action"
    assert not g.check(act, {"action": "lock.unlock", "target": {"entity_id": "lock.x"}}, {}).ok
    assert not g.check(act, {"action": "lock.open"}, {}).ok
    opener = {"action": "switch.turn_on", "target": {"entity_id": "switch.tueroeffner"}}
    assert not g.check(act, opener, {}).ok
    garage = {"action": "cover.open_cover", "target": {"entity_id": ["cover.garage"]}}
    assert not g.check(act, garage, {}).ok
    toggle = {"action": "homeassistant.toggle", "target": {"entity_id": "lock.haustuer"}}
    assert not g.check(act, toggle, {}).ok
    area = {"action": "cover.open_cover", "target": {"area_id": "garage"}}
    assert not g.check(act, area, {}).ok  # can't tell what's there: refused
    assert g.check(act, {"action": "lock.lock", "target": {"entity_id": "lock.haustuer"}}, {}).ok
    light = {"action": "light.turn_on", "target": {"entity_id": "light.flur"}}
    assert g.check(act, light, {}).ok
    rollo = {"action": "cover.open_cover", "target": {"entity_id": "cover.rollo_kueche"}}
    assert g.check(act, rollo, {}).ok


def test_fail_closed_and_read_only():
    unloaded = DoorGuard(HomeAssistantConfig())
    v = unloaded.check("HassTurnOn", {"name": "Wohnzimmer Licht"}, TURN_ON)
    assert not v.ok and "door list" in v.why
    assert unloaded.check("HassListAddItem", {"item": "Käse"}, {}).ok  # can't open a door
    ro = guard(allow_control=False)
    assert not ro.check("HassTurnOn", {"name": "Wohnzimmer Licht"}, TURN_ON).ok


def _tool(name: str, description: str = "", deferred: bool = True) -> DataTool:
    async def call(args):
        return {"ok": True, "run_llm": True}

    return DataTool(name, description, {}, [], call, deferred=deferred)


def test_find_tools_by_name_and_keywords():
    tools = [
        _tool("HassTimerStart", "Starts a new timer"),
        _tool("HassCancelTimer", "Cancels a timer"),
        _tool("HassSetPosition", "Sets the position of a cover or valve"),
        _tool("HassVacuumStart", "Starts a vacuum"),
    ]
    assert [t.name for t in find_tools(tools, ["hasssetposition"], "")] == ["HassSetPosition"]
    assert [t.name for t in find_tools(tools, ["intent__HassVacuumStart"], "")] == [
        "HassVacuumStart"
    ]
    names = [t.name for t in find_tools(tools, [], "timer")]
    assert names[:2] == ["HassCancelTimer", "HassTimerStart"]
    assert find_tools(tools, ["nope"], "") == []


def test_deferred_tools_load_on_demand():
    """Only names cost tokens until find_tools loads a tool into the context."""
    from pipecat.processors.aggregators.llm_context import LLMContext

    from test_voice import _bare_session

    session = _bare_session()
    session.skill_tools = [
        _tool("GetLiveContext", "Live states", deferred=False),
        _tool("HassTimerStart", "Starts a new timer"),
        _tool("HassVacuumStart", "Starts a vacuum"),
    ]
    session._loaded_tools, session._schemas = set(), []
    offered = session._offered_schemas(rebuild=True)
    names = [s.name for s in offered]
    assert "GetLiveContext" in names and "find_tools" in names
    assert "HassTimerStart" not in names
    find = next(s for s in offered if s.name == "find_tools")
    assert "HassTimerStart" in find.description and "HassVacuumStart" in find.description
    session._context = LLMContext(messages=[], tools=offered)
    out = session.load_tools({"query": "timer"})
    assert out["ok"] and out["loaded"] == ["HassTimerStart"] and out["run_llm"]
    now = [s.name for s in session._context.tools.standard_tools]
    assert "HassTimerStart" in now and "HassVacuumStart" not in now
    assert not session.load_tools({"names": ["nope"]})["ok"]


def searxng(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_web_search_trims_results_for_the_llm():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": f"Zoo {i}",
                        "content": "Geöffnet täglich 9–18 Uhr. " * 30,
                        "url": f"https://www.zoo{i}.de/oeffnungszeiten",
                    }
                    for i in range(8)
                ],
                "answers": [],
            },
        )

    search = WebSearch(WebSearchConfig(max_results=3), "http://127.0.0.1:8889", searxng(handler))
    out = asyncio.run(search({"query": "Öffnungszeiten Zoo Hannover"}))
    assert seen[0].url.params["format"] == "json" and seen[0].url.params["language"] == "de"
    assert out["ok"] and out["run_llm"] and len(out["results"]) == 3
    assert out["results"][0]["source"] == "zoo0.de"
    assert len(out["results"][0]["snippet"]) <= 300


def test_web_search_down_is_said_not_raised():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    search = WebSearch(WebSearchConfig(), "http://127.0.0.1:8889", searxng(handler))
    out = asyncio.run(search({"query": "x"}))
    assert not out["ok"] and out["run_llm"]  # the LLM says it couldn't look it up


def test_skill_tools_reach_the_llm_schemas():
    from types import SimpleNamespace

    from shikigami.voice.tools import build_tool_schemas

    async def call(args):
        return {"ok": True, "run_llm": True}

    tool = DataTool("web_search", "Search.", {"query": {"type": "string"}}, ["query"], call)
    hooks = SimpleNamespace(skill_tools=[tool])
    names = [s.name for s in build_tool_schemas(hooks)]
    assert "web_search" in names


def test_skill_calls_reach_every_level(tmp_path):
    """Tools panel, face, nod/shake and the day's events, not only the LLM."""
    from test_gestures import _app, _BodyMotion

    app, _ = _app(tmp_path)
    motion = _BodyMotion()
    app.hal.motion = motion
    faces: list[str] = []

    async def emote(name):
        faces.append(name)

    app.hal.expression.emote = emote
    events: list[tuple[str, dict]] = []

    async def seen(e):
        events.append((e.kind, e.payload))

    app.bus.subscribe("*", seen)

    async def search(args):
        return {"ok": True, "results": [{}, {}], "run_llm": True}

    async def turn_on(args):
        if args.get("name") == "Haustür":
            return {"ok": False, "refused": "Haustür is off limits", "run_llm": True}
        return {"ok": True, "result": "Turned on the lights", "run_llm": True}

    web = app._wrap_skill(DataTool("web_search", "", {}, [], search))
    home = app._wrap_skill(DataTool("HassTurnOn", "", {}, [], turn_on))

    async def run():
        await web.call({"query": "Zoo Hannover"})
        await home.call({"name": "Wohnzimmer Licht"})
        app._last_gesture = None
        await home.call({"name": "Haustür"})

    asyncio.run(run())
    assert faces == ["curious"]  # searching shows; switching doesn't need a face
    assert [g for g, _ in motion.gestures] == ["nod", "shake"]
    assert [k for k, _ in events] == ["searched", "home", "home"]
    assert events[2][1]["refused"] == "Haustür is off limits"
    log = app._ui_state.tool_log
    assert "web_search(query='Zoo Hannover')" in log and "→ 2 results" in log
    assert "→ refused: Haustür is off limits" in log


def test_prefixed_names():
    from shikigami.skills.home import base_name

    assert base_name("homeassistant__GetLiveContext") == "GetLiveContext"
    assert is_read_tool("homeassistant__GetLiveContext") and is_read_tool("todo__get_items")


CAMERA_STATES = [
    {"entity_id": "camera.parkplatz", "attributes": {"friendly_name": "Parkplatz Letzte Aufnahme"}},
    {
        "entity_id": "camera.parkplatz_live_ansicht",
        "attributes": {"friendly_name": "Parkplatz Live-Ansicht"},
    },
    {"entity_id": "camera.haustur", "attributes": {"friendly_name": "Haustür Live-Ansicht"}},
    {"entity_id": "light.flur", "attributes": {"friendly_name": "Flur"}},
]


def _jpeg() -> bytes:
    import cv2
    import numpy as np

    ok, buf = cv2.imencode(".jpg", np.zeros((1200, 1600, 3), np.uint8))
    return bytes(buf)


def test_cameras_grouped_by_place_live_first():
    from shikigami.skills.cameras import HomeCameras, place_name

    assert place_name("Parkplatz Live-Ansicht") == "Parkplatz"
    assert place_name("Garten Letzte Aufnahme") == "Garten"
    assert place_name("Garage Kamera") == "Garage"
    cams = HomeCameras(httpx.AsyncClient(), None)
    cams.set_states(CAMERA_STATES)
    assert cams.places == {
        "Haustür": ["camera.haustur"],
        "Parkplatz": ["camera.parkplatz_live_ansicht", "camera.parkplatz"],
    }
    assert cams.find("parkplatz") == "Parkplatz"
    assert cams.find("Kamera am Parkplatz") == "Parkplatz"
    assert cams.find("Haustür Live-Ansicht") == "Haustür"
    assert cams.find("Garten") is None


def test_look_camera_snapshot_to_spoken_answer():
    from shikigami.skills.cameras import HomeCameras

    asked: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("camera.parkplatz_live_ansicht"):
            return httpx.Response(500, text="Error")  # live view down: the recording
        if request.url.path.endswith("camera.parkplatz"):
            return httpx.Response(200, content=_jpeg(), headers={"content-type": "image/jpeg"})
        return httpx.Response(500, text="Error")

    async def vision(jpeg, question, camera):
        asked.append((len(jpeg), question, camera))
        return "Am Parkplatz steht ein rotes Auto."

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://ha")
    cams = HomeCameras(http, vision, max_side=640)
    cams.set_states(CAMERA_STATES)
    out = asyncio.run(cams.look({"camera": "Parkplatz", "question": "Auto da?"}))
    assert out["ok"] and out["say"] == "Am Parkplatz steht ein rotes Auto." and not out["run_llm"]
    assert asked[0][1:] == ("Auto da?", "Parkplatz") and asked[0][0] < 50_000  # shrunk
    out = asyncio.run(cams.look({"camera": "Haustür"}))
    assert not out["ok"] and "no picture" in out["error"] and out["run_llm"]
    out = asyncio.run(cams.look({"camera": "Mond"}))
    assert not out["ok"] and "Parkplatz" in out["error"]
    assert is_read_tool("look_camera")
