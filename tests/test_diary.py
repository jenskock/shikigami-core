"""Today in brief for the prompt: visits, pets, touches, dozing, what it last saw."""

from datetime import datetime

from shikigami.brain.prompts import build_today
from shikigami.memory.diary import day_start, summarize_day
from shikigami.memory.store import Event, MemoryStore


def at(h: int, m: int = 0) -> float:
    return datetime(2026, 12, 18, h, m).timestamp()


def test_a_day_in_brief():
    events = [
        Event(at(9, 5), "person_arrived", {"name": "Jens"}),
        Event(at(9, 6), "heard", {"text": "hallo"}),  # in the chat already
        Event(at(9, 7), "face_seen", {}),  # noise
        Event(at(11), "object_appeared", {"label": "cat", "count": 1}),
        Event(at(12), "touch", {}),
        Event(at(12, 1), "touch", {}),
        Event(at(12, 2), "touch", {}),
        Event(at(13), "person_arrived", {"name": "unknown"}),
        Event(at(14, 10), "dozed", {}),
        Event(at(15, 30), "woke", {}),
        Event(at(16), "person_arrived", {"name": "Ella"}),
        Event(at(17, 45), "person_arrived", {"name": "Jens"}),
        Event(at(18), "looked", {"saw": "Jens hält eine Tasse."}),
    ]
    text = summarize_day(events, turns=5, now=at(19))
    assert text.splitlines() == [
        "- Jens came by twice (first at 09:05, last at 17:45)",
        "- Ella came by once (first at 16:00)",
        "- someone you don't know came into view once",
        "- a cat was there once",
        "- you talked with people 5 times",
        "- you were touched 3 times",
        "- you dozed from 14:10 to 15:30",
        "- last time you looked (18:00) you saw: Jens hält eine Tasse.",
    ]


def test_still_dozing_and_short_naps():
    events = [
        Event(at(10), "dozed", {}),
        Event(at(10, 1), "woke", {}),  # one minute: not worth saying
        Event(at(20), "dozed", {}),
    ]
    assert summarize_day(events, now=at(21)) == "- you dozed off at 20:00"


def test_nothing_happened_means_no_section():
    assert summarize_day([Event(at(9), "face_seen", {})], now=at(10)) == ""
    assert build_today("") == ""
    assert build_today("- a cat was there once").startswith("## Today\n")


def test_only_today_from_the_store(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    store.log_event("person_arrived", {"name": "Jens"})
    store.log_event("turn", {"input": "hi", "reply": "hallo"})
    store.log_event("sound", {"direction_deg": 10})
    start = day_start(datetime.now().timestamp())
    kinds = [e.kind for e in store.events_since(start, skip=("sound",))]
    assert kinds == ["person_arrived", "turn"]
    assert store.count_since("turn", start) == 1
    assert store.events_since(start + 86_400) == []
    assert [e.kind for e in store.recent_events(8, skip=("turn", "sound"))] == ["person_arrived"]


def test_searches_and_house_actions():
    events = [
        Event(at(10), "searched", {"query": "Öffnungszeiten Zoo Hannover", "ok": True}),
        Event(at(19, 30), "home", {"tool": "HassTurnOff", "target": "Wohnzimmer", "ok": True}),
        Event(at(19, 31), "home", {"tool": "HassTurnOn", "target": "Haustür", "ok": False,
                                   "refused": "Haustür is off limits"}),
    ]  # fmt: skip
    assert summarize_day(events, now=at(20)).splitlines() == [
        '- you looked up on the web: "Öffnungszeiten Zoo Hannover"',
        "- in the house you did: HassTurnOff Wohnzimmer (19:30); "
        "refused HassTurnOn Haustür (19:31)",
    ]


def test_passing_facts_show_their_age_and_expire(tmp_path):
    import time

    from shikigami.brain.prompts import format_memory
    from shikigami.memory.store import MemoryStore

    store = MemoryStore(tmp_path / "m.sqlite3")
    store.remember("husten", "Reizhusten", person="Jens", days=7)
    store.remember("lieblingsfarbe", "Blau", person="Jens")
    text = format_memory(store.facts(), ["Jens"])
    assert "husten: Reizhusten (passing, told today)" in text
    assert "lieblingsfarbe: Blau\n" in text + "\n"
    later = store.facts(now=time.time() + 8 * 86400)
    assert [f.key for f in later] == ["lieblingsfarbe"]  # the cough is forgotten
    assert [f.key for f in store.facts()] == ["lieblingsfarbe"]  # and deleted


def test_remember_tool_takes_days():
    from shikigami.brain.actions import parse_tool_call

    a = parse_tool_call("remember", {"key": "husten", "value": "Reizhusten", "days": 7})
    assert a.days == 7
