"""Memory store round-trips (SQLite in tmp dir)."""

import sqlite3

from shikigami.brain.prompts import format_memory
from shikigami.memory.store import MemoryStore


def test_facts_roundtrip(tmp_path):
    m = MemoryStore(tmp_path / "m.sqlite3")
    m.remember("favorite_color", "blue")
    m.remember("favorite_color", "teal")  # upsert
    m.remember("name", "Jens")
    facts = {f.key: f.value for f in m.facts()}
    assert facts == {"favorite_color": "teal", "name": "Jens"}
    m.forget("name")
    assert [f.key for f in m.facts()] == ["favorite_color"]
    m.close()


def test_events_and_mood(tmp_path):
    m = MemoryStore(tmp_path / "m.sqlite3")
    m.log_event("heard", {"text": "hi"})
    m.log_event("turn", {"reply": "yo"})
    events = m.recent_events(10)
    assert [e.kind for e in events] == ["heard", "turn"]  # oldest first
    assert events[0].payload == {"text": "hi"}
    assert m.get_mood() == "neutral"
    m.set_mood("curious")
    assert m.get_mood() == "curious"
    m.close()


def test_facts_attach_to_people(tmp_path):
    m = MemoryStore(tmp_path / "m.sqlite3")
    m.remember("lieblingsfarbe", "Türkis und Blau", person="Ella")
    m.remember("lieblingsfarbe", "Grün", person="Jens")
    m.remember("lieblingsfarbe", "Türkis", person="ella")  # same person, other case: update
    m.remember("hund", "Milo")
    facts = {(f.person, f.key): f.value for f in m.facts()}
    assert facts == {
        ("Ella", "lieblingsfarbe"): "Türkis",
        ("Jens", "lieblingsfarbe"): "Grün",
        (None, "hund"): "Milo",
    }
    m.forget("lieblingsfarbe", person="Jens")
    assert ("Jens", "lieblingsfarbe") not in {(f.person, f.key) for f in m.facts()}
    m.close()


def test_old_store_keeps_its_facts_as_general(tmp_path):
    path = tmp_path / "m.sqlite3"
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE facts (key TEXT PRIMARY KEY, value TEXT NOT NULL, "
        "category TEXT NOT NULL DEFAULT 'fact', created_at REAL NOT NULL)"
    )
    db.execute("INSERT INTO facts VALUES ('Name', 'Jens', 'fact', 1.0)")
    db.commit()
    db.close()
    m = MemoryStore(path)
    assert [(f.person, f.key, f.value) for f in m.facts()] == [(None, "Name", "Jens")]
    m.remember("Name", "Ella", person="Ella")
    assert len(m.facts()) == 2
    m.close()


def test_memory_prompt_puts_people_in_view_first(tmp_path):
    m = MemoryStore(tmp_path / "m.sqlite3")
    m.remember("hobby", "Fußball", person="Anton")
    m.remember("lieblingsfarbe", "Blau", person="Ella")
    m.remember("hund", "Milo")
    text = format_memory(m.facts(), ["Ella"])
    assert text.index("About Ella (in view now):") < text.index("About Anton:")
    assert text.index("About Anton:") < text.index("General")
    assert "- lieblingsfarbe: Blau" in text and "- hund: Milo" in text
    assert format_memory([], ["Ella"]) == "- nothing yet"
    m.close()
