"""Small persistent store (SQLite via stdlib): user facts, recent events, mood, face embeddings."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Fact:
    key: str
    value: str
    category: str
    created_at: float
    person: str | None = None  # who the fact is about; None = general / household
    expires_at: float | None = None  # short-lived ("hat Husten"); None = for good


@dataclass
class Event:
    ts: float
    kind: str
    payload: dict


class MemoryStore:
    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS facts (
                person TEXT NOT NULL DEFAULT '',
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'fact',
                created_at REAL NOT NULL,
                PRIMARY KEY (person, key)
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS faces_name ON faces(name);
            CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
            CREATE TABLE IF NOT EXISTS kv (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        self._migrate_facts()
        cols = {r["name"] for r in self._db.execute("PRAGMA table_info(facts)")}
        if "expires_at" not in cols:
            self._db.execute("ALTER TABLE facts ADD COLUMN expires_at REAL")
        self._db.commit()

    def _migrate_facts(self) -> None:
        """Older stores keyed facts by key alone: rebuild with a person column (kept general)."""
        cols = {r["name"] for r in self._db.execute("PRAGMA table_info(facts)")}
        if "person" in cols:
            return
        self._db.executescript(
            """
            ALTER TABLE facts RENAME TO facts_old;
            CREATE TABLE facts (
                person TEXT NOT NULL DEFAULT '',
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'fact',
                created_at REAL NOT NULL,
                PRIMARY KEY (person, key)
            );
            INSERT INTO facts(person, key, value, category, created_at)
                SELECT '', key, value, category, created_at FROM facts_old;
            DROP TABLE facts_old;
            """
        )

    def close(self) -> None:
        self._db.close()

    def remember(
        self,
        key: str,
        value: str,
        category: str = "fact",
        person: str | None = None,
        days: float | None = None,
    ) -> None:
        """Store or update a fact; ``person`` attaches it to someone (None = general).
        ``days``: a short-lived fact (a cough, an exam on Friday) that is forgotten then."""
        now = time.time()
        expires = now + days * 86400 if days else None
        self._db.execute(
            "INSERT INTO facts(person, key, value, category, created_at, expires_at) "
            "VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(person, key) DO UPDATE SET value=excluded.value, "
            "category=excluded.category, created_at=excluded.created_at, "
            "expires_at=excluded.expires_at",
            (self._person_name(person), key.strip(), value, category, now, expires),
        )
        self._db.commit()

    def forget(self, key: str, person: str | None = None) -> None:
        self._db.execute(
            "DELETE FROM facts WHERE key=? AND lower(person)=lower(?)",
            (key, person or ""),
        )
        self._db.commit()

    def facts(self, now: float | None = None) -> list[Fact]:
        """Every fact still valid; short-lived ones past their time are deleted."""
        now = time.time() if now is None else now
        gone = self._db.execute(
            "DELETE FROM facts WHERE expires_at IS NOT NULL AND expires_at < ?", (now,)
        )
        if gone.rowcount:
            self._db.commit()
        rows = self._db.execute("SELECT * FROM facts ORDER BY created_at").fetchall()
        return [
            Fact(
                r["key"],
                r["value"],
                r["category"],
                r["created_at"],
                r["person"] or None,
                r["expires_at"],
            )
            for r in rows
        ]

    def _person_name(self, person: str | None) -> str:
        """The stored spelling of a person already known under any case, else as given."""
        person = (person or "").strip()
        if not person:
            return ""
        row = self._db.execute(
            "SELECT person FROM facts WHERE lower(person)=lower(?) LIMIT 1", (person,)
        ).fetchone()
        return row["person"] if row else person

    def log_event(self, kind: str, payload: dict | None = None) -> None:
        self._db.execute(
            "INSERT INTO events(ts, kind, payload) VALUES(?,?,?)",
            (time.time(), kind, json.dumps(payload or {})),
        )
        self._db.commit()

    def recent_events(self, n: int = 8, skip: tuple[str, ...] = ()) -> list[Event]:
        """The last ``n`` events, oldest first, leaving out the kinds in ``skip``."""
        marks = ",".join("?" * len(skip))
        where = f"WHERE kind NOT IN ({marks}) " if skip else ""
        rows = self._db.execute(
            f"SELECT ts, kind, payload FROM events {where}ORDER BY id DESC LIMIT ?", (*skip, n)
        ).fetchall()
        return [Event(r["ts"], r["kind"], json.loads(r["payload"])) for r in reversed(rows)]

    def events_since(self, since: float, skip: tuple[str, ...] = ()) -> list[Event]:
        """Every event after ``since`` (wall clock), oldest first, without ``skip`` kinds."""
        marks = ",".join("?" * len(skip))
        extra = f" AND kind NOT IN ({marks})" if skip else ""
        rows = self._db.execute(
            f"SELECT ts, kind, payload FROM events WHERE ts >= ?{extra} ORDER BY id",
            (since, *skip),
        ).fetchall()
        return [Event(r["ts"], r["kind"], json.loads(r["payload"])) for r in rows]

    def count_since(self, kind: str, since: float) -> int:
        row = self._db.execute(
            "SELECT count(*) AS n FROM events WHERE kind = ? AND ts >= ?", (kind, since)
        ).fetchone()
        return int(row["n"])

    def recent_turns(self, n: int, since: float = 0.0) -> list[Event]:
        """The last ``n`` conversation turns (event ``turn``) after ``since``, oldest first."""
        rows = self._db.execute(
            "SELECT ts, kind, payload FROM events WHERE kind = 'turn' AND ts >= ? "
            "ORDER BY id DESC LIMIT ?",
            (since, n),
        ).fetchall()
        return [Event(r["ts"], r["kind"], json.loads(r["payload"])) for r in reversed(rows)]

    def set_mood(self, mood: str) -> None:
        self._db.execute(
            "INSERT INTO kv(key, value, updated_at) VALUES('mood', ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (mood, time.time()),
        )
        self._db.commit()

    def get_mood(self, default: str = "neutral") -> str:
        row = self._db.execute("SELECT value FROM kv WHERE key='mood'").fetchone()
        return row["value"] if row else default

    def set_value(self, key: str, value: str) -> None:
        self._db.execute(
            "INSERT INTO kv(key, value, updated_at) VALUES(?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, value, time.time()),
        )
        self._db.commit()

    def get_value(self, key: str, default: str | None = None) -> str | None:
        row = self._db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def add_face(self, name: str, embedding: bytes) -> None:
        self._db.execute(
            "INSERT INTO faces(name, embedding, created_at) VALUES(?,?,?)",
            (name, embedding, time.time()),
        )
        self._db.commit()

    def faces(self) -> list[tuple[str, bytes]]:
        rows = self._db.execute("SELECT name, embedding FROM faces ORDER BY id").fetchall()
        return [(r["name"], bytes(r["embedding"])) for r in rows]

    def face_names(self) -> list[str]:
        rows = self._db.execute(
            "SELECT name, COUNT(*) AS n FROM faces GROUP BY name ORDER BY name"
        ).fetchall()
        return [r["name"] for r in rows]

    def forget_face(self, name: str) -> int:
        """Delete all embeddings for ``name`` (case-insensitive). Returns rows removed."""
        cur = self._db.execute("DELETE FROM faces WHERE lower(name)=lower(?)", (name,))
        self._db.commit()
        return cur.rowcount

    def prune_faces(self, name: str, keep: int) -> None:
        """Keep only the newest ``keep`` embeddings for ``name``."""
        self._db.execute(
            "DELETE FROM faces WHERE name=? AND id NOT IN "
            "(SELECT id FROM faces WHERE name=? ORDER BY id DESC LIMIT ?)",
            (name, name, keep),
        )
        self._db.commit()
