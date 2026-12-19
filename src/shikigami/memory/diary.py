"""What happened today, as a few short lines for the LLM prompt (V2 phase 7).

The live prompt already gets the last few raw events. This is the day in brief, so
Kogane can bring things up on its own ("Ella war heute schon da", "you petted me three
times"): who came by and when, pets, touches, obstacles, what it last looked at, how
much it talked, when it dozed. Built from the event log (``memory/store.py``) since the
start of the local day, in English like the rest of the prompt.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterable
from datetime import datetime

from .store import Event

# Kinds that say nothing about the day (or are covered elsewhere: turns, heard).
IGNORED = frozenset({"face_seen", "face_lost", "sound", "heard", "turn"})


def day_start(now: float) -> float:
    """Local midnight before ``now`` (wall clock)."""
    d = datetime.fromtimestamp(now)
    return d.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def _hm(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M")


def _times(n: int) -> str:
    return "once" if n == 1 else "twice" if n == 2 else f"{n} times"


def _clip(text: str, n: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def summarize_day(events: Iterable[Event], turns: int = 0, now: float | None = None) -> str:
    """A few lines about today, oldest facts first. "" when nothing happened.

    ``events`` are today's events (any order); ``turns`` the number of conversation
    turns today.
    """
    now = time.time() if now is None else now
    visits: dict[str, list[float]] = {}
    pets: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    looked: Event | None = None
    learned: list[str] = []
    dozes: list[tuple[float, float | None]] = []
    searches: list[str] = []
    house: list[str] = []
    for e in sorted(events, key=lambda e: e.ts):
        p = e.payload or {}
        if e.kind in IGNORED:
            continue
        if e.kind == "person_arrived":
            name = str(p.get("name") or "unknown")
            visits.setdefault(name, []).append(e.ts)
        elif e.kind == "object_appeared" and p.get("label"):
            pets[str(p["label"])] += 1
        elif e.kind == "looked" and p.get("saw"):
            looked = e
        elif e.kind == "face_learned" and p.get("name"):
            learned.append(str(p["name"]))
        elif e.kind == "searched" and p.get("query"):
            searches.append(str(p["query"]))
        elif e.kind == "home" and p.get("tool"):
            target = f" {p['target']}" if p.get("target") else ""
            what = f"{p['tool']}{target}"
            if p.get("refused"):
                house.append(f"refused {what} ({_hm(e.ts)})")
            elif p.get("ok"):
                house.append(f"{what} ({_hm(e.ts)})")
        elif e.kind == "dozed":
            dozes.append((e.ts, None))
        elif e.kind == "woke" and dozes and dozes[-1][1] is None:
            dozes[-1] = (dozes[-1][0], e.ts)
        else:
            kinds[e.kind] += 1

    lines: list[str] = []
    known = {n: ts for n, ts in visits.items() if n != "unknown"}
    for name, ts in sorted(known.items(), key=lambda kv: kv[1][0]):
        when = _hm(ts[0]) if len(ts) == 1 else f"{_hm(ts[0])}, last at {_hm(ts[-1])}"
        lines.append(f"{name} came by {_times(len(ts))} (first at {when})")
    if "unknown" in visits:
        lines.append(f"someone you don't know came into view {_times(len(visits['unknown']))}")
    for name in learned:
        lines.append(f"you learned {name}'s face")
    for label, n in pets.most_common():
        lines.append(f"a {label} was there {_times(n)}")
    if turns:
        lines.append(f"you talked with people {_times(turns)}")
    if kinds["touch"]:
        lines.append(f"you were touched {_times(kinds['touch'])}")
    if kinds["obstacle"]:
        lines.append(f"you stopped for an obstacle {_times(kinds['obstacle'])}")
    for start, end in dozes[-2:]:
        if end is None:
            lines.append(f"you dozed off at {_hm(start)}")
        elif end - start >= 120:
            lines.append(f"you dozed from {_hm(start)} to {_hm(end)}")
    if searches:
        recent = ", ".join(f'"{_clip(q, 40)}"' for q in searches[-3:])
        lines.append(f"you looked up on the web: {recent}")
    if house:
        lines.append(f"in the house you did: {'; '.join(house[-3:])}")
    if looked is not None:
        lines.append(
            f"last time you looked ({_hm(looked.ts)}) you saw: {_clip(looked.payload['saw'])}"
        )
    return "\n".join(f"- {line}" for line in lines)
