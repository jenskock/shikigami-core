"""After a restart the last turns come back into the prompt."""

import time

from shikigami.brain.prompts import build_situation, format_earlier_turns
from shikigami.memory.store import Event, MemoryStore


def test_recent_turns_newest_n_oldest_first_and_not_too_old(tmp_path):
    store = MemoryStore(tmp_path / "m.db")
    for i in range(5):
        store.log_event("turn", {"input": f"frage {i}", "reply": f"antwort {i}"})
        store.log_event("face_seen", {})
    turns = store.recent_turns(3)
    assert [t.payload["input"] for t in turns] == ["frage 2", "frage 3", "frage 4"]
    assert store.recent_turns(3, since=time.time() + 60) == []


def test_format_marks_the_past_and_own_lines():
    ts = time.mktime((2026, 12, 12, 19, 38, 0, 0, 0, -1))
    turns = [
        Event(ts, "turn", {"input": "Das Haus vom Nikolaus war gelb und grün.", "reply": "Schön!"}),
        Event(ts, "turn", {"input": "(Nobody said this. You noticed it yourself: Jens is back)",
                           "reply": "Hey Jens!"}),
        Event(ts, "turn", {"input": "", "reply": ""}),
    ]  # fmt: skip
    text = format_earlier_turns(turns)
    assert text.startswith("## Earlier conversation")
    assert "[Sat 19:38] Human: Das Haus vom Nikolaus war gelb und grün." in text
    assert "[Sat 19:38] You: Schön!" in text
    assert "(you spoke up on your own: Jens is back)" in text
    assert text.count("[Sat 19:38]") == 4  # the empty turn is skipped
    assert format_earlier_turns([]) == ""


def test_situation_leaves_turns_out():
    events = [Event(0.0, "turn", {"input": "hi"}), Event(0.0, "person_arrived", {"name": "Jens"})]
    text = build_situation(events, {})
    assert "person_arrived" in text and '"hi"' not in text


def test_a_new_session_puts_the_last_turns_into_the_system_prompt(tmp_path):
    from types import SimpleNamespace

    from pipecat.processors.aggregators.llm_context import LLMContext

    from shikigami.brain.agent import Brain
    from shikigami.config import REPO_ROOT, Config, LLMConfig
    from shikigami.personality.loader import load_personality
    from shikigami.voice.pipeline import VoiceSession

    cfg = Config()
    cfg.memory.path = str(tmp_path / "m.db")
    cfg.memory.history_turns = 2
    memory = MemoryStore(cfg.memory.path)
    for said in ("eins", "zwei", "drei"):  # the session before the restart
        memory.log_event("turn", {"input": said, "reply": "ok"})
    brain = Brain(
        LLMConfig(mock=False), load_personality(REPO_ROOT / "config" / "personality.yaml"), memory
    )
    session = VoiceSession(
        cfg, brain, memory,
        execute=lambda _a: None, expression=SimpleNamespace(), moving=lambda: False,
        on_level=None, state=lambda: {"mood": "neutral"}, events=lambda: [],
        note_tool_line=lambda _a: None,
    )  # fmt: skip
    session._earlier = session._load_earlier()  # what _start_pipeline does first
    context = LLMContext(messages=[{"role": "user", "content": "Weißt du noch?"}])
    session.prepare_context(context)
    system = context.messages[0]["content"]
    assert "## Earlier conversation" in system
    assert "Human: zwei" in system and "Human: drei" in system
    assert "Human: eins" not in system  # only the last 2
    cfg.memory.history_turns = 0
    assert session._load_earlier() == ""
