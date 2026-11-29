"""Sleep intent: rest the body, then power off — only when the human's words say so."""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from shikigami.app import loop as loop_mod
from shikigami.app.bus import EventBus
from shikigami.app.loop import BEDTIME_WORDS, App
from shikigami.brain.actions import SleepAction, parse_tool_call
from shikigami.config import load_config
from shikigami.memory.store import MemoryStore


class _Motion:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.wakes = 0
        self.moving = False

    async def rest(self) -> None:
        self.calls.append("rest")

    def wake(self) -> None:
        self.wakes += 1


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "_SLEEP_START_DELAY_S", 0.0)
    cfg = load_config()
    cfg.memory.path = str(tmp_path / "m.db")
    hal = SimpleNamespace(
        audio=SimpleNamespace(set_muted=lambda *_a, **_k: None),
        expression=SimpleNamespace(),
        motion=_Motion(),
        camera=None,
        backend="sim",
    )
    return App(
        cfg,
        hal,
        brain=None,
        memory=MemoryStore(cfg.memory.path),
        bus=EventBus(),
        log=logging.getLogger("test"),
        use_voice=False,
    )


@pytest.fixture
def shutdowns(monkeypatch):
    calls: list[tuple[str, ...]] = []

    class _Proc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(*args, **_kw):
        calls.append(args)
        return _Proc()

    monkeypatch.setattr(loop_mod.asyncio, "create_subprocess_exec", fake_exec)
    return calls


def _sleep(app: App, heard: str) -> None:
    async def run() -> None:
        await app._on_voice_heard(heard)
        await app.execute(SleepAction())
        if app._sleep_task is not None:
            await app._sleep_task

    asyncio.run(run())


@pytest.mark.parametrize(
    "text",
    [
        "Zeit zu schlafen",
        "Kogane, Zeit zu schlafen!",
        "Es ist Zeit zum Schlafen.",
        "Geh ins Bett.",
        "Ab ins Bett mit dir",
        "Schalt dich aus",
        "Schalte dich bitte mal aus.",
        "Mach dich aus",
        "Ausschalten!",
        "Fahr dich runter",
        "Herunterfahren bitte",
        "Gute Nacht, Kogane",
        "Feierabend für heute",
        "Leg dich schlafen",
        "Shut down",
        "turn yourself off",
    ],
)
def test_bedtime_words_match(text):
    assert BEDTIME_WORDS.search(text)


@pytest.mark.parametrize(
    "text", ["Ich bin müde.", "Zeit für Kaffee", "Sei mal still", "Wie geht es dir?"]
)
def test_other_words_are_no_bedtime(text):
    assert not BEDTIME_WORDS.search(text)


def test_sleep_is_a_tool():
    assert isinstance(parse_tool_call("sleep", {}), SleepAction)


def test_sleep_without_the_phrase_does_nothing(app, shutdowns):
    app.cfg.power.allow_shutdown = True
    _sleep(app, "Ich bin so müde heute.")  # the model must not decide this alone
    assert app.hal.motion.calls == []
    assert shutdowns == []


def test_sleep_rests_but_keeps_a_dev_machine_on(app, shutdowns):
    app.cfg.power.allow_shutdown = False  # the default: never power off a Mac
    _sleep(app, "Kogane, Zeit zu schlafen!")
    assert app.hal.motion.calls == ["rest"]
    assert app.hal.motion.wakes == 1  # power-off did not happen: body may move again
    assert app._posture == "lie"
    assert shutdowns == []


def test_sleep_rests_then_powers_off(app, shutdowns):
    app.cfg.power.allow_shutdown = True
    _sleep(app, "Zeit zum Schlafen")
    assert app.hal.motion.calls == ["rest"]
    assert shutdowns == [("sudo", "-n", "/usr/sbin/shutdown", "-h", "now")]


def test_pi_config_allows_shutdown_and_default_does_not(monkeypatch):
    assert load_config().power.allow_shutdown is False
    monkeypatch.setenv("SHIKIGAMI_CONFIG", "config/pi.yaml")
    assert load_config().power.allow_shutdown is True


def test_web_button_sleeps_without_spoken_words(app, shutdowns):
    app.cfg.power.allow_shutdown = True

    async def run() -> None:
        app._start_sleep(check_words=False)
        await app._sleep_task

    asyncio.run(run())
    assert app.hal.motion.calls == ["rest"]
    assert shutdowns == [("sudo", "-n", "/usr/sbin/shutdown", "-h", "now")]
