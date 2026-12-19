"""CLI: `uv run sim` (Mac buddy) or `uv run shikigami` (generic / Pi)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import signal
import sys

from .app.bus import NOT_PERSISTED, EventBus
from .app.loop import App
from .brain.agent import Brain
from .config import REPO_ROOT, Config, load_config
from .hal import create_hal, resolve_backend
from .memory.store import MemoryStore
from .personality.loader import load_personality


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="shikigami", description="shikigami-core robot companion")
    p.add_argument("--config", default=None, help="YAML config path (default: config/default.yaml)")
    p.add_argument("--backend", choices=["sim", "pidog", "picrawler"], default=None)
    p.add_argument("--text", default=None, help="run one turn with this text, then exit")
    p.add_argument("--mock", action="store_true", help="use the canned mock LLM (no network)")
    p.add_argument("--no-window", action="store_true", help="disable the sim face window")
    p.add_argument("--no-camera", action="store_true", help="disable the camera preview window")
    p.add_argument(
        "--camera-file", default=None, help="replay a video/image folder instead of the camera"
    )
    p.add_argument("--no-tts", action="store_true", help="disable speech output")
    p.add_argument("--no-stt", action="store_true", help="text input (disable mic/STT)")
    p.add_argument("--mic", action="store_true", help="force mic input + STT (default for `sim`)")
    p.add_argument("--text-input", action="store_true", help="type instead of speaking")
    p.add_argument("--log-level", default=None)
    return p.parse_args(argv)


def build_app(cfg: Config, log: logging.Logger) -> App:
    backend = resolve_backend(cfg.backend)
    hal = create_hal(backend, cfg)
    personality = load_personality(REPO_ROOT / cfg.personality.path)
    if lang := os.environ.get("SHIKIGAMI_LANGUAGE"):
        personality.language = lang
    if not cfg.stt.language and personality.language:
        cfg.stt.language = personality.language
    memory = MemoryStore(REPO_ROOT / cfg.memory.path)
    brain = Brain(cfg.llm, personality, memory, log=logging.getLogger("shikigami.brain"))
    bus = EventBus()

    async def _persist(e) -> None:
        if e.kind not in NOT_PERSISTED:
            memory.log_event(e.kind, e.payload)

    bus.subscribe("*", _persist)
    return App(cfg, hal, brain, memory, bus, log=log)


def _match_loguru_level(level: str) -> None:
    """Pipecat logs through loguru, which defaults to DEBUG and ignores ``log_level``.

    At DEBUG it writes the whole LLM context (system prompt + history, kilobytes)
    on every turn — on the Pi that floods the journal. Same level as our logging.
    """
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level=level.upper())


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv()
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.backend:
        cfg.backend = args.backend
    if args.mock:
        cfg.llm.mock = True
    if args.no_window:
        cfg.sim.window = False
    if args.no_camera:
        cfg.sim.camera_preview = False
        cfg.perception.track_faces = False
    if args.camera_file:
        cfg.camera.backend = "file"
        cfg.camera.file = args.camera_file
    if args.no_tts:
        cfg.tts.enabled = False
    if args.mic:
        cfg.sim.input = "mic"
        cfg.stt.enabled = True
    if args.text_input or args.no_stt:
        cfg.sim.input = "text"
        cfg.stt.enabled = False
    if args.log_level:
        cfg.log_level = args.log_level

    logging.basicConfig(
        level=getattr(
            logging, cfg.log_level.upper()
        ),  # AttributeError on a typo'd level = fail-fast
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    _match_loguru_level(cfg.log_level)
    log = logging.getLogger("shikigami")
    log.info("backend=%s llm=%s@%s", resolve_backend(cfg.backend), cfg.llm.model, cfg.llm.base_url)
    # Every I2C write (servo, OLED, battery) drops the GIL and has to get it back from
    # busy threads; at Python's default 5 ms a 12-servo frame took 37 ms on the Pi.
    sys.setswitchinterval(cfg.gil_switch_ms / 1000.0)

    app = build_app(cfg, log)

    async def run() -> None:
        # systemctl stop / restart sends SIGTERM; without a handler Python dies on the
        # spot and app.stop() never lowers the robot before its servos let go.
        with contextlib.suppress(NotImplementedError, RuntimeError):
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, app.request_stop)
        await app.start()
        try:
            if args.text is not None:
                await app.handle_text(args.text)
            else:
                await app.run()
        finally:
            # A failing stop must not hide why the app stopped (that error comes first).
            try:
                await app.stop()
            except Exception:
                log.exception("shutdown failed")

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run())
    return 0


def main_sim(argv: list[str] | None = None) -> int:
    """Mac entrypoint: `uv run sim` → mic on; backend from config/env (default picrawler).

    Pass ``--backend sim`` for the label-only sim HAL. SoftPicrawler is the default
    Mac path so ``uv run sim`` shows real gait/servo behaviour without env vars.
    """
    rest = list(sys.argv[1:] if argv is None else argv)
    return main(["--mic", *rest])


if __name__ == "__main__":
    sys.exit(main())
