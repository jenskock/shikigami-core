#!/usr/bin/env python3
"""Record Kogane's interjections ("Huch!", "Hm…", "Oh, hey!") once, in its own voice.

Uses the TTS voice from the config and .env (the same as for speech) and writes one
WAV per phrase to ``sounds.lines_dir/<voice>/``. Only missing phrases are made, so a
second run costs nothing; ``--force`` makes them all again. After a voice change, run
it again: the new voice gets its own folder.

On the robot (its voice, its .env): make voice-lines
Locally: uv run python scripts/make_voice_lines.py [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from shikigami.config import REPO_ROOT, load_config
from shikigami.voice.voice_lines import PHRASES, make_all


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="make every phrase again")
    args = ap.parse_args()
    load_dotenv()
    cfg = load_config()
    root = Path(cfg.sounds.lines_dir)
    if not root.is_absolute():
        root = REPO_ROOT / root
    total = sum(len(v) for v in PHRASES.values())
    print(f"voice: {cfg.tts.provider} {cfg.tts.model} {cfg.tts.voice} ({total} phrases)")
    folder, made, kept = make_all(cfg, root, force=args.force)
    print(f"{made} made, {kept} already there -> {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
