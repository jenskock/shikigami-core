#!/usr/bin/env python3
"""Record Kogane's interjections ("Huch!", "Hm…", "Oh, hey!") once, in its own voice.

Uses the TTS voice from the config and .env (the same as for speech) and writes one
WAV per phrase to ``sounds.lines_dir/<voice>/``. Only missing phrases are made, so a
second run costs nothing; ``--force`` makes them all again. After a voice change, run
it again: the new voice gets its own folder.

Made on the Mac with the robot's config (`make voice-lines`), copied to the Pi by
`make deploy`. Listen to them: `make voice-lines-play` (or `--play thinking yawn`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from shikigami.config import REPO_ROOT, load_config
from shikigami.voice.voice_lines import MANIFEST, PHRASES, make_all, voice_key


def play(folder: Path, moments: list[str]) -> int:
    import numpy as np
    import sounddevice as sd

    from shikigami.voice.piper_http import wav_pcm

    manifest = folder / MANIFEST
    if not manifest.exists():
        print(f"no lines in {folder}: make them first (make voice-lines)")
        return 1
    lines = json.loads(manifest.read_text())["lines"]
    unknown = [m for m in moments if m not in lines]
    if unknown:
        print(f"unknown moment(s) {unknown}; there are: {', '.join(lines)}")
        return 1
    for moment in moments or list(lines):
        print(f"\n{moment}")
        for entry in lines[moment]:
            path = folder / entry["file"]
            if not path.exists():
                print(f"  (missing) {entry['text']}")
                continue
            pcm, rate = wav_pcm(path.read_bytes())
            samples = np.frombuffer(pcm, dtype=np.int16)
            print(f"  {entry['text']:<22} {len(samples) / rate:4.1f} s  {path.name}")
            sd.play(samples, rate, blocking=True)
            time.sleep(0.6)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="make every phrase again")
    ap.add_argument(
        "--play",
        nargs="*",
        metavar="MOMENT",
        help="play the lines (all, or only these moments) instead of making them",
    )
    args = ap.parse_args()
    load_dotenv()
    cfg = load_config()
    root = Path(cfg.sounds.lines_dir)
    if not root.is_absolute():
        root = REPO_ROOT / root
    if args.play is not None:
        return play(root / voice_key(cfg), args.play)
    total = sum(len(v) for v in PHRASES.values())
    print(f"voice: {cfg.tts.provider} {cfg.tts.model} {cfg.tts.voice} ({total} phrases)")
    folder, made, kept = make_all(cfg, root, force=args.force)
    print(f"{made} made, {kept} already there -> {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
