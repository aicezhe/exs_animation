"""Record one word in 5 blocks (one per mode). Inside a block the script shows
SAY every 2 seconds; you say the word at each SAY. Clips are cut by known timing
(no loudness-based segmentation), each centered on the loudest moment.

Usage:
    python3 tools/record_blocks.py --word telegram

Requires: pip install pyserial numpy
Close Arduino Serial Monitor first. Say ONLY the chosen word, at each SAY.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from record_clips import (COUNTS, MODES, QUIET_PEAK, SAMPLE_RATE, center_clip,
                          find_port, save_wav)

LEAD_IN = 2.0     # s from block start to the first SAY
INTERVAL = 2.0    # s between SAY prompts
PRE = 0.3         # s of audio kept before each SAY (in case you start a bit early)
WINDOW = 1.5      # s of audio kept after each SAY
TAIL = 0.3        # s of extra recording at the end of the block


def block_seconds(count):
    return LEAD_IN + (count - 1) * INTERVAL + WINDOW + TAIL


def slice_block(x, count):
    """Cut `count` windows around the known SAY times and center a 1 s clip in each."""
    clips = []
    for k in range(count):
        say = LEAD_IN + k * INTERVAL
        start = int((say - PRE) * SAMPLE_RATE)
        end = int((say + WINDOW) * SAMPLE_RATE)
        window = x[start:end]
        clips.append(center_clip(window) if len(window) >= SAMPLE_RATE else None)
    return clips


def record_block(ser, word, count):
    need = int(block_seconds(count) * SAMPLE_RATE) * 2
    ser.reset_input_buffer()
    data = bytearray()
    next_k = 0
    deadline = time.time() + block_seconds(count) + 5
    while len(data) < need and time.time() < deadline:
        data += ser.read(min(4096, need - len(data)))
        t = len(data) / 2 / SAMPLE_RATE   # audio time, so prompts follow the recording
        while next_k < count and t >= LEAD_IN + next_k * INTERVAL:
            print(f"  {next_k + 1}/{count}  >>> SAY '{word}' NOW <<<", flush=True)
            next_k += 1
    if len(data) < need:
        sys.exit("\nNo audio from the board. Check cable, upload mic_stream, close Serial Monitor.")
    return np.frombuffer(bytes(data), dtype="<i2")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--word", required=True, help="telegram, elly, slack or focus")
    p.add_argument("--speaker", default="anna_board")
    p.add_argument("--out", default="tmp_clips/anna_board", help="output folder for 1 s clips")
    p.add_argument("--port", default=None)
    args = p.parse_args()

    import serial

    out = Path(args.out)
    blocks_dir = out.parent / (out.name + "_blocks")
    out.mkdir(parents=True, exist_ok=True)
    blocks_dir.mkdir(parents=True, exist_ok=True)

    ser = serial.Serial(args.port or find_port(), 921600, timeout=1)
    time.sleep(2)  # opening the port may reset the board

    print(f"Word: {args.word.upper()}. Say ONLY this word, and only at SAY.")
    for mode, (count, text) in enumerate(zip(COUNTS, MODES), 1):
        print(f"\nMODE {mode}/5: {text}")
        print(f"  {count} times, about {block_seconds(count):.0f} s. First SAY comes {LEAD_IN:.0f} s after the start.")
        input("  Get into position, press Enter to start... ")
        x = record_block(ser, args.word, count)
        save_wav(blocks_dir / f"{args.word}.{args.speaker}.m{mode}.block.wav", x)
        clips = slice_block(x, count)
        peaks = []
        for k, clip in enumerate(clips, 1):
            if clip is None:
                peaks.append("?")
                continue
            save_wav(out / f"{args.word}.{args.speaker}.m{mode}.{k:02d}.wav", clip)
            peak = int(np.abs(clip).max())
            peaks.append(f"{peak}{'(quiet)' if peak < QUIET_PEAK else ''}")
        print("  block done. peaks:", " ".join(peaks))

    ser.close()
    print(f"\nDone: {sum(COUNTS)} clips in {out}")


if __name__ == "__main__":
    main()
