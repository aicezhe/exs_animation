"""Record one word as separate 1-second clips, no segmentation needed.

For every utterance the script prints SAY, records a 1.5 s window from the board
(firmware/mic_stream over USB), finds the loudest moment and saves a 1 s clip
centered on it. Labels are exact: one run = one word.

Usage:
    python3 tools/record_clips.py --word telegram
    python3 tools/record_clips.py --word elly --out tmp_clips/anna_board

Requires: pip install pyserial numpy
Close Arduino Serial Monitor first. Stay silent between SAY prompts.
"""
import argparse
import glob
import sys
import time
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000          # Hz, must match the sketch
CLIP_LEN = SAMPLE_RATE       # 1 s clip, as in training data
WINDOW_LEN = int(1.5 * SAMPLE_RATE)   # recorded window per utterance
PRE_WAIT = 0.8               # s between prompts (get ready)
COUNTS = [8, 6, 4, 4, 7]     # utterances per mode, same protocol as before
MODES = [
    "0.5 m from the board, normal voice",
    "1 m from the board, normal voice",
    "2 m from the board, normal voice",
    "1 m from the board, QUIET voice",
    "1 m from the board, normal voice, turn BACKGROUND NOISE on",
]
QUIET_PEAK = 1000            # int16 peak below this is flagged (rough guess, adjust by ear)


def find_port():
    ports = glob.glob("/dev/cu.usbmodem*")
    if not ports:
        sys.exit("No /dev/cu.usbmodem* port found. Check cable and the board.")
    return ports[0]


def read_exact(ser, n_bytes, timeout_s):
    data = bytearray()
    deadline = time.time() + timeout_s
    while len(data) < n_bytes and time.time() < deadline:
        data += ser.read(min(4096, n_bytes - len(data)))
    return bytes(data)


def center_clip(x):
    """Return CLIP_LEN samples of x centered on the loudest 50 ms."""
    env = np.convolve(np.abs(x.astype(np.float32)), np.ones(800) / 800, mode="same")
    center = int(np.argmax(env))
    start = min(max(center - CLIP_LEN // 2, 0), len(x) - CLIP_LEN)
    return x[start:start + CLIP_LEN]


def save_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.astype("<i2").tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--word", required=True, help="the word you will say: telegram, elly, slack, focus")
    p.add_argument("--speaker", default="anna_board")
    p.add_argument("--out", default="tmp_clips/anna_board", help="output folder")
    p.add_argument("--port", default=None)
    args = p.parse_args()

    import serial  # imported here so the helper functions can be tested without pyserial

    out = Path(args.out)
    raw_dir = out.parent / (out.name + "_raw")
    out.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    ser = serial.Serial(args.port or find_port(), 921600, timeout=1)
    time.sleep(2)  # opening the port may reset the board

    print(f"Word: {args.word.upper()}   total {sum(COUNTS)} clips. Say ONLY this word.")
    for mode, (count, text) in enumerate(zip(COUNTS, MODES), 1):
        print(f"\nMODE {mode}/5: {text}   ({count} times)")
        input("  Get into position, press Enter to start... ")
        for k in range(1, count + 1):
            print(f"  {k}/{count} get ready...", end="", flush=True)
            time.sleep(PRE_WAIT)
            print(" SAY", end="", flush=True)
            ser.reset_input_buffer()
            data = read_exact(ser, WINDOW_LEN * 2, 4)
            if len(data) < WINDOW_LEN * 2:
                sys.exit("\nNo audio from the board. Check cable, upload mic_stream, close Serial Monitor.")
            x = np.frombuffer(data, dtype="<i2")
            clip = center_clip(x)
            name = f"{args.word}.{args.speaker}.m{mode}.{k:02d}.wav"
            save_wav(out / name, clip)
            save_wav(raw_dir / name, x)
            peak = int(np.abs(clip).max())
            flag = "   <- quiet, check by ear" if peak < QUIET_PEAK else ""
            print(f"   peak {peak}{flag}", flush=True)

    ser.close()
    print(f"\nDone: {sum(COUNTS)} clips in {out}")


if __name__ == "__main__":
    main()
