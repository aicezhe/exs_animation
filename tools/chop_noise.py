"""Chop a long board recording of background sound into 1 s clips for the `noise` class.

No word detection: the file is simply cut into consecutive 1 s pieces (the first --skip-start seconds
are dropped: the press-record thump). Pieces that are completely silent are kept too, on purpose:
real silence of the board (with its rumble) is exactly what the model must learn to ignore.

Usage:
    python3 tools/chop_noise.py "EXS audio noise/room.wav" --tag room --out model/data_noise/anna_board
Output: <out>/noise.<speaker>.<tag>.NN.wav

Requires: numpy.
"""
import argparse
import wave
from pathlib import Path

import numpy as np

SR = 16000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--tag", required=True, help="short name of the sound, e.g. room, talk, keys, music, moves")
    p.add_argument("--speaker", default="anna_board")
    p.add_argument("--out", required=True)
    p.add_argument("--skip-start", type=float, default=2.0)
    args = p.parse_args()

    with wave.open(args.wav) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    x = x[int(args.skip_start * SR):]
    n = len(x) // SR
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    peaks = []
    for k in range(n):
        clip = x[k * SR:(k + 1) * SR]
        peaks.append(int(np.abs(clip).max()))
        with wave.open(str(out / f"noise.{args.speaker}.{args.tag}.{k + 1:02d}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(clip.tobytes())
    print(f"{n} clips in {out}; peak per clip: median {int(np.median(peaks))}, max {max(peaks)}")


if __name__ == "__main__":
    main()