#!/usr/bin/env python3
"""Check a recorded WAV for a 1-byte shift (garbage, peak 32767) and write <name>_fixed.wav if it is shifted.

Usage: python3 tools/fix_byte_shift.py "EXS audio anna_s2/elly_01.wav"
The original file is not changed.
"""
import sys, wave
import numpy as np


def rough(b):
    v = np.frombuffer(b[: len(b) // 2 * 2], dtype="<i2").astype(np.float64)
    v -= v.mean()
    return float(np.sum(v[1:] * v[:-1]) / (np.sum(v * v) + 1e-9))


def main():
    for path in sys.argv[1:]:
        w = wave.open(path)
        raw = w.readframes(w.getnframes())
        w.close()
        a, b = rough(raw), rough(raw[1:])
        x = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2")
        print(f"{path}: roughness offset0 {a:.3f}, offset1 {b:.3f}, median abs {int(np.median(np.abs(x)))}")
        if b > a:
            out_path = path[:-4] + "_fixed.wav"
            y = raw[1:]
            y = y[: len(y) // 2 * 2]
            o = wave.open(out_path, "wb")
            o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000)
            o.writeframes(y); o.close()
            z = np.frombuffer(y, dtype="<i2")
            print(f"  SHIFTED by 1 byte -> wrote {out_path} (median abs now {int(np.median(np.abs(z)))})")
        else:
            print("  aligned, nothing written")


if __name__ == "__main__":
    main()
