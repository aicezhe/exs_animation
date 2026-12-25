"""Cut a long board recording into 1 s clips by taking the N loudest peaks.

Why: loudness-threshold cutting (split_recordings.py) latches onto the board's low rumble and
finds empty pieces. Here the rumble is removed with a high-pass filter first, and exactly N peaks
are taken (the N loudest, at least --min-gap seconds apart). Each clip is flagged by how far its
peak is above the typical noise level (SNR in dB); weak ones are likely empty - check by ear.

Usage:
    python3 tools/cut_peaks.py "EXS audio take4/telegram.wav" --word telegram --count 30 --out tmp_out5/anna_board
Then listen:
    python3 tools/review_clips.py tmp_out5/anna_board --word telegram

Requires: numpy, scipy.
"""
import argparse
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 16000
CLIP = SR
HOP = 160            # 10 ms
FRAME = 800          # 50 ms energy window


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def save_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(x.astype("<i2").tobytes())


def envelope(x, cutoff):
    """Smoothed rms energy per 10 ms step, after removing everything below `cutoff` Hz."""
    sos = butter(4, cutoff, btype="highpass", fs=SR, output="sos")
    y = sosfilt(sos, x.astype(np.float64))
    n = (len(y) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    return np.sqrt((y[idx] ** 2).mean(axis=1)), y


def pick_peaks(env, count, min_gap_s, skip_s):
    env = env.copy()
    gap = int(min_gap_s * SR / HOP)
    env[: int(skip_s * SR / HOP)] = 0
    peaks = []
    for _ in range(count):
        i = int(np.argmax(env))
        if env[i] <= 0:
            break
        peaks.append(i)
        env[max(0, i - gap): i + gap + 1] = 0
    return sorted(peaks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--word", required=True)
    p.add_argument("--count", type=int, default=30, help="how many clips to take")
    p.add_argument("--speaker", default="anna_board")
    p.add_argument("--out", required=True)
    p.add_argument("--highpass", type=float, default=150.0, help="Hz, removes the rumble")
    p.add_argument("--min-gap", type=float, default=1.2, help="s between two peaks")
    p.add_argument("--skip-start", type=float, default=1.0, help="s ignored at the start (press-record noise)")
    p.add_argument("--weak-db", type=float, default=8.0, help="flag clips whose peak is less than this above noise")
    args = p.parse_args()

    x = read_wav(args.wav)
    env, y = envelope(x, args.highpass)
    noise = float(np.median(env)) + 1e-9
    peaks = pick_peaks(env, args.count, args.min_gap, args.skip_start)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    weak = 0
    for k, i in enumerate(peaks, 1):
        center = i * HOP + FRAME // 2
        # center on the loudest 200 ms around the peak, not on the single frame
        lo, hi = max(0, center - 8000), min(len(y), center + 8000)
        sm = np.convolve(np.abs(y[lo:hi]), np.ones(3200) / 3200, mode="same")
        center = lo + int(np.argmax(sm))
        s = min(max(center - CLIP // 2, 0), len(x) - CLIP)
        clip = x[s:s + CLIP]
        snr = 20 * np.log10(env[i] / noise)
        flag = ""
        if snr < args.weak_db:
            flag = "   <-- weak, probably empty"
            weak += 1
        save_wav(out / f"{args.word}.{args.speaker}.p.{k:02d}.wav", clip)
        print(f"{k:02d}  t={center / SR:6.1f}s  peak {int(np.abs(clip).max()):5d}  SNR {snr:5.1f} dB{flag}")
    print(f"\n{len(peaks)} clips in {out}; weak: {weak}. Noise level (median) {noise:.0f}.")


if __name__ == "__main__":
    main()
