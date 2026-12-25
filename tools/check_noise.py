"""Quick noise check of a recording (best: 10 s of silence, nobody speaking).

Usage:
    python3 tools/record_serial.py --out "EXS audio/silence.wav" --seconds 10
    python3 tools/check_noise.py "EXS audio/silence.wav"

Prints: DC offset, noise level, where the energy sits in frequency, whether the
noise repeats rhythmically (the "tun-tun-tun"), and how many sudden jumps there
are (a sign of lost samples).
Requires: numpy
"""
import sys
import wave

import numpy as np

BANDS = [(20, 100), (100, 300), (300, 1000), (1000, 4000), (4000, 8000)]


def main(path):
    w = wave.open(path)
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
    print(f"{path}: {len(x) / sr:.1f} s, {sr} Hz")

    dc = x.mean()
    xd = x - dc
    print(f"DC offset (mean): {dc:.0f}   noise rms: {xd.std():.0f}   peak: {int(np.abs(x).max())}")

    # where the energy is
    spec = np.abs(np.fft.rfft(xd * np.hanning(len(xd)))) ** 2
    freqs = np.fft.rfftfreq(len(xd), 1 / sr)
    total = spec[(freqs >= 20) & (freqs <= sr / 2)].sum()
    print("energy by frequency band:")
    for lo, hi in BANDS:
        share = spec[(freqs >= lo) & (freqs < hi)].sum() / total * 100
        print(f"  {lo:>5}-{hi:<5} Hz  {share:5.1f} %")

    # rhythmic pattern: autocorrelation of the loudness envelope
    win = int(0.02 * sr)
    env = np.sqrt(np.convolve(xd ** 2, np.ones(win) / win, mode="same"))[::win // 2]
    step = (win // 2) / sr                     # seconds per envelope sample
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    ac = ac / (ac[0] + 1e-9)
    lo_lag, hi_lag = int(0.05 / step), int(2.0 / step)
    lag = lo_lag + int(np.argmax(ac[lo_lag:hi_lag]))
    print(f"rhythm: strongest repeat every {lag * step:.2f} s ({1 / (lag * step):.1f} per second), strength {ac[lag]:.2f} (0 = none, 1 = perfectly regular)")

    # sudden jumps (lost samples, clicks)
    jumps = np.abs(np.diff(x)) > 8 * xd.std()
    print(f"sudden jumps: {int(jumps.sum())} in {len(x) / sr:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
