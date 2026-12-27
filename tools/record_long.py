#!/usr/bin/env python3
"""Record a long audio file from the board (firmware/mic_stream) and save it as WAV segments.

Usage:
  python3 tools/record_long.py --minutes 30 --out "EXS audio speech" --name speech_it_podcast

Writes <out>/<name>_01.wav, <name>_02.wav, ... (one file per --segment minutes, default 10),
16 kHz, 16-bit, mono. Stop early with Ctrl+C: finished segments and the current one are kept.
The board must run mic_stream.ino and Serial Monitor must be closed.
"""
import argparse, glob, os, sys, time, wave
import numpy as np
import serial

RATE = 16000


def find_port():
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))
    if not ports:
        sys.exit("No /dev/cu.usbmodem* port found: plug the board in, close Serial Monitor.")
    return ports[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, required=True, help="total recording time")
    ap.add_argument("--segment", type=float, default=10, help="minutes per file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--port", default=None)
    ap.add_argument("--skip-start", type=float, default=2.0, help="seconds dropped after opening the port")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    port = a.port or find_port()
    print("port:", port)
    ser = serial.Serial(port, 115200, timeout=1)
    ser.reset_input_buffer()

    total_samples = int(a.minutes * 60 * RATE)
    seg_samples = int(a.segment * 60 * RATE)
    skip_samples = int(a.skip_start * RATE)
    got = 0          # samples received after the skip
    seen = 0         # samples received in total
    seg_idx = 0
    seg_got = 0
    wf = None
    leftover = b""
    t_start = time.time()
    last_report = t_start
    level_acc, level_n = 0.0, 0

    def open_seg():
        nonlocal wf, seg_idx, seg_got
        seg_idx += 1
        seg_got = 0
        path = os.path.join(a.out, f"{a.name}_{seg_idx:02d}.wav")
        wf = wave.open(path, "wb")
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(RATE)
        print("writing", path)

    try:
        while got < total_samples:
            data = ser.read(4096)
            if not data:
                if time.time() - t_start > 10 and seen == 0:
                    sys.exit("No data from the board. Is mic_stream.ino flashed? Serial Monitor closed?")
                continue
            data = leftover + data
            n = len(data) // 2
            leftover = data[n * 2:]
            x = np.frombuffer(data[:n * 2], dtype="<i2")
            seen += n
            if seen <= skip_samples:
                continue
            if seen - n < skip_samples:
                x = x[skip_samples - (seen - n):]
            while len(x):
                if wf is None:
                    open_seg()
                take = min(len(x), seg_samples - seg_got, total_samples - got)
                wf.writeframes(x[:take].tobytes())
                level_acc += float(np.sum(x[:take].astype(np.float64) ** 2)); level_n += take
                seg_got += take; got += take
                x = x[take:]
                if seg_got >= seg_samples or got >= total_samples:
                    wf.close(); wf = None
                if got >= total_samples:
                    break
            if time.time() - last_report > 60:
                rms = (level_acc / max(level_n, 1)) ** 0.5
                print(f"{got / RATE / 60:.1f} min recorded, rms {rms:.0f}")
                if rms < 20:
                    print("  WARNING: very quiet. Is the sound playing near the board?")
                level_acc, level_n = 0.0, 0
                last_report = time.time()
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        if wf is not None:
            wf.close()
        ser.close()
    print(f"done: {got / RATE / 60:.1f} min in {seg_idx} file(s) in {a.out}")


if __name__ == "__main__":
    main()
