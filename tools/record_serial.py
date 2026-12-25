"""Record audio streamed by firmware/mic_stream over USB and save it as a wav file.

Usage:
    python3 tools/record_serial.py --out "EXS audio/anna_board/Elly.wav" --seconds 150
    python3 tools/record_serial.py --out test.wav --seconds 10 --countdown 5

Requires: pip install pyserial
Close Arduino Serial Monitor first (only one program can hold the port).
"""
import argparse
import glob
import os
import sys
import time
import wave

import serial

SAMPLE_RATE = 16000   # Hz, must match the sketch
SAMPLE_WIDTH = 2      # bytes, 16-bit
CHANNELS = 1


def find_port():
    # macOS names for the XIAO ESP32-S3 USB serial device
    ports = glob.glob("/dev/cu.usbmodem*")
    if not ports:
        sys.exit("No /dev/cu.usbmodem* port found. Check cable, board, 'USB CDC On Boot: Enabled'.")
    return ports[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="output wav path")
    p.add_argument("--seconds", type=float, default=10, help="recording length")
    p.add_argument("--countdown", type=int, default=5, help="seconds before recording starts")
    p.add_argument("--port", default=None, help="serial port (auto-detected if omitted)")
    args = p.parse_args()

    port = args.port or find_port()
    ser = serial.Serial(port, 921600, timeout=1)
    time.sleep(2)  # opening the port may reset the board; let it start streaming

    for i in range(args.countdown, 0, -1):
        print(f"starting in {i}...", flush=True)
        time.sleep(1)
    ser.reset_input_buffer()  # drop everything streamed during the countdown

    need = int(args.seconds * SAMPLE_RATE) * SAMPLE_WIDTH
    data = bytearray()
    print("RECORDING - speak now", flush=True)
    deadline = time.time() + args.seconds + 5  # safety timeout
    last_report = time.time()
    while len(data) < need and time.time() < deadline:
        data += ser.read(min(4096, need - len(data)))
        if time.time() - last_report >= 30:  # progress line every 30 s
            print(f"  {len(data) / (SAMPLE_RATE * SAMPLE_WIDTH):.0f} s of {args.seconds:.0f} s", flush=True)
            last_report = time.time()
    ser.close()
    print("done", flush=True)

    if len(data) < need:
        sys.exit(f"Got only {len(data) / (SAMPLE_RATE * SAMPLE_WIDTH):.1f} s of audio, expected {args.seconds} s.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)  # create the output folder if missing
    with wave.open(args.out, "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(bytes(data))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
