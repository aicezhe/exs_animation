"""Make synthetic 1-second clips of our four words with the voices built into macOS (say + ffmpeg).

Each (voice, word, speed) becomes one clip, saved in the same naming pattern as the real data:
    model/data_tts/<voice>/<word>.tts_<voice>.m<speed number>.01.wav
The folder is outside model/data on purpose: synthetic clips go into training only, never into a test.
Every voice is a separate "speaker" folder, so the clips can be played through the board with
tools/record_playback.py --src model/data_tts --speakers all

Usage:
    python3 tools/make_tts_clips.py --list                  # show the voices that would be used
    python3 tools/make_tts_clips.py --max-voices 3          # quick test
    python3 tools/make_tts_clips.py                         # all voices, 3 speeds

Requires: macOS (say), ffmpeg on PATH, numpy.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
CLIP = SAMPLE_RATE                       # 1 s
WORDS = ["telegram", "elly", "slack", "focus"]
NOVELTY = {"Albert", "Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Good News", "Jester",
           "Organ", "Superstar", "Trinoids", "Whisper", "Wobble", "Zarvox", "Fred", "Junior", "Kathy", "Ralph"}
PEAKS = [1500, 3000, 6000]               # int16 peaks, roughly the board (2000-3000) up to phone-like levels
VOICE_LINE = re.compile(r"^(.+?)\s+([a-z]{2})_([A-Z]{2})\s+#")   # long names have only one space before the locale


def list_voices(langs):
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    voices = []
    for line in out.splitlines():
        m = VOICE_LINE.match(line.strip())
        if m and m.group(2) in langs and m.group(1) not in NOVELTY:
            voices.append((m.group(1), f"{m.group(2)}_{m.group(3)}"))
    return voices


def slug(voice):
    return re.sub(r"[^a-z0-9]+", "_", voice.lower()).strip("_")


def synthesize(voice, word, rate):
    """Return int16 samples at 16 kHz mono (say writes AIFF, ffmpeg converts and pipes it back)."""
    tmp = Path("/tmp") / f"tts_{slug(voice)}_{word}_{rate}.aiff"
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(tmp), word], check=True)
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(tmp), "-ar", str(SAMPLE_RATE), "-ac", "1",
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    tmp.unlink(missing_ok=True)
    return np.frombuffer(pcm, dtype="<i2")


def to_clip(x, peak, rng):
    """Cut the silence around the word, center it in 1 s, set the peak level, add a faint noise floor."""
    x = x.astype(np.float32)
    frame = SAMPLE_RATE // 100
    n = len(x) // frame
    env = np.sqrt((x[:n * frame].reshape(n, frame) ** 2).mean(axis=1)) if n else np.zeros(1)
    active = np.where(env > 0.1 * env.max())[0] if env.max() > 0 else np.array([])
    if len(active) == 0:
        return None
    start, end = active[0] * frame, (active[-1] + 1) * frame
    word = x[start:end]
    if len(word) > CLIP:                 # longer than 1 s: keep the loudest 1 s
        env_w = np.convolve(np.abs(word), np.ones(800) / 800, mode="same")
        c = int(np.argmax(env_w))
        s = min(max(c - CLIP // 2, 0), len(word) - CLIP)
        word = word[s:s + CLIP]
    clip = np.zeros(CLIP, dtype=np.float32)
    offset = (CLIP - len(word)) // 2
    clip[offset:offset + len(word)] = word
    clip *= peak / max(np.abs(clip).max(), 1.0)
    clip += rng.normal(0, 4, CLIP)       # no digital silence: real recordings always have a noise floor
    return np.clip(clip, -32768, 32767).astype("<i2")


def save_wav(path, samples):
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="model/data_tts")
    p.add_argument("--langs", nargs="+", default=["en", "it"], help="language codes of the voices")
    p.add_argument("--rates", nargs="+", type=int, default=[140, 175, 210], help="speeds in words per minute")
    p.add_argument("--max-voices", type=int, default=None)
    p.add_argument("--list", action="store_true", help="only print the voices")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not shutil.which("say"):
        sys.exit("The 'say' command was not found: this script runs on macOS only.")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH.")

    voices = list_voices(set(args.langs))
    if args.max_voices:
        voices = voices[:args.max_voices]
    print(f"{len(voices)} voices: " + ", ".join(f"{v} ({loc})" for v, loc in voices))
    if args.list:
        return

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    total = skipped = 0
    for voice, _ in voices:
        folder = out / slug(voice)
        folder.mkdir(parents=True, exist_ok=True)
        for word in WORDS:
            for k, rate in enumerate(args.rates, 1):
                clip = to_clip(synthesize(voice, word, rate), PEAKS[int(rng.integers(len(PEAKS)))], rng)
                if clip is None:
                    skipped += 1
                    print(f"  {voice} / {word} / {rate}: no sound, skipped")
                    continue
                save_wav(folder / f"{word}.tts_{slug(voice)}.m{k}.01.wav", clip)
                total += 1
        print(f"  {voice}: done", flush=True)
    print(f"\n{total} clips in {out} ({skipped} skipped)")


if __name__ == "__main__":
    main()
