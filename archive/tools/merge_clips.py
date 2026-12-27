"""Merge several clip folders into one and print the final count per word.

Clip names must look like <word>.<speaker>.m<mode>.<NN>.wav (what split_recordings.py
and record_manual.py produce). Clips are COPIED with new numbers (NN) so names
never collide, and the same naming pattern is kept. Sources are never changed.

Usage:
    python3 tools/merge_clips.py DEST SRC [SRC ...]
    python3 tools/merge_clips.py DEST SRC [SRC ...] --dry-run     # only count
"""
import argparse
import re
import shutil
from collections import Counter
from pathlib import Path

PATTERN = re.compile(r"^(?P<word>[a-z]+)\.(?P<speaker>[^.]+)\.m(?P<mode>\d+)\.(?P<num>\d+)\.wav$")
WORDS = ["telegram", "elly", "slack", "focus"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", help="output folder (created if missing)")
    p.add_argument("sources", nargs="+", help="folders with clips")
    p.add_argument("--dry-run", action="store_true", help="only count, copy nothing")
    args = p.parse_args()

    dest = Path(args.dest)
    last = {}  # (word, speaker, mode) -> highest number already used in dest
    final = Counter()
    if dest.exists():
        for f in dest.glob("*.wav"):
            m = PATTERN.match(f.name)
            if m:
                key = (m["word"], m["speaker"], m["mode"])
                last[key] = max(last.get(key, 0), int(m["num"]))
                final[m["word"]] += 1
    if not args.dry_run:
        dest.mkdir(parents=True, exist_ok=True)

    print(f"{'source':<32}" + "".join(f"{w:>10}" for w in WORDS) + f"{'total':>8}")
    for src in map(Path, args.sources):
        if not src.is_dir():
            print(f"{str(src):<32} (folder not found, skipped)")
            continue
        added = Counter()
        for f in sorted(src.glob("*.wav")):
            m = PATTERN.match(f.name)
            if not m:
                print(f"  skipped (unexpected name): {f.name}")
                continue
            key = (m["word"], m["speaker"], m["mode"])
            last[key] = last.get(key, 0) + 1
            if not args.dry_run:
                shutil.copy2(f, dest / f"{m['word']}.{m['speaker']}.m{m['mode']}.{last[key]:02d}.wav")
            added[m["word"]] += 1
            final[m["word"]] += 1
        print(f"{str(src):<32}" + "".join(f"{added[w]:>10}" for w in WORDS) + f"{sum(added.values()):>8}")

    print(f"{'FINAL' + (' (dry run)' if args.dry_run else ''):<32}" + "".join(f"{final[w]:>10}" for w in WORDS) + f"{sum(final.values()):>8}")
    if not args.dry_run:
        print(f"copied into {dest}")


if __name__ == "__main__":
    main()
