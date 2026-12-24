"""Play clips one by one and keep or reject each with a single key (macOS: uses afplay).

Usage:
    python3 tools/review_clips.py tmp_out/anna_board
    python3 tools/review_clips.py tmp_out/anna_board --word telegram

Keys after each clip:
    Enter  keep
    d      reject (moved to <folder>_rejected, not deleted)
    r      replay
    q      quit (progress is saved; kept clips are skipped on the next run)
"""
import argparse
import shutil
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", help="folder with the clips, e.g. tmp_out/anna_board")
    p.add_argument("--word", default="", help="only clips whose name starts with this word")
    args = p.parse_args()

    folder = Path(args.folder)
    rejected = folder.parent / (folder.name + "_rejected")
    rejected.mkdir(exist_ok=True)
    kept_log = rejected / "kept.txt"
    kept = set(kept_log.read_text().split("\n")) if kept_log.exists() else set()

    files = [f for f in sorted(folder.glob(f"{args.word}*.wav")) if f.name not in kept]
    total = len(files)
    print(f"{total} clips to review")

    n_rejected = 0
    for i, f in enumerate(files, 1):
        while True:
            subprocess.run(["afplay", str(f)])
            answer = input(f"[{i}/{total}] {f.name}   Enter=keep  d=reject  r=replay  q=quit > ").strip().lower()
            if answer != "r":
                break
        if answer == "q":
            break
        if answer == "d":
            shutil.move(str(f), str(rejected / f.name))
            n_rejected += 1
        else:
            with open(kept_log, "a") as log:
                log.write(f.name + "\n")

    print(f"done: rejected {n_rejected}, left in {folder}: {len(list(folder.glob('*.wav')))}")


if __name__ == "__main__":
    main()
