# Cleanup plan (stage 1: nothing has been moved or changed)

Scope: the whole project except `.venv`, `.git`, `.round8_cache`, all data (`model/data*`, `model/data_*`), all audio (`EXS audio*`), `secrets.h`, `.env.local`. Those are not touched.
Proposed archive: `archive/` at the project root with a mirrored structure (`archive/model/...`, `archive/tools/...`, `archive/firmware/...`, `archive/tmp/...`, `archive/root/...`). Files are moved with `git mv` when tracked and `mv` otherwise. Nothing is deleted, nothing is committed.

## How the dependencies were checked

`grep` for `import`, file names, paths and `subprocess` over `model/*.py`, `tools/*.py`, `firmware/*`, `server/*`, `docs/*`.
Findings that decide the plan:

- The import chain of the current experiments is `round10 -> round9 -> round8 -> round7 -> round6 -> board_experiments.py` (`bm`). **`board_experiments.py` (rounds 1-2 base module) must stay.** No current script imports rounds 3, 3b, 4, 5, 5b (only `export_for_board.py` imports round 5, and round 5b imports round 5).
- `make_experiments_summary.py` and `verify_experiments_summary.py` (current, they build `EXPERIMENTS_SUMMARY.md`) **read the csv/md files of rounds 1-5** (`board_experiments_results.csv`, `..._round3.csv`, `3b`, `4`, `5`, `5b`), `results.md`, `export/EXPORT_REPORT.md`, `export/REFERENCE_OUTPUTS.md`, `export_v2/...`.
- `board_experiments_round8.py` (`export_v3()`) reads `export_v2/FEATURES_SPEC.md`; round 10 (`export_v4()`) reads `export_v3/FEATURES_SPEC.md`.
- No current file uses `tools/split_recordings.py`, `merge_clips.py`, `record_blocks.py`, `record_clips.py` (they are only named in each other's docstrings and in the docstring of `cut_peaks.py`).
- `firmware/exs_assistant/exs_board_model.h` is **byte-identical to the one in `exs_features_test/` and `exs_model_test/` and differs from `export_v3` and `export_v4`** (md5 de4c5f59... vs 559e91bd... and 549d2074...): the board firmware does **not** contain the latest model yet. The three `exs_features.h` are identical.

## Table

Legend: **stays** = not moved; **archive** = moves to `archive/<same path>`; **fix paths** = moves/stays but a current script needs a path edit (listed in the third section).

### Root

| path | decision | reason |
|---|---|---|
| `README.md` | stays (rewritten in stage 2) | project description; will get the project map |
| `CONTEXT.md` | stays | style and theme rules of `docs/` |
| `NAVIGATION.md` | stays (merged into the new README in stage 2, then kept as is) | map written in round 9; the new README supersedes it |
| `results.md` | stays | read by `make_experiments_summary.py` (round-0 numbers) |
| `exs_export.zip`, `exs_export_v2.zip` | archive -> `archive/root/` | zips of old exports v1/v2 (untracked, yours; see "Disputed") |
| `round6_smoke.csv` | archive -> `archive/root/` | scratch output of round 6 smoke test; round 6 recreates it only in smoke mode |
| `tmp_clips/`, `tmp_old_anna_12/`, `tmp_out*/` (13 dirs), `tmp_out*_review/`, `tmp_src/`, `tmp_src3/`, `tmp_src4/`, `tmp_src5/` | archive -> `archive/tmp/` | temporary results of the early cutting (Dec 24-25); no script depends on them (only docstring examples in `tools/cut_peaks.py`, `review_clips.py`, `record_*.py`). Many are tracked in git. `tmp_src*` contain copies of raw recordings (22 MB) |
| `docs/` | stays | presentation (`docs/blocks`, `docs/animation`, `presentation-notes.md`) |
| `.gitignore` | stays (edited in stage 2) | |

### `firmware/`

| path | decision | reason |
|---|---|---|
| `exs_assistant/` | stays | main sketch (model + features + HTTP); **header is not the latest model** (see above) |
| `exs_features_test/` | stays | checks that on-board features match the reference (`exs_test_vectors.h`) |
| `mic_stream/` | stays | streams the PDM microphone for `tools/record_serial.py`, `record_long.py` |
| `wifi_test/` | stays (`secrets.h` untouched) | WiFi + HTTP to `receiver.py`; not on your list, see "Disputed" |
| `exs_model_test/` | archive -> `archive/firmware/exs_model_test/` | duplicate of the headers of `exs_features_test` + a model test; untracked; not on your list, see "Disputed" |
| `exs_assistant_old.txt` | archive -> `archive/firmware/` | empty (0 bytes) leftover |

### `server/`

| path | decision | reason |
|---|---|---|
| `receiver.py`, `test_receiver.py`, `.env.example`, `.env.local`, `logs/` | stays | the receiver, its tests, its config and log (`receiver.py` uses only `.env.local` and `logs/exs.log`; standard library only) |
| `app/`, `lib/`, `package.json`, `package-lock.json`, `tsconfig.json`, `next-env.d.ts`, `tsconfig.tsbuildinfo`, `.next/`, `node_modules/` | stays for now (see "Disputed") | a leftover Next.js app that `receiver.py` does not use; moving it would touch `server/` |

### `tools/`

| file | decision | reason |
|---|---|---|
| `record_long.py` | stays | long recording from the board (used for all recent data) |
| `record_serial.py` | stays | recording over USB; named in `firmware/mic_stream/mic_stream.ino` and used by `check_noise.py` |
| `check_noise.py` | stays | quick noise-level check before recording (uses `record_serial.py`) |
| `cut_peaks.py` | stays | current way to cut long recordings into 1 s clips (named in round 8) |
| `review_clips.py` | stays | keep/reject clips by ear; used with `cut_peaks.py` |
| `chop_noise.py` | stays | cuts noise recordings into 1 s noise clips (named in rounds 5-6) |
| `fix_byte_shift.py` | stays | repairs 1-byte-shifted wav files (found in round 10) |
| `make_firmware_headers.py` | stays | turns an `export*` folder into the C++ headers of `firmware/` |
| `make_tts_clips.py` | stays | builds the synthetic TTS data set (`model/data_tts`) |
| `export_code_for_site.py` | stays | builds `docs/blocks/code-data.js` from `model/exs.ipynb` |
| `make_tones.py` | stays | builds the tone data of the animation in `docs/` |
| `record_blocks.py`, `record_clips.py` | archive -> `archive/tools/` | early recording scripts by mode/blocks (Dec 24), superseded by `record_long.py` + `cut_peaks.py`; they name each other only |
| `split_recordings.py`, `merge_clips.py` | archive -> `archive/tools/` | loudness-based cutting (Nov 1) that `cut_peaks.py` replaced; no current user |
| `__pycache__/` | stays (git-ignored) | |

### `model/`

| path | decision | reason |
|---|---|---|
| `exs.ipynb` | stays (never touched) | main notebook |
| `experiments.ipynb` (72 bytes, empty notebook) | archive -> `archive/model/` | stub, nothing in it (see "Disputed") |
| `kws.py`, `requirements.txt` | stays | **both are empty files (0 bytes) but tracked**; not moved, flagged below |
| `board_experiments.py` | stays | base module `bm`, imported by round 6 and therefore by rounds 7-10 |
| `board_experiments_round6.py` ... `round10.py` and `round9b.py` with their `.csv`, `.md`, `.json` | stay | rounds 6-10 (presentation basis); they import each other |
| `board_experiments_round6_combos.json`, `..._round6_export.json`, `..._round7_flags.json`, `..._round8_*`, `..._round9*`, `..._round10_*` | stay | outputs of those rounds |
| `EXPERIMENTS_SUMMARY.md`, `experiments_summary.csv`, `make_experiments_summary.py`, `verify_experiments_summary.py` | stay | the summary and its generator and checker |
| `figures/`, `figures_round9/`, `figures_round10/` | stay | figures |
| `FEATURES_SPEC.md` | stays | spec of the F1 features; it cites `export_for_board.py` (text edit, see paths) |
| `export_v4/`, `export_v3/` | stay | final model and fallback |
| `exported/` | stays | first int8 model of the notebook; `exs.ipynb` is not touched |
| `board_experiments_results.csv`, `.md`, `board_experiments_c0.csv`, `board_experiments_plots/`, `board_experiments_round3.csv/.md`, `3b`, `4`, `5`, `5b` (csv, md) | stay (**fix-paths alternative in "Disputed"**) | rounds 1-5 results; they are inputs of the summary generator/verifier and referenced by `results.md`; moving them needs ~25 path edits |
| `board_experiments_round3.py`, `round3b.py`, `round4.py`, `round5.py`, `round5b.py` | archive -> `archive/model/` | scripts of rounds 3-5b; nothing current imports them. They import `board_experiments` and each other, so they will not run from `archive/` without adding `model/` to the path; they are kept as a record |
| `export_for_board.py` | archive -> `archive/model/` | exporter of v1 (imports round 5); the current exporters are inside rounds 7, 8, 10 |
| `export/` (v1) | archive -> `archive/model/export/` | **fix paths**: read by `make_experiments_summary.py` |
| `export_v2/` | archive -> `archive/model/export_v2/` | **fix paths**: read by `make_experiments_summary.py` and by `board_experiments_round8.py` (`export_v3()`) |
| `_old_tones/`, `results/` | archive -> `archive/model/` | empty directories (no content) |
| `data*`, `__pycache__/` | untouched | data / git-ignored |

## Fix paths (current files that touch moved things)

1. `model/make_experiments_summary.py`: `export/EXPORT_REPORT.md`, `export/REFERENCE_OUTPUTS.md` (lines ~449-456) and `export_v2/EXPORT_REPORT.md`, `export_v2/REFERENCE_OUTPUTS.md` (~641) and docstring line 2 -> point to `../archive/model/export...` (the helper `md_value` reads `HERE / name`). Logic unchanged.
2. `model/verify_experiments_summary.py`: reads `experiments_summary.csv`, whose `file` column may name `export/...` and `export_v2/...`; checked and patched in stage 2 only if it does.
3. `model/board_experiments_round8.py`, `export_v3()`: `HERE / "export_v2" / "FEATURES_SPEC.md"` -> `ROOT / "archive" / "model" / "export_v2" / "FEATURES_SPEC.md"` (only used when v3 is re-exported).
4. `model/board_experiments_round7.py`: `OUT = HERE / "export_v2"` would re-create the folder if round 7 is re-exported; not edited, noted in the log.
5. `model/FEATURES_SPEC.md`: text mentions `export_for_board.py` (`numpy_logmel`, `numpy_cmvn`) -> note the new location (documentation only).
6. `tools/make_firmware_headers.py`: docstring example uses `model/export_v2` -> example changed to `model/export_v4` (documentation only).
7. `model/EXPERIMENTS_SUMMARY.md` and the `export*/` reports contain the text `model/export/`, `model/export_v2/`; these are generated texts of the past, left as is (they describe where things were when written).
8. After the moves: `python3 -m py_compile` on all remaining `.py`, import checks of `board_experiments_round6..10`, `make_experiments_summary.py`, `verify_experiments_summary.py` (the verifier is re-run to prove that the summary still reproduces: it trains nothing).

## Disputed (need your decision)

1. **Should `archive/` be git-ignored?** You said "yes unless I say otherwise". Warning: many files to archive are tracked (`tmp_out*`, `export/`, `export_v2/`, round 3-5 scripts). `git mv` into an ignored folder turns them into deletions in the next commit (they stay in history) and **the summary generator will read `archive/model/export*` that other clones will not have**. My recommendation: do **not** ignore `archive/`, or ignore only `archive/tmp/`.
2. **Rounds 1-5 csv/md/plots:** the plan keeps them in `model/` (inputs of the summary). Alternative: move them too and patch ~25 path strings in `make_experiments_summary.py` and `verify_experiments_summary.py` (more risk, logic unchanged). Say if you want this.
3. **`server/` Next.js leftover** (`app/`, `lib/`, `package*.json`, `tsconfig*`, `next-env.d.ts`, `.next/`; 6 files tracked): not used by `receiver.py`. Stage 2 says `server/` must stay untouched, so I leave it. If you want it archived, say so (`git mv` to `archive/server/`).
4. **`firmware/wifi_test/`** (not on your list): kept because it exercises the board -> `receiver.py` path; `secrets.h` is never touched. **`firmware/exs_model_test/`**: proposed for archive (duplicate headers, model-vs-reference test); move it only if you agree, otherwise it stays.
5. **`exs_export.zip`, `exs_export_v2.zip`** are your untracked files; proposed for `archive/root/`.
6. **`model/experiments.ipynb`** (72 bytes) is tracked and empty; **`model/kws.py` and `model/requirements.txt` are tracked and empty (0 bytes)**. The requirements file should list the packages; I do not know your pinned versions (venv has TensorFlow 2.22rc0, librosa 1.0.0, scipy, pandas, scikit-learn, matplotlib, pyserial). I will not fill it in unless you ask.
7. **Firmware has an old model** (`exs_assistant/exs_board_model.h` differs from `export_v3`/`export_v4`). Not a cleanup matter and `firmware/` must not change in this task, but it needs a manual `tools/make_firmware_headers.py` run when you are ready to flash `export_v4`.
