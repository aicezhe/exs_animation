# Cleanup log

Executed after the plan in `CLEANUP_PLAN.md` and the decisions of the project owner. Nothing was deleted, nothing was committed. Tracked files were moved with `git mv` (they show as renames in `git status`), untracked ones with `mv`.

## Moves (old path -> new path)

| old | new | how |
|---|---|---|
| `exs_export.zip` | `archive/root/exs_export.zip` | mv |
| `exs_export_v2.zip` | `archive/root/exs_export_v2.zip` | mv |
| `round6_smoke.csv` | `archive/root/round6_smoke.csv` | mv |
| `tmp_clips` | `archive/tmp/tmp_clips` | git mv |
| `tmp_old_anna_12` | `archive/tmp/tmp_old_anna_12` | git mv |
| `tmp_out` | `archive/tmp/tmp_out` | git mv |
| `tmp_out2` | `archive/tmp/tmp_out2` | git mv |
| `tmp_out2_review` | `archive/tmp/tmp_out2_review` | git mv |
| `tmp_out3` | `archive/tmp/tmp_out3` | git mv |
| `tmp_out3_review` | `archive/tmp/tmp_out3_review` | git mv |
| `tmp_out4` | `archive/tmp/tmp_out4` | git mv |
| `tmp_out4_review` | `archive/tmp/tmp_out4_review` | git mv |
| `tmp_out5` | `archive/tmp/tmp_out5` | git mv |
| `tmp_out6` | `archive/tmp/tmp_out6` | git mv |
| `tmp_out7` | `archive/tmp/tmp_out7` | git mv |
| `tmp_out8` | `archive/tmp/tmp_out8` | git mv |
| `tmp_out9` | `archive/tmp/tmp_out9` | git mv |
| `tmp_out_review` | `archive/tmp/tmp_out_review` | git mv |
| `tmp_src` | `archive/tmp/tmp_src` | git mv |
| `tmp_src3` | `archive/tmp/tmp_src3` | git mv |
| `tmp_src4` | `archive/tmp/tmp_src4` | git mv |
| `tmp_src5` | `archive/tmp/tmp_src5` | mv |
| `firmware/exs_model_test` | `archive/firmware/exs_model_test` | mv |
| `firmware/exs_assistant_old.txt` | `archive/firmware/exs_assistant_old.txt` | mv |
| `server/app` | `archive/server_next/app` | git mv |
| `server/lib` | `archive/server_next/lib` | git mv |
| `server/package.json` | `archive/server_next/package.json` | git mv |
| `server/package-lock.json` | `archive/server_next/package-lock.json` | git mv |
| `server/tsconfig.json` | `archive/server_next/tsconfig.json` | git mv |
| `server/next-env.d.ts` | `archive/server_next/next-env.d.ts` | mv |
| `server/tsconfig.tsbuildinfo` | `archive/server_next/tsconfig.tsbuildinfo` | git mv |
| `server/.next` | `archive/server_next/.next` | mv |
| `server/node_modules` | `archive/server_next/node_modules` | mv |
| `tools/record_blocks.py` | `archive/tools/record_blocks.py` | git mv |
| `tools/record_clips.py` | `archive/tools/record_clips.py` | git mv |
| `tools/split_recordings.py` | `archive/tools/split_recordings.py` | git mv |
| `tools/merge_clips.py` | `archive/tools/merge_clips.py` | git mv |
| `model/experiments.ipynb` | `archive/model/experiments.ipynb` | git mv |
| `model/kws.py` | `archive/model/kws.py` | git mv |
| `model/board_experiments_round3.py` | `archive/model/board_experiments_round3.py` | git mv |
| `model/board_experiments_round3b.py` | `archive/model/board_experiments_round3b.py` | git mv |
| `model/board_experiments_round4.py` | `archive/model/board_experiments_round4.py` | git mv |
| `model/board_experiments_round5.py` | `archive/model/board_experiments_round5.py` | git mv |
| `model/board_experiments_round5b.py` | `archive/model/board_experiments_round5b.py` | git mv |
| `model/export_for_board.py` | `archive/model/export_for_board.py` | mv |
| `model/export` | `archive/model/export` | mv |
| `model/export_v2` | `archive/model/export_v2` | mv |
| `model/_old_tones` | `archive/model/_old_tones` | mv |
| `model/results` | `archive/model/results` | git mv |

Notes: `model/export/` and `model/export_v2/` were not tracked in git (they are now in `archive/model/`, untracked); `archive/` is **not** git-ignored. `server/node_modules/` and `server/.next/` (git-ignored) moved together with the Next.js app to `archive/server_next/`.

## Edits to current files (paths/docs only, logic unchanged)

| file | edit |
|---|---|
| `model/make_experiments_summary.py` | new helper `_src(name)`: reads `model/<name>` or, if it was archived, `archive/model/<name>` (used by `md_value` and `sci`) |
| `model/verify_experiments_summary.py` | same helper `_src` for the `parsed` records |
| `model/board_experiments_round8.py` | `export_v3()` reads `export_v2/FEATURES_SPEC.md` from `model/` or `archive/model/` |
| `model/FEATURES_SPEC.md` | note at the top about the archived files it names |
| `tools/make_firmware_headers.py` | docstring example: `model/export_v2` -> `model/export_v4` |
| `model/requirements.txt` | was empty; now the packages used by the remaining scripts with the versions of `.venv` |
| `.gitignore` | added `.venv/`, `*.bak`, `secrets.h`, `.env.local`, `model/data_*/`, `EXS audio*/` (`.round8_cache/` was already there); `archive/` is not ignored |
| `README.md` | rewritten (map, how to collect data, train, export, flash, run the receiver); the previous text is in `archive/root/README_before_cleanup.md` and its receiver section is kept at the end |
| `NAVIGATION.md` | a note at the top: superseded by `README.md` |

Not edited although they mention moved things: `model/board_experiments_round7.py` (`OUT = HERE / "export_v2"` would re-create the folder if round 7 is exported again), the generated `model/EXPERIMENTS_SUMMARY.md` and the `export*/` reports (texts of the past), docstring examples in `tools/cut_peaks.py`, `review_clips.py` (`tmp_out5/...`).

## Checks

See the end of the chat summary; results: py_compile of all remaining `.py`, import checks, `verify_experiments_summary.py` (1302 rows, 0 mismatches), a sandbox run of `make_experiments_summary.py` that reproduced `EXPERIMENTS_SUMMARY.md` and `experiments_summary.csv` byte for byte with the archived export folders.
