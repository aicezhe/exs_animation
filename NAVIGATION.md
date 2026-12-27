> **Superseded by `README.md` (project map) after the cleanup.** The paths below are those before the cleanup; moved items are listed in `model/CLEANUP_LOG.md` (they are now under `archive/`).

# EXS: folder navigation

Where things live. Counts and sizes are as of 2026-12-27. "Raw" means recordings straight from the board or a phone; "clips" means 1 s cuts.

## Start here

| I want to... | Open |
|---|---|
| Understand the project | `README.md`, `CONTEXT.md` (docs style rules) |
| See all experiment results in one place | `model/EXPERIMENTS_SUMMARY.md`, `model/experiments_summary.csv`, `model/figures/` |
| See the latest round (speech as noise, Oleg, export v3) | `model/board_experiments_round8.md` |
| Take the latest model for the board | `model/export_v3/` (`exs_board_model.h`, `EXPORT_REPORT.md`) |
| Read the feature pipeline spec | `model/FEATURES_SPEC.md` (also copied in each `export*/`) |
| Run the receiver on the Mac | `server/receiver.py` (see `README.md`) |

## Top level

| Path | What it is |
|---|---|
| `README.md`, `CONTEXT.md`, `results.md` | Project description; docs style rules; early notebook results (2026-11-01) |
| `model/` | Everything about the model: code, datasets, experiments, exports (see below) |
| `firmware/` | Arduino sketches for the board |
| `server/` | Receiver on the Mac (`receiver.py`, whitelisted actions) and a leftover Next.js app (`app/`, `lib/`) |
| `tools/` | Helper scripts for recording, cutting and checking audio (see below) |
| `docs/` | Presentation: `blocks/01..09` (animated explainer pages), `animation/`, `presentation-notes.md` |
| `exs_export.zip`, `exs_export_v2.zip` | Zipped exports v1 and v2 (yours) |
| `round6_smoke.csv` | Leftover smoke-test output of round 6 |
| `.venv/` | Python environment (TF, librosa) used for all experiments |
| `.round8_cache/` | Feature cache of round 8 (1.2 GB, safe to delete, rebuilt on demand) |

## Raw recordings (`EXS audio*`)

| Folder | Content |
|---|---|
| `EXS audio/anna_board/` | Anna on the board: Elly, Focus, Slack, Telegram (long takes) |
| `EXS audio take3/`, `take4/`, `take5/` | Later takes (take3 Anna; take4 and take5 per word) |
| `EXS audio ksenia/`, `dani/`, `diana/`, `oleg/` | Other speakers, one long file per word (dani has no slack, oleg has `_01` files) |
| `EXS audio noise/` | Board noise: `daily` (long, second half used as test), `keys`, `knocks`, `moves`, `music`, `room`, `talk`, `tv`, `voice_other` |
| `EXS audio speech/` | Speech as a noise class: Italian podcasts and loud files, Russian Anna files. `speech_it_loud_01.wav` is excluded from experiments |

## `model/`

Code and docs:

| Path | What it is |
|---|---|
| `exs.ipynb` | Main notebook (do not touch) |
| `experiments.ipynb`, `kws.py`, `requirements.txt` | Experiment notebook, shared helpers, dependencies |
| `board_experiments.py`, `board_experiments_round3 ... round8.py` | One script per round; each has a `.md` report and `.csv` results next to it. Round 8 imports round 7, which imports round 6 |
| `board_experiments_results.*`, `board_experiments_c0.csv`, `board_experiments_plots/` | Rounds 1-2 results and plots |
| `board_experiments_round6_*.json`, `round7_flags.json`, `round8_*.json`, `round8_sanity*.csv` | Side outputs: combos, flags, choice, export parameters, sanity checks |
| `make_experiments_summary.py`, `verify_experiments_summary.py` | Build and check `EXPERIMENTS_SUMMARY.md` and the csv |
| `export_for_board.py` | Original export script |

Data:

| Path | What it is |
|---|---|
| `data/` | Original phone voices (anna_board, franc, olya, vova); ignored by git |
| `data_board_train/` | Board clips for training: anna_take5, dani, diana, ksenia |
| `data_noise/anna_board/` | Noise clips (keys, knocks, moves, music, room, talk, tv, voice_other, speech_it1-3), 2158 files |
| `data_tts/` | Synthetic voices (TTS clips), 420 files |
| `data_review/` | Clips set aside for review or rejected |
| `data_test_final/` | Test only: `anna_board`, `ksenia_board`, `oleg_board` (45 clips) and `oleg_board_rejected` |
| `data_test_speech/anna_board/` | Held-out speech, test only (`speech_it_test`, `speech_it_loud_test`) |

Exports (the board model):

| Path | What it is |
|---|---|
| `exported/` | Very first int8 model from the notebook |
| `export/` | v1 (pre-board export) |
| `export_v2/` | v2, variant H1 (round 7) |
| `export_v3/` | v3, variant H3 (round 8, with speech as noise) |

Other: `figures/` (fig1-fig5 for the summary), `results/`, `_old_tones/`, `__pycache__/`.

Each `export*/` has `exs_board_int8.tflite`, `exs_board_model.h`, `mel_filterbank.npy`, `hann_window.npy`, `norm_mean.npy`/`norm_std.npy`, `FEATURES_SPEC.md`, `REFERENCE_OUTPUTS.md`, `EXPORT_REPORT.md`, `test_vectors/`.

## `firmware/`

| Sketch | Purpose |
|---|---|
| `exs_assistant/` | The main sketch: microphone, features, model, HTTP request. Headers `exs_board_model.h`, `exs_features.h`, `exs_mel_fb.h` hold model and features |
| `exs_assistant_old.txt` | Previous version of the main sketch |
| `exs_features_test/` | Checks that on-board features match the reference (`exs_test_vectors.h`) |
| `exs_model_test/` | Checks that the on-board model matches the reference outputs |
| `mic_stream/` | Streams the PDM microphone over I2S (for recording) |
| `wifi_test/` | Wi-Fi test; `secrets.h` is private and git-ignored |

## `tools/`

| Script | Purpose |
|---|---|
| `record_clips.py`, `record_blocks.py`, `record_long.py`, `record_serial.py` | Record from the board (clips, blocks, long takes, serial) |
| `split_recordings.py`, `cut_peaks.py`, `chop_noise.py`, `merge_clips.py` | Cut recordings into 1 s clips, around peaks, noise chunks, merge |
| `review_clips.py`, `check_noise.py` | Review and check clips |
| `make_tts_clips.py`, `make_tones.py` | Synthetic clips and tones |
| `make_firmware_headers.py`, `export_code_for_site.py` | Generate firmware headers; code for the docs site |

## Temporary leftovers (`tmp_*`)

Intermediate output of the early recording and cutting work (Dec 24-25). Nothing depends on them, but nothing was deleted.

| Folder | Content |
|---|---|
| `tmp_src`, `tmp_src3`, `tmp_src4`, `tmp_src5` | Source recordings for cutting (`tmp_src5` is empty) |
| `tmp_out`, `tmp_out2`...`tmp_out9` | Cutting results; `*_rejected` = discarded clips; `tmp_out6`/`7`/`8` = ksenia/diana/dani |
| `tmp_out*_review` | Clips to review |
| `tmp_clips/`, `tmp_old_anna_12/` | Old Anna clips and blocks |

## Git state

Round 6-8 files, the new audio folders, the exports and `.round8_cache/` are not committed. Your own uncommitted edits: `.gitignore`, `firmware/exs_assistant/exs_assistant.ino`, `firmware/wifi_test/wifi_test.ino`.
