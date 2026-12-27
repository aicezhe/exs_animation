# EXS

A small board listens to the microphone, recognises four spoken keywords (`telegram`, `elly`, `slack`, `focus`; everything else is `noise`) with a tiny int8 model, and a receiver on the Mac runs a whitelisted desktop action for each word.

**Targets (goals, not results):** accuracy >= 85 % on a new person, int8 model 20-50 KB, inference < 100 ms. The experiments in `model/` report what was actually measured; none of these targets is claimed as reached. Latency on the board has not been measured.

## Project map

```
EXS/
  README.md              this file
  CONTEXT.md             style and theme rules of the presentation in docs/
  NAVIGATION.md          earlier folder map (superseded by this file; data folders are described there in detail)
  results.md             first notebook results (round 0)
  model/                 Python: data sets, experiments (rounds 1-10), exports
    exs.ipynb              main notebook (original, not touched)
    board_experiments.py   base module (clip loading, features); imported by rounds 6-10
    board_experiments_round6 ... round10.py (+ round9b)   experiments; each has a .md report and a .csv with one row per training
    board_experiments_round1-5 results (.csv/.md, board_experiments_plots/)   results of rounds 1-5 (the scripts are in archive/)
    EXPERIMENTS_SUMMARY.md, experiments_summary.csv, figures/   summary of rounds 1-7 with its generator (make_experiments_summary.py) and checker (verify_experiments_summary.py)
    figures_round9/, figures_round10/   plots of rounds 9 and 10
    FEATURES_SPEC.md       exact feature pipeline (log-mel 32 + CMVN) for the C++ port
    export_v4/             final model (round 10); export_v3/ is the fallback; exported/ is the first notebook export
    CLEANUP_PLAN.md, CLEANUP_LOG.md   what was archived and where it went
    requirements.txt       Python packages with the versions of .venv
    data/, data_board_train/, data_noise/, data_test_final/, data_test_speech/, data_tts/, data_review/   data sets (see "Data")
  firmware/              Arduino sketches
    exs_assistant/         the main sketch: microphone -> features -> model -> detection (prints over Serial)
    exs_features_test/     checks that the board computes the same features as Python (exs_test_vectors.h)
    mic_stream/            streams the PDM microphone over USB for recording
    wifi_test/             WiFi + HTTP test request to the receiver (secrets.h is private and git-ignored)
  server/                receiver.py: HTTP receiver on the Mac (standard library only), its tests, .env.example, logs/
  tools/                 recording, cutting, checking and export helpers (see below)
  docs/                  the presentation (animated blocks, animation, notes)
  EXS audio*/            raw recordings (speakers, noise, speech); *_rejected folders hold files found to be broken
  archive/               everything that is no longer used (kept in the repository, see archive/ below)
```

`archive/` mirrors the old layout: `archive/model/` (rounds 3-5b scripts, `export/` v1, `export_v2/`, notebook stub, empty `kws.py`), `archive/tools/` (early recording and cutting scripts), `archive/firmware/` (`exs_model_test`, old sketch stub), `archive/server_next/` (an unused Next.js app that was in `server/`), `archive/tmp/` (temporary cutting results `tmp_*`), `archive/root/` (old zips, the previous README). Nothing was deleted; the old-to-new paths are in `model/CLEANUP_LOG.md`. Scripts of rounds 3-5b were written to run from `model/`; they are kept as a record and do not run from `archive/` without adding `model/` to the path.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r model/requirements.txt
```

`tools/make_tts_clips.py` also needs the macOS `say` command and `ffmpeg`.

## Data: collect and prepare

1. Flash `firmware/mic_stream/mic_stream.ino` (close the Serial Monitor afterwards).
2. Record: `python3 tools/record_long.py --minutes 10 --out "EXS audio <name>" --name <word>` (16 kHz, 16-bit mono WAV segments); for a short silence check `tools/record_serial.py` and `tools/check_noise.py`.
3. **Check every recording for a 1-byte shift** (a broken file is loud noise with clipping): `python3 tools/fix_byte_shift.py "<file>.wav"` writes `<name>_fixed.wav` if the file is shifted. Round 10 found five such files; see `model/board_experiments_round10.md`.
4. Words: `python3 tools/cut_peaks.py "<recording>.wav" --word telegram --count 30 --out <folder>`, then listen with `python3 tools/review_clips.py <folder> --word telegram` and move the kept clips into a data folder. Clip names are `<word>.<speaker>.<tag>.<NN>.wav`.
5. Noise and speech as the `noise` class: `python3 tools/chop_noise.py "EXS audio noise/room.wav" --tag room --out model/data_noise/anna_board`.
6. Synthetic voices (optional): `python3 tools/make_tts_clips.py`.
7. Check the whole data set (shift, level, clipping, `anna_s2` counts): `.venv/bin/python -u model/board_experiments_round10.py inventory` (add `--move` to put broken files into `*_rejected` folders).

Data folders: `model/data/` (phone and first board clips), `data_board_train/` (board clips by person/session, `anna_s2` = the preliminary test session), `data_noise/` (noise and speech clips), `data_test_final/` (test persons), `data_test_speech/` (speech used only for testing), `data_tts/` (synthetic), `data_review/` (set aside).

## Train and evaluate

All experiments are scripts in `model/`; run them from the project root, one at a time (they use all cores):

```
.venv/bin/python -u model/board_experiments_round10.py smoke    # 1 seed, quick check with timing
.venv/bin/python -u model/board_experiments_round10.py run      # A, B, B0 x 3 seeds, one csv row per training
.venv/bin/python -u model/board_experiments_round10.py report   # board_experiments_round10.md + figures_round10/
```

Rounds 6-9 work the same way (`smoke | run | report`, see the header of each file). The summary of rounds 1-7 is rebuilt with `.venv/bin/python model/make_experiments_summary.py` and checked with `.venv/bin/python model/verify_experiments_summary.py` (trains nothing).

## Export the model

`.venv/bin/python -u model/board_experiments_round10.py export` trains the chosen configuration on all data and writes `model/export_v4/` (`exs_board_int8.tflite`, `exs_board_model.h`, `mel_filterbank.npy`, `hann_window.npy`, `norm_mean.npy`, `norm_std.npy`, `FEATURES_SPEC.md`, `REFERENCE_OUTPUTS.md`, `EXPORT_REPORT.md`, `test_vectors/`). It needs the `report` step first (it reads the choice file). The exported model has seen all data, so its own accuracy is not estimated; test it on a new session.

## Flash the board

1. Arduino IDE with the ESP32 core and the libraries `Chirale_TensorFlowLite` and `ESP_I2S`; enable PSRAM in Tools (the sketch warns if it is off).
2. Generate the headers from the export: `python3 tools/make_firmware_headers.py --export model/export_v4 --out firmware/exs_assistant` (writes `exs_mel_fb.h` and `exs_board_model.h`; add `--vectors` to write `exs_test_vectors.h` for the test sketch). **The headers now in `firmware/` come from an older export and do not contain the `export_v4` model.** `exs_features_test.ino` has the input quantization (scale, zero point) written in the code; update it when the headers are regenerated.
3. Open `firmware/exs_assistant/exs_assistant.ino`, upload, open the Serial Monitor at 115200. The sketch prints detections; sending them to the receiver is tested separately in `firmware/wifi_test/` (put your WiFi data in `firmware/wifi_test/secrets.h`, which is git-ignored).
4. To check the features on the board: copy the generated headers with `--vectors` to `firmware/exs_features_test/` and run that sketch.

## Run the receiver

`cd server && cp .env.example .env.local` (fill in `EXS_TOKEN`), then `python3 receiver.py`. Details of the API, the variables, the logs and the one-time macOS setup:

### Run

```
cd server
cp .env.example .env.local   # then fill in the values
python3 receiver.py
```

### Check with curl

```
curl http://localhost:3000/health

curl -X POST http://localhost:3000/api/command \
  -H "Content-Type: application/json" \
  -H "X-EXS-Token: <your token>" \
  -d '{"label": "telegram", "confidence": 0.95}'
```

A wrong or missing token gives `401`.

### Request

`POST /api/command` with header `X-EXS-Token` and JSON body:

```
{"label": "telegram", "confidence": 0.95}
```

- `label`: one of `telegram`, `elly`, `slack`, `focus`. `noise` and `unknown`
  are ignored. Any other label is rejected with `400`.
- `confidence`: number from 0 to 1.

Response: `{"ok": bool, "action": str|null, "reason": str}`.
`action` is the executed action, or `null` if nothing ran
(ignored, below threshold, cooldown).

### Environment variables (`server/.env.local`)

| Name | Default | Meaning |
|------|---------|---------|
| `EXS_TOKEN` | none (required) | Shared secret; must match the `X-EXS-Token` header. |
| `EXS_PORT` | `3000` | Port to listen on (all interfaces). |
| `EXS_THRESHOLD` | `0.8` | Minimum confidence to run an action. |
| `EXS_COOLDOWN` | `3` | Seconds before the same action can run again. |

Real environment variables override values in `.env.local`.

### Logs

One line per request, printed to the terminal and appended to
`server/logs/exs.log`: time, label, confidence, decision
(`executed` / `below threshold` / `cooldown` / `ignored` / `rejected`).

### Tests

```
cd server
python3 -m unittest test_receiver
```

### One-time macOS setup

The `focus` action runs a shortcut named exactly `exs focus on` that turns on
Do Not Disturb. Create it in the Shortcuts app. The first run also asks to
allow your terminal to control System Events (System Settings > Privacy &
Security > Automation).
