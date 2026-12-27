# Round 11: export_v4 on the new session anna_s4

**anna_s4 is one session of one person (Anna), 120 clips (30 per word). It is a small test: one clip is 3.3 percentage points of its word's recall, and nothing here says how the model behaves on another day, room or person.** The clips were not in training, validation or normalisation of export_v4 and were not added to any training here.

## Summary

- Clips: 120 found, 0 excluded as suspicious, 120 evaluated.
- Balanced accuracy on anna_s4: **int8 0.942**, float 0.942 (argmax agreement int8/float 0.992).
- Board rule on streams (THRESH 0.6): word recall N=3 int8 0.755, N=2 0.707; wrong-word share 0.185 / 0.270.
- False triggers per minute (int8, THRESH 0.6, N=3): podcast_04 0.30, loud2_01 2.71, daily2 1.81.
- Room clips, share not classified as noise (int8): 0.190 of 58; see section 6.
- README targets (accuracy >= 85 % on a new person, int8 20-50 KB, < 100 ms) are **goals**; nothing in this report is a claim that they are reached; latency was not measured.

## 1. Clip check

Each clip: lag-1 correlation at byte offset 0 and 1, peak, median |x|, clipped windows (`board_experiments_round10.py` `file_stats`/`classify`: byte-shifted = correlation at offset 1 higher by > 0.1 and the level at offset 1 below 1/4; garbage = median |x| > 5000 or clipped in most windows with that level). Result: **0 suspicious clips** out of 120. Counts per word after the check: telegram 30, elly 30, slack 30, focus 30. Median level of anna_s4 clips: |x| 290, median peak 1222.

## 2. Models

- **int8** (what the board runs): `export_v4/exs_board_int8.tflite` with the numpy features of `FEATURES_SPEC.md` (no librosa), `export_v4/*.npy`, input quantization from the tflite. The path reproduces the stored `test_vectors/telegram` output exactly (checked).
- **float**: the Keras model re-created by the same training (configuration B, all data, seed 1, 59 epochs; `export_v4` stores only the int8 file). The re-created tflite is **byte-identical** to `export_v4/exs_board_int8.tflite`, so the float model is exactly the one the int8 file was made from.

## 3. Clip-level results on anna_s4

| model | balanced accuracy | accuracy | recall telegram | recall elly | recall slack | recall focus |
|---|---|---|---|---|---|---|
| int8 | 0.942 | 0.942 | 1.000 | 0.867 | 0.933 | 0.967 |
| float | 0.942 | 0.942 | 1.000 | 0.867 | 0.933 | 0.967 |

**Confusion matrix, int8** (rows = true word, columns = predicted; each row is 30 clips)

| true \ predicted | telegram | elly | slack | focus | noise |
|---|---|---|---|---|---|
| telegram | 30 | 0 | 0 | 0 | 0 |
| elly | 0 | 26 | 0 | 0 | 4 |
| slack | 0 | 0 | 28 | 2 | 0 |
| focus | 0 | 0 | 0 | 29 | 1 |

**Confusion matrix, float** (rows = true word, columns = predicted; each row is 30 clips)

| true \ predicted | telegram | elly | slack | focus | noise |
|---|---|---|---|---|---|
| telegram | 30 | 0 | 0 | 0 | 0 |
| elly | 0 | 26 | 0 | 1 | 3 |
| slack | 0 | 0 | 28 | 2 | 0 |
| focus | 0 | 0 | 0 | 29 | 1 |

## 4. Board rule

Word recall = share of the 2400 streams (120 clips x 20 random positions in 4 s of room/talk noise) with a trigger of the right word; wrong = a trigger of another word. FT/min = false triggers per minute.

| model | N | THRESH | word recall | wrong share | telegram | elly | slack | focus | podcast_04 FT/min | loud2_01 FT/min | daily 2nd half FT/min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| int8 | 2 | 0.6 | 0.707 | 0.270 | 0.67 | 0.61 | 0.84 | 0.71 | 0.60 | 3.61 | 2.01 |
| int8 | 2 | 0.7 | 0.753 | 0.191 | 0.70 | 0.69 | 0.88 | 0.76 | 0.30 | 2.51 | 1.01 |
| int8 | 2 | 0.8 | 0.768 | 0.117 | 0.69 | 0.70 | 0.90 | 0.78 | 0.20 | 1.71 | 0.60 |
| int8 | 3 | 0.6 | 0.755 | 0.185 | 0.69 | 0.68 | 0.89 | 0.76 | 0.30 | 2.71 | 1.81 |
| int8 | 3 | 0.7 | 0.760 | 0.112 | 0.68 | 0.69 | 0.90 | 0.78 | 0.00 | 1.91 | 0.60 |
| int8 | 3 | 0.8 | 0.683 | 0.068 | 0.56 | 0.65 | 0.85 | 0.68 | 0.00 | 0.80 | 0.60 |
| float | 2 | 0.6 | 0.707 | 0.270 | 0.67 | 0.60 | 0.82 | 0.72 | 0.60 | 4.11 | 2.01 |
| float | 2 | 0.7 | 0.758 | 0.190 | 0.72 | 0.68 | 0.85 | 0.79 | 0.40 | 2.91 | 1.01 |
| float | 2 | 0.8 | 0.767 | 0.118 | 0.69 | 0.70 | 0.88 | 0.80 | 0.20 | 1.71 | 0.40 |
| float | 3 | 0.6 | 0.758 | 0.183 | 0.70 | 0.68 | 0.88 | 0.78 | 0.40 | 3.11 | 1.81 |
| float | 3 | 0.7 | 0.762 | 0.112 | 0.69 | 0.69 | 0.89 | 0.79 | 0.00 | 2.31 | 0.60 |
| float | 3 | 0.8 | 0.697 | 0.068 | 0.58 | 0.65 | 0.85 | 0.71 | 0.00 | 1.20 | 0.60 |

Speech clips of `data_test_speech` (never in training), clip level:

| model | set | clips | share not classified as noise | share a word with p >= 0.9 |
|---|---|---|---|---|
| int8 | speech_it_loud_test | 598 | 0.140 | 0.008 |
| int8 | speech_it_test | 598 | 0.032 | 0.002 |
| float | speech_it_loud_test | 598 | 0.142 | 0.008 |
| float | speech_it_test | 598 | 0.030 | 0.002 |

The long speech files (podcast_04, loud2_01) and the daily.wav second half are 598 s, 598 s and 298 s; one trigger = 0.1 per minute on a 598 s file and 0.2 per minute on 298 s, so the per-minute numbers are coarse. The first 2 s of long files are dropped (assumption, as in rounds 8-10).

## 5. Wrong clips to listen to (int8 argmax != true word; sorted by the probability of the predicted class)

7 of 120 clips are wrong in the int8 model (float: 7). The 10 most confident errors (full list in `board_experiments_round11_clips.csv`; files are in `model/data_test_final/anna_s4/`):

| file | true | int8 predicted | int8 probabilities | float: top class |
|---|---|---|---|---|
| slack.anna_s4.p.20.wav | slack | focus | telegram 0.00, elly 0.00, slack 0.06, focus 0.89, noise 0.05 | 0.90 (focus) |
| elly.anna_s4.p.07.wav | elly | noise | telegram 0.00, elly 0.13, slack 0.00, focus 0.02, noise 0.85 | 0.82 (noise) |
| elly.anna_s4.p.11.wav | elly | noise | telegram 0.01, elly 0.14, slack 0.01, focus 0.03, noise 0.82 | 0.83 (noise) |
| elly.anna_s4.p.06.wav | elly | noise | telegram 0.02, elly 0.28, slack 0.02, focus 0.05, noise 0.65 | 0.65 (noise) |
| slack.anna_s4.p.29.wav | slack | focus | telegram 0.00, elly 0.02, slack 0.37, focus 0.62, noise 0.00 | 0.67 (focus) |
| focus.anna_s4.p.11.wav | focus | noise | telegram 0.01, elly 0.00, slack 0.45, focus 0.04, noise 0.50 | 0.50 (noise) |
| elly.anna_s4.p.23.wav | elly | noise | telegram 0.00, elly 0.11, slack 0.01, focus 0.38, noise 0.49 | 0.45 (focus) |

## 6. Quiet room clips and the `silence` test vector

The `silence` vector of export_v4 (`noise.anna_board.room.06.wav`, the quietest room clip) is classified slack 0.45 against noise 0.33 (int8 and float). Check on all 58 `room` clips of `model/data_noise` (the tag is part of the training noise: the first 85 % by clip number were in training, the last 15 % were not; the export model did not see those, see below):

| model | clips | share not-noise | in training block | held-out block | predicted classes | quietest third | loudest third | mean p(noise) |
|---|---|---|---|---|---|---|---|---|
| int8 | 58 | 0.190 | 0.204 | 0.111 | telegram 0, elly 0, slack 11, focus 0, noise 47 | 0.211 | 0.105 | 0.532 |
| float | 58 | 0.190 | 0.204 | 0.111 | telegram 0, elly 0, slack 11, focus 0, noise 47 | 0.211 | 0.105 | 0.523 |

Held-out room clips (9): int8 predictions: noise 8, slack 1. Digital silence (all-zero clip) is classified `slack` (int8) / `elly` (float): after CMVN a constant clip becomes all zeros, so this is a property of the pipeline, not of a recording.

Other noise tags, share not classified as noise (context; the tag blocks differ in size):

| tag | clips | of them in the training block | not-noise int8 | not-noise float |
|---|---|---|---|---|
| keys | 38 | 32 | 0.211 | 0.184 |
| knocks | 38 | 32 | 0.289 | 0.316 |
| moves | 38 | 32 | 0.368 | 0.368 |
| music | 38 | 32 | 0.053 | 0.053 |
| room | 58 | 49 | 0.190 | 0.190 |
| speech_it1 | 598 | 508 | 0.075 | 0.077 |
| speech_it2 | 598 | 508 | 0.018 | 0.018 |
| speech_it3 | 598 | 508 | 0.030 | 0.028 |
| talk | 58 | 49 | 0.345 | 0.345 |
| tv | 38 | 32 | 0.105 | 0.132 |
| voice_other | 58 | 49 | 0.259 | 0.241 |

The quietest clips are the hardest case for per-clip CMVN: with a tiny dynamic range the normalisation amplifies the microphone's own noise structure (`FEATURES_SPEC.md` notes this for silence). Whether the tendency is stronger for the quietest clips is in the 'quietest third' column; the evidence is 58 clips from one room.

## 7. Limitations

- One session (anna_s4), 120 clips, one person, one room and one microphone position; 3.3 points per clip. Differences of a few clips are noise.
- No seeds: export_v4 is one trained model (seed 1); the spread between training runs (seen in rounds 8-10: several points) is not included here.
- Stream recall uses room/talk noise from Anna's board that is also training noise, with the word inserted without cross-fading; it is a proxy for the real stream. False triggers on speech come from one Italian podcast and daily.wav; no Russian speech test is available.
- The board features are computed per 1 s window with the filter state reset (as in training); the firmware's continuous filter state differs slightly (round 7: up to 55 of 3168 int8 inputs). Latency and memory on the board were not measured.
- README goals (>= 85 % on a new person, int8 20-50 KB, < 100 ms) are goals, not results.
