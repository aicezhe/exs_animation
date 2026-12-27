# Experiments summary (rounds 1-7)

Written by `model/make_experiments_summary.py` from the existing result files only (no training). Every number comes from a csv/md/json file named next to it; `model/experiments_summary.csv` lists each reported number with its recipe and source, and `model/verify_experiments_summary.py` recomputes them independently. Goals from the README (accuracy >= 0.85 on a new speaker, int8 model 20-50 KB, inference < 100 ms) are goals, not results. 'Seeds' are random seeds of the split and training; 'mean ± std' is the mean and the sample std (n-1) over seeds. Verdict rule used throughout: a difference is **above noise** only if its size is at least max(0.07, std of both sides); otherwise **within noise**. With 3-5 seeds and 57-136 test clips per person this rule is a rough guide, not a significance test.

## 1. Setup

**Pipeline.** Audio 16 kHz mono, 1 s clips (`board_experiments.py`, `FEATURES_SPEC.md`). Features: MFCC 13 x 99 (F0, rounds 1-3b) or log-mel 32 x 99 with per-clip CMVN (F1; E9 in round 2; rounds 3-6). Model M1: Conv 8 - MaxPool - Conv 16 - MaxPool - Dropout 0.25 - GAP - Dense (1316 parameters with 4 classes, 1333 with 5 classes and 32 mel inputs); M2 and M3 are wider (round 5). Adam lr 0.005, batch 32, EarlyStopping on val loss (patience 15), 15 % stratified validation split. Class weights 'balanced' from round 3 on (rounds 1-2 had none). Classes: 4 words (telegram, elly, slack, focus) in rounds 1-3b; 5 outputs (+ noise) from round 4.

**Metric.** Balanced accuracy = mean recall over the 4 words. From round 4 on a `noise` prediction on a word clip counts as an error. Chance level: **0.25** for rounds 1-3b (4 classes); **0.20** for rounds 4-6 (random choice among 5 outputs; 'always noise' scores 0, 'always slack' scores 0.25).

**Rounds, tests, seeds** (date = file modification date of the csv):

| round | file | date | test set | seeds | what it tested |
|---|---|---|---|---|---|
| 0 (notebook) | `results.md` | n/a | vova (held-out phone speaker) | 1 | baseline MFCC model, accuracy (not balanced accuracy) |
| 1 | `board_experiments_results.csv` | 2026-12-25 | A_test: half (39 clips) of the 77 old anna_board clips, split by seed | 3 | E0-E6 |
| 2 | `board_experiments_results.csv` | 2026-12-25 | same A_test | 3 | E7-E12 (features, regularization) |
| 3 | `board_experiments_round3.csv` | 2026-12-25 | anna_board new (59 clips, `data_test_final`) | 3 | MFCC vs log-mel, with/without board clips and TTS |
| 3b | `board_experiments_round3b.csv` | 2026-12-25 | anna_board new (59) and ksenia_board (57) | 3 | same 8 variants, second test person |
| 4 | `board_experiments_round4.csv` | 2026-12-25 | anna_board new (59), ksenia_board (57), noise `moves` (38) | 5 | noise class, + dani |
| 5 | `board_experiments_round5.csv` | 2026-12-25 | leave-one-speaker-out: anna (136), ksenia (57), dani (60), diana (59); noise `moves` | 3 | M1/M2/M3 |
| 5b | `board_experiments_round5b.csv` | 2026-12-25 | same folds; anna fold split into A_old (77) and A_new (59) | 3 | old Anna clips |
| 6 | `board_experiments_round6.csv` | 2026-12-26 | leave-one-speaker-out as round 5; daily.wav; unseen noise tags | 3 | augmentations, filter, fine-tuning |
| 7 | `board_experiments_round7.csv` | 2026-12-26 | leave-one-speaker-out as round 5; second half of daily.wav; leave-one-tag-out (fold ksenia) | 3 | hard negatives H0/H1/H2, threshold and window-rule cost, export_v2 |

**Datasets (clip counts counted from the folders):**

| set | clips | notes |
|---|---|---|
| P (franc, olya, vova; phones) | 334 | `model/data` |
| T (macOS TTS voices) | 420 | `model/data_tts`, 35 voice folders |
| A_old (`data/anna_board`) | 77 | Anna on the board; suspected bad clips, never cleaned (see section 7) |
| A_new (`data_test_final/anna_board`) | 59 | Anna on the board; final test in rounds 3-4 |
| A_take5 (`EXS audio take5`) | not found | four raw recordings (`elly/focus/slack/telegram.wav`); no experiment file says how many clips were cut or used, whether A_new comes from it is not documented |
| Ksenia (`data_test_final/ksenia_board`) | 57 | test person in rounds 3b-4; fold in rounds 5-6 |
| Dani (`data_board_train/dani_board`) | 60 | training in round 4; fold in rounds 5-6 |
| Diana (`data_board_train/diana_board`) | 59 | not used in round 4; fold in rounds 5-6 |
| noise by tag (`data_noise`, Anna's board) | 364 | room 58, talk 58, keys 38, music 38, moves 38, knocks 38, tv 38, voice_other 58 |
| daily.wav | 600 s | one recording, only for false triggers; first 2 s dropped = 598 s, 2389 windows (round 6) |
| sysounds / bgsound | not found | no file or experiment with these names exists in the repository |

Noise tags used for training differ by round: rounds 4-5: room, talk, keys, music (test tag `moves`; knocks, tv, voice_other did not exist yet); round 6 B0 and all variants: room, talk, tv only (all others unseen); round 6 B0r: room, talk, keys, music (round-5 protocol); round 7 H0: room, talk, tv; H1: all eight tags; H2: all eight tags + first half of daily.wav.

## 2. All variants, in order of rounds

Balanced accuracy, mean ± std over seeds; 'vs ref' = difference to the reference variant of the same round and test (rule above). Rounds 1-3b: 4 classes (chance 0.25); rounds 4-7: 5 outputs (chance 0.20). Tests differ between rounds, so numbers of different rounds are **not** comparable.

| round | variant | what changed | test (clips) | seeds | balanced acc | vs ref | verdict | source |
|---|---|---|---|---|---|---|---|---|
| 1 | E0 | baseline (P only, MFCC, no class weights) | A_test, old Anna (39) | 3 | 0.240 ± 0.009 | reference | reference | `board_experiments_results.csv` |
| 1 | E1 | per-clip mean removal (CMN) | A_test, old Anna (39) | 3 | 0.291 ± 0.058 | +0.052 | within noise | `board_experiments_results.csv` |
| 1 | E2a | MFCC fmin = 100 Hz | A_test, old Anna (39) | 3 | 0.239 ± 0.008 | -0.001 | within noise | `board_experiments_results.csv` |
| 1 | E2b | zero-phase high-pass 100 Hz on the waveform | A_test, old Anna (39) | 3 | 0.326 ± 0.038 | +0.087 | above noise | `board_experiments_results.csv` |
| 1 | E3 | + all A_train board clips in training | A_test, old Anna (39) | 3 | 0.345 ± 0.064 | +0.105 | above noise | `board_experiments_results.csv` |
| 1 | E4 | gain + white-noise augmentation | A_test, old Anna (39) | 3 | 0.186 ± 0.096 | -0.053 | within noise | `board_experiments_results.csv` |
| 1 | E5_k10 | + 10 board clips | A_test, old Anna (39) | 3 | 0.275 ± 0.112 | +0.036 | within noise | `board_experiments_results.csv` |
| 1 | E5_k20 | + 20 board clips | A_test, old Anna (39) | 3 | 0.241 ± 0.056 | +0.001 | within noise | `board_experiments_results.csv` |
| 1 | E5_k30 | + 30 board clips | A_test, old Anna (39) | 3 | 0.340 ± 0.131 | +0.101 | within noise | `board_experiments_results.csv` |
| 1 | E6 | E2b + E3 combined | A_test, old Anna (39) | 3 | 0.555 ± 0.110 | +0.315 | above noise | `board_experiments_results.csv` |
| 2 | E7 | drop c0 (MFCC 1-12) | A_test, old Anna (39) | 3 | 0.245 ± 0.009 | +0.005 | within noise | `board_experiments_results.csv` |
| 2 | E8 | per-clip CMVN on MFCC | A_test, old Anna (39) | 3 | 0.260 ± 0.118 | +0.021 | within noise | `board_experiments_results.csv` |
| 2 | E9 | log-mel 32 + per-clip CMVN | A_test, old Anna (39) | 3 | 0.375 ± 0.079 | +0.135 | above noise | `board_experiments_results.csv` |
| 2 | E10 | SpecAugment | A_test, old Anna (39) | 3 | 0.250 ± 0.000 | +0.010 | within noise | `board_experiments_results.csv` |
| 2 | E11 | dropout 0.5 + L2 1e-3 | A_test, old Anna (39) | 3 | 0.240 ± 0.018 | +0.000 | within noise | `board_experiments_results.csv` |
| 2 | E12 | PCEN (non-standard for firmware) | A_test, old Anna (39) | 3 | 0.325 ± 0.086 | +0.085 | within noise | `board_experiments_results.csv` |
| 3 | F0+S0 | MFCC; train P | anna_board new (59) | 3 | 0.433 ± 0.017 | reference | reference | `board_experiments_round3.csv` |
| 3 | F0+S1 | MFCC; train P + A_old | anna_board new (59) | 3 | 0.716 ± 0.078 | +0.283 | above noise | `board_experiments_round3.csv` |
| 3 | F0+S4 | MFCC; train P + T | anna_board new (59) | 3 | 0.393 ± 0.087 | -0.040 | within noise | `board_experiments_round3.csv` |
| 3 | F0+S8 | MFCC; train P + A_old + T | anna_board new (59) | 3 | 0.606 ± 0.142 | +0.173 | above noise | `board_experiments_round3.csv` |
| 3 | F1+S0 | log-mel 32 + CMVN; train P | anna_board new (59) | 3 | 0.467 ± 0.023 | +0.033 | within noise | `board_experiments_round3.csv` |
| 3 | F1+S1 | log-mel 32 + CMVN; train P + A_old | anna_board new (59) | 3 | 0.533 ± 0.028 | +0.100 | above noise | `board_experiments_round3.csv` |
| 3 | F1+S4 | log-mel 32 + CMVN; train P + T | anna_board new (59) | 3 | 0.649 ± 0.111 | +0.216 | above noise | `board_experiments_round3.csv` |
| 3 | F1+S8 | log-mel 32 + CMVN; train P + A_old + T | anna_board new (59) | 3 | 0.714 ± 0.061 | +0.281 | above noise | `board_experiments_round3.csv` |
| 3b | F0+S0 | MFCC; train P | ksenia_board (57) | 3 | 0.283 ± 0.033 | reference | reference | `board_experiments_round3b.csv` |
| 3b | F0+S1 | MFCC; train P + A_old | ksenia_board (57) | 3 | 0.265 ± 0.167 | -0.018 | within noise | `board_experiments_round3b.csv` |
| 3b | F0+S4 | MFCC; train P + T | ksenia_board (57) | 3 | 0.382 ± 0.116 | +0.099 | within noise | `board_experiments_round3b.csv` |
| 3b | F0+S8 | MFCC; train P + A_old + T | ksenia_board (57) | 3 | 0.459 ± 0.050 | +0.176 | above noise | `board_experiments_round3b.csv` |
| 3b | F1+S0 | log-mel 32 + CMVN; train P | ksenia_board (57) | 3 | 0.440 ± 0.051 | +0.157 | above noise | `board_experiments_round3b.csv` |
| 3b | F1+S1 | log-mel 32 + CMVN; train P + A_old | ksenia_board (57) | 3 | 0.432 ± 0.071 | +0.149 | above noise | `board_experiments_round3b.csv` |
| 3b | F1+S4 | log-mel 32 + CMVN; train P + T | ksenia_board (57) | 3 | 0.576 ± 0.060 | +0.293 | above noise | `board_experiments_round3b.csv` |
| 3b | F1+S8 | log-mel 32 + CMVN; train P + A_old + T | ksenia_board (57) | 3 | 0.554 ± 0.097 | +0.271 | above noise | `board_experiments_round3b.csv` |
| 4 | B0 | P + T + noise (5 classes, log-mel + CMVN) | anna_board new (59) | 5 | 0.310 ± 0.044 | reference | reference | `board_experiments_round4.csv` |
| 4 | B1 | + A_old (5 classes, log-mel + CMVN) | anna_board new (59) | 5 | 0.556 ± 0.062 | +0.246 | above noise | `board_experiments_round4.csv` |
| 4 | B2 | + A_old + dani (5 classes, log-mel + CMVN) | anna_board new (59) | 5 | 0.625 ± 0.071 | +0.315 | above noise | `board_experiments_round4.csv` |
| 4 | B3 | + dani (no Anna) (5 classes, log-mel + CMVN) | anna_board new (59) | 5 | 0.601 ± 0.037 | +0.291 | above noise | `board_experiments_round4.csv` |
| 4 | B0 | P + T + noise (5 classes, log-mel + CMVN) | ksenia_board (57) | 5 | 0.418 ± 0.066 | reference | reference | `board_experiments_round4.csv` |
| 4 | B1 | + A_old (5 classes, log-mel + CMVN) | ksenia_board (57) | 5 | 0.536 ± 0.090 | +0.118 | above noise | `board_experiments_round4.csv` |
| 4 | B2 | + A_old + dani (5 classes, log-mel + CMVN) | ksenia_board (57) | 5 | 0.595 ± 0.089 | +0.177 | above noise | `board_experiments_round4.csv` |
| 4 | B3 | + dani (no Anna) (5 classes, log-mel + CMVN) | ksenia_board (57) | 5 | 0.614 ± 0.060 | +0.197 | above noise | `board_experiments_round4.csv` |
| 5 | M1 | Conv 8-16 | LOSO, mean of anna/ksenia/dani/diana | 3 | 0.656 ± 0.026 | reference | reference | `board_experiments_round5.csv` |
| 5 | M2 | Conv 16-32 | LOSO, mean of anna/ksenia/dani/diana | 3 | 0.687 ± 0.034 | +0.031 | within noise | `board_experiments_round5.csv` |
| 5 | M3 | Conv 24-48 | LOSO, mean of anna/ksenia/dani/diana | 3 | 0.694 ± 0.033 | +0.038 | within noise | `board_experiments_round5.csv` |
| 5b | V1 | Anna in training: A_old + A_new (136) | mean of ksenia, dani, diana folds | 3 | 0.736 ± 0.046 | reference | reference | `board_experiments_round5b.csv` |
| 5b | V2 | Anna in training: A_new only (59) | mean of ksenia, dani, diana folds | 3 | 0.649 ± 0.053 | -0.087 | below noise | `board_experiments_round5b.csv` |
| 5b | anna fold on A_old | model never saw Anna | A_old (77) | 3 | 0.235 ± 0.074 | -0.190 | below noise | `board_experiments_round5b.csv` |
| 5b | anna fold on A_new | model never saw Anna | A_new (59) | 3 | 0.683 ± 0.008 | +0.258 | above noise | `board_experiments_round5b.csv` |
| 5b | anna fold on A_old + A_new | model never saw Anna | A_old + A_new (136) | 3 | 0.425 ± 0.041 | reference | reference | `board_experiments_round5b.csv` |
| 6 | B0r | round-5 protocol (noise room/talk/keys/music): reproduction | LOSO, mean of 4 folds | 3 | 0.656 ± 0.026 | +0.024 | within noise | `board_experiments_round6.csv` |
| 6 | B0 | baseline, round-6 rules (noise room/talk/tv) | LOSO, mean of 4 folds | 3 | 0.632 ± 0.012 | reference | reference | `board_experiments_round6.csv` |
| 6 | A1 | time shift +-250 ms | LOSO, mean of 4 folds | 3 | 0.680 ± 0.046 | +0.048 | within noise | `board_experiments_round6.csv` |
| 6 | A2 | mix board noise (room/talk/tv), SNR 5-20 dB | LOSO, mean of 4 folds | 3 | 0.670 ± 0.027 | +0.039 | within noise | `board_experiments_round6.csv` |
| 6 | A3 | speed/pitch +-10 % | LOSO, mean of 4 folds | 3 | 0.685 ± 0.040 | +0.053 | within noise | `board_experiments_round6.csv` |
| 6 | A4 | causal 2nd-order high-pass 100 Hz | LOSO, mean of 4 folds | 3 | 0.683 ± 0.042 | +0.051 | within noise | `board_experiments_round6.csv` |
| 6 | A5a | fine-tune all layers | LOSO, mean of 4 folds | 3 | 0.600 ± 0.039 | -0.032 | within noise | `board_experiments_round6.csv` |
| 6 | A5b | fine-tune, first Conv frozen | LOSO, mean of 4 folds | 3 | 0.592 ± 0.039 | -0.040 | within noise | `board_experiments_round6.csv` |
| 6 | C1 | A1 + A2 | LOSO, mean of 4 folds | 3 | 0.707 ± 0.017 | +0.075 | above noise | `board_experiments_round6.csv` |
| 6 | C2 | A1 + A2 + A3 | LOSO, mean of 4 folds | 3 | 0.699 ± 0.038 | +0.067 | within noise | `board_experiments_round6.csv` |
| 6 | C3 | C1 + A4 | LOSO, mean of 4 folds | 3 | 0.716 ± 0.040 | +0.084 | above noise | `board_experiments_round6.csv` |
| 6 | C4 | C3 + A5a | LOSO, mean of 4 folds | 3 | 0.721 ± 0.047 | +0.089 | above noise | `board_experiments_round6.csv` |
| 7 | H0 | C3 recipe; noise tags room/talk/tv (as round 6) | LOSO, mean of 4 folds | 3 | 0.716 ± 0.040 | reference | reference | `board_experiments_round7.csv` |
| 7 | H1 | H0 + noise tags keys, knocks, moves, music, voice_other | LOSO, mean of 4 folds | 3 | 0.705 ± 0.043 | -0.011 | within noise | `board_experiments_round7.csv` |
| 7 | H2 | H1 + first half of daily.wav as noise (windows near flagged commands removed) | LOSO, mean of 4 folds | 3 | 0.687 ± 0.056 | -0.029 | within noise | `board_experiments_round7.csv` |

Round-0 reference from `results.md`: held-out vova, accuracy (not balanced accuracy) 0.397 (46 of 116 clips); mean over three held-out phone speakers 0.472. These are accuracies of the 4-class phone-only model on phone speakers.

## 3. What helped and what did not, by factor

Each row is a difference of balanced accuracy (second minus first) measured in one round on one test; verdict by the rule in the header.

| factor | comparison | test | diff | verdict | source |
|---|---|---|---|---|---|
| features: MFCC -> log-mel + CMVN | F0 -> F1, train P | anna_board new (59) | +0.033 | within noise | `round3.csv` |
| features: MFCC -> log-mel + CMVN | F0 -> F1, train P + A_old | anna_board new (59) | -0.183 | below noise | `round3.csv` |
| features: MFCC -> log-mel + CMVN | F0 -> F1, train P + T | anna_board new (59) | +0.256 | above noise | `round3.csv` |
| features: MFCC -> log-mel + CMVN | F0 -> F1, train P + A_old + T | anna_board new (59) | +0.108 | within noise | `round3.csv` |
| features: MFCC -> log-mel + CMVN | F0 -> F1, train P | ksenia_board (57) | +0.157 | above noise | `round3b.csv` |
| features: MFCC -> log-mel + CMVN | F0 -> F1, train P + A_old | ksenia_board (57) | +0.167 | above noise | `round3b.csv` |
| features: MFCC -> log-mel + CMVN | F0 -> F1, train P + T | ksenia_board (57) | +0.194 | above noise | `round3b.csv` |
| features: MFCC -> log-mel + CMVN | F0 -> F1, train P + A_old + T | ksenia_board (57) | +0.095 | within noise | `round3b.csv` |
| features: MFCC -> log-mel + CMVN | E0 -> E9 (P only) | A_test, old Anna (39) | +0.135 | above noise | `results.csv` |
| synthetic TTS data | F0: train P -> P + T | anna_board new (59) | -0.040 | within noise | `round3.csv` |
| synthetic TTS data | F0: train P + A_old -> P + A_old + T | anna_board new (59) | -0.110 | within noise | `round3.csv` |
| synthetic TTS data | F1: train P -> P + T | anna_board new (59) | +0.182 | above noise | `round3.csv` |
| synthetic TTS data | F1: train P + A_old -> P + A_old + T | anna_board new (59) | +0.181 | above noise | `round3.csv` |
| synthetic TTS data | F0: train P -> P + T | ksenia_board (57) | +0.099 | within noise | `round3b.csv` |
| synthetic TTS data | F0: train P + A_old -> P + A_old + T | ksenia_board (57) | +0.194 | above noise | `round3b.csv` |
| synthetic TTS data | F1: train P -> P + T | ksenia_board (57) | +0.136 | above noise | `round3b.csv` |
| synthetic TTS data | F1: train P + A_old -> P + A_old + T | ksenia_board (57) | +0.122 | above noise | `round3b.csv` |
| board clips of Anna in training | F0: train P -> P + A_old | ksenia_board (57), a new person | -0.018 | within noise | `round3b.csv` |
| board clips of Anna in training | F1: train P -> P + A_old | ksenia_board (57), a new person | -0.008 | within noise | `round3b.csv` |
| board clips of Anna in training | F0: train P -> P + A_old | anna_board new (59), the same speaker | +0.283 | above noise | `round3.csv` |
| board clips of Anna in training | F1: train P -> P + A_old | anna_board new (59), the same speaker | +0.066 | within noise | `round3.csv` |
| number of board speakers | B0 -> B3 (+ dani) | ksenia_board (57) | +0.197 | above noise | `round4.csv` |
| number of board speakers | B0 -> B1 (+ A_old) | ksenia_board (57) | +0.118 | above noise | `round4.csv` |
| number of board speakers | B1 -> B2 (+ dani on top of Anna) | ksenia_board (57) | +0.059 | within noise | `round4.csv` |
| number of board speakers | B0 -> B3 (+ dani) | anna_board new (59) | +0.291 | above noise | `round4.csv` |
| number of Anna clips | V2 (59 clips) -> V1 (136 clips) | ksenia, dani, diana mean | +0.087 | above noise | `round5b.csv` |
| noise class (confounded: 4 -> 5 outputs, 3 -> 5 seeds) | F1+S4 (P + T, 4 classes) -> B0 (P + T + noise, 5 outputs) | ksenia_board (57) | -0.158 | below noise | `round3b.csv, round4.csv` |
| noise class (confounded: 4 -> 5 outputs, 3 -> 5 seeds) | F1+S4 -> B0 | anna_board new (59) | -0.339 | below noise | `round3.csv, round4.csv` |
| model size | M1 -> M2 (Conv 16-32) | LOSO mean | +0.031 | within noise | `round5.csv` |
| model size | M1 -> M3 (Conv 24-48) | LOSO mean | +0.038 | within noise | `round5.csv` |
| augmentation (round 6) | B0 -> A1 (time shift +-250 ms) | LOSO mean | +0.048 | within noise | `round6.csv` |
| augmentation (round 6) | B0 -> A2 (mix board noise (room/talk/tv), SNR 5-20 dB) | LOSO mean | +0.039 | within noise | `round6.csv` |
| augmentation (round 6) | B0 -> A3 (speed/pitch +-10 %) | LOSO mean | +0.053 | within noise | `round6.csv` |
| augmentation (round 1) | E0 -> E4 (gain + white noise) | A_test, old Anna (39) | -0.053 | within noise | `results.csv` |
| augmentation (round 2) | E0 -> E10 (SpecAugment) | A_test, old Anna (39) | +0.010 | within noise | `results.csv` |
| combined augmentations | B0 -> C1 (A1 + A2) | LOSO mean | +0.075 | above noise | `round6.csv` |
| combined augmentations | B0 -> C2 (A1 + A2 + A3) | LOSO mean | +0.067 | within noise | `round6.csv` |
| fine-tuning on other board voices | B0 -> A5a | LOSO mean | -0.032 | within noise | `round6.csv` |
| fine-tuning on other board voices | B0 -> A5b | LOSO mean | -0.040 | within noise | `round6.csv` |
| fine-tuning on other board voices | C3 -> C4 (+ A5a) | LOSO mean | +0.005 | within noise | `round6.csv` |
| high-pass filter 100 Hz | E0 -> E2a (MFCC fmin 100 Hz) | A_test, old Anna (39) | -0.001 | within noise | `results.csv` |
| high-pass filter 100 Hz | E0 -> E2b (zero-phase on waveform) | A_test, old Anna (39) | +0.087 | above noise | `results.csv` |
| high-pass filter 100 Hz | B0 -> A4 (causal biquad) | LOSO mean | +0.051 | within noise | `round6.csv` |
| high-pass filter 100 Hz | C1 -> C3 (adds A4) | LOSO mean | +0.009 | within noise | `round6.csv` |
| noise tag set (B0r vs B0) | B0r (room/talk/keys/music) -> B0 (room/talk/tv) | LOSO mean | -0.024 | within noise | `round6.csv` |
| more noise tags (round 7) | H0 -> H1 (+ keys, knocks, moves, music, voice_other) | LOSO mean | -0.011 | within noise | `round7.csv` |
| more noise tags (round 7) | H0 -> H2 (+ the same tags + daily.wav first half) | LOSO mean | -0.029 | within noise | `round7.csv` |
| more noise tags (round 7) | H1 -> H2 (+ daily.wav first half) | LOSO mean | -0.018 | within noise | `round7.csv` |

**Class weights:** 'balanced' class weights were switched on in round 3 together with a new test set; no experiment toggles them, so their effect is **not isolated** (round 1 E0 and round 3 F0+S0 differ in test set and in class weights).

**Cross-file consistency checks (done by this script):**

- Round 3 vs round 3b, anna_board, same 24 runs retrained: max difference of balanced accuracy 0.000 (consistent).
- Round 5 M1 LOSO mean 0.656 ± 0.026 vs round 6 B0r 0.656 ± 0.026 (same protocol; difference +0.000, consistent).
- **Inconsistent:** round 5 M1 and round 5b V1 describe the same configuration (Anna's 136 clips in training) but differ per fold: ksenia 0.704 ± 0.042 vs 0.656 ± 0.040; dani 0.883 ± 0.159 vs 0.944 ± 0.025; diana 0.611 ± 0.062 vs 0.608 ± 0.108. Cause (hypothesis from reading the code, not tested): round 5b appends Anna's clips last, which changes the order of the training clips and therefore the position-based validation split for the same seed. This shows how much the split alone moves a fold result.
- Anna fold: round 5 M1 0.425 ± 0.041, round 5b 0.425 ± 0.041, round 6 B0r 0.425 ± 0.041 (consistent; identical training sets).

## 4. Honest estimate for a new person (leave-one-speaker-out)

The held-out person is not in training in any form (rounds 5, 6 and 7). 3 seeds. Test sizes: anna 136, ksenia 57, dani 60, diana 59 clips. 'Range' = lowest and highest person mean; the last column is the mean over the four persons, mean ± std over seeds.

| round | variant | anna | ksenia | dani | diana | range of person means | mean of 4 | source |
|---|---|---|---|---|---|---|---|---|
| 5 | M1 | 0.425 ± 0.041 | 0.704 ± 0.042 | 0.883 ± 0.159 | 0.611 ± 0.062 | 0.425 - 0.883 | 0.656 ± 0.026 | `board_experiments_round5.csv` |
| 5 | M2 | 0.478 ± 0.018 | 0.650 ± 0.092 | 0.944 ± 0.010 | 0.674 ± 0.192 | 0.478 - 0.944 | 0.687 ± 0.034 | `board_experiments_round5.csv` |
| 5 | M3 | 0.474 ± 0.038 | 0.715 ± 0.037 | 0.872 ± 0.075 | 0.714 ± 0.023 | 0.474 - 0.872 | 0.694 ± 0.033 | `board_experiments_round5.csv` |
| 6 | B0r | 0.425 ± 0.041 | 0.704 ± 0.042 | 0.883 ± 0.159 | 0.611 ± 0.062 | 0.425 - 0.883 | 0.656 ± 0.026 | `board_experiments_round6.csv` |
| 6 | B0 | 0.402 ± 0.072 | 0.632 ± 0.007 | 0.883 ± 0.101 | 0.611 ± 0.035 | 0.402 - 0.883 | 0.632 ± 0.012 | `board_experiments_round6.csv` |
| 6 | A1 | 0.414 ± 0.033 | 0.681 ± 0.095 | 0.922 ± 0.025 | 0.704 ± 0.081 | 0.414 - 0.922 | 0.680 ± 0.046 | `board_experiments_round6.csv` |
| 6 | A2 | 0.370 ± 0.012 | 0.686 ± 0.067 | 0.939 ± 0.051 | 0.686 ± 0.073 | 0.370 - 0.939 | 0.670 ± 0.027 | `board_experiments_round6.csv` |
| 6 | A3 | 0.406 ± 0.008 | 0.642 ± 0.095 | 0.972 ± 0.025 | 0.720 ± 0.099 | 0.406 - 0.972 | 0.685 ± 0.040 | `board_experiments_round6.csv` |
| 6 | A4 | 0.433 ± 0.092 | 0.647 ± 0.139 | 0.989 ± 0.010 | 0.663 ± 0.054 | 0.433 - 0.989 | 0.683 ± 0.042 | `board_experiments_round6.csv` |
| 6 | A5a | 0.398 ± 0.015 | 0.593 ± 0.067 | 0.717 ± 0.017 | 0.693 ± 0.089 | 0.398 - 0.717 | 0.600 ± 0.039 | `board_experiments_round6.csv` |
| 6 | A5b | 0.392 ± 0.009 | 0.600 ± 0.062 | 0.678 ± 0.025 | 0.699 ± 0.101 | 0.392 - 0.699 | 0.592 ± 0.039 | `board_experiments_round6.csv` |
| 6 | C1 | 0.399 ± 0.053 | 0.780 ± 0.071 | 0.872 ± 0.063 | 0.777 ± 0.020 | 0.399 - 0.872 | 0.707 ± 0.017 | `board_experiments_round6.csv` |
| 6 | C2 | 0.426 ± 0.045 | 0.722 ± 0.058 | 0.933 ± 0.029 | 0.715 ± 0.055 | 0.426 - 0.933 | 0.699 ± 0.038 | `board_experiments_round6.csv` |
| 6 | C3 | 0.421 ± 0.018 | 0.685 ± 0.072 | 0.967 ± 0.033 | 0.790 ± 0.059 | 0.421 - 0.967 | 0.716 ± 0.040 | `board_experiments_round6.csv` |
| 6 | C4 | 0.508 ± 0.068 | 0.626 ± 0.035 | 0.972 ± 0.025 | 0.776 ± 0.118 | 0.508 - 0.972 | 0.721 ± 0.047 | `board_experiments_round6.csv` |
| 7 | H0 | 0.421 ± 0.018 | 0.685 ± 0.072 | 0.967 ± 0.033 | 0.790 ± 0.059 | 0.421 - 0.967 | 0.716 ± 0.040 | `board_experiments_round7.csv` |
| 7 | H1 | 0.420 ± 0.006 | 0.661 ± 0.028 | 0.911 ± 0.063 | 0.827 ± 0.080 | 0.420 - 0.911 | 0.705 ± 0.043 | `board_experiments_round7.csv` |
| 7 | H2 | 0.411 ± 0.056 | 0.711 ± 0.078 | 0.839 ± 0.118 | 0.787 ± 0.076 | 0.411 - 0.839 | 0.687 ± 0.056 | `board_experiments_round7.csv` |
| 5b | V1 (3 persons) | - | 0.656 ± 0.040 | 0.944 ± 0.025 | 0.608 ± 0.108 | 0.608 - 0.944 | 0.736 ± 0.046 | `board_experiments_round5b.csv` |
| 5b | V2 (3 persons) | - | 0.604 ± 0.082 | 0.833 ± 0.104 | 0.509 ± 0.042 | 0.509 - 0.833 | 0.649 ± 0.053 | `board_experiments_round5b.csv` |

Per-person spread is larger than the differences between most variants: the person means of B0 range over 0.402 - 0.883.

**Shift test** (round 6): the held-out person's clips are shifted in time by -400 ... +400 ms (gap filled with the clip's quiet floor) to imitate a sliding window. Balanced accuracy, mean over the 4 persons, mean ± std over seeds.

| variant | -400 ms | -250 ms | 0 | +250 ms | +400 ms |
|---|---|---|---|---|---|
| B0 | 0.410 ± 0.033 | 0.576 ± 0.012 | 0.632 ± 0.012 | 0.567 ± 0.039 | 0.476 ± 0.029 |
| A1 | 0.484 ± 0.032 | 0.665 ± 0.019 | 0.680 ± 0.046 | 0.612 ± 0.016 | 0.510 ± 0.039 |
| A2 | 0.426 ± 0.031 | 0.620 ± 0.017 | 0.670 ± 0.027 | 0.589 ± 0.039 | 0.525 ± 0.044 |
| A3 | 0.465 ± 0.037 | 0.648 ± 0.007 | 0.685 ± 0.040 | 0.592 ± 0.040 | 0.514 ± 0.053 |
| A4 | 0.495 ± 0.066 | 0.610 ± 0.005 | 0.683 ± 0.042 | 0.586 ± 0.010 | 0.511 ± 0.060 |
| A5a | 0.373 ± 0.049 | 0.520 ± 0.037 | 0.600 ± 0.039 | 0.531 ± 0.011 | 0.452 ± 0.082 |
| C1 | 0.489 ± 0.013 | 0.688 ± 0.036 | 0.707 ± 0.017 | 0.650 ± 0.027 | 0.557 ± 0.033 |
| C2 | 0.515 ± 0.048 | 0.673 ± 0.009 | 0.699 ± 0.038 | 0.634 ± 0.013 | 0.543 ± 0.027 |
| C3 | 0.539 ± 0.056 | 0.702 ± 0.052 | 0.716 ± 0.040 | 0.662 ± 0.052 | 0.534 ± 0.012 |
| C4 | 0.524 ± 0.044 | 0.660 ± 0.047 | 0.721 ± 0.047 | 0.641 ± 0.025 | 0.505 ± 0.011 |

- C3 minus B0 at -250 ms: +0.126 (above noise). Source: `board_experiments_round6.csv`.
- C3 minus B0 at +250 ms: +0.095 (above noise). Source: `board_experiments_round6.csv`.
- C3 minus B0 at -400 ms: +0.130 (above noise). Source: `board_experiments_round6.csv`.
- C3 minus B0 at +400 ms: +0.058 (within noise). Source: `board_experiments_round6.csv`.

Data for 'the owner after personalization': **not found**. No experiment trains on a person's own clips and then tests on the same person's new recordings as a personalization protocol. The nearest numbers are same-speaker results (Anna in training, new Anna clips): round 3 F0+S1 0.716 ± 0.078 and F1+S8 0.714 ± 0.061 on anna_board new (59 clips), which are **not** a personalization measurement (sessions and conditions of the two Anna sets differ, see section 7).

## 5. False triggers

**By noise tag** (share of the tag's clips whose argmax is not `noise`; lower is better). Round 6, mean over the 4 folds, mean ± std over seeds. Tags in training: B0 and all A/C variants: room, talk, tv (**not** keys, knocks, music, moves, voice_other); B0r: room, talk, keys, music (so for B0r the columns keys and music are *seen*).

| variant | keys | knocks | music | moves | voice_other |
|---|---|---|---|---|---|
| B0r | 0.000 ± 0.000 | 0.914 ± 0.024 | 0.002 ± 0.004 | 0.897 ± 0.008 | 0.269 ± 0.051 |
| B0 | 0.800 ± 0.145 | 0.978 ± 0.010 | 0.140 ± 0.015 | 0.890 ± 0.023 | 0.368 ± 0.021 |
| A1 | 0.928 ± 0.023 | 0.980 ± 0.007 | 0.127 ± 0.085 | 0.904 ± 0.034 | 0.417 ± 0.056 |
| A2 | 0.829 ± 0.099 | 0.982 ± 0.010 | 0.204 ± 0.065 | 0.908 ± 0.030 | 0.454 ± 0.029 |
| A3 | 0.914 ± 0.029 | 0.982 ± 0.010 | 0.154 ± 0.045 | 0.888 ± 0.026 | 0.399 ± 0.013 |
| A4 | 0.798 ± 0.053 | 0.991 ± 0.008 | 0.044 ± 0.025 | 0.945 ± 0.032 | 0.364 ± 0.057 |
| A5a | 0.925 ± 0.027 | 0.980 ± 0.017 | 0.504 ± 0.083 | 0.923 ± 0.079 | 0.670 ± 0.065 |
| A5b | 0.910 ± 0.023 | 0.976 ± 0.017 | 0.546 ± 0.091 | 0.917 ± 0.076 | 0.681 ± 0.054 |
| C1 | 0.932 ± 0.015 | 0.976 ± 0.014 | 0.204 ± 0.116 | 0.893 ± 0.047 | 0.473 ± 0.065 |
| C2 | 0.941 ± 0.007 | 0.978 ± 0.008 | 0.149 ± 0.048 | 0.888 ± 0.039 | 0.454 ± 0.081 |
| C3 | 0.941 ± 0.007 | 0.989 ± 0.008 | 0.050 ± 0.055 | 0.912 ± 0.056 | 0.437 ± 0.041 |
| C4 | 0.901 ± 0.029 | 1.000 ± 0.000 | 0.149 ± 0.039 | 0.965 ± 0.004 | 0.536 ± 0.033 |

**On daily.wav** (round 6, 600 s file, 598 s used after dropping the first 2 s, 2389 windows of 1 s with hop 250 ms; the file is assumed to contain no spoken commands, not verified). Triggers per minute; 'window' counts every window with a command at confidence >= thr; 'run3' counts a run of >= 3 consecutive windows with the same command, each >= thr, once. One run3 event = 0.10 per minute here. Round 7 re-measures this on the second half of the file only and with more noise tags (section 9).

| variant | window >= 0.7 | run3 >= 0.7 | window >= 0.9 | run3 >= 0.9 |
|---|---|---|---|---|
| B0r | 13.60 ± 3.21 | 1.00 ± 0.29 | 3.50 ± 0.54 | 0.28 ± 0.09 |
| B0 | 31.12 ± 4.00 | 2.74 ± 0.66 | 9.80 ± 3.77 | 0.70 ± 0.45 |
| A1 | 33.65 ± 4.94 | 3.30 ± 0.58 | 11.54 ± 2.04 | 0.90 ± 0.25 |
| A2 | 30.08 ± 3.24 | 2.54 ± 0.44 | 10.59 ± 1.33 | 0.69 ± 0.03 |
| A3 | 34.48 ± 3.40 | 3.13 ± 0.45 | 12.25 ± 2.10 | 0.85 ± 0.20 |
| A4 | 24.76 ± 4.68 | 2.65 ± 0.94 | 8.63 ± 2.13 | 0.64 ± 0.29 |
| A5a | 61.60 ± 13.19 | 6.27 ± 1.88 | 24.13 ± 4.75 | 1.92 ± 0.77 |
| A5b | 61.87 ± 9.66 | 6.71 ± 1.23 | 25.21 ± 2.97 | 2.03 ± 0.64 |
| C1 | 33.14 ± 6.68 | 3.03 ± 0.89 | 11.40 ± 3.40 | 0.90 ± 0.38 |
| C2 | 27.03 ± 3.07 | 2.37 ± 0.51 | 8.29 ± 0.92 | 0.67 ± 0.26 |
| C3 | 22.87 ± 3.36 | 2.07 ± 0.13 | 6.91 ± 0.48 | 0.48 ± 0.03 |
| C4 | 27.15 ± 2.27 | 2.71 ± 0.66 | 8.30 ± 1.81 | 0.85 ± 0.51 |

**Change from round 4 to round 6 on the only tag measured in all three rounds, `moves`** (share of the 38 `moves` clips with a command as argmax, or with a command at confidence >= 0.9). `moves` was never in training in these rounds, but the other training tags differ (rounds 4-5: room, talk, keys, music; round 6: room, talk, tv for B0), and rounds 4-5 used the test tag as `N_test` only.

| round | variant | argmax | confidence >= 0.9 | source |
|---|---|---|---|---|
| 4 | B0 | 0.716 ± 0.073 | 0.137 ± 0.094 | `board_experiments_round4.csv` (5 seeds) |
| 4 | B1 | 0.921 ± 0.032 | 0.105 ± 0.093 | `board_experiments_round4.csv` (5 seeds) |
| 4 | B2 | 0.921 ± 0.019 | 0.116 ± 0.090 | `board_experiments_round4.csv` (5 seeds) |
| 4 | B3 | 0.868 ± 0.037 | 0.221 ± 0.035 | `board_experiments_round4.csv` (5 seeds) |
| 5 | M1 | 0.897 ± 0.008 | 0.164 ± 0.056 | `board_experiments_round5.csv` |
| 5 | M2 | 0.921 ± 0.007 | 0.217 ± 0.017 | `board_experiments_round5.csv` |
| 5 | M3 | 0.890 ± 0.032 | 0.224 ± 0.024 | `board_experiments_round5.csv` |
| 6 | B0 | 0.890 ± 0.023 | not recorded | `board_experiments_round6.csv` |
| 6 | C3 | 0.912 ± 0.056 | not recorded | `board_experiments_round6.csv` |

Round 5 on the long `moves.wav` (38 s after dropping 2 s, 149 windows; not comparable to daily.wav): triggers per minute, window / run3 at >= 0.7: M1 105.3 ± 16.8 / 11.8 ± 2.8; M2 127.5 ± 3.6 / 12.9 ± 2.0; M3 123.0 ± 4.0 / 12.1 ± 0.9.

Cost of a confidence threshold, measured only in round 4 (balanced accuracy on ksenia_board when a command needs confidence >= 0.9): B0 0.124 ± 0.094 (argmax 0.418 ± 0.066), B3 0.142 ± 0.079 (argmax 0.614 ± 0.060). Not measured in round 6.

## 6. Size and speed

| model | parameters | weight-only int8 estimate, KB | measured int8 .tflite, KB | MACs | source |
|---|---|---|---|---|---|
| M1 | 1333 (csv: 1333) | 1.4 | 5.6 | 1131344 | `board_experiments_round5.md`, `board_experiments_round5.csv` |
| M2 | 4965 (csv: 4965) | 5.0 | 9.8 | 4069024 | `board_experiments_round5.md`, `board_experiments_round5.csv` |
| M3 | 10901 (csv: 10901) | 10.9 | 16.2 | 8813040 | `board_experiments_round5.md`, `board_experiments_round5.csv` |

**Final exported model** (`model/export/exs_board_int8.tflite`, M1 + F1, trained on all data, no augmentation, 5 classes): 5728 bytes (5.59 KB), 1333 parameters. Float vs int8 on its 215-clip validation split (used for early stopping, not independent): accuracy 0.879 vs 0.879, argmax agreement 0.991 (source: `model/export/REFERENCE_OUTPUTS.md`, `EXPORT_REPORT.md`). There is no held-out data for this model.

**Float vs int8 of the best round-6 variant by mean (C4, seed 1, 4 folds):** balanced accuracy 0.694 float vs 0.699 int8; size 5.66 KB (source: `board_experiments_round6_export.json`).

All measured int8 sizes (5.6-16.2 KB for M1-M3, 5.59 KB for the final model) are below the README range of 20-50 KB (a goal). Latency on the board: **not measured**. MACs are counts, not time.

## 7. Limitations

- **Small tests:** 57-136 clips per person (about 13-34 per word); one clip is roughly 1-2 points of balanced accuracy. Noise tests are 38-58 clips from single recordings; daily.wav is one 10-minute recording.
- **Few seeds:** 3 seeds in most rounds (5 in round 4). The seed std from 3 values is itself uncertain; the verdict rule is a rough guide.
- **Test sets looked at many times:** the same people and clips served as tests in rounds 3-6; rounds 1-2 chose variants by their A_test results. No number here is a clean held-out estimate.
- **Optimistic selection:** round 6 chose C3 (C1 over C2) and C4 (A5a over A5b) by the LOSO results themselves, so their advantage is biased upward. Round 7 chose H1 among H0/H1/H2 by the LOSO results and by the daily.wav second half, which is also biased upward.
- **Round-to-round comparison:** tests, classes (4 vs 5 outputs), class weights, noise tags and seeds changed between rounds; only differences inside one round and test are meaningful. The round 5 vs 5b mismatch above shows that a change of clip order alone moved a fold by several points.
- **A_old is suspicious:** a model that never saw Anna scores 0.235 ± 0.074 on A_old (77 clips) and 0.683 ± 0.008 on A_new (59 clips) (round 5b); most word clips of A_old are predicted as noise. Recording-level measures (median peak, rms, c0) were close between the two sets in round 5b; the cause is **not established** (candidates: empty or very quiet clips, wrong labels, another session). A_old was never cleaned (`model/data_review/anna_old_suspect` does not exist).
- **Anna is the hardest fold** in rounds 5-6 (M1: 0.425 ± 0.041, other persons 0.704 ± 0.042, 0.883 ± 0.159, 0.611 ± 0.062). *Hypothesis (not proven):* in the anna fold the model has fewer board clips of other people in training (176 clips, against 255 / 252 / 253 in the ksenia / dani / diana folds; counts from the folders). The round 5b data point to A_old rather than to the amount of data: on A_new alone the anna fold gives 0.683 ± 0.008, similar to ksenia (0.704 ± 0.042) and diana (0.611 ± 0.062).
- **Noise generalization:** the noise class was trained on few noise types from one person's board; impulsive noises not in training (knocks, moves, keys) are classified as commands in 80-100 % of clips (section 5; lowest and highest mean over all round-6 variants except B0r and the three tags keys, knocks, moves). Round 7 (section 9) reduced this with more noise tags, but only for tags that were in training; tags left out of training (leave-one-tag-out, one fold) stay partly open: see the table in section 9.
- **Windows and latency:** the shift test is an approximation of a sliding window; end-to-end behavior with the real firmware (window hop, filter state, timing) was not tested.

## 8. Open items (not done)

- Replay through the board (R = phone clips played through a speaker and recorded by the board, TR = TTS replayed): folders `data_replay`, `data_tts_replay` do not exist; round 3 variants S2, S3, S5, S6, S7 were never run.
- `sysounds` / `bgsound`: not found in the repository, nothing was run with them.
- Latency and memory on the board: not measured. No on-device accuracy check.
- Cleaning or relabeling A_old (listen to the clips predicted as noise); A_take5 usage is undocumented.
- Owner personalization (fine-tuning on a person's own clips, test on the same person's later clips): no experiment and no data.
- Round 7 did more varied noise (all eight tags) and the cost of confidence threshold and window rule (section 9). Still open: noise from other environments and other devices (daily.wav is one environment), a model trained with the same window/state handling as the firmware (continuous high-pass state), and listening to the daily.wav windows flagged in section 9.
- Round 8: not planned in the repository.

## 9. Round 7: hard negatives, threshold and window rule, export_v2

Source: `board_experiments_round7.csv` (45 trainings; written by `board_experiments_round7.py`), `board_experiments_round7.md`, `board_experiments_round7_flags.json`, `export_v2/`. Base recipe = C3 of round 6 (M1, log-mel 32 + CMVN, 5 outputs, TTS + all board voices, time shift +-250 ms, board-noise mixing from room/talk/tv, causal 100 Hz high-pass, balanced class weights). Variants differ only in the noise class: **H0** room/talk/tv (as round 6); **H1** + keys, knocks, moves, music, voice_other; **H2** H1 + the first half of daily.wav (file time 2-299 s). LOSO over anna/ksenia/dani/diana, seeds 1-3; mean over folds per seed, then mean ± std over seeds.

Test for false triggers: the **second half of daily.wav** (file time 300-598 s, 1189 windows of 1 s, hop 250 ms, 4.97 min; never in training of H0/H1, in part 1 also not of H2); one event = 0.20 per minute. The first half (593 windows, hop 0.5 s) is training data of H2 only; 9 of its windows overlapping a flagged possible command were removed. All triggers on the file are counted as false, except that the flagged windows below may be real commands (not verified).

**Accuracy on words.** H0 repeats the round-6 C3 recipe (LOSO 0.716 ± 0.040 vs C3 0.716 ± 0.040, difference +0.000).

| variant | LOSO balanced acc | vs H0 | verdict | anna | ksenia | dani | diana |
|---|---|---|---|---|---|---|---|
| H0 | 0.716 ± 0.040 | reference | reference | 0.421 ± 0.018 | 0.685 ± 0.072 | 0.967 ± 0.033 | 0.790 ± 0.059 |
| H1 | 0.705 ± 0.043 | -0.011 | within noise | 0.420 ± 0.006 | 0.661 ± 0.028 | 0.911 ± 0.063 | 0.827 ± 0.080 |
| H2 | 0.687 ± 0.056 | -0.029 | within noise | 0.411 ± 0.056 | 0.711 ± 0.078 | 0.839 ± 0.118 | 0.787 ± 0.076 |

Shift test (clip shifted in time, balanced accuracy, mean of 4 persons):

| variant | -400 ms | -250 ms | 0 | +250 ms | +400 ms |
|---|---|---|---|---|---|
| H0 | 0.539 ± 0.056 | 0.702 ± 0.052 | 0.716 ± 0.040 | 0.662 ± 0.052 | 0.534 ± 0.012 |
| H1 | 0.466 ± 0.046 | 0.652 ± 0.028 | 0.705 ± 0.043 | 0.639 ± 0.031 | 0.560 ± 0.059 |
| H2 | 0.506 ± 0.024 | 0.642 ± 0.053 | 0.687 ± 0.056 | 0.637 ± 0.063 | 0.556 ± 0.069 |

**False triggers on the second half of daily.wav** (events per minute, mean over 4 folds ± std over seeds). k = 1: every window with a command at confidence >= thr counts; k = 3 or 4: a run of at least k consecutive windows with the same command counts once.

| variant | k=1, >= 0.7 | k=3, >= 0.7 | k=4, >= 0.7 | k=1, >= 0.9 | k=3, >= 0.9 | k=4, >= 0.9 |
|---|---|---|---|---|---|---|
| H0 | 26.21 ± 4.62 | 2.72 ± 0.53 | 1.61 ± 0.10 | 8.10 ± 1.54 | 0.72 ± 0.15 | 0.37 ± 0.08 |
| H1 | 2.35 ± 1.31 | 0.15 ± 0.10 | 0.03 ± 0.06 | 0.37 ± 0.47 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| H2 | 1.31 ± 0.33 | 0.08 ± 0.08 | 0.03 ± 0.06 | 0.30 ± 0.18 | 0.02 ± 0.03 | 0.00 ± 0.00 |

H0 -> H1 is a reduction of about an order of magnitude or more at every rule shown; H1 and H2 are not distinguishable (H2 trains on the same recording, so its test is not independent). These are events on one recording of one environment; zero in this table means zero on these 4.97 minutes, not a rate of zero.

**Leave-one-tag-out** (fold ksenia only, 3 seeds): share of the tag's clips not classified as noise (lower is better). 'H1 minus tag' is trained like H1 without that tag; 'H0' saw none of the impulsive tags; 'H1' saw the tag.

| tag | H0 (tag unseen) | H1 minus tag (tag unseen) | H1 (tag seen) |
|---|---|---|---|
| keys | 0.974 ± 0.000 | 0.912 ± 0.015 | 0.018 ± 0.030 |
| knocks | 0.991 ± 0.015 | 0.193 ± 0.199 | 0.026 ± 0.026 |
| moves | 0.921 ± 0.026 | 0.596 ± 0.066 | 0.193 ± 0.092 |

All four folds, share not classified as noise per tag (H0 saw none of these five tags; H1 and H2 saw all five, so their columns measure seen tags, not generalization):

| variant | keys | knocks | music | moves | voice_other |
|---|---|---|---|---|---|
| H0 | 0.941 ± 0.007 | 0.989 ± 0.008 | 0.050 ± 0.055 | 0.912 ± 0.056 | 0.437 ± 0.041 |
| H1 | 0.024 ± 0.031 | 0.020 ± 0.011 | 0.004 ± 0.008 | 0.162 ± 0.027 | 0.129 ± 0.038 |
| H2 | 0.024 ± 0.004 | 0.035 ± 0.008 | 0.015 ± 0.010 | 0.226 ± 0.062 | 0.193 ± 0.028 |

**Cost of the threshold and the window rule in word recall.** A held-out word clip (4 words, LOSO folds) is placed in a 3 s stream of its own floor noise; 1 s windows slide with hop 250 ms (9 windows); the word counts as detected when k consecutive windows give it with confidence >= thr. Recall per word and the mean of the four words (± std over seeds); mean over folds and seeds.

| variant | thr | k | telegram | elly | slack | focus | mean of words |
|---|---|---|---|---|---|---|---|
| H0 | 0.7 | 1 | 0.79 | 0.79 | 0.92 | 0.81 | 0.83 ± 0.01 |
| H0 | 0.7 | 3 | 0.50 | 0.47 | 0.57 | 0.40 | 0.49 ± 0.07 |
| H0 | 0.7 | 4 | 0.24 | 0.24 | 0.43 | 0.22 | 0.28 ± 0.03 |
| H0 | 0.8 | 1 | 0.76 | 0.73 | 0.90 | 0.71 | 0.78 ± 0.03 |
| H0 | 0.8 | 3 | 0.40 | 0.39 | 0.47 | 0.32 | 0.39 ± 0.06 |
| H0 | 0.8 | 4 | 0.18 | 0.19 | 0.32 | 0.17 | 0.22 ± 0.04 |
| H0 | 0.9 | 1 | 0.64 | 0.62 | 0.82 | 0.60 | 0.67 ± 0.04 |
| H0 | 0.9 | 3 | 0.28 | 0.29 | 0.29 | 0.18 | 0.26 ± 0.05 |
| H0 | 0.9 | 4 | 0.12 | 0.11 | 0.19 | 0.07 | 0.12 ± 0.02 |
| H1 | 0.7 | 1 | 0.75 | 0.71 | 0.91 | 0.79 | 0.79 ± 0.03 |
| H1 | 0.7 | 3 | 0.36 | 0.34 | 0.52 | 0.41 | 0.41 ± 0.08 |
| H1 | 0.7 | 4 | 0.17 | 0.11 | 0.40 | 0.23 | 0.23 ± 0.03 |
| H1 | 0.8 | 1 | 0.72 | 0.62 | 0.87 | 0.70 | 0.73 ± 0.06 |
| H1 | 0.8 | 3 | 0.31 | 0.26 | 0.46 | 0.31 | 0.34 ± 0.09 |
| H1 | 0.8 | 4 | 0.15 | 0.07 | 0.33 | 0.17 | 0.18 ± 0.03 |
| H1 | 0.9 | 1 | 0.63 | 0.49 | 0.80 | 0.61 | 0.63 ± 0.09 |
| H1 | 0.9 | 3 | 0.18 | 0.19 | 0.34 | 0.18 | 0.22 ± 0.05 |
| H1 | 0.9 | 4 | 0.10 | 0.03 | 0.24 | 0.06 | 0.11 ± 0.01 |
| H2 | 0.7 | 1 | 0.75 | 0.75 | 0.86 | 0.71 | 0.77 ± 0.06 |
| H2 | 0.7 | 3 | 0.30 | 0.49 | 0.49 | 0.31 | 0.40 ± 0.09 |
| H2 | 0.7 | 4 | 0.16 | 0.28 | 0.30 | 0.18 | 0.23 ± 0.07 |
| H2 | 0.8 | 1 | 0.68 | 0.69 | 0.82 | 0.64 | 0.71 ± 0.07 |
| H2 | 0.8 | 3 | 0.26 | 0.37 | 0.40 | 0.24 | 0.32 ± 0.08 |
| H2 | 0.8 | 4 | 0.13 | 0.21 | 0.23 | 0.12 | 0.17 ± 0.05 |
| H2 | 0.9 | 1 | 0.52 | 0.58 | 0.73 | 0.50 | 0.58 ± 0.09 |
| H2 | 0.9 | 3 | 0.19 | 0.24 | 0.26 | 0.15 | 0.21 ± 0.06 |
| H2 | 0.9 | 4 | 0.09 | 0.10 | 0.16 | 0.06 | 0.10 ± 0.03 |

Reference without threshold or window rule (argmax on the clip itself): mean recall H0 0.72, H1 0.70, H2 0.69 (the LOSO balanced accuracy above).

**Trade-off for H0 -> H1** (events per minute on the second half of daily.wav, and mean word recall in the stream; each cell H0 -> H1):

| thr | k | false events per minute | word recall |
|---|---|---|---|
| 0.7 | 1 | 26.21 -> 2.35 | 0.83 -> 0.79 |
| 0.7 | 3 | 2.72 -> 0.15 | 0.49 -> 0.41 |
| 0.7 | 4 | 1.61 -> 0.03 | 0.28 -> 0.23 |
| 0.9 | 1 | 8.10 -> 0.37 | 0.67 -> 0.63 |
| 0.9 | 3 | 0.72 -> 0.00 | 0.26 -> 0.22 |
| 0.9 | 4 | 0.37 -> 0.00 | 0.12 -> 0.11 |

Reading: in this measurement every step that lowers false events also lowers word recall. For H1, one window at >= 0.7 keeps most words (recall 0.79) at 2.35 events per minute; three windows at >= 0.9 gives 0.00 events per minute but recall 0.22. The low recall for k = 3 or 4 is probably partly caused by training on aligned 1 s clips (accuracy falls at +-250 ms, see the shift test), i.e. by how the stream is scored, not only by the threshold; a model trained for streaming was not tested (hypothesis).

**Possible commands in daily.wav** (detector: H1, fold ksenia, seed 1, a word at confidence >= 0.9). **Unverified, to be checked by ear:** nobody has listened to these windows. Time = file time in seconds, window = [t, t + 1]. If one is a real command, a trigger there is not false.

| half | file time, s | word | confidence | status |
|---|---|---|---|---|
| first half | 78.50 | slack | 0.910 | unverified, to be checked by ear |
| first half | 202.50 | elly | 0.909 | unverified, to be checked by ear |
| first half | 238.00 | focus | 0.912 | unverified, to be checked by ear |
| second half | 401.25 | focus | 0.941 | unverified, to be checked by ear |

The three first-half windows were excluded (with neighbours) from H2's negatives; the second-half window counts as a false trigger in every table above if H1 fires there.

**Export v2** (`model/export_v2/`, variant H1 trained on all data, seed 1; `FEATURES_SPEC.md` there gives the exact pipeline, including the biquad coefficients and the order int16 -> high-pass -> frames -> log-mel -> CMVN -> int8):

| item | value | source |
|---|---|---|
| size | 5728 bytes (5.59 KB), 1333 parameters (README goal 20-50 KB is a goal; this is smaller) | `export_v2/EXPORT_REPORT.md` |
| input quantization | int8 [1, 99, 32, 1], scale `0.0520186797`, zero point -58 | `export_v2/EXPORT_REPORT.md` |
| output quantization | int8 [1, 5], scale `0.00390625`, zero point -128; probability = (q - zero point) * scale | `export_v2/EXPORT_REPORT.md` |
| float vs int8 on its validation split (215 clips, used for early stopping, not independent) | accuracy 0.916 float, 0.916 int8, argmax agreement 0.981; stopped after 174 epochs | `export_v2/EXPORT_REPORT.md` |
| features without librosa (numpy/scipy, hand-written biquad loop) | max abs diff log-mel 1.91e-06, CMVN output 3.28e-03; on the silence vector 43 of 3168 int8 inputs differ by one step or more | `export_v2/REFERENCE_OUTPUTS.md` |

**Filter state** (the training used a zero state at the start of every 1 s window; a firmware that runs the high-pass continuously has a different state). Each vector preceded by 1 s of quiet room noise, filtered as one stream, last second compared with the window filtered from zero state:

| vector | max abs diff of CMVN output | int8 input values that differ (of 3168) |
|---|---|---|
| telegram | 7.45e-02 | 4 |
| elly | 7.80e-03 | 0 |
| slack | 3.76e-02 | 2 |
| silence | 2.10e-01 | 62 |
| knocks | 2.50e-03 | 0 |

The effect is largest on the quietest vector (silence), where the per-clip CMVN amplifies tiny differences, and small on speech vectors. Consequence for the firmware: either reset the filter state before every window (as in training) or accept this small input difference; whether it changes the decisions was not measured.

The exported model has **no held-out estimate** (trained on all people, including those used as tests). The honest numbers are those in this section from models that did not see the test person.

## 10. Conclusion

1. **Final recommendation: H1** = C3 (M1, log-mel 32 + per-clip CMVN, 5 outputs, TTS + all board voices, time shift and board-noise mixing, causal 100 Hz high-pass) with the noise class trained on all eight noise tags. Word accuracy is not worse than H0 beyond noise: LOSO H1 0.705 ± 0.043 vs H0 0.716 ± 0.040; false triggers on the second half of daily.wav fall from 26.21 to 2.35 events per minute (one window, >= 0.7) and from 0.72 to 0.00 (three windows, >= 0.9). H2 is not better than H1 beyond noise and adds a dependence on one recording, so it is not recommended.
2. **Two honest numbers.** (a) New person (leave-one-speaker-out, four board voices): balanced accuracy 0.705 ± 0.043 for H1 (person means 0.420 - 0.911; chance 0.20; README goal 0.85 **not reached**). (b) False triggers and their price: with H1, 2.35 ± 1.31 events per minute at one window >= 0.7 (word recall 0.79 ± 0.03), and 0.00 ± 0.00 at three windows >= 0.9 (word recall 0.22 ± 0.05); one recording, one environment. Owner after personalization: **not measured (no data)**.
3. Feature choice with the clearest evidence (round 3b, ksenia_board): log-mel + CMVN with TTS data F1+S4 0.576 ± 0.060, against F1+S0 0.440 ± 0.051 (no TTS) and F0+S4 0.382 ± 0.116 (MFCC with TTS); on anna_board new (round 3) the same F1 gain from TTS is 0.649 ± 0.111 vs 0.467 ± 0.023. MFCC did not gain from TTS (section 3).
4. Robustness to window misalignment is the clearest effect of augmentation: at +-250 ms B0 0.576 ± 0.012 / 0.567 ± 0.039, C3 0.702 ± 0.052 / 0.662 ± 0.052, H1 0.652 ± 0.028 / 0.639 ± 0.031. Fine-tuning on other board voices (A5) did not help and raised false triggers.
5. False triggers are reduced but not solved: tags seen in training are mostly rejected, but tags left out of training are still often called commands (leave-one-tag-out, fold ksenia: keys 0.91, moves 0.60, knocks 0.19 of clips); the daily.wav result covers one environment, and every rule that lowers false events also lowers word recall.
6. Export v2: 5728 bytes (5.59 KB), 1333 parameters, int8 input scale `0.0520186797` / zero point -58, float vs int8 argmax agreement 0.981 on a non-independent validation split; latency on the board is not measured; the continuous-stream filter state differs from the training state (section 9).
7. Limits: small tests (57-136 clips per person), 3 seeds, test sets reused across rounds, H1 chosen on the same results, daily.wav not verified by ear, the exported model has no held-out estimate (section 7).
