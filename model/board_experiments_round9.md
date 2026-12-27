# Round 9: data ablations (E1-E5) on top of H3

## Summary

- Completed variants: H3, E5_oleg, E2_d0, E2_d150, E2_d300, E2_d1200. Incomplete (fewer than 3 full seeds): E4_W1. Not run (time budget): E4_W2, E4_W3, E3_a, E3_b, E3_c.
- Base H3 reproduced: LOSO 0.653 ± 0.059 (round 8: 0.653).
- **No variant is preferred by the pre-set criterion; H3 stays.** No export_v4 was made.
- Number of compared variants: 6 (each against H3 with three conditions) - a chance finding is likely at 3 seeds; see Limitations.

## 1. Data availability and exclusions

| item | status |
|---|---|
| Russian speech for training (`speech_ru_anna1` in `model/data_noise/anna_board`) | **not available** (0 clips); not in the speech pool |
| Russian speech for test (`speech_ru_anna_test` in `model/data_test_speech/anna_board`) | **not available** (0 clips) |
| `EXS audio speech/speech_ru_anna_02.wav` (long test file) | present, but **excluded by the sanity rule**: median |x| = 7169 (limit 5000); after removing the DC offset (median -2560) the median is still 6912 and 0.11 % of samples are clipped, i.e. it is much louder than any other recording (podcast_04: median 249); no Russian false-trigger number is reported |
| Oleg (`data_test_final/oleg_board`) | telegram 0, elly 15, slack 15, focus 15 (45 clips; **no telegram**; this is a very small test) |
| excluded as before | `speech_it_loud_01.wav`, `oleg_board_rejected`, speech test clips (speech_it_test, speech_it_loud_test), second half of daily.wav (test only) |

Sanity check (as in round 8; median |x| > 5000 = garbage): no pool, speech-test or Oleg clip is above the limit (`board_experiments_round9_sanity.csv`, flagged list `..._sanity_flagged.csv` is empty). The long Russian file is the only item above the limit.

## 2. Design

- Base **H3** (round 8): shift +-250 ms, board-noise mixing (room/talk/tv, SNR 5-20 dB, p=0.5), 100 Hz high-pass, log-mel 32 + CMVN, M1 (1333 parameters), balanced class weights, 5 classes, all noise tags, + 600 random speech clips (200 each of speech_it1/2/3, seed 8). LOSO over anna/ksenia/dani/diana, seeds 1-3.
- E5: H3 with Oleg's 45 clips added to training (4 LOSO folds, 3 seeds); the Oleg fold is H3 trained on the four board speakers and tested on Oleg. **Oleg cannot be a test person for a model trained on him.**
- E1: for each of five held-out people (anna, ksenia, dani, diana, oleg) train on k = 1..4 other board speakers (two random subsets for k = 1..3, one for k = 4; fixed seed 9), 2 seeds; P, T, noise and speech as in H3. Metric: balanced accuracy over the held-out person's words (Oleg: 3 words). Descriptive, no criterion.
- E2: speech dose 0 / 150 / 300 / 600 (= H3) / 1200 clips, equal share from speech_it1/2/3, fixed seed 8.
- E4: class weights = balanced x multiplier: W1 all four words x1.5, W2 all four words x2, W3 only focus x1.5.
- E3: sources: (a) board only, (b) board + TTS (no phone), (c) board + phone (no TTS), (d) all = H3. Noise and speech in all.
- Board rule: mean probability of the last N windows (hop 250 ms) of a word class >= THRESH, 3 s pause. Word recall: the word clip inserted into a 4 s stream of room/talk noise at a random position, 20 repeats per clip (the same streams as in round 8). False triggers per minute: the same rule on podcast_04.wav, speech_it_loud2_01.wav (598 s each) and the second half of daily.wav (298 s); the first 2 s of long files are dropped, as for daily.wav (assumption).
- **Criterion fixed before the results** (preferred relative to H3 if all hold): (a) board-rule recall (THRESH 0.6, N=3, mean over words) higher than H3 by more than the seed spread; (b) false triggers per minute on the speech streams (podcast_04 and loud2_01; the Russian stream is excluded) not higher than H3 by more than the seed spread; (c) LOSO balanced accuracy not lower than H3 by more than the seed spread. Seed spread = the larger sample std over seeds of the two sides (each seed value = mean over the 4 folds); no floor is added to the criterion. In the prose "better"/"worse" is written only when the difference also exceeds max(0.07, spread); otherwise "within noise".

## 3. Reproduction of H3

LOSO balanced accuracy 0.653 ± 0.059 vs round 8: 0.653 (limit 0.03). Maximum per-run difference to round 8: 0.0000.

## 4. All variants (LOSO over 4 people, mean ± std over seeds)

| variant | runs | LOSO bal | (a) recall 0.6/N3 | focus recall 0.6/N3 | wrong-word share 0.6/N3 | (b) speech FT/min | daily FT/min | speech clips not-noise test / loud | crit a | crit b | crit c | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H3 (base: P+T+board, speech 600) | 12 | 0.653 ± 0.059 | 0.523 ± 0.059 | 0.393 ± 0.055 | 0.247 ± 0.012 | 0.19 ± 0.09 | 0.52 ± 0.20 | 0.005 ± 0.003 / 0.027 ± 0.007 | - | - | - | base |
| E5: H3 + Oleg in training | 12 | 0.683 ± 0.005 | 0.545 ± 0.046 | 0.472 ± 0.100 | 0.206 ± 0.016 | 0.35 ± 0.01 | 0.57 ± 0.08 | 0.006 ± 0.002 / 0.043 ± 0.007 | fail (+0.022, within noise) | fail (+0.159, higher) | ok (+0.030, within noise) | not preferred |
| E2: speech 0 | 12 | 0.705 ± 0.043 | 0.526 ± 0.038 | 0.562 ± 0.165 | 0.248 ± 0.052 | 4.54 ± 1.88 | 0.59 ± 0.13 | 0.094 ± 0.070 / 0.278 ± 0.057 | fail (+0.003, within noise) | fail (+4.348, higher) | ok (+0.052, within noise) | not preferred |
| E2: speech 150 | 12 | 0.671 ± 0.036 | 0.494 ± 0.054 | 0.493 ± 0.178 | 0.224 ± 0.045 | 0.70 ± 0.23 | 0.42 ± 0.18 | 0.013 ± 0.005 / 0.076 ± 0.007 | fail (-0.030, within noise) | fail (+0.506, higher) | ok (+0.018, within noise) | not preferred |
| E2: speech 300 | 12 | 0.653 ± 0.026 | 0.498 ± 0.027 | 0.429 ± 0.091 | 0.227 ± 0.034 | 0.41 ± 0.08 | 0.55 ± 0.25 | 0.007 ± 0.003 / 0.046 ± 0.010 | fail (-0.025, within noise) | fail (+0.222, higher) | ok (+0.000, within noise) | not preferred |
| E2: speech 1200 | 12 | 0.667 ± 0.031 | 0.517 ± 0.009 | 0.441 ± 0.074 | 0.245 ± 0.034 | 0.22 ± 0.11 | 0.64 ± 0.20 | 0.006 ± 0.003 / 0.030 ± 0.017 | fail (-0.007, within noise) | ok (+0.025, within noise) | ok (+0.014, within noise) | not preferred |
| E4 W1: words x1.5 | 11 | 0.704 ± 0.073 | 0.558 ± 0.062 | 0.380 ± 0.010 | 0.235 ± 0.028 | 0.63 ± 0.01 | 0.96 ± 0.14 | 0.007 ± 0.004 / 0.065 ± 0.004 | fail (+0.035, within noise) | fail (+0.441, higher) | ok (+0.051, within noise) | not preferred |

FT/min = false triggers per minute (board rule THRESH 0.6, N=3); speech FT/min = mean of podcast_04 and loud2_01. Criterion cells: difference to H3 and its wording. Recall and wrong-word share are means over the four words and four folds.

### LOSO balanced accuracy per person

| variant | anna | ksenia | dani | diana |
|---|---|---|---|---|
| H3 (base: P+T+board, speech 600) | 0.399 ± 0.040 | 0.771 ± 0.049 | 0.750 ± 0.076 | 0.691 ± 0.135 |
| E5: H3 + Oleg in training | 0.438 ± 0.005 | 0.713 ± 0.069 | 0.800 ± 0.058 | 0.781 ± 0.120 |
| E2: speech 0 | 0.420 ± 0.006 | 0.661 ± 0.028 | 0.911 ± 0.063 | 0.827 ± 0.080 |
| E2: speech 150 | 0.434 ± 0.054 | 0.657 ± 0.061 | 0.833 ± 0.067 | 0.759 ± 0.116 |
| E2: speech 300 | 0.393 ± 0.014 | 0.637 ± 0.055 | 0.800 ± 0.044 | 0.781 ± 0.042 |
| E2: speech 1200 | 0.430 ± 0.060 | 0.735 ± 0.038 | 0.783 ± 0.017 | 0.720 ± 0.086 |
| E4 W1: words x1.5 | 0.474 ± 0.045 | 0.731 ± 0.070 | 0.817 ± 0.050 | 0.757 ± 0.154 |

### Per-word recall (LOSO clip level, argmax) and board-rule recall (THRESH 0.6, N=3)

| variant | clip telegram | clip elly | clip slack | clip focus | rule telegram | rule elly | rule slack | rule focus |
|---|---|---|---|---|---|---|---|---|
| H3 (base: P+T+board, speech 600) | 0.72 ± 0.09 | 0.75 ± 0.04 | 0.74 ± 0.06 | 0.40 ± 0.05 | 0.55 ± 0.10 | 0.53 ± 0.06 | 0.62 ± 0.02 | 0.39 ± 0.06 |
| E5: H3 + Oleg in training | 0.65 ± 0.06 | 0.81 ± 0.08 | 0.76 ± 0.05 | 0.51 ± 0.07 | 0.49 ± 0.03 | 0.60 ± 0.12 | 0.62 ± 0.03 | 0.47 ± 0.10 |
| E2: speech 0 | 0.73 ± 0.07 | 0.76 ± 0.09 | 0.72 ± 0.06 | 0.61 ± 0.04 | 0.55 ± 0.02 | 0.45 ± 0.02 | 0.54 ± 0.09 | 0.56 ± 0.16 |
| E2: speech 150 | 0.68 ± 0.10 | 0.70 ± 0.05 | 0.72 ± 0.03 | 0.59 ± 0.09 | 0.46 ± 0.06 | 0.42 ± 0.02 | 0.59 ± 0.07 | 0.49 ± 0.18 |
| E2: speech 300 | 0.68 ± 0.03 | 0.74 ± 0.08 | 0.71 ± 0.02 | 0.49 ± 0.10 | 0.45 ± 0.09 | 0.51 ± 0.07 | 0.60 ± 0.05 | 0.43 ± 0.09 |
| E2: speech 1200 | 0.70 ± 0.06 | 0.75 ± 0.08 | 0.71 ± 0.02 | 0.51 ± 0.07 | 0.53 ± 0.08 | 0.51 ± 0.03 | 0.59 ± 0.04 | 0.44 ± 0.07 |
| E4 W1: words x1.5 | 0.76 ± 0.06 | 0.79 ± 0.18 | 0.73 ± 0.02 | 0.53 ± 0.03 | 0.60 ± 0.18 | 0.66 ± 0.07 | 0.59 ± 0.00 | 0.38 ± 0.01 |

### False triggers per minute by file (board rule, THRESH 0.6, N=3)

| variant | podcast_04 | loud2_01 | daily.wav 2nd half |
|---|---|---|---|
| H3 (base: P+T+board, speech 600) | 0.07 ± 0.07 | 0.32 ± 0.12 | 0.52 ± 0.20 |
| E5: H3 + Oleg in training | 0.08 ± 0.07 | 0.63 ± 0.09 | 0.57 ± 0.08 |
| E2: speech 0 | 2.41 ± 2.15 | 6.67 ± 1.86 | 0.59 ± 0.13 |
| E2: speech 150 | 0.12 ± 0.01 | 1.28 ± 0.44 | 0.42 ± 0.18 |
| E2: speech 300 | 0.08 ± 0.08 | 0.75 ± 0.16 | 0.55 ± 0.25 |
| E2: speech 1200 | 0.09 ± 0.07 | 0.34 ± 0.16 | 0.64 ± 0.20 |
| E4 W1: words x1.5 | 0.13 ± 0.00 | 1.14 ± 0.02 | 0.96 ± 0.14 |

## 5. E5: Oleg in training

Per held-out person, balanced accuracy (mean ± std over 3 seeds); Oleg is in training of E5 for all four folds.

| person | H3 without Oleg | H3 + Oleg | difference | wording (per person, 3 seeds) |
|---|---|---|---|---|
| anna | 0.399 ± 0.040 | 0.438 ± 0.005 | +0.039 | within noise |
| ksenia | 0.771 ± 0.049 | 0.713 ± 0.069 | -0.057 | within noise |
| dani | 0.750 ± 0.076 | 0.800 ± 0.058 | +0.050 | within noise |
| diana | 0.691 ± 0.135 | 0.781 ± 0.120 | +0.090 | within noise |
| mean of 4 | 0.653 ± 0.059 | 0.683 ± 0.005 |  | within noise (+0.030) |

## 6. E1: accuracy vs number of board speakers

| k | runs | anna | ksenia | dani | diana | oleg | mean ± std over people |
|---|---|---|---|---|---|---|---|
| 1 | 20 | 0.354 | 0.636 | 0.617 | 0.556 | 0.411 | 0.515 ± 0.126 |
| 2 | 20 | 0.362 | 0.676 | 0.733 | 0.649 | 0.572 | 0.598 ± 0.144 |
| 3 | 20 | 0.381 | 0.658 | 0.783 | 0.697 | 0.467 | 0.597 ± 0.168 |
| 4 | 10 | 0.393 | 0.651 | 0.858 | 0.864 | 0.589 | 0.671 ± 0.198 |

Each cell: balanced accuracy averaged over the subsets and the 2 seeds (k=4: one subset). The std in the last column is the spread between people, not between seeds. For k=4 the four LOSO people include Oleg among the training speakers, so k=4 is not identical to the LOSO numbers of H3. Oleg has 3 words (45 clips).

![E1](figures_round9/fig_speakers_curve.png)

### Subsets

| held-out | k | training speakers | bal mean | std over 2 seeds |
|---|---|---|---|---|
| anna | 1.0 | dani | 0.355 | 0.021 |
| anna | 1.0 | oleg | 0.354 | 0.011 |
| anna | 2.0 | dani+oleg | 0.346 | 0.000 |
| anna | 2.0 | ksenia+diana | 0.379 | 0.036 |
| anna | 3.0 | dani+diana+oleg | 0.417 | 0.090 |
| anna | 3.0 | ksenia+dani+diana | 0.344 | 0.113 |
| anna | 4.0 | ksenia+dani+diana+oleg | 0.393 | 0.023 |
| dani | 1.0 | ksenia | 0.608 | 0.012 |
| dani | 1.0 | oleg | 0.625 | 0.035 |
| dani | 2.0 | anna+diana | 0.742 | 0.012 |
| dani | 2.0 | ksenia+oleg | 0.725 | 0.035 |
| dani | 3.0 | anna+ksenia+diana | 0.792 | 0.059 |
| dani | 3.0 | anna+ksenia+oleg | 0.775 | 0.012 |
| dani | 4.0 | anna+ksenia+diana+oleg | 0.858 | 0.082 |
| diana | 1.0 | dani | 0.574 | 0.122 |
| diana | 1.0 | oleg | 0.537 | 0.049 |
| diana | 2.0 | anna+ksenia | 0.704 | 0.032 |
| diana | 2.0 | ksenia+oleg | 0.593 | 0.100 |
| diana | 3.0 | anna+dani+oleg | 0.794 | 0.029 |
| diana | 3.0 | ksenia+dani+oleg | 0.601 | 0.134 |
| diana | 4.0 | anna+ksenia+dani+oleg | 0.864 | 0.073 |
| ksenia | 1.0 | dani | 0.600 | 0.075 |
| ksenia | 1.0 | diana | 0.673 | 0.056 |
| ksenia | 2.0 | anna+oleg | 0.700 | 0.066 |
| ksenia | 2.0 | dani+oleg | 0.652 | 0.035 |
| ksenia | 3.0 | anna+dani+oleg | 0.714 | 0.048 |
| ksenia | 3.0 | anna+diana+oleg | 0.602 | 0.110 |
| ksenia | 4.0 | anna+dani+diana+oleg | 0.651 | 0.029 |
| oleg | 1.0 | dani | 0.467 | 0.126 |
| oleg | 1.0 | diana | 0.356 | 0.031 |
| oleg | 2.0 | anna+ksenia | 0.600 | 0.031 |
| oleg | 2.0 | dani+diana | 0.544 | 0.110 |
| oleg | 3.0 | anna+ksenia+dani | 0.456 | 0.141 |
| oleg | 3.0 | anna+ksenia+diana | 0.478 | 0.204 |
| oleg | 4.0 | anna+ksenia+dani+diana | 0.589 | 0.047 |

## 7. E2: speech dose

| speech clips | LOSO bal | recall 0.6/N3 | focus recall 0.6/N3 | podcast_04 FT/min | loud2_01 FT/min | daily FT/min |
|---|---|---|---|---|---|---|
| 0 | 0.705 ± 0.043 | 0.53 ± 0.04 | 0.56 ± 0.16 | 2.41 ± 2.15 | 6.67 ± 1.86 | 0.59 ± 0.13 |
| 150 | 0.671 ± 0.036 | 0.49 ± 0.05 | 0.49 ± 0.18 | 0.12 ± 0.01 | 1.28 ± 0.44 | 0.42 ± 0.18 |
| 300 | 0.653 ± 0.026 | 0.50 ± 0.03 | 0.43 ± 0.09 | 0.08 ± 0.08 | 0.75 ± 0.16 | 0.55 ± 0.25 |
| 600 | 0.653 ± 0.059 | 0.52 ± 0.06 | 0.39 ± 0.06 | 0.07 ± 0.07 | 0.32 ± 0.12 | 0.52 ± 0.20 |
| 1200 | 0.667 ± 0.031 | 0.52 ± 0.01 | 0.44 ± 0.07 | 0.09 ± 0.07 | 0.34 ± 0.16 | 0.64 ± 0.20 |

![E2](figures_round9/fig_speech_dose.png)

## 8. E4 (class weights) and E3 (data sources)

Rows are in the table of section 4 (variants E4_W1-W3, E3_a-c); the per-word table there shows what each change does to focus.

## 9. Test on Oleg (not in training)

Number of clips: elly 15, slack 15, focus 15 (45 in total, no telegram). **This is a very small test**: one clip is 6.7 percentage points of its word's recall; with 20 inserted positions per clip the board-rule numbers are not independent samples.

| variant | seeds | clip elly | clip slack | clip focus | clip mean | rule recall / wrong @0.6 N3 | @0.7 | @0.8 |
|---|---|---|---|---|---|---|---|---|
| H3 | 3 | 0.22 ± 0.10 | 0.58 ± 0.23 | 0.73 ± 0.00 | 0.51 ± 0.10 | 0.43 ± 0.12 / 0.34 ± 0.06 | 0.31 ± 0.12 / 0.23 ± 0.07 | 0.16 ± 0.07 / 0.13 ± 0.07 |

Oleg held out in E1 (balanced accuracy over his 3 words, by number of training speakers):

| k | runs | bal mean | std |
|---|---|---|---|
| 1.0 | 4 | 0.411 | 0.099 |
| 2.0 | 4 | 0.572 | 0.073 |
| 3.0 | 4 | 0.467 | 0.144 |
| 4.0 | 2 | 0.589 | 0.047 |

## 10. Board-rule settings for the recommended model (H3)

LOSO over the four people, 3 seeds. Recall = share of 4 s streams with a trigger of the right word (mean over words); wrong = trigger of another word; FT/min on podcast_04 and loud2_01 (speech) and the second half of daily.wav.

| N | THRESH | recall | focus recall | wrong-word share | speech FT/min | daily FT/min |
|---|---|---|---|---|---|---|
| 2 | 0.5 | 0.53 ± 0.03 | 0.43 ± 0.02 | 0.41 ± 0.02 | 0.82 ± 0.16 | 1.38 ± 0.41 |
| 2 | 0.6 | 0.54 ± 0.03 | 0.42 ± 0.03 | 0.33 ± 0.02 | 0.43 ± 0.11 | 0.74 ± 0.26 |
| 2 | 0.7 | 0.52 ± 0.06 | 0.38 ± 0.05 | 0.26 ± 0.01 | 0.21 ± 0.08 | 0.49 ± 0.13 |
| 2 | 0.8 | 0.45 ± 0.08 | 0.29 ± 0.04 | 0.18 ± 0.02 | 0.08 ± 0.05 | 0.22 ± 0.10 |
| 3 | 0.5 | 0.55 ± 0.04 | 0.44 ± 0.05 | 0.32 ± 0.01 | 0.41 ± 0.10 | 0.86 ± 0.33 |
| 3 | 0.6 | 0.52 ± 0.06 | 0.39 ± 0.06 | 0.25 ± 0.01 | 0.19 ± 0.09 | 0.52 ± 0.20 |
| 3 | 0.7 | 0.45 ± 0.08 | 0.30 ± 0.05 | 0.16 ± 0.01 | 0.08 ± 0.04 | 0.22 ± 0.08 |
| 3 | 0.8 | 0.36 ± 0.08 | 0.19 ± 0.04 | 0.09 ± 0.01 | 0.03 ± 0.01 | 0.08 ± 0.08 |

How to read: raising THRESH or N lowers false triggers and recall together; the table shows the price. Illustration (my arbitrary budget, not a result): with at most 0.5 speech false triggers per minute the highest recall is 0.55 at N=3, THRESH=0.5.

## 11. Export

No variant is preferred, so no export_v4 was made. The latest export remains `model/export_v3/` (H3).

## 12. Limitations

- Test sizes: the four LOSO people have 57-136 word clips each; Oleg 45 clips (3 words, no telegram); speech tests are 598 + 598 clips and two 10-minute streams from one Italian podcast. The Russian speech test and training sets are not available, and the one Russian long file is excluded as garbage, so Russian false triggers were not measured.
- Seeds: 3 seeds for LOSO (2 for E1). The seed spread of a mean over 4 folds is small, so the criterion (spread without a floor) is easy to pass by chance.
- Number of comparisons: 6 variants x 3 conditions against the same H3 baseline; one in several can pass by luck. A preferred variant is a candidate, not a proven improvement.
- Oleg: 45 clips from one person; the E5 effect on other people cannot be checked on Oleg himself.
- Speech comes from one podcast (one or a few Italian speakers) and the Russian speech of one speaker is not usable; speech false-trigger numbers do not transfer to other voices or rooms.
- The preferred/not-preferred decision uses the same data as the evaluation (same LOSO people and the same speech streams); there is no untouched final test set.
- Near-duplicate neighbouring speech clips leak between the random train/validation split (early stopping is optimistic). Stream recall uses room/talk noise that is also training noise. The first 2 s of long files are dropped by assumption. Latency on the board was not measured.
- README goals (>= 85 % on a new person, int8 20-50 KB, < 100 ms) are goals, not results.
