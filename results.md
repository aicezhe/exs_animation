# exs: model results log

Source of every number: the notebook run of 2026-11-01. Nothing here is estimated.
Targets (goals, not results): test accuracy >= 0.85 on a new speaker, int8 model 20-50 KB, inference < 100 ms.

## Setup of the baseline run

| Item | Value |
|---|---|
| Classes (4) | telegram, elly, slack, focus |
| Speakers | franc, olya, vova (phone recordings, m4a) |
| Clips | 334 total |
| Split | train 185 / val 33 / test 116 |
| Held-out (test) speaker | **vova** (29 clips per word) |
| Train / val speakers | franc + olya (random 85/15) |
| Features | MFCC 13 coeff, 99 frames, shape (334, 99, 13) |
| Standardization | mean/std from train only, per coefficient |
| Model | Conv2D(8) - Pool - Conv2D(16) - Pool - Dropout(0.25) - GAP - Dense(4) |
| Parameters | 1316 (5.14 KB float) |
| Optimizer | Adam, lr 0.005, batch 32, up to 100 epochs, EarlyStopping patience 15 |
| SEED | (fill in from block 1) |

## Baseline: held-out = vova

### Bug tests (block 8)

| Test | Result | Expected |
|---|---|---|
| overfit on 20 clips, train accuracy | 1.0 | about 1.0 |
| shuffled labels, val accuracy | 0.303 | about 0.25 (noise +-0.075) |

### Training (block 8)

| Item | Value |
|---|---|
| loss at epoch 1 | 1.4114 (ln 4 = 1.386) |
| train accuracy, last visible epochs (72, 73) | 0.9784, 0.9514 |
| val accuracy, last visible epochs (72, 73) | 0.9394, 0.9697 |
| stopped at epoch | (fill in: last line of the fit output) |

### Evaluation on vova (block 9)

**test accuracy: 0.397** (46 of 116). Chance level with 4 classes: 0.25.

Confusion matrix (rows = true word, columns = predicted word):

| true \ predicted | telegram | elly | slack | focus |
|---|---|---|---|---|
| telegram | 24 | 4 | 1 | 0 |
| elly | 17 | 8 | 3 | 1 |
| slack | 17 | 1 | 11 | 0 |
| focus | 18 | 0 | 8 | 3 |

classification_report:

| word | precision | recall | f1 | support |
|---|---|---|---|---|
| telegram | 0.32 | 0.83 | 0.46 | 29 |
| elly | 0.62 | 0.28 | 0.38 | 29 |
| slack | 0.48 | 0.38 | 0.42 | 29 |
| focus | 0.75 | 0.10 | 0.18 | 29 |
| macro avg | 0.54 | 0.40 | 0.36 | 116 |

Accuracy per recording mode:

| mode | accuracy | clips |
|---|---|---|
| m1 | 0.406 | 32 |
| m2 | 0.458 | 24 |
| m3 | 0.500 | 16 |
| m4 | 0.312 | 16 |
| m5 | 0.321 | 28 |

### Quantization (block 10)

| Item | Value |
|---|---|
| float test accuracy | 0.397 |
| int8 test accuracy | 0.388 |
| model size | 5.6 KB |

### Reading of the baseline

- Code and pipeline are fine: overfit = 1.0, shuffled is near chance.
- train 0.95-0.98 and val 0.94-0.97, but test on a new speaker 0.397. The gap val - test is about 0.55.
- 76 of 116 vova clips (65%) are answered "telegram". recall of focus is 0.10 (3 of 29).
- Accuracy is low in every mode, so no single recording mode explains it.
- int8 is 1 clip below float (45 vs 46 of 116): quantization is not the problem.
- Is vova an outlier? Checked with franc as held-out: 0.538, also low (see the comparison section).

## Other held-out speakers (same code, only HELD_OUT_SPEAKER changed)

Fill after each run. Restart kernel, Run All.

| Held-out | test accuracy | val accuracy (last epoch) | worst word (recall) | bug tests OK? |
|---|---|---|---|---|
| vova | 0.397 | 0.9697 (epoch 73) | focus (0.10) | yes |
| franc | 0.538 | 0.9429 (epoch 100) | telegram (0.08) | not seen yet, check overfit and shuffled lines |
| olya | 0.482 | 0.9394 (epoch 60, log truncated) | telegram (0.00) | not seen yet, check overfit and shuffled lines |
| **mean of three** | **0.472** (range 0.397-0.538, sd 0.07) | | | |

c0 mean per speaker (cell from block 5, raw X):

| speaker | c0 mean | std of other coeffs |
|---|---|---|
| franc | | |
| olya | | |
| vova | | |

## Comparison of blocks 8 and 9: held-out vova vs held-out franc

Same code, same hyperparameters, only HELD_OUT_SPEAKER changed. Run date of franc: 2026-11-04.

### Block 8 (training)

| Item | held-out vova | held-out franc |
|---|---|---|
| train / val / test clips | 185 / 33 / 116 | 195 / 35 / 104 |
| train + val speakers | franc, olya | olya, vova |
| loss at epoch 1 | 1.4114 | 1.4523 (ln 4 = 1.386) |
| train accuracy, end of log | 0.9784, 0.9514 (epochs 72, 73) | 0.9795 (epoch 100) |
| val accuracy, end of log | 0.9394, 0.9697 (epochs 72, 73) | 0.9143, 0.9429 (epochs 99, 100) |
| train loss, end of log | 0.0889, 0.0956 | 0.0582 |
| val loss, end of log | not seen | 0.2853 (epoch 99) |
| train - val accuracy | -0.02 to 0.04 | 0.04 to 0.07 |
| epochs run | not seen (log truncated) | 100 (EarlyStopping did not stop earlier) |
| bug tests (overfit, shuffled) | 1.0 / 0.303 | not seen yet |

Curves of the franc run: loss falls from 1.45 to about 0.06 (train); val loss stops improving around epoch 40 and stays at 0.2-0.3 with spikes (up to 0.5 near epoch 86). Val accuracy is noisy, 0.86-0.97, because val has only 35 clips (1 clip = 2.9%). Mild overfitting on the known speakers, as expected. Both runs are healthy training runs.

### Block 9 (evaluation on the unseen speaker)

| Item | held-out vova | held-out franc |
|---|---|---|
| **test accuracy** | **0.397** (46 / 116) | **0.538** (56 / 104) |
| macro precision | 0.54 | 0.73 |
| macro recall | 0.40 | 0.54 |
| macro f1 | 0.36 | 0.51 |
| val accuracy (end) minus test accuracy | about 0.57 | about 0.40 |
| where the answers go | 65% "telegram" (76 of 116) | 55% "slack" (57 of 104) |

Recall per word (higher is better):

| word | vova | franc |
|---|---|---|
| telegram | 0.83 | 0.08 |
| elly | 0.28 | 0.79 |
| slack | 0.38 | 0.77 |
| focus | 0.10 | 0.52 |

Precision per word:

| word | vova | franc |
|---|---|---|
| telegram | 0.32 | 1.00 |
| elly | 0.62 | 1.00 |
| slack | 0.48 | 0.35 |
| focus | 0.75 | 0.58 |

Confusion matrix, held-out franc (rows = true word, columns = predicted):

| true \ predicted | telegram | elly | slack | focus |
|---|---|---|---|---|
| telegram | 2 | 0 | 20 | 3 |
| elly | 0 | 19 | 3 | 2 |
| slack | 0 | 0 | 20 | 6 |
| focus | 0 | 0 | 14 | 15 |

Accuracy per recording mode:

| mode | vova (clips) | franc (clips) |
|---|---|---|
| m1 | 0.406 (32) | 0.643 (28) |
| m2 | 0.458 (24) | 0.500 (24) |
| m3 | 0.500 (16) | 0.357 (14) |
| m4 | 0.312 (16) | 0.429 (14) |
| m5 | 0.321 (28) | 0.625 (24) |

Mean of these two runs: 0.468. The three-speaker summary with olya is further below.

### Findings

1. **Both unseen speakers fail.** train/val 0.94-0.98, test 0.40 and 0.54. So vova is not a special outlier: the model does not generalize to a speaker it has not heard. (Confirmed later by olya, see the three-speaker summary.) The gap 0.397 vs 0.538 is borderline against the noise (about +-0.13 for a difference of two such measurements), so it is not safe to say that franc is "easier".
2. **Each new speaker collapses into a different class.** vova goes to "telegram", franc goes to "slack" and "focus". Recall of telegram is 0.83 for vova and 0.08 for franc, elly is 0.28 vs 0.79. No word is good or bad for everyone, so the words are not the problem. This pattern fits a speaker/channel shift (level, distance, spectrum), which per-clip normalization and augmentation target.
3. **No consistent mode effect.** The best and worst modes differ between the two runs (small counts, +-0.13 or more per mode), so recording modes do not explain the failure.
4. **Training is healthy in both runs.** Remaining issue is mild overfitting (train loss 0.06 vs val loss 0.2-0.3) and a noisy val of 33-35 clips. Fewer epochs (about 40-60) would probably give the same result, low priority.
5. **Still unchecked for the franc run:** overfit and shuffled bug tests, and the line `test speaker: franc` in block 6.

## Three-speaker baseline (leave-one-speaker-out), run of 2026-11-04

| Held-out | train / val / test clips | test accuracy | most answers go to | recall telegram / elly / slack / focus |
|---|---|---|---|---|
| vova | 185 / 33 / 116 | 0.397 | telegram (65%) | 0.83 / 0.28 / 0.38 / 0.10 |
| franc | 195 / 35 / 104 | 0.538 | slack (55%) | 0.08 / 0.79 / 0.77 / 0.52 |
| olya | 187 / 33 / 114 | 0.482 | focus (75%, 85 of 114) | 0.00 / 0.75 / 0.17 / 1.00 |
| **mean** | | **0.472** | | |

Confusion matrix, held-out olya (rows = true word, columns = predicted):

| true \ predicted | telegram | elly | slack | focus |
|---|---|---|---|---|
| telegram | 0 | 0 | 1 | 27 |
| elly | 2 | 21 | 0 | 5 |
| slack | 0 | 0 | 5 | 24 |
| focus | 0 | 0 | 0 | 29 |

classification_report for olya (it matches the values recomputed from the matrix: diagonal 0 + 21 + 5 + 29 = 55, 55 / 114 = 0.482):

| word | precision | recall | f1 | support |
|---|---|---|---|---|
| telegram | 0.00 | 0.00 | 0.00 | 28 |
| elly | 1.00 | 0.75 | 0.86 | 28 |
| slack | 0.83 | 0.17 | 0.29 | 29 |
| focus | 0.34 | 1.00 | 0.51 | 29 |
| macro avg | 0.54 | 0.48 | 0.41 | 114 |

Accuracy per recording mode, all three runs:

| mode | vova | franc | olya |
|---|---|---|---|
| m1 | 0.406 (32) | 0.643 (28) | 0.452 (31) |
| m2 | 0.458 (24) | 0.500 (24) | 0.391 (23) |
| m3 | 0.500 (16) | 0.357 (14) | 0.500 (16) |
| m4 | 0.312 (16) | 0.429 (14) | 0.500 (16) |
| m5 | 0.321 (28) | 0.625 (24) | 0.571 (28) |

Best / worst mode per run: vova m3 / m4, franc m1 / m3, olya m5 / m2. No mode is consistently good or bad across the three runs (clip counts per mode are small), so recording modes do not explain the failure.

Olya training log (truncated at epoch 60): loss at epoch 1 is 1.5011, at epoch 60 train accuracy 0.9679 and val accuracy 0.9394, val loss 0.2720. Healthy, same picture as the other runs.

### Findings from three speakers

1. **Baseline: mean test accuracy 0.472** (0.397 / 0.538 / 0.482, sd 0.07 between speakers), chance 0.25, goal 0.85. Every later experiment is compared with this number.
2. **Every unseen speaker collapses into one class, and each into a different one** (vova to telegram, franc to slack, olya to focus). Together with the swapping per-word recalls this is the strongest sign of a speaker/channel shift (level, distance, spectrum) and not of a problem with any particular word.
3. **Observation to check:** telegram recall is about 0 for franc (0.08) and olya (0.00), and 0.83 for vova. Telegram is recognized only in the run where vova is held out, i.e. when franc and olya are in the training set. Hypothesis (not verified): vova's telegram clips differ from the others (level, distance, clip quality). Check by listening to vova/telegram and franc/telegram clips and with the c0 cell.
4. Training is healthy in all three runs. The bug tests (overfit, shuffled) for the franc and olya runs were not seen yet.

### Next steps

1. Run the c0 per speaker cell (table in the section "Other held-out speakers") to test the level/channel hypothesis.
2. Listen to 5 clips of vova/telegram and 5 of franc/telegram (observation 3).
3. Experiment 1: per-clip mean normalization. Evaluate it as the mean over the same three held-out speakers and compare with 0.472. A difference below about 0.07-0.09 counts as noise.

## Experiments

Rule: one change at a time. Compare the mean test accuracy over the three held-out speakers, 3 seeds each. A difference below about 0.09 is noise.

| # | Change | Mean test acc (3 speakers) | Spread over seeds | Verdict |
|---|---|---|---|---|
| 0 | baseline | 0.472 (0.397 / 0.538 / 0.482) | sd 0.07 between speakers, one seed per speaker so far | reference |
| 1 | per-clip mean normalization | | | |
| 2 | augmentation (gain, shift, noise) on train | | | |
| 3 | dropout 0.4-0.5 / L2 | | | |
| 4 | board recordings (anna) added | | | |
