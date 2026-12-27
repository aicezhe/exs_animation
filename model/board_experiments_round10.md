# Round 10: does the model orient itself on the owner? (Anna, preliminary test on anna_s2)

## Summary

- Test: **anna_s2** (120 clips, 30 per word) was never in training, validation or normalisation. It is a **preliminary** test (one session of the owner), **not** a final one; the final check is anna_s4.
- Balanced accuracy on anna_s2 (mean ± std over 3 seeds): A 0.839 ± 0.051, B 0.933 ± 0.008, B0 0.908 ± 0.014.
- Board-rule word recall (THRESH 0.6, N=3): A 0.361 ± 0.300, B 0.735 ± 0.016, B0 0.733 ± 0.033.
- False triggers per minute (THRESH 0.6, N=3), speech streams / daily.wav second half: A 0.50 ± 0.48 / 0.87 ± 0.62, B 0.75 ± 0.74 / 0.74 ± 0.31, B0 0.64 ± 0.53 / 0.74 ± 0.12.
- **Choice by the pre-set criterion: B.** B is preferred: higher balanced accuracy than both A and B0 beyond the seed spread, false triggers not higher.
- 35 suspicious files (30 byte-shifted clips, 5 byte-shifted long recordings) were moved into `*_rejected` folders; Russian speech was **not** added to training (speech_ru_anna_01 fails the alignment check).

## 1. Data inventory

| folder (model/) | speaker / session / noise tag | class | clips | flagged |
|---|---|---|---|---|
| data/anna_board | anna_board | elly | 10 | 0 |
| data/anna_board | anna_board | focus | 18 | 0 |
| data/anna_board | anna_board | slack | 32 | 0 |
| data/anna_board | anna_board | telegram | 17 | 0 |
| data/franc | franc | elly | 24 | 0 |
| data/franc | franc | focus | 29 | 0 |
| data/franc | franc | slack | 26 | 0 |
| data/franc | franc | telegram | 25 | 0 |
| data/olya | olya | elly | 28 | 0 |
| data/olya | olya | focus | 29 | 0 |
| data/olya | olya | slack | 29 | 0 |
| data/olya | olya | telegram | 28 | 0 |
| data/vova | vova | elly | 29 | 0 |
| data/vova | vova | focus | 29 | 0 |
| data/vova | vova | slack | 29 | 0 |
| data/vova | vova | telegram | 29 | 0 |
| data_board_train/anna_s2 | anna_s2 | elly | 30 | 0 |
| data_board_train/anna_s2 | anna_s2 | focus | 30 | 0 |
| data_board_train/anna_s2 | anna_s2 | slack | 30 | 0 |
| data_board_train/anna_s2 | anna_s2 | telegram | 30 | 0 |
| data_board_train/anna_s2_old_1625 | anna_s2 | elly | 30 | 30 |
| data_board_train/anna_s2_old_1625 | anna_s2 | focus | 30 | 0 |
| data_board_train/anna_s2_old_1625 | anna_s2 | slack | 30 | 0 |
| data_board_train/anna_s2_old_1625 | anna_s2 | telegram | 30 | 0 |
| data_board_train/anna_take5 | anna_board | elly | 15 | 0 |
| data_board_train/anna_take5 | anna_board | focus | 13 | 0 |
| data_board_train/anna_take5 | anna_board | slack | 15 | 0 |
| data_board_train/anna_take5 | anna_board | telegram | 15 | 0 |
| data_board_train/dani_board | dani_board | elly | 15 | 0 |
| data_board_train/dani_board | dani_board | focus | 15 | 0 |
| data_board_train/dani_board | dani_board | slack | 15 | 0 |
| data_board_train/dani_board | dani_board | telegram | 15 | 0 |
| data_board_train/diana_board | diana_board | elly | 15 | 0 |
| data_board_train/diana_board | diana_board | focus | 15 | 0 |
| data_board_train/diana_board | diana_board | slack | 15 | 0 |
| data_board_train/diana_board | diana_board | telegram | 14 | 0 |
| data_noise/anna_board | anna_board/keys | noise | 38 | 0 |
| data_noise/anna_board | anna_board/knocks | noise | 38 | 0 |
| data_noise/anna_board | anna_board/moves | noise | 38 | 0 |
| data_noise/anna_board | anna_board/music | noise | 38 | 0 |
| data_noise/anna_board | anna_board/room | noise | 58 | 0 |
| data_noise/anna_board | anna_board/speech_it | noise | 1794 | 0 |
| data_noise/anna_board | anna_board/talk | noise | 58 | 0 |
| data_noise/anna_board | anna_board/tv | noise | 38 | 0 |
| data_noise/anna_board | anna_board/voice_other | noise | 58 | 0 |
| data_review/franc | franc | elly | 5 | 0 |
| data_review/franc | franc | slack | 3 | 0 |
| data_review/franc | franc | telegram | 4 | 0 |
| data_review/olya | olya | elly | 1 | 0 |
| data_review/olya | olya | telegram | 1 | 0 |
| data_test_final/anna_board | anna_board | elly | 15 | 0 |
| data_test_final/anna_board | anna_board | focus | 13 | 0 |
| data_test_final/anna_board | anna_board | slack | 14 | 0 |
| data_test_final/anna_board | anna_board | telegram | 17 | 0 |
| data_test_final/ksenia_board | ksenia_board | elly | 15 | 0 |
| data_test_final/ksenia_board | ksenia_board | focus | 15 | 0 |
| data_test_final/ksenia_board | ksenia_board | slack | 14 | 0 |
| data_test_final/ksenia_board | ksenia_board | telegram | 13 | 0 |
| data_test_final/oleg_board | oleg_board | elly | 15 | 0 |
| data_test_final/oleg_board | oleg_board | focus | 15 | 0 |
| data_test_final/oleg_board | oleg_board | slack | 15 | 0 |
| data_test_speech/anna_board | anna_board/speech_it_loud_test | noise | 598 | 0 |
| data_test_speech/anna_board | anna_board/speech_it_test | noise | 598 | 0 |
| data_tts/* | 35 synthetic voices | elly | 105 | 0 |
| data_tts/* | 35 synthetic voices | focus | 105 | 0 |
| data_tts/* | 35 synthetic voices | slack | 105 | 0 |
| data_tts/* | 35 synthetic voices | telegram | 105 | 0 |

Checks per clip (`board_experiments_round10_files.csv`): lag-1 correlation of the samples decoded at byte offset 0 and at offset 1, peak, median |x| (int16 units), clipped windows. A file is **byte-shifted** if the centred correlation at offset 1 exceeds offset 0 by more than 0.1 and the level at offset 1 is below 1/4 of that at offset 0 (a loud file read at the wrong byte is noise; a quiet clip read at offset 1 looks smooth too, so correlation alone is not enough). **Garbage**: median |x| above 5000, or clipped in most 50 ms windows together with that level. Both groups are excluded from training and tests and moved to `<folder>_rejected`.

Flagged clips before the move: **30**, all in `data_board_train/anna_s2_old_1625` (the 30 old elly clips of a first recording of the session, median |x| 9700-25600; the other 90 clips of that folder are identical to anna_s2 and are not used; the folder itself is not read by any experiment). No clip of anna_s2, of any training folder, of the noise/speech clips, of the speech test or of Oleg is flagged.

Long recordings flagged and moved:

| file | seconds | median |x| at offset 0 | at offset 1 | corr offset 0 | corr offset 1 | reason |
|---|---|---|---|---|---|---|
| EXS audio anna_s2/elly_01.wav | 60 | 15872 | 284 | 0.70 | 1.00 | byte_shift,level>5000 |
| EXS audio oleg/telegram_01.wav | 45 | 10240 | 234 | 0.43 | 0.74 | byte_shift,level>5000,clipped_most_windows |
| EXS audio speech/speech_it_loud_01.wav | 600 | 10497 | 247 | 0.38 | 0.99 | byte_shift,level>5000,clipped_most_windows |
| EXS audio speech/speech_ru_anna_01.wav | 300 | 10240 | 243 | 0.79 | 0.99 | byte_shift,level>5000 |
| EXS audio speech/speech_ru_anna_02.wav | 300 | 7169 | 244 | 0.83 | 0.97 | byte_shift,level>5000 |

All five are **recoverable**: read from byte 1 (drop the first byte) they have a normal level (~240) and smooth samples. I did not create repaired copies (not asked). Consequences: `speech_ru_anna_01.wav` fails the alignment check, so **no Russian speech was added**; `speech_ru_anna_02.wav` (a speech-test file in round 9, excluded there as 'too loud') was byte-shifted too; Oleg's long `telegram_01.wav` is byte-shifted, which is why Oleg has **no telegram clips** (45 clips: elly 15, slack 15, focus 15); `speech_it_loud_01.wav` (excluded since round 8) is byte-shifted as well. `EXS audio anna_s2/elly_01.wav` is the shifted original of `elly_01_fixed.wav` (kept). Round-9 scripts that read `speech_ru_anna_02.wav` will now find the file missing (it was excluded there anyway).

`anna_s2`: **30 clips for each of the 4 words** (elly, focus, slack, telegram), checked. Exact duplicates of anna_s2 clips in the rest of the pool: 0 (md5 of the samples).

## 2. Design

- Base recipe H3: M1 (1333 parameters), log-mel 32 + per-clip CMVN as in `export_v3/FEATURES_SPEC.md`, shift +-250 ms, mixing of board noise (room/talk/tv, SNR 5-20 dB), 100 Hz high-pass, balanced class weights, 5 classes, K=2 augmented copies per word clip, all noise tags, 600 Italian speech clips as noise (200 from each of speech_it1/2/3). Russian speech: not added (see section 1).
- **A**: Anna only: her sessions (anna_old 77 clips = `data/anna_board`, anna_p 59 = `data_test_final/anna_board`, anna_take5 58) minus the validation session of the seed, + noise + speech. No phone, TTS or friends.
- **B**: all data (phone P 334, TTS T 420, friends ksenia 57, dani 60, diana 59, oleg 45 [no telegram], Anna's sessions) + noise + speech; Anna's clips and their augmented copies have sample weight **x3**.
- **B0**: as B with weight x1 (to see whether the weight helps).
- 3 seeds each. **Validation by session/speaker/block, not by random clips**: the validation session of Anna is take5 / anna_p / anna_old for seed 1 / 2 / 3 (identical for A, B and B0, so they see the same Anna clips); in B and B0 also one phone speaker (vova / olya / franc) and about 1/7 of the TTS voices are held out; for noise and speech the last 15 % (contiguous by clip number) of each tag is validation and training clips come from the first 85 %. Friends and Oleg are always in training. Early stopping on the validation loss (patience 15). Because the validation session of Anna is not in training, each model has seen 117-136 Anna word clips; the final export uses all sessions.
- Test: anna_s2 as clips (balanced accuracy, recall per word, confusion matrix) and as streams (the word clip in a 4 s stream of room/talk noise at a random position, 20 repeats per clip, fixed seed 8810; board rule: mean probability of the last N windows >= THRESH, 3 s pause). False triggers per minute by the board rule on podcast_04 and loud2_01 (speech, 598 s each) and the second half of daily.wav (298 s); clip-level shares on `data_test_speech` (speech_it_test, speech_it_loud_test). The Russian speech test is not available.
- **Criterion fixed before the results**: B is preferred over A and over B0 if its balanced accuracy on anna_s2 is higher than that of the other variant by more than the seed spread (the larger sample std over 3 seeds of the two) and its false triggers per minute (speech streams, and daily separately; THRESH 0.6, N=3) are not higher by more than the seed spread. Otherwise the variant with the highest board-rule recall among those whose false triggers are not higher is taken; if the recalls are within the spread, B0.

## 3. Results on anna_s2 (mean ± std over 3 seeds)

![variants](figures_round10/fig_variants.png)

| variant | balanced accuracy | per seed | accuracy | recall telegram | recall elly | recall slack | recall focus |
|---|---|---|---|---|---|---|---|
| A | 0.839 ± 0.051 | 0.783, 0.850, 0.883 | 0.839 ± 0.051 | 0.90 ± 0.10 | 0.82 ± 0.18 | 0.89 ± 0.10 | 0.74 ± 0.11 |
| B | 0.933 ± 0.008 | 0.925, 0.933, 0.942 | 0.933 ± 0.008 | 0.90 ± 0.03 | 0.97 ± 0.06 | 0.92 ± 0.07 | 0.94 ± 0.04 |
| B0 | 0.908 ± 0.014 | 0.917, 0.917, 0.892 | 0.908 ± 0.014 | 0.86 ± 0.08 | 0.96 ± 0.04 | 0.90 ± 0.00 | 0.92 ± 0.02 |

### Confusion matrix (sum over the 3 seeds; rows = true word, columns = predicted; 90 clips per row)

**A**

| true \ predicted | telegram | elly | slack | focus | noise |
|---|---|---|---|---|---|
| telegram | 81 | 1 | 5 | 0 | 3 |
| elly | 5 | 74 | 2 | 9 | 0 |
| slack | 2 | 0 | 80 | 8 | 0 |
| focus | 4 | 1 | 8 | 67 | 10 |

**B**

| true \ predicted | telegram | elly | slack | focus | noise |
|---|---|---|---|---|---|
| telegram | 81 | 3 | 0 | 1 | 5 |
| elly | 3 | 87 | 0 | 0 | 0 |
| slack | 2 | 0 | 83 | 3 | 2 |
| focus | 0 | 0 | 4 | 85 | 1 |

**B0**

| true \ predicted | telegram | elly | slack | focus | noise |
|---|---|---|---|---|---|
| telegram | 77 | 4 | 3 | 0 | 6 |
| elly | 2 | 86 | 0 | 0 | 2 |
| slack | 0 | 2 | 81 | 5 | 2 |
| focus | 0 | 0 | 4 | 83 | 3 |

### Board rule

| variant | N | recall / wrong-word share @0.6 | @0.7 | @0.8 | speech FT/min @0.6 | daily FT/min @0.6 |
|---|---|---|---|---|---|---|
| A | 3 | 0.36 ± 0.30 / 0.12 ± 0.04 | 0.24 ± 0.31 / 0.04 ± 0.05 | 0.16 ± 0.24 / 0.02 ± 0.03 | 0.50 ± 0.48 | 0.87 ± 0.62 |
| A | 2 | 0.41 ± 0.25 / 0.22 ± 0.02 | 0.29 ± 0.31 / 0.09 ± 0.07 | 0.20 ± 0.29 / 0.04 ± 0.06 | 0.79 ± 0.73 | 1.21 ± 0.81 |
| B | 3 | 0.74 ± 0.02 / 0.20 ± 0.01 | 0.72 ± 0.03 / 0.12 ± 0.01 | 0.64 ± 0.05 / 0.05 ± 0.00 | 0.75 ± 0.74 | 0.74 ± 0.31 |
| B | 2 | 0.67 ± 0.02 / 0.30 ± 0.02 | 0.72 ± 0.01 / 0.22 ± 0.01 | 0.71 ± 0.03 / 0.13 ± 0.02 | 1.30 ± 1.06 | 1.07 ± 0.42 |
| B0 | 3 | 0.73 ± 0.03 / 0.17 ± 0.02 | 0.70 ± 0.09 / 0.10 ± 0.02 | 0.60 ± 0.14 / 0.05 ± 0.02 | 0.64 ± 0.53 | 0.74 ± 0.12 |
| B0 | 2 | 0.69 ± 0.02 / 0.27 ± 0.04 | 0.71 ± 0.04 / 0.18 ± 0.04 | 0.69 ± 0.09 / 0.11 ± 0.03 | 1.07 ± 0.53 | 0.94 ± 0.23 |

Recall = share of the 2400 streams (120 clips x 20) with a trigger of the right word; wrong = trigger of another word. FT/min = false triggers per minute.

### Per-word board-rule recall (THRESH 0.6, N=3)

| variant | telegram | elly | slack | focus |
|---|---|---|---|---|
| A | 0.42 ± 0.40 | 0.38 ± 0.37 | 0.49 ± 0.25 | 0.15 ± 0.24 |
| B | 0.81 ± 0.06 | 0.75 ± 0.10 | 0.61 ± 0.07 | 0.78 ± 0.08 |
| B0 | 0.67 ± 0.11 | 0.79 ± 0.05 | 0.69 ± 0.09 | 0.79 ± 0.01 |

### Speech false triggers by file (THRESH 0.6, N=3, per minute) and clip-level shares

| variant | podcast_04 | loud2_01 | daily 2nd half | speech_it_test not-noise | speech_it_loud_test not-noise |
|---|---|---|---|---|---|
| A | 0.20 ± 0.17 | 0.80 ± 0.87 | 0.87 ± 0.62 | 0.057 ± 0.053 | 0.135 ± 0.108 |
| B | 0.10 ± 0.00 | 1.40 ± 1.48 | 0.74 ± 0.31 | 0.013 ± 0.007 | 0.090 ± 0.069 |
| B0 | 0.20 ± 0.20 | 1.07 ± 0.85 | 0.74 ± 0.12 | 0.008 ± 0.001 | 0.069 ± 0.022 |

Training sizes and validation: `n_train` incl. augmented copies, best epoch (early stopping) and the validation-session accuracy are in the csv (`val_anna_bal` is the balanced accuracy on Anna's validation session, which the model did not see).

## 4. Criterion and choice

- B_vs_A: balanced accuracy difference +0.094 (seed spread 0.051); speech FT/min difference +0.25 (spread 0.74); daily FT/min difference -0.13 (spread 0.62); condition met.
- B_vs_B0: balanced accuracy difference +0.025 (seed spread 0.014); speech FT/min difference +0.12 (spread 0.74); daily FT/min difference +0.00 (spread 0.31); condition met.

**Result: B.** B is preferred: higher balanced accuracy than both A and B0 beyond the seed spread, false triggers not higher.

Caveat: B passes the criterion as written, but against B0 the margin is small: +0.025 balanced accuracy at a seed spread of 0.014. With the 0.07 floor used for 'within noise' in rounds 8-9 this would be **within noise**; the board-rule recall of B and B0 is the same (0.735 vs 0.733). The clear difference is between A (Anna only) and the two all-data variants: B vs A +0.094 (spread 0.051); A's board-rule recall is much lower and much less stable between seeds. So the data supports 'all data beats Anna only' on this session; 'weight x3 helps' is not established. False triggers per minute differ by less than their seed spread everywhere (0.7 on speech streams for a spread of ~0.7), so none of the variants is shown to have more false triggers than another.

## 5. Export

`model/export_v4/` (see `EXPORT_REPORT.md`): configuration B, trained on all data including anna_s2, with the number of epochs fixed from the experiment (median best epoch of the three seeds; no validation split because there is nothing left out). This model has seen anna_s2, so **it has no honest estimate of its own**; it is to be checked on anna_s4, which is not in the training data.

## 6. Limitations

- **anna_s2 is a preliminary test**: one session of one person, 120 clips (30 per word). Results on it do not show that the model works for Anna next week or for another person. The final test is anna_s4.
- 3 seeds; the seed spread is large relative to small differences; differences inside it are not reported as better or worse.
- Validation sessions rotate with the seed, so each model sees 117-136 of Anna's 194 word clips; A and B train on identical Anna clips for a given seed, so the comparison is fair, but A is small (words only from Anna, no phone/TTS/friends).
- Oleg has 45 clips and no telegram (his telegram recording is byte-shifted, not repaired); so telegram in B/B0 comes from Anna, three friends, phone and TTS.
- No Russian speech (speech_ru_anna_01 fails the alignment check); false-trigger numbers are for one Italian podcast and the daily.wav second half (assumption: the first 2 s of long files are dropped).
- The choice by the criterion and the evaluation use the same test session. README goals (accuracy >= 85 % on a new person, int8 20-50 KB, < 100 ms) are goals, not results; latency on the board was not measured.
- The byte-shift check is heuristic (level + correlation); clips whose level is normal at both offsets cannot be flagged by it.
