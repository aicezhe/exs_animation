# Round 9b: pseudo-labels (E6) and active learning (E7) as adaptation to a new person

## Summary

- Evaluated rows: 38; persons: anna, ksenia, dani, diana; (split, seed) units finished per person: anna 1/4, ksenia 1/4, dani 1/4, diana 1/4.
- Oleg was skipped: 15 clips per word and no telegram (rule: at least 16 clips per word so that pool and test halves have >= 8).
- Russian speech test (`speech_ru_anna_test`) is not available (see round 9); speech false triggers are measured on speech_it_test, speech_it_loud_test, podcast_04, loud2_01 and the second half of daily.wav.
- Mean balanced accuracy over persons and runs: S0 0.606, S1a 0.703, S1b 0.711, S2 0.825, R4 0.678, R8 0.735, R16 0.693, U4 0.616, U8 0.675, U16 0.668 (see the tables for the spread and the wording).

## 1. Protocol

Base model: H3 of round 8 trained without the person (the LOSO model; seeds 1 and 2). The person's word clips are split at random, stratified by word, into a pool (labels hidden) and a test half; two different splits per person. Retraining means the H3 recipe from scratch plus the added clips; added clips are repeated **x3** in the training part (never in validation), and every repetition gets the usual 2 augmented copies (so a clip is 3 originals + 6 augmented). Variants: S0 base; S1a / S1b pseudo-labels with max word probability >= 0.9 / 0.7 and argmax != noise; S2 oracle (whole pool, true labels); R4/R8/R16 random B clips; U4/U8/U16 the B most uncertain clips (lowest max probability of the base model). Each cell is the mean ± std over the (split, seed) runs of that person (4 runs); the last two columns use the mean over persons per (split, seed). "within noise" = the difference to S0 is smaller than the larger of the two stds. Test halves have about 14-34 clips; one clip is 3-7 points of a word's recall.

## 2. balanced accuracy (test half)

| variant | anna | ksenia | dani | diana | mean of persons | difference to S0 |
|---|---|---|---|---|---|---|
| S0 | 0.423 | 0.696 | 0.719 | 0.585 | 0.606 | - |
| S1a | 0.361 | 0.737 | 0.906 | 0.808 | 0.703 | n/a |
| S1b | 0.392 | 0.701 | 0.812 | 0.938 | 0.711 | n/a |
| S2 | 0.599 | 0.795 | 1.000 | 0.906 | 0.825 | n/a |
| R4 | 0.484 | 0.576 | 0.906 | 0.746 | 0.678 | n/a |
| R8 | 0.459 | 0.768 | 0.781 | 0.933 | 0.735 | n/a |
| R16 | 0.440 | 0.737 | 0.844 | 0.750 | 0.693 | n/a |
| U4 | 0.437 | 0.496 | 0.812 | 0.719 | 0.616 | n/a |
| U8 | 0.454 | 0.728 | 0.844 | n/a | 0.675 | n/a |
| U16 | 0.470 | 0.723 | 0.812 | n/a | 0.668 | n/a |

## 2. board-rule word recall (0.6, N=3)

| variant | anna | ksenia | dani | diana | mean of persons | difference to S0 |
|---|---|---|---|---|---|---|
| S0 | 0.294 | 0.480 | 0.625 | 0.474 | 0.468 | - |
| S1a | 0.372 | 0.566 | 0.770 | 0.579 | 0.572 | n/a |
| S1b | 0.278 | 0.519 | 0.714 | 0.654 | 0.541 | n/a |
| S2 | 0.484 | 0.468 | 0.798 | 0.629 | 0.595 | n/a |
| R4 | 0.422 | 0.400 | 0.702 | 0.614 | 0.534 | n/a |
| R8 | 0.428 | 0.517 | 0.731 | 0.683 | 0.590 | n/a |
| R16 | 0.389 | 0.521 | 0.742 | 0.708 | 0.590 | n/a |
| U4 | 0.394 | 0.280 | 0.703 | 0.520 | 0.474 | n/a |
| U8 | 0.347 | 0.470 | 0.680 | n/a | 0.499 | n/a |
| U16 | 0.393 | 0.398 | 0.778 | n/a | 0.523 | n/a |

## 2. board-rule wrong-word share

| variant | anna | ksenia | dani | diana | mean of persons | difference to S0 |
|---|---|---|---|---|---|---|
| S0 | 0.385 | 0.336 | 0.077 | 0.262 | 0.265 | - |
| S1a | 0.237 | 0.305 | 0.125 | 0.191 | 0.214 | n/a |
| S1b | 0.211 | 0.263 | 0.109 | 0.123 | 0.177 | n/a |
| S2 | 0.354 | 0.381 | 0.181 | 0.188 | 0.276 | n/a |
| R4 | 0.325 | 0.403 | 0.136 | 0.188 | 0.263 | n/a |
| R8 | 0.307 | 0.362 | 0.162 | 0.160 | 0.248 | n/a |
| R16 | 0.381 | 0.285 | 0.119 | 0.157 | 0.235 | n/a |
| U4 | 0.397 | 0.544 | 0.125 | 0.298 | 0.341 | n/a |
| U8 | 0.320 | 0.412 | 0.125 | n/a | 0.286 | n/a |
| U16 | 0.344 | 0.461 | 0.111 | n/a | 0.305 | n/a |

## 3. False triggers (must not grow compared with S0)

### podcast_04 FT/min

| variant | anna | ksenia | dani | diana | mean of persons | difference to S0 |
|---|---|---|---|---|---|---|
| S0 | 0.00 | 0.00 | 0.10 | 0.00 | 0.03 | - |
| S1a | 0.10 | 0.10 | 0.10 | 0.00 | 0.08 | n/a |
| S1b | 0.10 | 0.10 | 0.00 | 0.00 | 0.05 | n/a |
| S2 | 0.10 | 0.00 | 0.10 | 0.00 | 0.05 | n/a |
| R4 | 0.10 | 0.00 | 0.00 | 0.10 | 0.05 | n/a |
| R8 | 0.20 | 0.10 | 0.00 | 0.00 | 0.08 | n/a |
| R16 | 0.00 | 0.20 | 0.10 | 0.10 | 0.10 | n/a |
| U4 | 0.00 | 0.30 | 0.00 | 0.00 | 0.08 | n/a |
| U8 | 0.10 | 0.10 | 0.10 | n/a | 0.10 | n/a |
| U16 | 0.00 | 0.00 | 0.10 | n/a | 0.03 | n/a |

### loud2_01 FT/min

| variant | anna | ksenia | dani | diana | mean of persons | difference to S0 |
|---|---|---|---|---|---|---|
| S0 | 0.50 | 0.10 | 0.00 | 0.10 | 0.18 | - |
| S1a | 0.20 | 1.61 | 0.50 | 0.40 | 0.68 | n/a |
| S1b | 1.71 | 0.40 | 1.91 | 1.10 | 1.28 | n/a |
| S2 | 0.30 | 0.70 | 0.80 | 0.50 | 0.58 | n/a |
| R4 | 0.90 | 0.10 | 1.10 | 0.20 | 0.58 | n/a |
| R8 | 2.81 | 0.40 | 0.50 | 0.40 | 1.03 | n/a |
| R16 | 1.10 | 0.90 | 0.20 | 0.30 | 0.63 | n/a |
| U4 | 0.70 | 1.20 | 0.60 | 0.30 | 0.70 | n/a |
| U8 | 1.10 | 0.30 | 0.20 | n/a | 0.54 | n/a |
| U16 | 1.10 | 0.70 | 0.30 | n/a | 0.70 | n/a |

### daily 2nd half FT/min

| variant | anna | ksenia | dani | diana | mean of persons | difference to S0 |
|---|---|---|---|---|---|---|
| S0 | 0.81 | 0.20 | 0.60 | 0.60 | 0.55 | - |
| S1a | 0.60 | 0.60 | 0.40 | 0.20 | 0.45 | n/a |
| S1b | 0.20 | 0.60 | 0.40 | 0.40 | 0.40 | n/a |
| S2 | 0.60 | 0.60 | 2.01 | 1.01 | 1.06 | n/a |
| R4 | 1.01 | 1.01 | 0.20 | 0.60 | 0.70 | n/a |
| R8 | 0.60 | 1.01 | 1.21 | 0.60 | 0.86 | n/a |
| R16 | 0.60 | 1.21 | 1.21 | 0.40 | 0.86 | n/a |
| U4 | 0.60 | 2.42 | 0.20 | 0.60 | 0.96 | n/a |
| U8 | 1.01 | 1.21 | 0.60 | n/a | 0.94 | n/a |
| U16 | 0.60 | 1.61 | 0.81 | n/a | 1.01 | n/a |

### speech_it_test not-noise

| variant | anna | ksenia | dani | diana | mean of persons | difference to S0 |
|---|---|---|---|---|---|---|
| S0 | 0.007 | 0.003 | 0.007 | 0.007 | 0.006 | - |
| S1a | 0.003 | 0.007 | 0.008 | 0.008 | 0.007 | n/a |
| S1b | 0.003 | 0.008 | 0.007 | 0.005 | 0.006 | n/a |
| S2 | 0.007 | 0.007 | 0.015 | 0.005 | 0.008 | n/a |
| R4 | 0.005 | 0.005 | 0.010 | 0.008 | 0.007 | n/a |
| R8 | 0.008 | 0.008 | 0.008 | 0.005 | 0.008 | n/a |
| R16 | 0.002 | 0.005 | 0.008 | 0.008 | 0.006 | n/a |
| U4 | 0.005 | 0.020 | 0.003 | 0.005 | 0.008 | n/a |
| U8 | 0.007 | 0.010 | 0.008 | n/a | 0.008 | n/a |
| U16 | 0.005 | 0.010 | 0.008 | n/a | 0.008 | n/a |

### speech_it_loud_test not-noise

| variant | anna | ksenia | dani | diana | mean of persons | difference to S0 |
|---|---|---|---|---|---|---|
| S0 | 0.045 | 0.013 | 0.008 | 0.012 | 0.020 | - |
| S1a | 0.033 | 0.064 | 0.045 | 0.035 | 0.044 | n/a |
| S1b | 0.065 | 0.067 | 0.114 | 0.079 | 0.081 | n/a |
| S2 | 0.028 | 0.060 | 0.054 | 0.059 | 0.050 | n/a |
| R4 | 0.059 | 0.023 | 0.075 | 0.027 | 0.046 | n/a |
| R8 | 0.104 | 0.032 | 0.037 | 0.027 | 0.050 | n/a |
| R16 | 0.052 | 0.062 | 0.022 | 0.025 | 0.040 | n/a |
| U4 | 0.040 | 0.067 | 0.032 | 0.030 | 0.042 | n/a |
| U8 | 0.057 | 0.042 | 0.042 | n/a | 0.047 | n/a |
| U16 | 0.047 | 0.055 | 0.025 | n/a | 0.042 | n/a |

## 4. E6: added pseudo-labelled clips

| variant | person | pool size | added clips | share of correct pseudo-labels |
|---|---|---|---|---|
| S1a | anna | 67.0 | 5.0 | 1.000 |
| S1a | ksenia | 27.0 | 7.0 | 0.857 |
| S1a | dani | 28.0 | 14.0 | 1.000 |
| S1a | diana | 28.0 | 7.0 | 0.857 |
| S1b | anna | 67.0 | 21.0 | 0.857 |
| S1b | ksenia | 27.0 | 18.0 | 0.944 |
| S1b | dani | 28.0 | 19.0 | 1.000 |
| S1b | diana | 28.0 | 14.0 | 0.929 |
| S2 | anna | 67.0 | 67.0 | 1.000 (true) |
| S2 | ksenia | 27.0 | 27.0 | 1.000 (true) |
| S2 | dani | 28.0 | 28.0 | 1.000 (true) |
| S2 | diana | 28.0 | 28.0 | 1.000 (true) |

Pseudo-label accuracy = share of added clips whose pseudo-label equals the true label (computed against the hidden labels after the fact; they were not used in selection).

## 5. E7: words chosen by the selection (sum over the runs of a person)

| variant | person | runs | telegram | elly | slack | focus |
|---|---|---|---|---|---|---|
| R4 | anna | 1 | 2 | 1 | 1 | 0 |
| R4 | ksenia | 1 | 2 | 0 | 1 | 1 |
| R4 | dani | 1 | 0 | 1 | 2 | 1 |
| R4 | diana | 1 | 2 | 1 | 1 | 0 |
| R8 | anna | 1 | 5 | 1 | 1 | 1 |
| R8 | ksenia | 1 | 1 | 1 | 3 | 3 |
| R8 | dani | 1 | 2 | 3 | 1 | 2 |
| R8 | diana | 1 | 1 | 3 | 1 | 3 |
| R16 | anna | 1 | 4 | 1 | 7 | 4 |
| R16 | ksenia | 1 | 5 | 4 | 2 | 5 |
| R16 | dani | 1 | 3 | 3 | 6 | 4 |
| R16 | diana | 1 | 4 | 3 | 4 | 5 |
| U4 | anna | 1 | 1 | 0 | 1 | 2 |
| U4 | ksenia | 1 | 0 | 0 | 0 | 4 |
| U4 | dani | 1 | 1 | 3 | 0 | 0 |
| U4 | diana | 1 | 1 | 0 | 2 | 1 |
| U8 | anna | 1 | 2 | 1 | 2 | 3 |
| U8 | ksenia | 1 | 2 | 2 | 0 | 4 |
| U8 | dani | 1 | 2 | 6 | 0 | 0 |
| U8 | diana | 0 | 0 | 0 | 0 | 0 |
| U16 | anna | 1 | 4 | 2 | 5 | 5 |
| U16 | ksenia | 1 | 4 | 4 | 1 | 7 |
| U16 | dani | 1 | 5 | 7 | 0 | 4 |
| U16 | diana | 0 | 0 | 0 | 0 | 0 |

R = random, U = uncertainty. A perfectly balanced selection has the same count in each word column.

## 6. Limitations

- **Pool and test come from the same recording of the same person**, so the gain is overstated relative to real use the next day (same room, same microphone position, same voice state, neighbouring clips of one session are near-duplicates). The experiment shows adaptation within a session; it does not show that the gain survives to another day.
- Small tests: a person's test half has about 14-34 word clips; 2 random splits and 2 seeds (4 runs per cell). The spread between runs is large; most differences will be within noise and differences between nearby variants (R vs U, S1a vs S1b) cannot be resolved.
- What **cannot** be concluded: that adaptation works for a new person on another day; that U beats R or pseudo-labelling helps in general (many comparisons, same small data); that false triggers on other speech or rooms stay unchanged (measured on one Italian podcast and the daily.wav second half only); anything about Russian speech (no usable Russian test); anything about Oleg (skipped).
- The base model, the pool and the test come from the same pool of persons as rounds 8 and 9; the choice of H3 as the base was made on the same data. README goals are goals, not results.
- If the time budget stopped the run, only finished (split, seed) units are included; the first line of the summary shows how many per person.
