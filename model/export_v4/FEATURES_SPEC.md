# Feature specification v4 (pipeline unchanged from v2/v3): high-pass 100 Hz -> log-mel 32 -> per-clip CMVN

Reproduces the model input in C++ without Python (variant H3, trained with this front end). Source lines refer to `model/board_experiments_round6.py` (`r6`) and `model/board_experiments.py` (`bm`); librosa 1.0.0 internals as in `model/FEATURES_SPEC.md`.
Checked numerically with numpy/scipy only: `export_v4/REFERENCE_OUTPUTS.md` (max difference to the librosa-based pipeline: log-mel 1.9e-06, CMVN output 3.3e-03).

Order of operations: **int16 -> /32768 -> high-pass biquad -> append 192 zeros -> 99 frames x 512 (Hann) -> |FFT|^2 -> 32 mel bands -> ln(x + 1e-6) -> per-clip CMVN -> standardization (identity) -> int8**.

| # | Step | Value | Source |
|---|---|---|---|
| 1 | Input | mono 16 kHz, exactly 16000 samples (1 s); int16 / 32768.0 -> float, range [-1, 1) | `bm:63-72`, `r6:96` |
| 2 | **High-pass filter** | Butterworth, order 2, 100 Hz, fs 16 kHz, ONE biquad, causal (no zero-phase). b0 = 0.9726138985, b1 = -1.945227797, b2 = 0.9726138985, a0 = 1, a1 = -1.944477658, a2 = 0.9459779362. Transposed direct form II: `y = b0*x + z1; z1 = b1*x - a1*y + z2; z2 = b2*x - a2*y` (float32 is enough; the check used float64 in scipy and a hand loop) | `r6:46` (`scipy.signal.butter(2, 100, 'highpass', fs=16000, output='sos')`), `r6:92` |
| 3 | Filter state | **zero at the start of every 1 s window**, applied to all 16000 samples of the window before anything else (training and tests did exactly this). The state is not carried between windows. A continuous stream (state kept across windows) gives a slightly different start of the window: measured max |difference| of the CMVN output 2.10e-01 and at most 62 of 3168 int8 input values changed (see `REFERENCE_OUTPUTS.md`); to reproduce the experiments exactly, re-filter each window from zero state (16000 samples per hop; with hop 250 ms this is cheap). | `r6:93` |
| 4 | Padding | 192 zeros appended **after** filtering: 16000 -> 16192 samples. Nothing is added at the start (`center=False`) | `bm:117`, `bm:119` |
| 5 | Frames | window 320 (periodic Hann, zero-padded in the centre to 512: 96 zeros, 320 values, 96 zeros = `hann_window.npy`), hop 160, FFT 512; frame t = padded samples [160t, 160t + 512); 99 frames | `bm:42-44`, `bm:118-119` |
| 6 | Spectrum | power |X|^2, 257 bins | librosa default `power=2.0` |
| 7 | Mel | 32 bands, Slaney scale, Slaney area normalization, fmin 0, fmax 8000 Hz: table `mel_filterbank.npy` (32 x 257 float32); `M = P @ fb.T` | `bm:118` |
| 8 | Log | natural log: `L = ln(M + 1e-6)`, float32, layout (99 frames, 32 bands) | `bm:121` |
| 9 | CMVN | per band over the 99 frames: `(L - mean) / (std + 1e-6)`, population std (divide by 99), eps added to the std | `bm:144-145` |
| 10 | Global standardization | `(C - kNormMean) / kNormStd`; the stored values are numerically the identity (mean ~1e-6, std ~1), can be skipped | `norm_mean.npy`, `norm_std.npy` |
| 11 | Int8 input | `q = clip(round(x / kInputScale) + kInputZeroPoint, -128, 127)`, scale 0.0520186797, zero point -58; shape (1, 99, 32, 1), band index changes fastest | `exs_board_model.h` |
| 12 | Output | int8 x 5 (telegram, elly, slack, focus, noise); probability = (q - -128) * 0.00390625 | `exs_board_model.h` |

Boundaries: the first samples of every window are affected by the filter's start-up (zero state), the last 192 zeros of the padding are not filtered. A window shorter than 16000 samples must be completed with zeros at the end before filtering (as `load_clip` does); the sliding window of the experiments had hop 250 ms.

**v3 note.** The feature pipeline is identical to export_v2 (same filter, frames, filterbank, CMVN); only the model weights, `norm_mean/std` and the quantization changed (variant H3, input scale 0.0523725376, zero point -62; output scale 0.00390625, zero point -128). Numerical check of this export: max |diff| log-mel 9.5e-07, CMVN output 3.3e-03; continuous-stream filter state: max |diff| CMVN output 2.10e-01, at most 55 of 3168 int8 values.

**v4 note.** The feature pipeline is identical to export_v2/v3; only the model weights, `norm_mean/std` and the quantization changed (configuration B, input scale 0.05481527, zero point -53; output scale 0.00390625, zero point -128). Numerical check: max |diff| log-mel 9.5e-07, CMVN output 3.3e-03; continuous-stream filter state: max |diff| CMVN output 2.10e-01, at most 47 of 3168 int8 values.
