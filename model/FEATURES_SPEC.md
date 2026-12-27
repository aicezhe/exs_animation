# Feature specification: log-mel 32 + per-clip CMVN (variant E9, "F1")
> Note (project cleanup): `export_for_board.py`, `board_experiments_round3-5b.py` and the folders `export/` and `export_v2/` named in this file now live in `archive/model/`. The current model export is `model/export_v4/` (fallback `export_v3/`); its pipeline is the one described here.

Goal: reproduce the model input in C++ without Python. Every item cites the code it comes from.
`board_experiments.py` is `model/board_experiments.py`; librosa is version 1.0.0 (`.venv/lib/python3.14/site-packages/librosa/`).
The spec was checked numerically: a numpy-only implementation of exactly the steps below (see `export_for_board.py`, `numpy_logmel`, `numpy_cmvn`)
matches `bm.features(..., {"feat": "logmel", "cmvn": True})` on 4 test clips with max |difference| 1.9e-6 in log-mel and 2.4e-5 in CMVN output
(6.8e-4 on the silence clip, whose per-band std is tiny and amplifies float32 rounding).

## Pipeline

| # | Step | Value | Source |
|---|---|---|---|
| 1 | Input | mono, 16 kHz, exactly 16000 samples (1 s). Longer clips: the loudest 1 s window; shorter: zeros appended at the end | `board_experiments.py:63-72` (`load_clip`), `:31` `SAMPLE_RATE = 16000`, `:41` `N_SAMPLES` |
| 2 | Sample scale | int16 / 32768.0, float32, range [-1, 1) (this is what `librosa.load` returns; verified equal on the test vectors). No DC removal, no pre-emphasis, no gain | `:64` `librosa.load(path, sr=SAMPLE_RATE, mono=True)` |
| 3 | Padding | 192 zeros appended at the end (`np.pad(y, (0, N_FFT - WIN))`): 16000 -> 16192 samples | `:117` |
| 4 | Frame length / hop | window 320 samples (20 ms), hop 160 samples (10 ms), FFT size 512 | `:42` `WIN`, `:43` `HOP`, `:44` `N_FFT`, `:118-119` |
| 5 | `center=False` | no padding by librosa; frame t covers padded samples `[160*t, 160*t + 512)` | `:119` `center=False`; `librosa/core/spectrum.py:252` (`if center:` branch only) |
| 6 | Number of frames | 1 + (16192 - 512) / 160 = **99** | computed; output asserted `99 x 32` / `99 x 13` in `board_experiments.py` |
| 7 | Window | Hann, **periodic** (`fftbins=True`): `w[n] = 0.5 - 0.5*cos(2*pi*n/320)`, n = 0..319, then **zero-padded in the centre to 512**: 96 zeros, 320 window values, 96 zeros. The saved table is `export/hann_window.npy` (512 values, float32). Equivalent: each FFT frame uses 320 samples `[160*t + 96, 160*t + 416)` of the padded signal times the 320-point window | `:119` `window="hann"`; `librosa/core/spectrum.py:243` `get_window(window, win_length, fftbins=True)`, `:246` `util.pad_center(fft_window, size=n_fft)` |
| 8 | FFT | real FFT, 512 points, 257 bins (0 ... 8000 Hz, bin spacing 31.25 Hz) | `librosa/core/spectrum.py` (`stft`) |
| 9 | Spectrum | **power**: `P = |X|^2` (`power=2.0`, not amplitude) | `librosa/feature/spectral.py:2033` (default `power: float = 2.0`), `:2162` |
| 10 | Mel scale | **Slaney** (`htk=False`): linear below 1000 Hz (`f_sp = 200/3` Hz per mel), logarithmic above (`logstep = ln(6.4)/27`) | `librosa/filters.py:87` (`htk: bool = False`), `librosa/core/convert.py:1040-1056` |
| 11 | Mel bands | **32**, `fmin = 0.0` Hz, `fmax = sr/2 = 8000` Hz (`fmax=None`), triangular filters with edges at `mel_frequencies(34, fmin, fmax)` | `:36` `N_MELS`, `:118` `n_mels=N_MELS`; `librosa/filters.py:87` (`fmin: float = 0.0`), `:177-178` (`fmax = sr/2`), `:188-199` |
| 12 | Filter normalization | **Slaney area normalization**: filter i is multiplied by `2 / (mel_f[i+2] - mel_f[i])` (Hz) (`norm="slaney"`, default) | `librosa/filters.py:202-205` |
| 13 | Filter table | `export/mel_filterbank.npy`, shape 32 x 257, float32 (`librosa.filters.mel(sr=16000, n_fft=512, n_mels=32)`); the nonzero range of filter 0 is bins 1..5, of filter 31 bins 213..255 | `librosa/feature/spectral.py:2170` |
| 14 | Mel energies | `M[m, t] = sum_k fb[m, k] * P[k, t]` (matrix product, float32) | `librosa/feature/spectral.py:2172` |
| 15 | Log | **natural log** with a floor: `L = ln(M + 1e-6)`. No `power_to_db`, no `log10`, no `amin`, no `top_db`, no `ref`; eps = 1e-6 is added to the power (on the [-1, 1) sample scale of step 2) | `board_experiments.py:121` `np.log(S + 1e-6)` |
| 16 | Layout | transposed to (frames, bands) = **99 x 32**, float32 (frame-major: `x[t][b]`) | `:121` `.T.astype(np.float32)` |
| 17 | CMVN (per clip) | for each band b separately over the 99 frames: `mean_b = mean_t L[t, b]`, `std_b = sqrt(mean_t (L[t, b] - mean_b)^2)` (**population std**, divide by 99, numpy `ddof=0`); `C[t, b] = (L[t, b] - mean_b) / (std_b + 1e-6)`. The eps is added to the std, not under the root | `:144-145` |
| 18 | Global standardization | applied in training after CMVN: `(C - mean_b) / std_b` with per-band `mean_b`, `std_b` computed over the training set (`board_experiments_round5.py`, `run`, `prep`). Because CMVN already gives every clip zero mean and unit std per band, these values are **numerically the identity**: mean in [-2.1e-6, 2.5e-6], std in [0.99998, 1.000001] (saved in `export/norm_mean.npy`, `export/norm_std.npy` and in `export/exs_board_model.h`). The firmware may skip this step or apply it, with the same result to within the int8 step | `board_experiments_round5.py` (`prep`), `export_for_board.py` |
| 19 | Quantization of the input | `q = clip(round(x / kInputScale) + kInputZeroPoint, -128, 127)` as int8, with `kInputScale = 0.0556218363`, `kInputZeroPoint = -51` (see `export/exs_board_model.h`); tensor shape (1, 99, 32, 1), band index changes fastest | `export_for_board.py` (`run_int8`) |

## Notes for the C++ implementation

- The log argument is a power spectrum of samples scaled to [-1, 1); do not feed raw int16 magnitudes (the 1e-6 floor would then be meaningless).
- Silence is a legal input: a digitally silent clip gives `M = 0`, `L = ln(1e-6)` everywhere, `std = 0` and `C = 0`. Real board silence has a small noise floor (tiny `std_b`), so keep float32 (or better) for the CMVN statistics.
- Features are computed per 1 s clip; for a sliding window, recompute the whole 99 x 32 matrix (including its own mean/std) for every window position.
- The test vectors in `export/test_vectors/` (raw int16, log-mel before CMVN, after CMVN, model input int8) let each step be checked separately.
