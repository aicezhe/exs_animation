# %% [markdown]
# Board-domain experiments: which change fixes the drop on anna_board audio?
# Run from the project venv:  .venv/bin/python model/board_experiments.py
# Writes: board_experiments_results.md / .csv and board_experiments_plots/ (next to this file).
# Audio/MFCC/model/training code is copied from exs.ipynb (blocks 1-17) without changes.

# %%
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import scipy.signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
PLOT_DIR = HERE / "board_experiments_plots"
SILENCE_WAV = HERE.parent / "EXS audio" / "silence.wav"
PLOT_DIR.mkdir(exist_ok=True)

# --- constants: same values as the notebook ---
SAMPLE_RATE = 16000
CLIP_SECONDS = 1.0
FRAME_LENGTH = 0.02
FRAME_STRIDE = 0.01
N_MFCC = 13
N_MELS = 32
CLASSES = ["telegram", "elly", "slack", "focus"]
EPOCHS = 100
LEARNING_RATE = 0.005
BATCH_SIZE = 32
N_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
WIN = int(SAMPLE_RATE * FRAME_LENGTH)   # 320
HOP = int(SAMPLE_RATE * FRAME_STRIDE)   # 160
N_FFT = 512

# --- experiment constants ---
BOARD = "anna_board"
PHONE = ["franc", "olya", "vova"]
SEEDS = [1, 2, 3]
NOISE_THR = 0.07          # differences below this are treated as noise
E5_KS = [0, 10, 20, 30]


# %% data loading (notebook blocks 3 and 6)
def parse_name(path):
    parts = path.stem.split(".")
    if len(parts) < 3:
        return None
    mode = parts[2] if parts[2].startswith("m") and parts[2][1:].isdigit() else None
    return {"path": path, "label": parts[0].lower(), "speaker": parts[1].lower(), "mode": mode}


def load_clip(path):
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if len(y) > N_SAMPLES:
        cs = np.concatenate([[0], np.cumsum(y ** 2)])
        energy = cs[N_SAMPLES:] - cs[:-N_SAMPLES]
        start = int(np.argmax(energy))
        y = y[start:start + N_SAMPLES]
    else:
        y = np.pad(y, (0, N_SAMPLES - len(y)))
    return y.astype(np.float32)


def compute_mfcc(y, fmin=0.0):
    # fmin=0.0 is the librosa default, so the baseline is identical to the notebook
    y = np.pad(y, (0, N_FFT - WIN))
    m = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_mels=N_MELS,
                             n_fft=N_FFT, win_length=WIN, hop_length=HOP,
                             window="hann", center=False, fmin=fmin)
    return m.T.astype(np.float32)       # (frames, 13)


def build_model(input_shape, n_classes, dropout=0.25, l2=None):
    # dropout / l2 are only changed in round 2 (E11); defaults give the notebook model
    reg = keras.regularizers.l2(l2) if l2 else None
    return keras.Sequential([
        keras.layers.Input(shape=input_shape),
        keras.layers.Conv2D(8, (3, 3), padding="same", activation="relu", kernel_regularizer=reg),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu", kernel_regularizer=reg),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(dropout),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(n_classes, activation="softmax", kernel_regularizer=reg),
    ])


all_wavs = sorted(p for p in DATA_DIR.rglob("*.wav") if not any(part.startswith("_") for part in p.parts))
rows = [r for p in all_wavs if (r := parse_name(p))]
df = pd.DataFrame(rows, columns=["path", "label", "speaker", "mode"])
df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
class_to_idx = {c: i for i, c in enumerate(CLASSES)}
y_all = df["label"].map(class_to_idx).values.astype(np.int64)
speaker = df["speaker"].values
AUDIO = np.stack([load_clip(p) for p in df["path"]])          # (N, 16000)
is_board = speaker == BOARD
is_phone = np.isin(speaker, PHONE)
assert is_board.sum() > 0 and is_phone.sum() > 0
assert set(speaker) == set(PHONE + [BOARD]), f"unexpected speakers: {sorted(set(speaker))}"


# %% feature pipeline: optional filter -> MFCC -> optional per-clip mean removal
# cfg keys: hp (bool, Butterworth 4th order 100 Hz via sosfiltfilt), fmin (Hz), cmn (bool)
def compute_mel(y, kind):
    """Round 2: log-mel (E9) or PCEN (E12) on the 32-band mel spectrogram; same window/hop/padding as MFCC."""
    y = np.pad(y, (0, N_FFT - WIN))
    S = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, win_length=WIN,
                                       hop_length=HOP, window="hann", center=False)   # power spectrogram
    if kind == "logmel":
        return np.log(S + 1e-6).T.astype(np.float32)
    if kind == "pcen":    # librosa defaults; input scaled by 2**31 as in the librosa pcen docs
        return librosa.pcen(S * (2 ** 31), sr=SAMPLE_RATE, hop_length=HOP).T.astype(np.float32)
    raise ValueError(kind)


SOS_HP = scipy.signal.butter(4, 100, btype="highpass", fs=SAMPLE_RATE, output="sos")


def features(audio, cfg):
    out = []
    for a in audio:
        if cfg.get("hp"):
            a = scipy.signal.sosfiltfilt(SOS_HP, a).astype(np.float32)
        kind = cfg.get("feat", "mfcc")
        if kind == "mfcc":
            m = compute_mfcc(a, fmin=cfg.get("fmin", 0.0))
        else:
            m = compute_mel(a, kind)
        if cfg.get("drop_c0"):
            m = m[:, 1:]                             # E7: keep MFCC 1-12
        if cfg.get("cmn"):
            m = m - m.mean(axis=0, keepdims=True)    # mean over frames, per coefficient
        if cfg.get("cmvn"):
            m = (m - m.mean(axis=0, keepdims=True)) / (m.std(axis=0, keepdims=True) + 1e-6)
        out.append(m.astype(np.float32))
    return np.stack(out)


_feat_cache = {}


def features_all(cfg):
    """MFCC of every clip in the dataset for one feature config (cached)."""
    key = (cfg.get("hp", False), cfg.get("fmin", 0.0), cfg.get("cmn", False),
           cfg.get("feat", "mfcc"), cfg.get("drop_c0", False), cfg.get("cmvn", False))
    if key not in _feat_cache:
        _feat_cache[key] = features(AUDIO, cfg)
    return _feat_cache[key]


# %% augmentation (E4): random gain (log-uniform 0.3-2.0) + additive noise at random SNR 10-30 dB
SILENCE = None
if SILENCE_WAV.exists():
    SILENCE = librosa.load(SILENCE_WAV, sr=SAMPLE_RATE, mono=True)[0].astype(np.float32)
    assert len(SILENCE) >= N_SAMPLES, "silence.wav is shorter than 1 s"


def augment(a, rng, noise_kind):
    gain = float(np.exp(rng.uniform(np.log(0.3), np.log(2.0))))
    a = a * gain
    snr_db = rng.uniform(10, 30)
    p_sig = float(np.mean(a ** 2))
    if p_sig > 0:
        if noise_kind == "white":
            noise = rng.randn(N_SAMPLES).astype(np.float32)
        else:  # "board": random 1 s piece of the recorded board silence
            s = rng.randint(0, len(SILENCE) - N_SAMPLES + 1)
            noise = SILENCE[s:s + N_SAMPLES]
        p_noise = float(np.mean(noise ** 2)) + 1e-20
        noise = noise * np.sqrt(p_sig / (10 ** (snr_db / 10)) / p_noise)
        a = a + noise
    return a.astype(np.float32)


# %% metrics
def metrics(y_true, y_pred):
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    recall = np.array([cm[i, i] / cm[i].sum() if cm[i].sum() else np.nan for i in range(len(CLASSES))])
    return {"acc": float((y_true == y_pred).mean()), "bal": float(np.nanmean(recall)),
            "recall": recall, "cm": cm}


class SpecAugSequence(keras.utils.Sequence):
    """Batches with one random time mask (<= 15 frames) and one frequency mask (<= 2 coefficients).
    Applied after standardization; masked values are set to 0 (the standardized mean)."""

    def __init__(self, X, y, batch_size, seed):
        super().__init__()
        self.X, self.y, self.bs = X, y, batch_size
        self.rng = np.random.RandomState(seed)
        self.order = self.rng.permutation(len(X))

    def __len__(self):
        return int(np.ceil(len(self.X) / self.bs))

    def __getitem__(self, i):
        idx = self.order[i * self.bs:(i + 1) * self.bs]
        xb = self.X[idx].copy()                    # (B, frames, coefs, 1)
        tw = self.rng.randint(0, 16); t0 = self.rng.randint(0, xb.shape[1] - tw + 1)
        fw = self.rng.randint(0, 3); f0 = self.rng.randint(0, xb.shape[2] - fw + 1)
        xb[:, t0:t0 + tw] = 0.0
        xb[:, :, f0:f0 + fw] = 0.0
        return xb, self.y[idx]

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.X))


# %% one training run (notebook blocks 11, 12, 15, 17 logic)
def run(cfg, seed, use_board_k=0, augment_copies=0, noise_kind="white", specaug=False, model_kw=None):
    """Train one model. Returns metrics on A_test and on all board clips.

    cfg: feature config. use_board_k: number of A_train board clips added to training
    (None = all of A_train). augment_copies: extra augmented copies of every train clip.
    """
    # protocol split: board clips 50/50 by word, A_test is never used for training/early stopping
    b_idx = np.where(is_board)[0]
    a_train, a_test = train_test_split(b_idx, test_size=0.5, stratify=y_all[b_idx], random_state=seed)
    if use_board_k is None:
        add = a_train
    elif use_board_k > 0:
        add, _ = train_test_split(a_train, train_size=use_board_k, stratify=y_all[a_train], random_state=seed)
    else:
        add = np.array([], dtype=int)
    tv_idx = np.concatenate([np.where(is_phone)[0], add])
    # val = 15 % of train clips, stratified by class
    tr_idx, va_idx = train_test_split(tv_idx, test_size=0.15, stratify=y_all[tv_idx], random_state=seed)

    F = features_all(cfg)
    X_tr, y_tr = F[tr_idx], y_all[tr_idx]
    if augment_copies:
        rng = np.random.RandomState(seed)
        aug_audio, aug_y = [], []
        for i in tr_idx:
            for _ in range(augment_copies):
                aug_audio.append(augment(AUDIO[i], rng, noise_kind))
                aug_y.append(y_all[i])
        X_tr = np.concatenate([X_tr, features(np.stack(aug_audio), cfg)])
        y_tr = np.concatenate([y_tr, np.array(aug_y)])
    X_va, y_va = F[va_idx], y_all[va_idx]

    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]

    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    model = build_model(X_tr.shape[1:] + (1,), len(CLASSES), **(model_kw or {}))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    train_data = prep(X_tr)
    if specaug:   # E10: one time mask and one frequency mask per batch, train only
        train_data = SpecAugSequence(train_data, y_tr, BATCH_SIZE, seed)
        hist = model.fit(train_data, validation_data=(prep(X_va), y_va), epochs=EPOCHS,
                         callbacks=[early], verbose=0)
    else:
        hist = model.fit(train_data, y_tr, validation_data=(prep(X_va), y_va), epochs=EPOCHS,
                         batch_size=BATCH_SIZE, callbacks=[early], verbose=0)

    pred = lambda idx: model.predict(prep(F[idx]), verbose=0).argmax(axis=1)
    res = {"A_test": metrics(y_all[a_test], pred(a_test)),
           "all77": metrics(y_all[b_idx], pred(b_idx)),
           "n_train": len(tr_idx) + (len(X_tr) - len(tr_idx)), "n_board_in_train": int(np.isin(tr_idx, add).sum()),
           "n_a_test": len(a_test), "epochs": len(hist.history["loss"]),
           "val_acc": float(max(hist.history["val_accuracy"]))}
    keras.backend.clear_session()
    return res


# %% variants. uses_board=True means A_train clips are in training (no all-77 metric is reported for them)
VARIANTS = {
    "E0":  dict(desc="baseline (franc+olya+vova)", cfg={}, kw={}),
    "E1":  dict(desc="per-clip mean removal (CMN)", cfg={"cmn": True}, kw={}),
    "E2a": dict(desc="MFCC fmin=100 Hz", cfg={"fmin": 100.0}, kw={}),
    "E2b": dict(desc="Butterworth HP 100 Hz (sosfiltfilt)", cfg={"hp": True}, kw={}),
    "E3":  dict(desc="+ all A_train board clips in training", cfg={}, kw={"use_board_k": None}, uses_board=True),
    "E4":  dict(desc="augmentation: gain + white noise, 3 copies", cfg={},
                kw={"augment_copies": 3, "noise_kind": "white"}),
}
if SILENCE is not None:
    VARIANTS["E4b"] = dict(desc="augmentation: gain + board silence noise, 3 copies", cfg={},
                           kw={"augment_copies": 3, "noise_kind": "board"})
for k in E5_KS:
    if k > 0:  # k=0 is identical to E0 and is reused
        VARIANTS[f"E5_k{k}"] = dict(desc=f"+ {k} A_train board clips", cfg={}, kw={"use_board_k": k}, uses_board=True)

results = {}   # (variant, seed) -> result dict


def go(name, seed):
    v = VARIANTS[name]
    t = time.time()
    r = run(v["cfg"], seed, **v["kw"])
    results[(name, seed)] = r
    print(f"  {name:8s} seed={seed} balAcc={r['A_test']['bal']:.3f} acc={r['A_test']['acc']:.3f} "
          f"(n_test={r['n_a_test']}, n_train={r['n_train']}, board_in_train={r['n_board_in_train']}, "
          f"epochs={r['epochs']}, {time.time()-t:.0f}s)", flush=True)


def agg(name, split="A_test", key="bal"):
    vals = [results[(name, s)][split][key] for s in SEEDS]
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


# %% main
# %% Round 2 (E7-E12): run with `python board_experiments.py round2`.
# E0-E6 are NOT re-run: the E0 reference is read from board_experiments_results.csv.
VARIANTS2 = {
    "E7":  dict(desc="drop c0 (MFCC 1-12, input 99x12)", cfg={"drop_c0": True}, kw={}),
    "E8":  dict(desc="per-clip CMVN (mean/std over frames)", cfg={"cmvn": True}, kw={}),
    "E9":  dict(desc="log-mel 32 + per-clip CMVN (input 99x32)", cfg={"feat": "logmel", "cmvn": True}, kw={}),
    "E10": dict(desc="SpecAugment (1 time mask <=15, 1 freq mask <=2)", cfg={}, kw={"specaug": True}),
    "E11": dict(desc="dropout 0.5 + L2 1e-3", cfg={}, kw={"model_kw": {"dropout": 0.5, "l2": 1e-3}}),
    "E12": dict(desc="PCEN, 32 mel bands (non-standard for firmware)", cfg={"feat": "pcen"}, kw={}),
}


def round2_main():
    csv_path, md_path = HERE / "board_experiments_results.csv", HERE / "board_experiments_results.md"
    old = pd.read_csv(csv_path)
    assert "Round 2" not in md_path.read_text(), "Round 2 already in the report; refusing to append twice"
    e0 = old[(old.variant == "E0") & (old.split == "A_test")].sort_values("seed")
    assert list(e0.seed) == SEEDS
    base = float(e0.balanced_acc.mean())
    print(f"=== ROUND 2 PLAN === {len(VARIANTS2)} variants x {len(SEEDS)} seeds = {len(VARIANTS2)*len(SEEDS)} trainings; "
          f"E0 reference (from csv) balanced acc {base:.3f}", flush=True)
    res = {}
    for n, v in VARIANTS2.items():
        for sd in SEEDS:
            t = time.time()
            r = run(v["cfg"], sd, **v["kw"])
            res[(n, sd)] = r
            print(f"  {n:4s} seed={sd} balAcc={r['A_test']['bal']:.3f} acc={r['A_test']['acc']:.3f} "
                  f"(n_test={r['n_a_test']}, n_train={r['n_train']}, epochs={r['epochs']}, {time.time()-t:.0f}s)", flush=True)
    ag = lambda n, split="A_test", key="bal": (np.mean([res[(n, s)][split][key] for s in SEEDS]),
                                              np.std([res[(n, s)][split][key] for s in SEEDS], ddof=1))
    rows = []
    for n in VARIANTS2:
        for sd in SEEDS:
            for split in ["A_test", "all77"]:
                m_ = res[(n, sd)][split]
                row = {"variant": n, "seed": sd, "split": split, "n_test": int(m_["cm"].sum()),
                       "balanced_acc": m_["bal"], "accuracy": m_["acc"]}
                row.update({f"recall_{c}": m_["recall"][i] for i, c in enumerate(CLASSES)})
                rows.append(row)
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(csv_path, index=False)

    def verdict(n):
        g = ag(n)[0] - base
        if g > NOISE_THR:
            return f"above noise (+{g:.3f} vs E0)"
        if g < -NOISE_THR:
            return f"below noise ({g:+.3f} vs E0)"
        return f"within noise ({g:+.3f} vs E0, threshold 0.07)"

    L = ["", "## Round 2 (E7-E12)", "",
         "Same protocol as above: seeds 1-3, A_train/A_test as before, training on franc + olya + vova only, "
         "all other training parameters as in E0. E0 reference (A_test) is taken from the table above: "
         f"balanced accuracy {base:.3f}. E0-E6 were not re-run. Nothing was tuned on A_test. "
         "E12 (PCEN) is a non-standard, more complex step for the firmware than MFCC.", "",
         "| variant | description | balanced acc | accuracy | recall telegram | recall elly | recall slack | recall focus | balanced acc, all 77 clips | vs E0 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, v in VARIANTS2.items():
        b, a, f = ag(n), ag(n, key="acc"), ag(n, "all77")
        rec = [f"{np.mean([res[(n, s)]['A_test']['recall'][i] for s in SEEDS]):.2f} ± "
               f"{np.std([res[(n, s)]['A_test']['recall'][i] for s in SEEDS], ddof=1):.2f}" for i in range(4)]
        L.append(f"| {n} | {v['desc']} | {b[0]:.3f} ± {b[1]:.3f} | {a[0]:.3f} ± {a[1]:.3f} | " + " | ".join(rec) +
                 f" | {f[0]:.3f} ± {f[1]:.3f} | {verdict(n)} |")
    L += ["", "### Round 2 ranking relative to E0 (balanced accuracy on A_test)", "",
          f"0. E0 (reference): {base:.3f}"]
    for i, n in enumerate(sorted(VARIANTS2, key=lambda n: -ag(n)[0]), 1):
        L.append(f"{i}. {n}: {ag(n)[0]:.3f} ± {ag(n)[1]:.3f}, {verdict(n)}")
    L += ["", "### Confusion matrices (A_test, summed over 3 seeds; rows = true, columns = predicted)", ""]
    for n in VARIANTS2:
        cm = sum(res[(n, s)]["A_test"]["cm"] for s in SEEDS)
        L += [f"**{n}**", "", "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 4]
        L += [f"| {c} | " + " | ".join(str(x) for x in cm[i]) + " |" for i, c in enumerate(CLASSES)] + [""]
    names = list(VARIANTS2)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(["E0"] + names, [base] + [ag(n)[0] for n in names], yerr=[0] + [ag(n)[1] for n in names], capsize=3,
           color=["#555"] + ["#27a"] * len(names))
    ax.axhline(0.25, ls=":", c="gray"); ax.axhline(base + NOISE_THR, ls="--", c="#c60", lw=0.8)
    ax.set_ylabel("balanced accuracy (A_test)"); ax.set_title("Round 2 (dashed = E0 + 0.07)")
    plt.tight_layout(); plt.savefig(PLOT_DIR / "round2_bal_acc.png", dpi=130); plt.close()
    L += ["Plot: `board_experiments_plots/round2_bal_acc.png`.", ""]
    with open(md_path, "a") as fh:
        fh.write("\n".join(L))
    print("appended Round 2 to report and csv")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "round2":
        sys.exit(round2_main())
    n_runs = len(VARIANTS) * len(SEEDS) + 1 + len(SEEDS)   # + sanity + E6 (if any)
    print("=== PLAN ===")
    print(f"clips: {len(df)} (board {is_board.sum()}, phone {is_phone.sum()}); seeds {SEEDS}")
    for n, v in VARIANTS.items():
        print(f"  {n:8s} {v['desc']}")
    print("  E5_k0    = E0 (reused, identical setup)")
    print("  E4b      " + ("enabled" if SILENCE is not None else f"SKIPPED: {SILENCE_WAV} does not exist"))
    print("  E0d      c0 diagnostic (no training)")
    print("  E6       combination of variants with gain > 0.07 (3 more runs if any)")
    print(f"total trainings: up to {n_runs} (1 sanity + {len(VARIANTS)}x{len(SEEDS)} + E6 {len(SEEDS)}); "
          f"a few seconds to ~1 min each", flush=True)

    # --- E0 sanity: notebook split (seed 42), all 77 board clips as test ---
    print("\n=== E0 sanity check (notebook protocol, seed 42, test = all board clips) ===")
    F0 = features_all({})
    trv = np.where(is_phone)[0]
    tr, va = train_test_split(trv, test_size=0.15, stratify=y_all[trv], random_state=42)
    mean = F0[tr].mean(axis=(0, 1), keepdims=True); std = F0[tr].std(axis=(0, 1), keepdims=True) + 1e-6
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    random.seed(42); np.random.seed(42); tf.random.set_seed(42)
    m = build_model((99, 13, 1), len(CLASSES))
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    m.fit(prep(F0[tr]), y_all[tr], validation_data=(prep(F0[va]), y_all[va]), epochs=EPOCHS,
          batch_size=BATCH_SIZE, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)])
    bi = np.where(is_board)[0]
    sanity = metrics(y_all[bi], m.predict(prep(F0[bi]), verbose=0).argmax(axis=1))
    keras.backend.clear_session()
    print(f"sanity: accuracy on {len(bi)} board clips = {sanity['acc']:.3f}, balanced = {sanity['bal']:.3f} "
          f"(expected accuracy ~0.39, as in notebook block 9)", flush=True)

    # --- E0d: c0 diagnostic ---
    print("\n=== E0d: c0 diagnostic ===")
    c0 = F0[:, :, 0].mean(axis=1)
    d_rows = []
    for sp in PHONE + [BOARD]:
        s = c0[speaker == sp]
        d_rows.append({"group": sp, "n": len(s), "c0_mean": s.mean(), "c0_std_between_clips": s.std(ddof=1)})
    for w in CLASSES:
        s = c0[is_board & (df["label"].values == w)]
        d_rows.append({"group": f"{BOARD}/{w}", "n": len(s), "c0_mean": s.mean(), "c0_std_between_clips": s.std(ddof=1)})
    d0 = pd.DataFrame(d_rows)
    print(d0.round(2).to_string(index=False), flush=True)

    # --- main runs, one at a time ---
    print("\n=== RUNS ===")
    t0 = time.time()
    for name in VARIANTS:
        for s in SEEDS:
            go(name, s)
    # E5 k=0 is E0
    for s in SEEDS:
        results[("E5_k0", s)] = results[("E0", s)]

    # --- E6: combine variants that beat E0 by more than the noise threshold ---
    base = agg("E0")[0]
    gains = {n: agg(n)[0] - base for n in ["E1", "E2a", "E2b", "E3", "E4"] + (["E4b"] if "E4b" in VARIANTS else [])}
    winners = [n for n, g in gains.items() if g > NOISE_THR]
    # E2a and E2b are two ways to do the same thing: keep only the better one
    if "E2a" in winners and "E2b" in winners:
        winners.remove("E2a" if gains["E2a"] < gains["E2b"] else "E2b")
    # E4 and E4b are two noise sources of the same augmentation: keep the better one
    if "E4" in winners and "E4b" in winners:
        winners.remove("E4" if gains["E4"] < gains["E4b"] else "E4b")
    print(f"\n=== E6 === gains vs E0: { {n: round(g, 3) for n, g in gains.items()} }; winners: {winners}")
    e6_uses_board = False
    if winners:
        cfg, kw = {}, {}
        for n in winners:
            cfg.update(VARIANTS[n]["cfg"]); kw.update(VARIANTS[n]["kw"])
        e6_uses_board = "use_board_k" in kw
        VARIANTS["E6"] = dict(desc="combination: " + " + ".join(winners), cfg=cfg, kw=kw, uses_board=e6_uses_board)
        for s in SEEDS:
            go("E6", s)
    else:
        print("E6 skipped: no variant improved balanced accuracy by more than 0.07.")
    print(f"\nall runs done in {(time.time()-t0)/60:.1f} min", flush=True)

    # --- tables ---
    order = list(VARIANTS)
    csv_rows = []
    for n in order:
        v = VARIANTS[n]
        for s in SEEDS:
            r = results[(n, s)]
            for split in ["A_test", "all77"]:
                if split == "all77" and v.get("uses_board"):
                    continue
                m_ = r[split]
                row = {"variant": n, "seed": s, "split": split, "n_test": int(m_["cm"].sum()),
                       "balanced_acc": m_["bal"], "accuracy": m_["acc"]}
                row.update({f"recall_{c}": m_["recall"][i] for i, c in enumerate(CLASSES)})
                csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(HERE / "board_experiments_results.csv", index=False)
    d0.to_csv(HERE / "board_experiments_c0.csv", index=False)

    def verdict(n):
        if n == "E0":
            return "reference"
        g = agg(n)[0] - base
        if g > NOISE_THR:
            return f"improves (+{g:.3f} balanced accuracy vs E0)"
        if g < -NOISE_THR:
            return f"worsens ({g:+.3f} balanced accuracy vs E0)"
        return f"within noise ({g:+.3f} balanced accuracy vs E0, threshold 0.07)"

    L = []
    L.append("# Board experiments: results\n")
    L.append("Generated by `model/board_experiments.py`. Train: franc + olya + vova (+ board clips where stated). "
             "Test: A_test = a stratified-by-word 50 % half of the 77 `anna_board` clips (random_state = seed), "
             "same split for every variant. Seeds 1, 2, 3; mean ± sample std (ddof=1) over seeds. "
             "Differences below 0.07 are treated as noise.\n")
    L.append(f"Sanity check E0 (notebook split, seed 42, all 77 board clips): accuracy {sanity['acc']:.3f}, "
             f"balanced accuracy {sanity['bal']:.3f}.\n")
    if SILENCE is None:
        L.append(f"E4b was not run: `{SILENCE_WAV.relative_to(HERE.parent)}` does not exist.\n")
    L.append("## Main table (test = A_test, ~39 clips)\n")
    hdr = ["variant", "description", "balanced acc", "accuracy"] + [f"recall {c}" for c in CLASSES] + \
          ["balanced acc, all 77 clips", "verdict vs E0"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for n in order + ["E5_k0"]:
        v = VARIANTS.get(n, {"desc": "= E0 (k=0)"})
        b = agg(n)
        a = agg(n, key="acc")
        rec = []
        for i in range(len(CLASSES)):
            vals = [results[(n, s)]["A_test"]["recall"][i] for s in SEEDS]
            rec.append(f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}")
        if v.get("uses_board") or n in ("E5_k0",) and False:
            full = "n/a (uses board clips)"
        elif n == "E5_k0":
            full = "—"
        else:
            f = agg(n, "all77")
            full = f"{f[0]:.3f} ± {f[1]:.3f}"
        L.append(f"| {n} | {v['desc']} | {b[0]:.3f} ± {b[1]:.3f} | {a[0]:.3f} ± {a[1]:.3f} | " +
                 " | ".join(rec) + f" | {full} | {verdict(n) if n != 'E5_k0' else '= E0'} |")
    L.append("\nChance for balanced accuracy with 4 classes is 0.25. 'Always slack' gives accuracy about 0.42 "
             "and balanced accuracy 0.25.\n")

    L.append("## E5: balanced accuracy vs number of board clips in training (test = A_test)\n")
    L.append("| k board clips | balanced acc | accuracy |")
    L.append("|---|---|---|")
    for k in E5_KS:
        n = f"E5_k{k}"
        b, a = agg(n), agg(n, key="acc")
        L.append(f"| {k} | {b[0]:.3f} ± {b[1]:.3f} | {a[0]:.3f} ± {a[1]:.3f} |")
    e3b = agg("E3")
    L.append(f"| all A_train (E3, ~{results[('E3', 1)]['n_board_in_train'] + 0} after val split) | "
             f"{e3b[0]:.3f} ± {e3b[1]:.3f} | {agg('E3', key='acc')[0]:.3f} ± {agg('E3', key='acc')[1]:.3f} |")
    L.append("\nNote: k clips are drawn from A_train (before the 15 % val split, so slightly fewer reach the train part).\n")

    L.append("## E0d: c0 (mean over frames of MFCC coefficient 0)\n")
    L.append("| group | n clips | c0 mean | c0 std between clips |")
    L.append("|---|---|---|---|")
    for _, r in d0.iterrows():
        L.append(f"| {r['group']} | {r['n']} | {r['c0_mean']:.2f} | {r['c0_std_between_clips']:.2f} |")
    L.append("")

    L.append("## Ranking (by balanced accuracy on A_test, mean over 3 seeds)\n")
    rk = sorted(order, key=lambda n: -agg(n)[0])
    for i, n in enumerate(rk, 1):
        b = agg(n)
        L.append(f"{i}. {n} ({VARIANTS[n]['desc']}): {b[0]:.3f} ± {b[1]:.3f}"
                 + ("  [uses board clips in training]" if VARIANTS[n].get("uses_board") else ""))
    L.append("\n## One line per variant\n")
    for n in order[1:]:
        L.append(f"- {n}: {verdict(n)}")
    if "E6" not in VARIANTS:
        L.append("- E6: skipped, no variant improved balanced accuracy by more than 0.07.")
    L.append("")

    # --- plots ---
    names = order
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(names, [agg(n)[0] for n in names], yerr=[agg(n)[1] for n in names], capsize=3,
           color=["#555" if n == "E0" else ("#c60" if VARIANTS[n].get("uses_board") else "#27a") for n in names])
    ax.axhline(0.25, ls=":", c="gray"); ax.set_ylabel("balanced accuracy (A_test)")
    ax.set_title("Variants, mean ± std over 3 seeds (orange = uses board clips in training)")
    plt.xticks(rotation=45); plt.tight_layout(); plt.savefig(PLOT_DIR / "variants_bal_acc.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ks = E5_KS
    ax.errorbar(ks, [agg(f"E5_k{k}")[0] for k in ks], yerr=[agg(f"E5_k{k}")[1] for k in ks], marker="o", capsize=3)
    ax.axhline(0.25, ls=":", c="gray"); ax.set_xlabel("board clips in training"); ax.set_ylabel("balanced accuracy (A_test)")
    ax.set_title("E5: learning curve"); plt.tight_layout(); plt.savefig(PLOT_DIR / "e5_curve.png", dpi=130); plt.close()

    cms = [n for n in ["E0", rk[0]] if True]
    cms = list(dict.fromkeys(cms))
    fig, axs = plt.subplots(1, len(cms), figsize=(4.5 * len(cms), 4), squeeze=False)
    for ax, n in zip(axs[0], cms):
        cm = sum(results[(n, s)]["A_test"]["cm"] for s in SEEDS)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES, rotation=45); ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        ax.set_title(f"{n}: confusion (A_test, sum over seeds)"); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    plt.tight_layout(); plt.savefig(PLOT_DIR / "confusion_E0_and_best.png", dpi=130); plt.close()

    L.append("## Confusion matrices (A_test, summed over 3 seeds; rows = true, columns = predicted)\n")
    for n in order:
        cm = sum(results[(n, s)]["A_test"]["cm"] for s in SEEDS)
        L.append(f"**{n}**\n")
        L.append("| true \\ pred | " + " | ".join(CLASSES) + " |")
        L.append("|---|" + "---|" * len(CLASSES))
        for i, c in enumerate(CLASSES):
            L.append(f"| {c} | " + " | ".join(str(x) for x in cm[i]) + " |")
        L.append("")
    L.append("Plots: `board_experiments_plots/variants_bal_acc.png`, `e5_curve.png`, `confusion_E0_and_best.png`.\n")
    (HERE / "board_experiments_results.md").write_text("\n".join(L))
    print("\nwritten: board_experiments_results.md/.csv, plots")
