# %% [markdown]
# Round 6: augmentations, high-pass filter and fine-tuning on top of M1 / F1 (log-mel 32 + CMVN), leave-one-speaker-out.
# Usage (from the project root, project venv):
#   .venv/bin/python -u model/board_experiments_round6.py smoke     # B0 and A1, seed 1, fold ksenia (writes to a scratch csv)
#   .venv/bin/python -u model/board_experiments_round6.py full      # all variants; resumable: finished runs in the csv are skipped
#   .venv/bin/python -u model/board_experiments_round6.py export    # int8 vs float for the best variant
#   .venv/bin/python -u model/board_experiments_round6.py report    # writes board_experiments_round6.md from the csv
# Every training run appends one row to model/board_experiments_round6.csv.
# Rules: augmentations touch only training clips (never validation/test); noise for mixing comes only from tags room, talk, tv;
# the held-out voice is never used for training, validation, augmentation or fine-tuning.

# %%
import json
import random
import sys
import time
import wave

import numpy as np
import pandas as pd
import scipy.signal
import librosa
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import board_experiments as bm      # module level only loads the phone + anna_board data

HERE = bm.HERE
ROOT = HERE.parent
CSV = HERE / "board_experiments_round6.csv"
MD = HERE / "board_experiments_round6.md"
CLASSES = ["telegram", "elly", "slack", "focus", "noise"]
C2I = {c: i for i, c in enumerate(CLASSES)}
SR, NS = bm.SAMPLE_RATE, bm.N_SAMPLES
SEEDS = [1, 2, 3]
FOLDS = ["anna", "ksenia", "dani", "diana"]
EPOCHS = 200
FEAT = {"feat": "logmel", "cmvn": True}
SHIFTS_MS = [-400, -250, 0, 250, 400]
THRS = [0.7, 0.9]
UNSEEN_TAGS = ["keys", "knocks", "music", "moves", "voice_other"]
MIX_TAGS = ("room", "talk", "tv")                    # the only noise used for mixing (augmentation A2)
K_COPIES = 2                                         # augmented copies per training word clip (generated once per run, fixed seed)
SOS_HP = scipy.signal.butter(2, 100, btype="highpass", fs=SR, output="sos")     # A4: one biquad, causal


# %% data: one pool of clips (audio, label, source, tag)
def load_dir(root):
    wavs = sorted(p for p in root.rglob("*.wav") if not any(part.startswith("_") for part in p.parts))
    d = pd.DataFrame([r for p in wavs if (r := bm.parse_name(p))], columns=["path", "label", "speaker", "mode"])
    d = d[d["label"].isin(CLASSES)].reset_index(drop=True)
    return d, np.stack([bm.load_clip(p) for p in d["path"]])


T_df, T_a = load_dir(HERE / "data_tts")
N_df, N_a = load_dir(HERE / "data_noise")
A_new_df, A_new_a = load_dir(HERE / "data_test_final" / "anna_board")
live_a, live_y = {}, {}
live_a["anna"] = np.concatenate([bm.AUDIO[bm.is_board], A_new_a])     # A_old (77) + A_new (59), as in round 5
live_y["anna"] = np.concatenate([bm.y_all[bm.is_board], A_new_df["label"].map(C2I).values])
for v, folder in [("ksenia", HERE / "data_test_final" / "ksenia_board"), ("dani", HERE / "data_board_train" / "dani_board"),
                  ("diana", HERE / "data_board_train" / "diana_board")]:
    d, a = load_dir(folder); live_a[v], live_y[v] = a, d["label"].map(C2I).values
noise_tag = N_df["path"].map(lambda p: p.stem.split(".")[2]).values

# pool order: P, T, noise (all tags, sorted by path), anna, ksenia, dani, diana
parts = [("P", bm.AUDIO[bm.is_phone], bm.y_all[bm.is_phone], ""), ("T", T_a, T_df["label"].map(C2I).values, "")]
parts.append(("N", N_a, np.full(len(N_a), C2I["noise"]), None))
for v in FOLDS:
    parts.append((v, live_a[v], live_y[v], ""))
AUD = np.concatenate([p[1] for p in parts])
Y = np.concatenate([p[2] for p in parts]).astype(np.int64)
SRC = np.concatenate([[p[0]] * len(p[1]) for p in parts])
TAG = np.concatenate([noise_tag if p[0] == "N" else np.array([""] * len(p[1])) for p in parts])
ISWORD = Y < 4
print("pool:", {s: int((SRC == s).sum()) for s in ["P", "T", "N"] + FOLDS}, "| noise tags:", sorted(set(noise_tag)), flush=True)
missing = [t for t in ["room", "talk", "tv", *UNSEEN_TAGS] if t not in set(noise_tag)]
assert not missing, f"missing noise tags: {missing}"

# long recording for false triggers (first 2 s dropped: press-record thump, as in tools/chop_noise.py)
with wave.open(str(ROOT / "EXS audio noise" / "daily.wav")) as w:
    assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
    DAILY = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)[2 * SR:] / 32768.0
DAILY_MIN = len(DAILY) / SR / 60
DAILY_STARTS = np.arange(0, len(DAILY) - NS + 1, SR // 4)
print(f"daily.wav: {len(DAILY)/SR:.0f} s after dropping 2 s, {len(DAILY_STARTS)} windows", flush=True)


# %% features (with optional causal 2nd-order high-pass before log-mel) and caches
def hp_filter(a):
    return scipy.signal.sosfilt(SOS_HP, a.astype(np.float64)).astype(np.float32)      # zero initial state, per 1 s clip


def feat(audio, hp):
    if len(audio) == 0:
        return np.zeros((0, 99, 32), np.float32)
    if hp:
        audio = np.stack([hp_filter(a) for a in audio])
    return bm.features(audio, FEAT)


_cache = {}


def pool_feats(hp):
    if ("pool", hp) not in _cache:
        _cache[("pool", hp)] = feat(AUD, hp)
    return _cache[("pool", hp)]


def daily_feats(hp):
    if ("daily", hp) not in _cache:
        _cache[("daily", hp)] = feat(np.stack([DAILY[s:s + NS] for s in DAILY_STARTS]), hp)
    return _cache[("daily", hp)]


# %% augmentations (training only)
def floor_fill(y, n, rng=None):
    """n samples of 'floor noise': the quietest 100 ms of the clip, tiled."""
    seg = 1600
    e = np.convolve(y.astype(np.float64) ** 2, np.ones(seg) / seg, mode="valid")[::160]
    s = int(np.argmin(e)) * 160
    return np.resize(y[s:s + seg], n).astype(np.float32)


def shift_clip(y, n_shift):
    """n_shift > 0 moves the content later (empty start), < 0 earlier; the empty part is filled with floor noise, not zeros."""
    out = floor_fill(y, len(y)) if n_shift != 0 else y.copy()
    if n_shift > 0:
        out[n_shift:] = y[:len(y) - n_shift]
    elif n_shift < 0:
        out[:len(y) + n_shift] = y[-n_shift:]
    return out.astype(np.float32)


def aug_clip(y, cfg, rng, noise_pool):
    if cfg.get("stretch") and rng.rand() < 0.5:                     # A3: speed/pitch +-10 % (resampling), then centre-fit to 1 s
        r = rng.uniform(0.9, 1.1)
        z = librosa.resample(y, orig_sr=SR * r, target_sr=SR)
        fill = floor_fill(y, NS)
        if len(z) >= NS:
            o = (len(z) - NS) // 2; y = z[o:o + NS]
        else:
            o = (NS - len(z)) // 2; y = fill.copy(); y[o:o + len(z)] = z
    if cfg.get("shift"):                                            # A1: uniform +-250 ms
        y = shift_clip(y, int(rng.uniform(-0.25, 0.25) * SR))
    if cfg.get("mix") and rng.rand() < 0.5:                         # A2: real board noise (room/talk/tv), SNR 5-20 dB
        nz = noise_pool[rng.randint(len(noise_pool))]
        e = np.convolve(y.astype(np.float64) ** 2, np.ones(4800) / 4800, mode="valid")
        p_sig = float(e.max())                                      # signal power: loudest 300 ms of the clip
        p_noise = float(np.mean(nz.astype(np.float64) ** 2)) + 1e-12
        y = y + nz * np.sqrt(p_sig / (10 ** (rng.uniform(5, 20) / 10)) / p_noise)
    return y.astype(np.float32)


# %% model and training
def build_model():
    return keras.Sequential([
        keras.layers.Input(shape=(99, 32, 1)),
        keras.layers.Conv2D(8, (3, 3), padding="same", activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(0.25),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(5, activation="softmax"),
    ])


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def make_sets(idx, cfg, seed, rng, hp):
    """idx: pool indices of the training clips (in pool order). Stratified 15 % validation split of the ORIGINAL clips;
    augmented copies are generated only from the training part."""
    pos_tr, pos_va = train_test_split(np.arange(len(idx)), test_size=0.15, stratify=Y[idx], random_state=seed)
    tr, va = idx[pos_tr], idx[pos_va]
    F = pool_feats(hp)
    X_tr, y_tr = F[tr], Y[tr]
    if any(cfg.get(k) for k in ("shift", "mix", "stretch")):
        pool_noise = AUD[(SRC == "N") & np.isin(TAG, MIX_TAGS)]
        src = tr[ISWORD[tr]]                                        # word clips only; the noise class is not augmented
        copies = [aug_clip(AUD[i], cfg, rng, pool_noise) for i in src for _ in range(K_COPIES)]
        X_tr = np.concatenate([X_tr, feat(np.stack(copies), hp)])
        y_tr = np.concatenate([y_tr, np.repeat(Y[src], K_COPIES)])
    return X_tr, y_tr, F[va], Y[va]


def fit(model, X_tr, y_tr, X_va, y_va, mean, std, lr, epochs, patience, start_from=0):
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(5), y=y_tr)))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, start_from_epoch=start_from)
    h = model.fit(prep(X_tr), y_tr, validation_data=(prep(X_va), y_va), epochs=epochs, batch_size=bm.BATCH_SIZE,
                  callbacks=[early], class_weight=cw, verbose=0)
    return len(h.history["loss"])


_pretrained = {}


def train_model(v, fold, seed):
    """Returns (model, mean, std, n_train, epochs, ft_epochs)."""
    hp = bool(v.get("hp"))
    noise_idx = np.where((SRC == "N") & np.isin(TAG, list(v["noise"])))[0]
    others = [f for f in FOLDS if f != fold]
    base_idx = np.concatenate([np.where(SRC == "P")[0], np.where(SRC == "T")[0], noise_idx])
    live_idx = np.concatenate([np.where(SRC == f)[0] for f in others])
    rng = np.random.RandomState(seed * 100 + FOLDS.index(fold))
    seed_all(seed)
    model = build_model()
    if not v.get("ft"):
        X_tr, y_tr, X_va, y_va = make_sets(np.concatenate([base_idx, live_idx]), v, seed, rng, hp)
        mean = X_tr.mean(axis=(0, 1), keepdims=True); std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
        ep = fit(model, X_tr, y_tr, X_va, y_va, mean, std, bm.LEARNING_RATE, EPOCHS, 15)
        return model, mean, std, len(y_tr), ep, 0
    # A5: pre-train on P + T + noise (independent of the fold: cached per seed), then fine-tune on the other board voices
    key = (json.dumps({k: v.get(k) for k in ("shift", "mix", "stretch", "hp")}), tuple(sorted(v["noise"])), seed)
    if key not in _pretrained:
        r0 = np.random.RandomState(seed * 100 + 99)
        X_tr, y_tr, X_va, y_va = make_sets(base_idx, v, seed, r0, hp)
        mean = X_tr.mean(axis=(0, 1), keepdims=True); std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
        seed_all(seed); m0 = build_model()
        ep0 = fit(m0, X_tr, y_tr, X_va, y_va, mean, std, bm.LEARNING_RATE, EPOCHS, 15)
        _pretrained[key] = (m0.get_weights(), mean, std, ep0)
        keras.backend.clear_session()
    w, mean, std, ep0 = _pretrained[key]
    model = build_model(); model.set_weights(w)
    if v["ft"] == "freeze1":
        next(l for l in model.layers if isinstance(l, keras.layers.Conv2D)).trainable = False
    # fine-tune set: the other board voices + the noise clips (so the noise class is not forgotten)
    X_tr, y_tr, X_va, y_va = make_sets(np.concatenate([live_idx, noise_idx]), v, seed, rng, hp)
    ep = fit(model, X_tr, y_tr, X_va, y_va, mean, std, 0.0005, 30, 5, start_from=10)
    return model, mean, std, len(y_tr), ep0, ep


# %% evaluation
def bal_words(y, pred):
    rec = np.array([np.mean(pred[y == i] == i) for i in range(4)])
    return float(rec.mean()), rec


def trig_per_min(prob, thr, k):
    pred, conf = prob.argmax(axis=1), prob.max(axis=1)
    vote = np.where((pred < 4) & (conf >= thr), pred, -1)
    if k == 1:
        return float((vote >= 0).sum() / DAILY_MIN)
    ev, i = 0, 0
    while i < len(vote):
        j = i
        while j < len(vote) and vote[j] == vote[i]:
            j += 1
        ev += int(vote[i] >= 0 and j - i >= k); i = j
    return float(ev / DAILY_MIN)


def evaluate(model, mean, std, v, fold):
    hp = bool(v.get("hp"))
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    pred = lambda F: model.predict(prep(F), verbose=0)
    te = np.where(SRC == fold)[0]
    out = {}
    p = pred(pool_feats(hp)[te]).argmax(axis=1)
    out["bal"], rec = bal_words(Y[te], p); out["acc"] = float((p == Y[te]).mean())
    for i, c in enumerate(CLASSES[:4]):
        out[f"recall_{c}"] = float(rec[i])
    for ms in SHIFTS_MS:                                            # shift test: clip content moved by ms, floor noise fills the gap
        sh = np.stack([shift_clip(AUD[i], int(ms * SR / 1000)) for i in te])
        out[f"shift_{ms}"] = bal_words(Y[te], pred(feat(sh, hp)).argmax(axis=1))[0]
    pd_ = pred(daily_feats(hp))
    for t in THRS:
        out[f"daily_win_{t}"] = trig_per_min(pd_, t, 1); out[f"daily_run3_{t}"] = trig_per_min(pd_, t, 3)
    for tag in UNSEEN_TAGS:
        idx = np.where((SRC == "N") & (TAG == tag))[0]
        out[f"tag_{tag}"] = float((pred(pool_feats(hp)[idx]).argmax(axis=1) != C2I["noise"]).mean())
    return out


def run(name, v, fold, seed, csv_path):
    t = time.time()
    model, mean, std, n_train, ep, ep_ft = train_model(v, fold, seed)
    row = {"variant": name, "fold": fold, "seed": seed, "n_train": n_train, "epochs": ep, "ft_epochs": ep_ft}
    row.update(evaluate(model, mean, std, v, fold))
    row["seconds"] = round(time.time() - t, 1)
    keras.backend.clear_session()
    pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
    print(f"  {name:5s} fold={fold:6s} seed={seed} bal={row['bal']:.3f} shifts={[round(row[f'shift_{m}'], 2) for m in SHIFTS_MS]} "
          f"daily run3@0.7={row['daily_run3_0.7']:.1f}/min epochs={ep}+{ep_ft} ({row['seconds']:.0f}s)", flush=True)
    return row


# %% variants
N_R5 = {"room", "talk", "keys", "music"}                 # noise tags of round 5 (reproduction check B0r only)
N_NEW = set(MIX_TAGS)                                    # round 6 rules: only room, talk, tv in training
V = {
    "B0r": dict(noise=N_R5),
    "B0": dict(noise=N_NEW),
    "A1": dict(noise=N_NEW, shift=True),
    "A2": dict(noise=N_NEW, mix=True),
    "A3": dict(noise=N_NEW, stretch=True),
    "A4": dict(noise=N_NEW, hp=True),
    "A5a": dict(noise=N_NEW, ft="all"),
    "A5b": dict(noise=N_NEW, ft="freeze1"),
    "C1": dict(noise=N_NEW, shift=True, mix=True),
    "C2": dict(noise=N_NEW, shift=True, mix=True, stretch=True),
}


def done(name, fold, seed):
    if not CSV.exists():
        return False
    d = pd.read_csv(CSV)
    return bool(((d.variant == name) & (d.fold == fold) & (d.seed == seed)).any())


def mean_bal(name):
    d = pd.read_csv(CSV); d = d[d.variant == name]
    return float(d.groupby("seed").bal.mean().mean())


def run_variant(name):
    for fold in FOLDS:
        for seed in SEEDS:
            if not done(name, fold, seed):
                run(name, V[name], fold, seed, CSV)


# %% export check for the best variant: float vs int8 and size (seed 1, every fold)
COMBOS = HERE / "board_experiments_round6_combos.json"
EXPORT_JSON = HERE / "board_experiments_round6_export.json"


def variant_cfg(name):
    if name in V:
        return V[name]
    c = json.load(open(COMBOS))[f"{name}_cfg"]
    c["noise"] = set(c["noise"]); return c


def best_variant():
    d = pd.read_csv(CSV)
    cands = [n for n in d.variant.unique() if n != "B0r"]
    return max(cands, key=lambda n: float(d[d.variant == n].groupby("seed").bal.mean().mean()))


def export_best():
    name = best_variant(); v = variant_cfg(name); hp = bool(v.get("hp"))
    res = []
    for fold in FOLDS:
        model, mean, std, n_train, _, _ = train_model(v, fold, 1)
        prep = lambda a: ((a - mean) / std)[..., np.newaxis].astype(np.float32)
        te = np.where(SRC == fold)[0]
        F = pool_feats(hp)
        bal_f = bal_words(Y[te], model.predict(prep(F[te]), verbose=0).argmax(axis=1))[0]
        rep_idx = np.random.RandomState(0).choice(np.where(~np.isin(SRC, [fold]))[0], 200, replace=False)
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([prep(F[i:i + 1])[0:1]] for i in rep_idx)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
        blob = conv.convert()
        it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors()
        i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
        (si, zi), (so, zo) = i_d["quantization"], o_d["quantization"]
        pred = []
        for x in prep(F[te]):
            q = np.clip(np.round(x[None] / si + zi), -128, 127).astype(np.int8)
            it.set_tensor(i_d["index"], q); it.invoke(); pred.append(int(it.get_tensor(o_d["index"])[0].argmax()))
        bal_q = bal_words(Y[te], np.array(pred))[0]
        res.append({"fold": fold, "float_bal": bal_f, "int8_bal": bal_q, "tflite_kb": len(blob) / 1024})
        print(f"  export {name} fold={fold}: float {bal_f:.3f} int8 {bal_q:.3f} size {len(blob)/1024:.2f} KB", flush=True)
        keras.backend.clear_session()
    json.dump({"variant": name, "folds": res}, open(EXPORT_JSON, "w"), indent=1)


# %% report
def write_report():
    d = pd.read_csv(CSV)
    order = [n for n in ["B0r", "B0", "A1", "A2", "A3", "A4", "A5a", "A5b", "C1", "C2", "C3", "C4"] if n in set(d.variant)]
    combos = json.load(open(COMBOS)) if COMBOS.exists() else {}
    fmt = lambda a: f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}"
    per_seed = lambda n, col: d[d.variant == n].groupby("seed")[col].mean().values          # mean over folds, one value per seed
    base_m, base_s = per_seed("B0", "bal").mean(), per_seed("B0", "bal").std(ddof=1)

    def verdict(n):
        a = per_seed(n, "bal"); diff = a.mean() - base_m; thr = max(a.std(ddof=1), base_s)
        # with 3 seeds the seed std alone is a weak yardstick (B0 has std 0.012), so the 0.07 threshold of earlier rounds is also required
        if abs(diff) < max(thr, 0.07):
            return f"within noise ({diff:+.3f})"
        return f"better ({diff:+.3f})" if diff > 0 else f"worse ({diff:+.3f})"

    desc = {"B0r": "round-5 protocol (noise tags room, talk, keys, music): reproduction check",
            "B0": "baseline, round-6 rules (noise tags room, talk, tv)", "A1": "time shift +-250 ms, floor-noise fill",
            "A2": "mix real board noise (room/talk/tv), SNR 5-20 dB, p=0.5", "A3": "speed/pitch +-10 %, p=0.5",
            "A4": "causal 2nd-order high-pass 100 Hz before log-mel (train and test)",
            "A5a": "fine-tune all layers (lr 0.0005, <= 30 epochs)", "A5b": "fine-tune, first Conv frozen",
            "C1": "A1 + A2", "C2": "A1 + A2 + A3", "C3": f"{combos.get('C3', '?')}", "C4": f"{combos.get('C4', '?')}"}
    n_runs = len(d)
    L = ["# Board experiments: round 6 (augmentations, high-pass filter, fine-tuning)", "",
         "Generated by `model/board_experiments_round6.py report` from `board_experiments_round6.csv` "
         f"({n_runs} training runs: variant x 4 folds x 3 seeds). Base: M1 (Conv 8-16, 5 classes), features F1 (log-mel 32 + per-clip CMVN), "
         "class_weight='balanced', EarlyStopping(val_loss, patience 15), up to 200 epochs, leave-one-speaker-out over anna / ksenia / dani / diana. "
         "Balanced accuracy over the 4 words (predicting noise on a word is an error). "
         "'mean ± std': the mean over the 4 folds is taken per seed, then mean and sample std over seeds 1-3. "
         "A difference to B0 is called 'within noise' when it is smaller than the larger of the two seed stds (B0 and the variant) **or** smaller than 0.07 (the threshold used in earlier rounds).", "",
         "Data notes: `model/data_review/anna_old_suspect` does not exist (only an empty `anna_old_suspect_rejected`), so A_old was used as in round 5 (not cleaned). "
         "Training noise class uses only tags room, talk, tv (B0r: room, talk, keys, music, as round 5, only for the reproduction check). "
         "Tags keys, knocks, music, moves, voice_other and `daily.wav` are never in training for B0 and all A/C variants. "
         "Augmentation: K=2 augmented copies per training word clip, generated once per run with a fixed seed; the noise class is not augmented; "
         "validation (stratified 15 % of the original training clips) and test are not augmented. "
         "A5 (fine-tuning) pre-trains on P + T + noise, then fine-tunes on the three other board voices **plus the noise clips** (so the noise class is not forgotten), "
         "lr 0.0005, up to 30 epochs, early stopping patience 5 from epoch 10.", "",
         "Reproduction check: round 5 M1 mean was 0.656. B0r here: " + (f"{per_seed('B0r', 'bal').mean():.3f}" if "B0r" in order else "n/a") + ".", "",
         "## Table 1: all variants (balanced accuracy, mean over folds)", "",
         "| variant | description | balanced acc | vs B0 |", "|---|---|---|---|"]
    for n in order:
        L.append(f"| {n} | {desc[n]} | {fmt(per_seed(n, 'bal'))} | {'reference' if n == 'B0' else ('-' if n == 'B0r' else verdict(n))} |")
    L += ["", "## Table 2: per held-out person (balanced accuracy, mean ± std over seeds)", "",
          "| variant | " + " | ".join(FOLDS) + " |", "|---|" + "---|" * len(FOLDS)]
    for n in order:
        L.append(f"| {n} | " + " | ".join(fmt(d[(d.variant == n) & (d.fold == f)].sort_values("seed").bal.values) for f in FOLDS) + " |")
    L += ["", "## Table 3: shift test (held-out clips shifted in time, gap filled with floor noise; balanced accuracy, mean over folds, ± std over seeds)", "",
          "| variant | " + " | ".join(f"{m:+d} ms" for m in SHIFTS_MS) + " |", "|---|" + "---|" * len(SHIFTS_MS)]
    for n in order:
        L.append(f"| {n} | " + " | ".join(fmt(per_seed(n, f"shift_{m}")) for m in SHIFTS_MS) + " |")
    L += ["", f"## Table 4: false triggers (mean over folds, ± std over seeds)", "",
          f"`daily.wav`: {600} s file, first 2 s dropped = {len(DAILY)/SR:.0f} s ({DAILY_MIN:.2f} min), {len(DAILY_STARTS)} windows of 1 s, hop 250 ms. "
          "Every trigger is counted as false, assuming the recording contains no spoken commands (not verified). "
          "'window' = every window with a command at confidence >= thr; 'run3' = a run of >= 3 consecutive windows with the same command at confidence >= thr counts once. "
          f"One run3 event in this file = {1/DAILY_MIN:.2f} per minute.", "",
          "| variant | window >= 0.7 | run3 >= 0.7 | window >= 0.9 | run3 >= 0.9 |", "|---|---|---|---|---|"]
    for n in order:
        L.append(f"| {n} | " + " | ".join(fmt(per_seed(n, c)) for c in ["daily_win_0.7", "daily_run3_0.7", "daily_win_0.9", "daily_run3_0.9"]) + " |")
    L += ["", "Share of clips of a never-trained noise tag whose argmax is not `noise` (lower is better; B0r trained on keys and music, so those two columns are not 'unseen' for B0r):", "",
          "| variant | " + " | ".join(UNSEEN_TAGS) + " |", "|---|" + "---|" * len(UNSEEN_TAGS)]
    for n in order:
        L.append(f"| {n} | " + " | ".join(fmt(per_seed(n, f"tag_{t}")) for t in UNSEEN_TAGS) + " |")
    if EXPORT_JSON.exists():
        e = json.load(open(EXPORT_JSON))
        L += ["", f"## Table 5: float vs int8 for the best variant ({e['variant']}), seed 1", "",
              "| fold | float balanced acc | int8 balanced acc | int8 .tflite size, KB |", "|---|---|---|---|"]
        L += [f"| {r['fold']} | {r['float_bal']:.3f} | {r['int8_bal']:.3f} | {r['tflite_kb']:.2f} |" for r in e["folds"]]
        L.append(f"| mean | {np.mean([r['float_bal'] for r in e['folds']]):.3f} | {np.mean([r['int8_bal'] for r in e['folds']]):.3f} | {np.mean([r['tflite_kb'] for r in e['folds']]):.2f} |")
    L += ["", "## High-pass filter coefficients (A4 / C3 / C4), for the firmware", "",
          "Butterworth, order 2, high-pass, fc = 100 Hz, fs = 16 kHz, one biquad (`scipy.signal.butter(2, 100, 'highpass', fs=16000, output='sos')`): "
          f"b0 = {SOS_HP[0, 0]:.10g}, b1 = {SOS_HP[0, 1]:.10g}, b2 = {SOS_HP[0, 2]:.10g}, a0 = 1, a1 = {SOS_HP[0, 4]:.10g}, a2 = {SOS_HP[0, 5]:.10g}. "
          "Transposed direct form II: `y = b0*x + z1; z1 = b1*x - a1*y + z2; z2 = b2*x - a2*y`, state starts at 0 for each 1 s clip in these experiments "
          "(a continuously running filter differs only in the first milliseconds). It is applied to the samples scaled to [-1, 1) before the log-mel step; "
          "the 192-sample zero padding is added after filtering. This is a causal filter (`sosfilt`), not the zero-phase `sosfiltfilt` used in round 1 (E2b).", ""]
    (HERE / "board_experiments_round6.md").write_text("\n".join(L))
    print("written", MD)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smoke":
        scratch = ROOT / "round6_smoke.csv"
        for name in ["B0", "A1"]:
            run(name, V[name], "ksenia", 1, scratch)
    elif mode == "full":
        for name in ["B0r", "B0"]:
            run_variant(name)
        r = mean_bal("B0r")
        print(f"\nREPRODUCTION CHECK: B0r mean balanced accuracy {r:.3f} vs round 5 M1 0.656 (limit 0.03)", flush=True)
        if abs(r - 0.656) > 0.03:
            sys.exit(f"STOP: B0r differs from 0.656 by more than 0.03 ({r:.3f}); not continuing, see the report to the user.")
        for name in ["A1", "A2", "A3", "A4", "A5a", "A5b", "C1", "C2"]:
            run_variant(name)
        best12 = max(["C1", "C2"], key=mean_bal)
        V["C3"] = dict(V[best12], hp=True); print("C3 = ", best12, "+ A4", flush=True)
        run_variant("C3")
        best_c = max(["C1", "C2", "C3"], key=mean_bal)
        best_ft = max(["A5a", "A5b"], key=mean_bal)
        V["C4"] = dict(V[best_c], ft=V[best_ft]["ft"]); print("C4 = ", best_c, "+", best_ft, flush=True)
        run_variant("C4")
        json.dump({"C3": best12 + "+A4", "C4": f"{best_c}+{best_ft}",
                   "C3_cfg": {k: sorted(x) if isinstance(x, set) else x for k, x in V["C3"].items()},
                   "C4_cfg": {k: sorted(x) if isinstance(x, set) else x for k, x in V["C4"].items()}},
                  open(HERE / "board_experiments_round6_combos.json", "w"), indent=1)
    elif mode == "export":
        export_best()
    elif mode == "report":
        write_report()
    else:
        sys.exit("usage: smoke | full | export | report")
