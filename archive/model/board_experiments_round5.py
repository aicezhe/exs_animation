# %% [markdown]
# Round 5: leave-one-speaker-out over the four live board voices (anna, ksenia, dani, diana), 5 classes.
# Run:  .venv/bin/python model/board_experiments_round5.py
# Features: log-mel 32 + per-clip CMVN (as E9 in board_experiments.py).
# Models M1/M2/M3 (Conv 8-16 / 16-32 / 24-48), seeds 1-3, 4 folds = 36 trainings. Fixed in advance.
# The held-out voice and the noise test tag never enter training, validation or normalization.

# %%
import random
import time
import wave

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import board_experiments as bm      # module-level code only loads the phone + anna_board data

HERE = bm.HERE
ROOT = HERE.parent
CLASSES = ["telegram", "elly", "slack", "focus", "noise"]
C2I = {c: i for i, c in enumerate(CLASSES)}
SEEDS = [1, 2, 3]
EPOCHS = 200
FEAT = {"feat": "logmel", "cmvn": True}
THRS = [0.7, 0.9]
MODELS = {"M1": (8, 16), "M2": (16, 32), "M3": (24, 48)}
NOISE_TAGS_ALL = ["room", "talk", "keys", "music", "moves", "knocks", "voice_other", "tv"]
missing = []


def load_dir(root, name):
    if not root.exists():
        missing.append(name)
        return pd.DataFrame(columns=["path", "label", "speaker", "mode"]), np.zeros((0, bm.N_SAMPLES), np.float32)
    wavs = sorted(p for p in root.rglob("*.wav") if not any(part.startswith("_") for part in p.parts))
    d = pd.DataFrame([r for p in wavs if (r := bm.parse_name(p))], columns=["path", "label", "speaker", "mode"])
    d = d[d["label"].isin(CLASSES)].reset_index(drop=True)
    return d, np.stack([bm.load_clip(p) for p in d["path"]])


# %% data
T_df, T_a = load_dir(HERE / "data_tts", "data_tts")
N_df, N_a = load_dir(HERE / "data_noise", "data_noise")
tags = N_df["path"].map(lambda p: p.stem.split(".")[2]).values
present_tags = sorted(set(tags))
missing += [f"noise tag `{t}`" for t in NOISE_TAGS_ALL if t not in present_tags]
TEST_TAG = "knocks" if "knocks" in present_tags else "moves"
nt_mask = tags == TEST_TAG
print("noise tags present:", present_tags, "| false-trigger test tag:", TEST_TAG, flush=True)

live = {}   # voice -> (audio, labels)
a_main = bm.AUDIO[bm.is_board], bm.y_all[bm.is_board]
d1, a1 = load_dir(HERE / "data_test_final" / "anna_board", "data_test_final/anna_board")
live["anna"] = (np.concatenate([a_main[0], a1]), np.concatenate([a_main[1], d1["label"].map(C2I).values]))
for voice, folder in [("ksenia", HERE / "data_test_final" / "ksenia_board"),
                      ("dani", HERE / "data_board_train" / "dani_board"),
                      ("diana", HERE / "data_board_train" / "diana_board")]:
    d, a = load_dir(folder, str(folder.relative_to(HERE)))
    if len(d):
        live[voice] = (a, d["label"].map(C2I).values)
print({k: len(v[1]) for k, v in live.items()}, "| missing:", missing, flush=True)

base = {"P": (bm.AUDIO[bm.is_phone], bm.y_all[bm.is_phone]),
        "T": (T_a, T_df["label"].map(C2I).values),
        "N": (N_a[~nt_mask], np.full((~nt_mask).sum(), C2I["noise"]))}
feat = lambda a: bm.features(a, FEAT) if len(a) else np.zeros((0, 99, 32), np.float32)
F_base = {k: feat(a) for k, (a, _) in base.items()}
F_live = {k: feat(a) for k, (a, _) in live.items()}
F_nt = feat(N_a[nt_mask])

# long recording of the test tag (sliding windows). First 2 s dropped (press-record thump), as in tools/chop_noise.py.
LONG = ROOT / "EXS audio noise" / f"{TEST_TAG}.wav"
F_long, long_minutes = None, None
if LONG.exists():
    with wave.open(str(LONG)) as w:
        assert w.getframerate() == bm.SAMPLE_RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
        sig = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    sig = sig[2 * bm.SAMPLE_RATE:]
    starts = np.arange(0, len(sig) - bm.N_SAMPLES + 1, bm.SAMPLE_RATE // 4)
    F_long = feat(np.stack([sig[s:s + bm.N_SAMPLES] for s in starts]))
    long_minutes = len(sig) / bm.SAMPLE_RATE / 60
    print(f"long file: {len(starts)} windows, {long_minutes*60:.0f} s", flush=True)
else:
    missing.append(f"EXS audio noise/{TEST_TAG}.wav")


# %% models
def build(filters, n_classes=5, shape=(99, 32, 1)):
    f1, f2 = filters
    return keras.Sequential([
        keras.layers.Input(shape=shape),
        keras.layers.Conv2D(f1, (3, 3), padding="same", activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Conv2D(f2, (3, 3), padding="same", activation="relu"),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(0.25),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(n_classes, activation="softmax"),
    ])


def macs(filters, shape=(99, 32, 1), n_classes=5):
    f1, f2 = filters
    h, w, c = shape
    m1 = h * w * 9 * c * f1                       # conv1 (same padding)
    h, w = h // 2, w // 2
    m2 = h * w * 9 * f1 * f2                      # conv2
    return m1 + m2 + f2 * n_classes               # + dense (GAP and pooling are not counted)


def int8_size_kb(model, X_rep):
    """Measured size of the int8 TFLite model (same conversion as the notebook, block 22)."""
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([X_rep[i:i + 1].astype(np.float32)] for i in range(min(200, len(X_rep))))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return len(conv.convert()) / 1024


# %% metrics
def word_metrics(y_true, prob):
    pred = prob.argmax(axis=1)
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(y_true, pred):
        cm[t, p] += 1
    recall = np.array([cm[i, i] / cm[i].sum() for i in range(4)])
    return {"bal": float(recall.mean()), "acc": float((pred == y_true).mean()), "recall": recall, "cm": cm}


def triggers_per_minute(prob, thr, k):
    """Events per minute on the long file. A window 'votes' for a command when argmax is a word and confidence >= thr.
    k=1: every voting window is an event (raw count). k=3: a run of >= 3 consecutive windows with the same word is one event."""
    pred, conf = prob.argmax(axis=1), prob.max(axis=1)
    vote = np.where((pred < 4) & (conf >= thr), pred, -1)
    if k == 1:
        return float((vote >= 0).sum() / long_minutes)
    events, i = 0, 0
    while i < len(vote):
        j = i
        while j < len(vote) and vote[j] == vote[i]:
            j += 1
        if vote[i] >= 0 and j - i >= k:
            events += 1
        i = j
    return float(events / long_minutes)


# %% one run
size_measured = {}


def run(mname, voice, seed):
    parts = [base["P"], base["T"], base["N"]] + [(live[v][0], live[v][1]) for v in live if v != voice]
    Xs = np.concatenate([F_base["P"], F_base["T"], F_base["N"]] + [F_live[v] for v in live if v != voice])
    ys = np.concatenate([p[1] for p in parts])
    tr, va = train_test_split(np.arange(len(ys)), test_size=0.15, stratify=ys, random_state=seed)
    X_tr, y_tr, X_va, y_va = Xs[tr], ys[tr], Xs[va], ys[va]
    mean = X_tr.mean(axis=(0, 1), keepdims=True); std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(5), y=y_tr)))
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    model = build(MODELS[mname])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=bm.LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    h = model.fit(prep(X_tr), y_tr, validation_data=(prep(X_va), y_va), epochs=EPOCHS,
                  batch_size=bm.BATCH_SIZE, callbacks=[early], class_weight=cw, verbose=0)
    out = {"epochs": len(h.history["loss"]), "n_train": len(tr)}
    out["words"] = word_metrics(live[voice][1], model.predict(prep(F_live[voice]), verbose=0))      # final evaluation only
    pn = model.predict(prep(F_nt), verbose=0)
    pred, conf = pn.argmax(axis=1), pn.max(axis=1)
    out["ft"] = {"argmax": float((pred < 4).mean()), **{t: float(((pred < 4) & (conf >= t)).mean()) for t in THRS}}
    out["cm_noise"] = np.bincount(pred, minlength=5)
    if F_long is not None:
        pl = model.predict(prep(F_long), verbose=0)
        out["long"] = {"win_0.7": triggers_per_minute(pl, 0.7, 1), "run3_0.7": triggers_per_minute(pl, 0.7, 3),
                       "win_0.9": triggers_per_minute(pl, 0.9, 1), "run3_0.9": triggers_per_minute(pl, 0.9, 3)}
    if mname not in size_measured:
        try:
            size_measured[mname] = int8_size_kb(model, prep(X_tr))
        except Exception as e:     # conversion problems must not stop the experiment
            size_measured[mname] = float("nan"); print("tflite conversion failed:", e)
    out["params"] = model.count_params()
    keras.backend.clear_session()
    return out


# %% main
if __name__ == "__main__":
    voices = list(live)
    print(f"PLAN: {len(MODELS)} models x {len(voices)} folds x {len(SEEDS)} seeds = {len(MODELS)*len(voices)*len(SEEDS)} trainings; "
          f"missing: {missing}", flush=True)
    res = {}
    for m in MODELS:
        for v in voices:
            for sd in SEEDS:
                t = time.time(); res[(m, v, sd)] = r = run(m, v, sd)
                print(f"  {m} fold={v} seed={sd} bal={r['words']['bal']:.3f} falseTrig(argmax)={r['ft']['argmax']:.3f} "
                      f"epochs={r['epochs']} ({time.time()-t:.0f}s)", flush=True)

    ms = lambda a: f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}"
    csv = []
    for (m, v, sd), r in res.items():
        row = {"model": m, "fold": v, "seed": sd, "balanced_acc": r["words"]["bal"], "accuracy": r["words"]["acc"],
               "epochs": r["epochs"], "n_train": r["n_train"], "params": r["params"],
               **{f"recall_{c}": r["words"]["recall"][i] for i, c in enumerate(CLASSES[:4])},
               "false_trigger_argmax": r["ft"]["argmax"], **{f"false_trigger_thr{t}": r["ft"][t] for t in THRS}}
        row.update({f"long_{k}": x for k, x in r.get("long", {}).items()})
        csv.append(row)
    pd.DataFrame(csv).to_csv(HERE / "board_experiments_round5.csv", index=False)

    # per-seed mean over folds, then mean ± std over seeds
    fold_mean = {m: [np.mean([res[(m, v, sd)]["words"]["bal"] for v in voices]) for sd in SEEDS] for m in MODELS}
    L = ["# Board experiments: round 5 (leave-one-speaker-out over board voices)", "",
         "Generated by `model/board_experiments_round5.py`. Classes: telegram, elly, slack, focus, noise. Features: log-mel 32 + CMVN. "
         "Each fold holds out one live board voice (all of its clips: not in training, validation or normalization); training = P (franc, olya, vova) "
         "+ T (data_tts) + N_train (noise clips except the test tag) + the other live voices. Up to 200 epochs, EarlyStopping(val_loss, patience 15) on a "
         "15 % stratified validation split of the training clips, class_weight='balanced', seeds 1-3, mean ± sample std over seeds. "
         "Balanced accuracy is over the 4 words; predicting noise on a word clip is an error.", "",
         "Live voices: " + ", ".join(f"{v} ({len(live[v][1])} clips)" for v in voices) + ". "
         f"Noise test tag (never in training): `{TEST_TAG}` ({int(nt_mask.sum())} clips" +
         (f"; long file {long_minutes*60:.0f} s, first 2 s dropped" if F_long is not None else "") + ").", "",
         "**Missing:** " + (", ".join(f"`{m}`" for m in missing) if missing else "none") + ".", "",
         "## Balanced accuracy per held-out voice", "",
         "| model | " + " | ".join(voices) + " | mean over folds |", "|---|" + "---|" * (len(voices) + 1)]
    for m in MODELS:
        L.append(f"| {m} (Conv {MODELS[m][0]}-{MODELS[m][1]}) | " +
                 " | ".join(ms([res[(m, v, sd)]["words"]["bal"] for sd in SEEDS]) for v in voices) + f" | {ms(fold_mean[m])} |")
    L += ["", "Per-word recall (mean over seeds):", "",
          "| model | held-out | telegram | elly | slack | focus |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        for v in voices:
            L.append(f"| {m} | {v} | " + " | ".join(f"{np.mean([res[(m, v, sd)]['words']['recall'][i] for sd in SEEDS]):.2f}" for i in range(4)) + " |")
    L += ["", f"## False triggers on `{TEST_TAG}` noise clips (share classified as a command; mean over folds, then ± std over seeds)", "",
          "| model | argmax | conf >= 0.7 | conf >= 0.9 |", "|---|---|---|---|"]
    for m in MODELS:
        f = lambda k: ms([np.mean([res[(m, v, sd)]["ft"][k] for v in voices]) for sd in SEEDS])
        L.append(f"| {m} | {f('argmax')} | {f(0.7)} | {f(0.9)} |")
    if F_long is not None:
        L += ["", f"## Triggers per minute on the long `{TEST_TAG}` recording ({long_minutes*60:.0f} s after dropping the first 2 s, "
              f"{len(F_long)} windows of 1 s, hop 0.25 s; mean over folds, ± std over seeds)", "",
              "Single window: every window with a command at confidence >= thr counts (overlapping windows can count one sound several times). "
              "Three-window rule: a run of >= 3 consecutive windows with the same command at confidence >= thr counts once. "
              "The file is short, so one event = %.1f per minute." % (1 / long_minutes), "",
              "| model | single window, >= 0.7 | 3-window rule, >= 0.7 | single window, >= 0.9 | 3-window rule, >= 0.9 |", "|---|---|---|---|---|"]
        for m in MODELS:
            f = lambda k: ms([np.mean([res[(m, v, sd)]["long"][k] for v in voices]) for sd in SEEDS])
            L.append(f"| {m} | {f('win_0.7')} | {f('run3_0.7')} | {f('win_0.9')} | {f('run3_0.9')} |")
    L += ["", "## Model size", "",
          "MACs: conv layers + dense, input 99x32; pooling and GAP not counted. Measured int8 size: TFLite conversion as in the notebook "
          "(block 22) of one trained model per architecture, includes flatbuffer overhead. Weight-only estimate = weights (1 byte) + biases (4 bytes).", "",
          "| model | parameters | weight-only int8 estimate, KB | measured int8 .tflite, KB | MACs |", "|---|---|---|---|---|"]
    for m, flt in MODELS.items():
        mdl = build(flt)
        nb = sum(int(np.prod(w.shape)) for w in mdl.weights if len(w.shape) == 1)
        L.append(f"| {m} | {mdl.count_params()} | {(mdl.count_params() - nb + 4 * nb) / 1024:.1f} | {size_measured[m]:.1f} | {macs(flt)} |")
    best = max(MODELS, key=lambda m: np.mean(fold_mean[m]))
    cm = sum(res[(best, v, sd)]["words"]["cm"] for v in voices for sd in SEEDS)
    cm[C2I["noise"]] = sum(res[(best, v, sd)]["cm_noise"] for v in voices for sd in SEEDS)
    L += ["", f"## Confusion matrix of the best model ({best}), summed over 4 folds and 3 seeds",
          f"Rows = true class; word rows from the held-out voices, noise row from the `{TEST_TAG}` clips. Columns = predicted (argmax).", "",
          "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 5]
    L += [f"| {c} | " + " | ".join(str(x) for x in cm[i]) + " |" for i, c in enumerate(CLASSES)] + [""]
    (HERE / "board_experiments_round5.md").write_text("\n".join(L))
    print("written round5 md/csv; best:", best)
