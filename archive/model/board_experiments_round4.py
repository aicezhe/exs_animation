# %% [markdown]
# Round 4: five classes (telegram, elly, slack, focus, noise) + live board voices (D) in training.
# Run:  .venv/bin/python model/board_experiments_round4.py
# Features: F1 only (log-mel 32 + per-clip CMVN, as E9 in board_experiments.py). Model as in round 3, 5 outputs.
# Final tests (never used for training, early stopping or normalization):
#   data_test_final/anna_board, data_test_final/ksenia_board, and the noise clips tagged "moves" (N_test).
# Variants are fixed in advance: B0-B3 x seeds 1-5.

# %%
import random
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import board_experiments as bm      # module-level code only loads the 4-word phone + board data

HERE = bm.HERE
CLASSES = ["telegram", "elly", "slack", "focus", "noise"]
WORDS = 4
C2I = {c: i for i, c in enumerate(CLASSES)}
SEEDS = [1, 2, 3, 4, 5]
EPOCHS = 200
FEAT = {"feat": "logmel", "cmvn": True}
THRS = [0.5, 0.7, 0.9]
missing = []


def load_dir(root, name):
    """Load every clip under `root`; returns (dataframe, audio). Records the folder as missing if absent."""
    if not root.exists():
        missing.append(name)
        return pd.DataFrame(columns=["path", "label", "speaker", "mode"]), np.zeros((0, bm.N_SAMPLES), np.float32)
    wavs = sorted(p for p in root.rglob("*.wav") if not any(part.startswith("_") for part in p.parts))
    d = pd.DataFrame([r for p in wavs if (r := bm.parse_name(p))], columns=["path", "label", "speaker", "mode"])
    d = d[d["label"].isin(CLASSES)].reset_index(drop=True)
    return d, np.stack([bm.load_clip(p) for p in d["path"]])


# %% data: one pool of clips with labels and a tag per source
T_df, T_a = load_dir(HERE / "data_tts", "data_tts")
D_df, D_a = load_dir(HERE / "data_board_train", "data_board_train")
N_df, N_a = load_dir(HERE / "data_noise", "data_noise")
anna_df, anna_a = load_dir(HERE / "data_test_final" / "anna_board", "data_test_final/anna_board")
ks_df, ks_a = load_dir(HERE / "data_test_final" / "ksenia_board", "data_test_final/ksenia_board")
assert len(anna_df) == 59 and len(ks_df) == 57, "unexpected test sets"
assert set(N_df["label"]) == {"noise"}
tag = N_df["path"].map(lambda p: p.stem.split(".")[2])          # room / talk / keys / music / moves
is_moves = (tag == "moves").values
print("noise tags:", dict(tag.value_counts()), "| D speakers:", sorted(D_df["speaker"].unique()), flush=True)
# diana_board is expected but may be absent
for spk in ["dani_board", "diana_board"]:
    if spk not in set(D_df["speaker"]):
        missing.append(f"data_board_train/{spk}")

SOURCES = {   # name -> (audio, labels)
    "P": (bm.AUDIO[bm.is_phone], bm.y_all[bm.is_phone]),
    "T": (T_a, T_df["label"].map(C2I).values),
    "A77": (bm.AUDIO[bm.is_board], bm.y_all[bm.is_board]),
    "D": (D_a, D_df["label"].map(C2I).values),
    "N": (N_a[~is_moves], N_df["label"].map(C2I).values[~is_moves]),
}
NTEST_a = N_a[is_moves]
assert len(NTEST_a) > 0
VARIANTS = {"B0": ["P", "T", "N"], "B1": ["P", "T", "N", "A77"], "B2": ["P", "T", "N", "A77", "D"], "B3": ["P", "T", "N", "D"]}
F = {k: bm.features(a, FEAT) if len(a) else np.zeros((0, 99, 32), np.float32) for k, (a, _) in SOURCES.items()}
F_anna, F_ks, F_nt = (bm.features(a, FEAT) for a in (anna_a, ks_a, NTEST_a))
y_anna, y_ks = anna_df["label"].map(C2I).values, ks_df["label"].map(C2I).values


# %% metrics
def word_metrics(y_true, prob, thr=None):
    """Balanced accuracy over the 4 words; predicting noise (or a confidence below `thr`) on a word clip is an error."""
    pred = prob.argmax(axis=1)
    if thr is not None:
        pred = np.where(prob.max(axis=1) > thr, pred, C2I["noise"])
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(y_true, pred):
        cm[t, p] += 1
    recall = np.array([cm[i, i] / cm[i].sum() for i in range(WORDS)])
    return {"bal": float(recall.mean()), "acc": float((pred == y_true).mean()), "recall": recall, "cm": cm}


def false_trigger(prob, thr=None):
    """Share of noise clips classified as one of the 4 commands (with confidence > thr if given)."""
    pred = prob.argmax(axis=1)
    hit = pred < WORDS
    if thr is not None:
        hit &= prob.max(axis=1) > thr
    return float(hit.mean())


# %% one run
def run(vname, seed):
    parts = VARIANTS[vname]
    Xs = np.concatenate([F[p] for p in parts]); ys = np.concatenate([SOURCES[p][1] for p in parts])
    counts = np.bincount(ys, minlength=5)
    tr, va = train_test_split(np.arange(len(ys)), test_size=0.15, stratify=ys, random_state=seed)
    X_tr, y_tr, X_va, y_va = Xs[tr], ys[tr], Xs[va], ys[va]
    mean = X_tr.mean(axis=(0, 1), keepdims=True); std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(5), y=y_tr)))
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    model = bm.build_model(X_tr.shape[1:] + (1,), 5)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=bm.LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    h = model.fit(prep(X_tr), y_tr, validation_data=(prep(X_va), y_va), epochs=EPOCHS,
                  batch_size=bm.BATCH_SIZE, callbacks=[early], class_weight=cw, verbose=0)
    out = {"epochs": len(h.history["loss"]), "counts": counts, "params": model.count_params()}
    pa, pk, pn = (model.predict(prep(f), verbose=0) for f in (F_anna, F_ks, F_nt))     # final evaluation only
    for name, p, y in (("anna", pa, y_anna), ("ksenia", pk, y_ks)):
        out[name] = word_metrics(y, p)
        for t in THRS:
            out[f"{name}_{t}"] = word_metrics(y, p, t)["bal"]
    out["ft"] = {"argmax": false_trigger(pn), **{t: false_trigger(pn, t) for t in THRS}}
    # 5x5 confusion on ksenia: word rows from ksenia, noise row from N_test
    cm = out["ksenia"]["cm"].copy(); cm[C2I["noise"]] = np.bincount(pn.argmax(axis=1), minlength=5)
    out["cm5"] = cm
    keras.backend.clear_session()
    return out


# %% main
if __name__ == "__main__":
    print(f"PLAN: {len(VARIANTS)} variants x {len(SEEDS)} seeds = {len(VARIANTS)*len(SEEDS)} trainings; "
          f"missing folders: {missing}; noise test (moves) = {len(NTEST_a)} clips", flush=True)
    res = {}
    for v in VARIANTS:
        for sd in SEEDS:
            t = time.time(); res[(v, sd)] = r = run(v, sd)
            print(f"  {v} seed={sd} anna={r['anna']['bal']:.3f} ksenia={r['ksenia']['bal']:.3f} "
                  f"falseTrig(argmax)={r['ft']['argmax']:.3f} epochs={r['epochs']} ({time.time()-t:.0f}s)", flush=True)

    g = lambda v, f: np.array([f(res[(v, s)]) for s in SEEDS])
    ms = lambda a: f"{a.mean():.3f} ± {a.std(ddof=1):.3f}"
    csv = []
    for v in VARIANTS:
        for sd in SEEDS:
            r = res[(v, sd)]
            row = {"variant": v, "seed": sd, "epochs": r["epochs"], "params": r["params"],
                   "bal_anna": r["anna"]["bal"], "bal_ksenia": r["ksenia"]["bal"],
                   "acc_anna": r["anna"]["acc"], "acc_ksenia": r["ksenia"]["acc"]}
            row.update({f"recall_ksenia_{c}": r["ksenia"]["recall"][i] for i, c in enumerate(CLASSES[:4])})
            row.update({f"recall_anna_{c}": r["anna"]["recall"][i] for i, c in enumerate(CLASSES[:4])})
            row.update({f"bal_anna_thr{t}": r[f"anna_{t}"] for t in THRS})
            row.update({f"bal_ksenia_thr{t}": r[f"ksenia_{t}"] for t in THRS})
            row.update({"false_trigger_argmax": r["ft"]["argmax"], **{f"false_trigger_thr{t}": r["ft"][t] for t in THRS}})
            row.update({f"train_n_{c}": int(r["counts"][i]) for i, c in enumerate(CLASSES)})
            csv.append(row)
    pd.DataFrame(csv).to_csv(HERE / "board_experiments_round4.csv", index=False)

    L = ["# Board experiments: round 4 (noise class + live board voices)", "",
         "Generated by `model/board_experiments_round4.py`. Classes: telegram, elly, slack, focus, noise. Features F1 (log-mel 32 + CMVN). "
         "Model as in round 3 with 5 outputs; Adam lr 0.005, batch 32, up to 200 epochs, EarlyStopping(val_loss, patience 15), "
         "15 % stratified validation split of the training clips, class_weight='balanced'. Seeds 1-5, mean ± sample std. "
         "Final tests, never used for training, early stopping or normalization: anna_board (59 clips), ksenia_board (57 clips), "
         f"N_test = noise clips tagged `moves` ({len(NTEST_a)} clips). Balanced accuracy is over the 4 words; predicting noise on a word clip is an error.", "",
         f"Sets: P = franc + olya + vova; T = data_tts ({len(T_df)} clips); A77 = data/anna_board (77); D = data_board_train "
         f"({len(D_df)} clips, speakers: {', '.join(sorted(D_df['speaker'].unique()))}); N_train = data_noise without `moves` "
         f"({(~is_moves).sum()} clips: " + ", ".join(f"{k} {v}" for k, v in tag[~is_moves].value_counts().items()) + ").", "",
         "**Missing folders / speakers:** " + (", ".join(f"`{m}`" for m in missing) if missing else "none") + ". "
         "Variants B2 and B3 were run with the D data that exists.", "",
         "## Main table", "",
         "| variant | sets | bal. acc anna_board | bal. acc ksenia_board | acc ksenia | recall telegram (ksenia) | recall elly | recall slack | recall focus |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v, parts in VARIANTS.items():
        L.append(f"| {v} | {' + '.join(parts)} | {ms(g(v, lambda r: r['anna']['bal']))} | {ms(g(v, lambda r: r['ksenia']['bal']))} | "
                 f"{ms(g(v, lambda r: r['ksenia']['acc']))} | " +
                 " | ".join(ms(g(v, lambda r, i=i: r['ksenia']['recall'][i])) for i in range(4)) + " |")
    L += ["", "Reference: random choice among 5 classes = 0.20 per-class recall; 4-word balanced accuracy of 'always noise' = 0.", "",
          "## False triggers on noise (N_test, `moves`), share of noise clips classified as a command", "",
          "| variant | argmax | conf > 0.5 | conf > 0.7 | conf > 0.9 | ksenia bal. acc at conf > 0.5 | > 0.7 | > 0.9 |", "|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        L.append(f"| {v} | {ms(g(v, lambda r: r['ft']['argmax']))} | " + " | ".join(ms(g(v, lambda r, t=t: r['ft'][t])) for t in THRS) +
                 " | " + " | ".join(ms(g(v, lambda r, t=t: r[f'ksenia_{t}'])) for t in THRS) + " |")
    L += ["", f"N_test has {len(NTEST_a)} clips, so one clip = {100/len(NTEST_a):.1f} % false-trigger rate.", "",
          "## Training clips by class and model size", "",
          "| variant | " + " | ".join(CLASSES) + " | total | model parameters |", "|---|" + "---|" * 7]
    for v in VARIANTS:
        c = res[(v, SEEDS[0])]["counts"]
        L.append(f"| {v} | " + " | ".join(str(int(x)) for x in c) + f" | {int(c.sum())} | {res[(v, SEEDS[0])]['params']} |")
    best = max(VARIANTS, key=lambda v: g(v, lambda r: r["ksenia"]["bal"]).mean())
    cm = sum(res[(best, s)]["cm5"] for s in SEEDS)
    L += ["", f"## Confusion matrix of the best variant on ksenia_board ({best}), summed over 5 seeds",
          "Rows = true class; word rows are from ksenia_board, the noise row is from N_test (`moves`). Columns = predicted (argmax).", "",
          "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 5]
    L += [f"| {c} | " + " | ".join(str(x) for x in cm[i]) + " |" for i, c in enumerate(CLASSES)]
    L.append("")
    (HERE / "board_experiments_round4.md").write_text("\n".join(L))
    print("written round4 md/csv; best on ksenia:", best)
