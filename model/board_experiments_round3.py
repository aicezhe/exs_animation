# %% [markdown]
# Round 3: does synthetic (TTS) data help on real board audio?
# Run:  .venv/bin/python model/board_experiments_round3.py
# Reuses the audio/feature/model code of board_experiments.py (imported, unchanged).
# Test = model/data_test_final/anna_board ONLY: never used for training, early stopping or normalization.
# Variants are fixed in advance: S0, S1, S4, S8 x F0, F1 x seeds 1-3. R / TR sets are not run.

# %%
import random
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import board_experiments as bm      # module-level code only loads data; nothing is trained on import

HERE = bm.HERE
CLASSES, SEEDS = bm.CLASSES, bm.SEEDS
TEST_DIR = HERE / "data_test_final" / "anna_board"
TTS_DIR = HERE / "data_tts"


# %% data
def load_dir(root):
    wavs = sorted(p for p in root.rglob("*.wav") if not any(part.startswith("_") for part in p.parts))
    rows = [r for p in wavs if (r := bm.parse_name(p))]
    d = pd.DataFrame(rows, columns=["path", "label", "speaker", "mode"])
    d = d[d["label"].isin(CLASSES)].reset_index(drop=True)
    audio = np.stack([bm.load_clip(p) for p in d["path"]])
    return d, audio, d["label"].map(bm.class_to_idx).values.astype(np.int64)


# phone + board come from board_experiments (same loader as the notebook)
P = np.where(bm.is_phone)[0]
A77 = np.where(bm.is_board)[0]
tts_df, tts_audio, tts_y = load_dir(TTS_DIR)
test_df, test_audio, test_y = load_dir(TEST_DIR)
assert len(test_df) == 59 and set(test_df["speaker"]) == {"anna_board"}, "unexpected test set"
print("test per word:", dict(zip(CLASSES, np.bincount(test_y, minlength=4))), flush=True)
print(f"TTS: {len(tts_df)} clips, {tts_df['speaker'].nunique()} voices", flush=True)

# one pool of all training candidates (audio, labels); sets are index lists into it
POOL_AUDIO = np.concatenate([bm.AUDIO, tts_audio])
POOL_Y = np.concatenate([bm.y_all, tts_y])
TTS = np.arange(len(bm.AUDIO), len(POOL_Y))
SETS = {
    "S0": ("P", P),
    "S1": ("P + A77", np.concatenate([P, A77])),
    "S4": ("P + T", np.concatenate([P, TTS])),
    "S8": ("P + A77 + T", np.concatenate([P, A77, TTS])),
}
FEATS = {"F0": {}, "F1": {"feat": "logmel", "cmvn": True}}
_cache = {}


def feats(fname):
    if fname not in _cache:
        _cache[fname] = (bm.features(POOL_AUDIO, FEATS[fname]), bm.features(test_audio, FEATS[fname]))
    return _cache[fname]


# %% one run
def run(fname, sname, seed):
    F_pool, F_test = feats(fname)
    idx = SETS[sname][1]
    tr, va = train_test_split(idx, test_size=0.15, stratify=POOL_Y[idx], random_state=seed)
    X_tr, y_tr, X_va, y_va = F_pool[tr], POOL_Y[tr], F_pool[va], POOL_Y[va]
    mean = X_tr.mean(axis=(0, 1), keepdims=True)                  # train only; the test never enters
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(4), y=y_tr)))
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    model = bm.build_model(X_tr.shape[1:] + (1,), 4)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=bm.LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    h = model.fit(prep(X_tr), y_tr, validation_data=(prep(X_va), y_va), epochs=bm.EPOCHS,
                  batch_size=bm.BATCH_SIZE, callbacks=[early], class_weight=cw, verbose=0)
    m = bm.metrics(test_y, model.predict(prep(F_test), verbose=0).argmax(axis=1))   # final evaluation only
    keras.backend.clear_session()
    m["epochs"] = len(h.history["loss"])
    m["n_words"] = np.bincount(POOL_Y[idx], minlength=4)           # training clips per word (before val split)
    return m


# %% main
if __name__ == "__main__":
    combos = [(f, s) for f in FEATS for s in SETS]
    print(f"PLAN: {len(combos)} variants x {len(SEEDS)} seeds = {len(combos) * len(SEEDS)} trainings; "
          "R and TR sets are not run.", flush=True)
    res = {}
    for f, s in combos:
        for sd in SEEDS:
            t = time.time()
            res[(f, s, sd)] = run(f, s, sd)
            r = res[(f, s, sd)]
            print(f"  {f}+{s} seed={sd} balAcc={r['bal']:.3f} acc={r['acc']:.3f} epochs={r['epochs']} "
                  f"({time.time()-t:.0f}s)", flush=True)

    ms = lambda f, s, k: (np.mean([res[(f, s, sd)][k] for sd in SEEDS]), np.std([res[(f, s, sd)][k] for sd in SEEDS], ddof=1))
    rec = lambda f, s, i: (np.mean([res[(f, s, sd)]["recall"][i] for sd in SEEDS]),
                           np.std([res[(f, s, sd)]["recall"][i] for sd in SEEDS], ddof=1))
    rows, csv = [], []
    for f, s in combos:
        for sd in SEEDS:
            r = res[(f, s, sd)]
            row = {"features": f, "train_set": s, "seed": sd, "balanced_acc": r["bal"], "accuracy": r["acc"],
                   "epochs": r["epochs"]}
            row.update({f"recall_{c}": r["recall"][i] for i, c in enumerate(CLASSES)})
            row.update({f"train_n_{c}": int(r["n_words"][i]) for i, c in enumerate(CLASSES)})
            csv.append(row)
    pd.DataFrame(csv).to_csv(HERE / "board_experiments_round3.csv", index=False)

    always_slack_acc = float((test_y == bm.class_to_idx["slack"]).mean())
    L = ["# Board experiments: round 3 (synthetic data)", "",
         "Generated by `model/board_experiments_round3.py`. Test: `model/data_test_final/anna_board`, 59 clips "
         f"({', '.join(f'{c} {n}' for c, n in zip(CLASSES, np.bincount(test_y, minlength=4)))}); used only for the final "
         "evaluation of trained models (not for training, early stopping, normalization or tuning). "
         "Seeds 1, 2, 3; mean ± sample std (ddof=1). Same model, optimizer and early stopping as board_experiments.py; "
         "15 % stratified validation split from the training clips; class_weight='balanced' (computed from each training set) "
         "in every variant. Note: earlier rounds used no class_weight, so numbers are not directly comparable with them.", "",
         "Sets: P = franc + olya + vova; A77 = model/data/anna_board (77 clips); T = model/data_tts (34 voices, "
         f"{len(tts_df)} clips). F0 = MFCC as in the notebook; F1 = log-mel 32 + per-clip CMVN (as E9).", "",
         "Not run (as instructed): sets with R (model/data_replay) and TR (model/data_tts_replay); these folders do not exist. "
         "S2, S3, S5, S6, S7 are therefore skipped.", "",
         "| features | train set | balanced acc | accuracy | recall telegram | recall elly | recall slack | recall focus | train clips (tel/elly/slack/focus) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for f, s in combos:
        b, a = ms(f, s, "bal"), ms(f, s, "acc")
        n = res[(f, s, SEEDS[0])]["n_words"]
        L.append(f"| {f} | {s} ({SETS[s][0]}) | {b[0]:.3f} ± {b[1]:.3f} | {a[0]:.3f} ± {a[1]:.3f} | " +
                 " | ".join(f"{rec(f, s, i)[0]:.2f} ± {rec(f, s, i)[1]:.2f}" for i in range(4)) +
                 " | " + "/".join(str(int(x)) for x in n) + " |")
    L += ["", "References on the same test: random choice = 0.25 balanced accuracy; always 'slack' = "
          f"0.25 balanced accuracy, {always_slack_acc:.3f} accuracy.", ""]
    best = max(combos, key=lambda c: ms(*c, "bal")[0])
    cm = sum(res[(*best, sd)]["cm"] for sd in SEEDS)
    L += [f"## Confusion matrix of the best variant ({best[0]} + {best[1]}), summed over 3 seeds "
          "(rows = true, columns = predicted)", "",
          "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 4]
    L += [f"| {c} | " + " | ".join(str(x) for x in cm[i]) + " |" for i, c in enumerate(CLASSES)]
    L += ["", "## Synthetic data effect (balanced accuracy, mean ± std over seeds)", ""]
    for f in FEATS:
        for a_, b_ in [("S4", "S0"), ("S8", "S1")]:
            d = ms(f, a_, "bal")[0] - ms(f, b_, "bal")[0]
            L.append(f"- {f}: {a_} - {b_} = {d:+.3f} (std of the two: {ms(f, a_, 'bal')[1]:.3f}, {ms(f, b_, 'bal')[1]:.3f})")
    L.append("")
    (HERE / "board_experiments_round3.md").write_text("\n".join(L))
    print("written round3 md/csv; best:", best)
