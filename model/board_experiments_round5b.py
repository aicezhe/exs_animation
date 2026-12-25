# %% [markdown]
# Round 5b: do the old Anna clips (A_old = data/anna_board, 77) hurt? Same protocol as round 5, model M1 only.
# Run:  .venv/bin/python -u model/board_experiments_round5b.py
# V1: Anna = A_old + A_new (as round 5).  V2: Anna = A_new only (A_old unused anywhere in training).
# A_new = data_test_final/anna_board (59). Fixed in advance. Reuses data/features/training code of round 5 (imported).

# %%
import random
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import board_experiments_round5 as r5     # module level: loads data and features only

bm = r5.bm
HERE, CLASSES, SEEDS = r5.HERE, r5.CLASSES, r5.SEEDS
N_OLD = int(bm.is_board.sum())            # first N_OLD clips of live["anna"] are A_old, the rest A_new
assert N_OLD == 77 and len(r5.live["anna"][1]) == 77 + 59
audio_a, y_a = r5.live["anna"]
F_a = r5.F_live["anna"]
SL = {"old": slice(0, N_OLD), "new": slice(N_OLD, None), "both": slice(0, None)}
OTHERS = ["ksenia", "dani", "diana"]


def run(fold, anna_part, seed):
    """Train on P + T + N_train + the other live voices (Anna restricted to `anna_part`), evaluate on the held-out voice.
    fold == 'anna': Anna is not in training; returns metrics on old / new / both."""
    Xs = [r5.F_base["P"], r5.F_base["T"], r5.F_base["N"]]
    ys = [r5.base["P"][1], r5.base["T"][1], r5.base["N"][1]]
    for v in OTHERS:
        if v != fold:
            Xs.append(r5.F_live[v]); ys.append(r5.live[v][1])
    if fold != "anna":
        sl = SL[anna_part]
        Xs.append(F_a[sl]); ys.append(y_a[sl])
    Xs, ys = np.concatenate(Xs), np.concatenate(ys)
    tr, va = train_test_split(np.arange(len(ys)), test_size=0.15, stratify=ys, random_state=seed)
    X_tr, y_tr, X_va, y_va = Xs[tr], ys[tr], Xs[va], ys[va]
    mean = X_tr.mean(axis=(0, 1), keepdims=True); std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(5), y=y_tr)))
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    model = r5.build(r5.MODELS["M1"])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=bm.LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    h = model.fit(prep(X_tr), y_tr, validation_data=(prep(X_va), y_va), epochs=r5.EPOCHS,
                  batch_size=bm.BATCH_SIZE, callbacks=[early], class_weight=cw, verbose=0)
    if fold == "anna":
        p = model.predict(prep(F_a), verbose=0)                       # final evaluation only
        out = {k: r5.word_metrics(y_a[s], p[s]) for k, s in SL.items()}
    else:
        out = {"words": r5.word_metrics(r5.live[fold][1], model.predict(prep(r5.F_live[fold]), verbose=0))}
    out["epochs"] = len(h.history["loss"])
    keras.backend.clear_session()
    return out


if __name__ == "__main__":
    print(f"PLAN: V1/V2 x 3 folds x 3 seeds = 18 + anna fold 3 = 21 trainings (M1)", flush=True)
    res = {}
    for sd in SEEDS:
        t = time.time(); res[("anna", sd)] = r = run("anna", "both", sd)
        print(f"  fold=anna seed={sd} bal old={r['old']['bal']:.3f} new={r['new']['bal']:.3f} both={r['both']['bal']:.3f} "
              f"({time.time()-t:.0f}s)", flush=True)
    for var, part in [("V1", "both"), ("V2", "new")]:
        for fold in OTHERS:
            for sd in SEEDS:
                t = time.time(); res[(var, fold, sd)] = r = run(fold, part, sd)
                print(f"  {var} fold={fold} seed={sd} bal={r['words']['bal']:.3f} epochs={r['epochs']} ({time.time()-t:.0f}s)", flush=True)

    ms = lambda a: f"{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}"
    # --- recording conditions of A_old vs A_new ---
    pk = np.abs(audio_a).max(axis=1) * 32768
    rms = np.sqrt((audio_a ** 2).mean(axis=1)) * 32768
    c0 = np.array([bm.compute_mfcc(a)[:, 0].mean() for a in audio_a])
    cond = {k: dict(n=len(pk[s]), peak=np.median(pk[s]), rms=np.median(rms[s]), c0=np.median(c0[s])) for k, s in SL.items() if k != "both"}

    csv = []
    for sd in SEEDS:
        for part in SL:
            m = res[("anna", sd)][part]
            csv.append({"variant": "anna-fold (Anna not in training)", "eval_set": f"A_{part}", "seed": sd,
                        "balanced_acc": m["bal"], "accuracy": m["acc"],
                        **{f"recall_{c}": m["recall"][i] for i, c in enumerate(CLASSES[:4])}})
    for var in ["V1", "V2"]:
        for fold in OTHERS:
            for sd in SEEDS:
                m = res[(var, fold, sd)]["words"]
                csv.append({"variant": var, "eval_set": fold, "seed": sd, "balanced_acc": m["bal"], "accuracy": m["acc"],
                            **{f"recall_{c}": m["recall"][i] for i, c in enumerate(CLASSES[:4])}})
    pd.DataFrame(csv).to_csv(HERE / "board_experiments_round5b.csv", index=False)

    L = ["# Board experiments: round 5b (do the old Anna clips hurt?)", "",
         "Generated by `model/board_experiments_round5b.py`. Same protocol as round 5 (leave-one-speaker-out, M1 = Conv 8-16, log-mel 32 + CMVN, "
         "5 classes, up to 200 epochs, patience 15, class_weight='balanced', seeds 1-3, noise tags as in round 5, test noise tag excluded). "
         "A_old = `model/data/anna_board` (77 clips), A_new = `model/data_test_final/anna_board` (59 clips). "
         "V1: Anna in training = A_old + A_new; V2: Anna in training = A_new only. Balanced accuracy over 4 words, mean ± sample std over seeds.", "",
         "## Held-out ksenia / dani / diana: V1 vs V2", "",
         "| held-out | V1 (A_old + A_new) | V2 (A_new only) | V2 - V1 |", "|---|---|---|---|"]
    mean_by = {}
    for var in ["V1", "V2"]:
        for sd in SEEDS:
            mean_by[(var, sd)] = np.mean([res[(var, f, sd)]["words"]["bal"] for f in OTHERS])
    for f in OTHERS:
        a = [res[("V1", f, sd)]["words"]["bal"] for sd in SEEDS]; b = [res[("V2", f, sd)]["words"]["bal"] for sd in SEEDS]
        L.append(f"| {f} | {ms(a)} | {ms(b)} | {np.mean(b)-np.mean(a):+.3f} |")
    a = [mean_by[("V1", sd)] for sd in SEEDS]; b = [mean_by[("V2", sd)] for sd in SEEDS]
    L.append(f"| mean of the three | {ms(a)} | {ms(b)} | {np.mean(b)-np.mean(a):+.3f} |")
    L += ["", "## Fold anna: one model per seed trained without Anna, evaluated on three sets", "",
          "| eval set | clips | balanced acc | accuracy | recall telegram | recall elly | recall slack | recall focus |", "|---|---|---|---|---|---|---|---|"]
    for part, name in [("old", "A_old"), ("new", "A_new"), ("both", "A_old + A_new")]:
        g = lambda f: [f(res[("anna", sd)][part]) for sd in SEEDS]
        n = {"old": N_OLD, "new": len(y_a) - N_OLD, "both": len(y_a)}[part]
        L.append(f"| {name} | {n} | {ms(g(lambda m: m['bal']))} | {ms(g(lambda m: m['acc']))} | " +
                 " | ".join(ms(g(lambda m, i=i: m['recall'][i])) for i in range(4)) + " |")
    L += ["", "## Recording conditions (raw 16-bit scale)", "",
          "| set | clips | median peak | median rms | median c0 (MFCC coef 0, mean over frames) |", "|---|---|---|---|---|"]
    for k, name in [("old", "A_old"), ("new", "A_new")]:
        c = cond[k]; L.append(f"| {name} | {c['n']} | {c['peak']:.0f} | {c['rms']:.0f} | {c['c0']:.1f} |")
    L += ["", "By word (median peak / median c0):", "", "| set | " + " | ".join(CLASSES[:4]) + " |", "|---|---|---|---|---|"]
    for k, s in [("A_old", SL["old"]), ("A_new", SL["new"])]:
        cells = []
        for i in range(4):
            m = y_a[s] == i
            cells.append(f"{np.median(pk[s][m]):.0f} / {np.median(c0[s][m]):.1f}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    for part, name in [("old", "A_old"), ("new", "A_new")]:
        cm = sum(res[("anna", sd)][part]["cm"] for sd in SEEDS)
        L += ["", f"## Confusion matrix on {name} (anna fold, summed over 3 seeds; rows = true, columns = predicted)", "",
              "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 5]
        L += [f"| {c} | " + " | ".join(str(x) for x in cm[i]) + " |" for i, c in enumerate(CLASSES[:4])]
    L.append("")
    (HERE / "board_experiments_round5b.md").write_text("\n".join(L))
    print("written round5b md/csv")
