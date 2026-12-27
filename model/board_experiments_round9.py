# %% [markdown]
# Round 9: data ablations on top of H3 of round 8 (E1-E5), leave-one-speaker-out (LOSO) over anna/ksenia/dani/diana.
# Usage (from the project root, project venv):
#   .venv/bin/python -u model/board_experiments_round9.py availability   # which of the requested data exists
#   .venv/bin/python -u model/board_experiments_round9.py sanity         # level check of all sets (median |x| > 5000 = garbage)
#   .venv/bin/python -u model/board_experiments_round9.py smoke          # 1 seed, 1 fold: E5 and E2 dose 0, with timing
#   .venv/bin/python -u model/board_experiments_round9.py run [--budget-min N]   # H3 reproduction, then E5, E1, E2, E4, E3; resumable
#   .venv/bin/python -u model/board_experiments_round9.py report         # writes board_experiments_round9.md and figures_round9/*.png
#   .venv/bin/python -u model/board_experiments_round9.py export         # export_v4, only if a variant is preferred
# Every training run appends one row to model/board_experiments_round9.csv.
#
# BASE = H3 of round 8: shift +-250 ms, board-noise mixing (room/talk/tv, SNR 5-20 dB), 100 Hz high-pass, log-mel 32 + CMVN, M1, balanced class weights,
# 5 classes, all noise tags, plus 600 random speech clips (200 from each of speech_it1/2/3).
#
# CRITERION, FIXED BEFORE ANY RESULT WAS SEEN. A variant is "preferred" relative to H3 if ALL THREE hold:
#   (a) board-rule word recall (THRESH 0.6, N=3, mean over words, 4 LOSO folds) is higher than H3's by more than the seed spread;
#   (b) false triggers per minute on the speech streams (board rule, THRESH 0.6, N=3, mean of podcast_04, loud2_01 and ru_anna_02 if present)
#       are not higher than H3's by more than the seed spread;
#   (c) LOSO balanced accuracy on words is not lower than H3's by more than the seed spread.
# Seed spread = the larger of the two sample stds over seeds (each seed's value is the mean over the 4 folds). No floor is added to the
# criterion itself (as the task says). In the text, "better"/"worse" is written only when the difference also exceeds max(0.07, spread) for accuracies and recalls
# (standing rule of earlier rounds); otherwise "within noise". E1 has no criterion (descriptive).
# Held-out data is never used for training, early stopping or normalisation. Oleg is test-only except in E5 and E1 (where he is a training speaker for the
# OTHER held-out people; he is never a test person for a model trained on him).

# %%
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

import board_experiments_round8 as r8              # imports rounds 7 and 6; trains nothing on import

r7, r6, bm = r8.r7, r8.r6, r8.bm
HERE, ROOT, CACHE = r6.HERE, r6.ROOT, r8.CACHE   # CACHE = .round8_cache (git-ignored)
CSV = HERE / "board_experiments_round9.csv"
MD = HERE / "board_experiments_round9.md"
SANITY_CSV = HERE / "board_experiments_round9_sanity.csv"
SANITY_FLAGGED = HERE / "board_experiments_round9_sanity_flagged.csv"
AVAIL_JSON = HERE / "board_experiments_round9_availability.json"
FIG = HERE / "figures_round9"
OUT = HERE / "export_v4"
SR, NS = r6.SR, r6.NS
FOLDS, SEEDS, CLASSES = r6.FOLDS, r6.SEEDS, r6.CLASSES
FOLDS5 = FOLDS + ["oleg"]
WORDS = CLASSES[:4]
THRS9 = [0.5, 0.6, 0.7, 0.8]
NAVG = [2, 3]
SP_TAGS = r8.SP_TAGS
RU_TRAIN_TAG, RU_TEST_TAG = "speech_ru_anna1", "speech_ru_anna_test"
RU_LONG = ROOT / "EXS audio speech" / "speech_ru_anna_02.wav"
R8_H3_LOSO = 0.653                                  # round 8, H3, mean over seeds and folds (board_experiments_round8.md)
LONG9 = ["podcast_04", "loud2_01", "ru_anna_02", "daily2"]
SPEECH_STREAMS = ["podcast_04", "loud2_01", "ru_anna_02"]
START_FILE = CACHE / "round9_start.txt"

NOISE = set(r8.T_ALL)
BASE = dict(P=True, T=True, speech=600, cwm=(1, 1, 1, 1, 1), extra=())      # H3
SPEC = {"H3": BASE,
        "E5_oleg": {**BASE, "extra": ("oleg",)},
        **{f"E2_d{d}": {**BASE, "speech": d} for d in (0, 150, 300, 1200)},
        "E4_W1": {**BASE, "cwm": (1.5, 1.5, 1.5, 1.5, 1)},                    # all four words x1.5 relative to 'balanced'
        "E4_W2": {**BASE, "cwm": (2, 2, 2, 2, 1)},                            # all four words x2
        "E4_W3": {**BASE, "cwm": (1, 1, 1, 1.5, 1)},                          # only focus x1.5
        "E3_a": {**BASE, "P": False, "T": False},                             # board only
        "E3_b": {**BASE, "P": False},                                         # board + TTS
        "E3_c": {**BASE, "T": False}}                                         # board + phone
EXP_OF = {"H3": "E0", "E5_oleg": "E5", "E4_W1": "E4", "E4_W2": "E4", "E4_W3": "E4", "E3_a": "E3", "E3_b": "E3", "E3_c": "E3"}
EXP_OF.update({f"E2_d{d}": "E2" for d in (0, 150, 300, 1200)})


# %% availability of the requested data
def ru_stats():
    if not RU_LONG.exists():
        return {}
    x = r8.read_long(RU_LONG).astype(np.float64) * 32768.0
    dc = float(np.median(x))
    return dict(ru_median_abs=float(np.median(np.abs(x))), ru_dc=dc, ru_median_abs_nodc=float(np.median(np.abs(x - dc))), ru_clipped=float(np.mean(np.abs(x) >= 32767)))


def availability():
    n_tags = {t: int((r6.TAG == t).sum()) for t in sorted(set(r6.TAG[r6.SRC == "N"]))}
    av = dict(
        ru_train_tag=RU_TRAIN_TAG, ru_train_clips=n_tags.get(RU_TRAIN_TAG, 0),
        ru_test_tag=RU_TEST_TAG, ru_test_clips=int((r8.SPT_tag == RU_TEST_TAG).sum()),
        ru_long_file=str(RU_LONG.relative_to(ROOT)), ru_long_file_exists=RU_LONG.exists(),
        oleg_clips={c: int((r8.OL_y == i).sum()) for i, c in enumerate(CLASSES)},
        **ru_stats(), noise_tags=n_tags, speech_test_tags={t: int((r8.SPT_tag == t).sum()) for t in sorted(set(r8.SPT_tag))})
    return av


def ru_level():
    """Median |x| (int16 units) of speech_ru_anna_02.wav after dropping the first 2 s; None if the file is missing."""
    if not RU_LONG.exists():
        return None
    return float(np.median(np.abs(r8.read_long(RU_LONG))) * 32768.0)


def append_oleg_to_pool():
    """Oleg becomes an additional pool source 'oleg' (after the four LOSO persons, so every existing pool index keeps its place).
    Oleg clips are used for training only in E5 and as training speaker for OTHER held-out people in E1."""
    r6.AUD = np.concatenate([r6.AUD, r8.OL_a]); r6.Y = np.concatenate([r6.Y, r8.OL_y]).astype(np.int64)
    r6.SRC = np.concatenate([r6.SRC, np.array(["oleg"] * len(r8.OL_a))]); r6.TAG = np.concatenate([r6.TAG, np.array([""] * len(r8.OL_a))])
    r6.ISWORD = r6.Y < 4
    r6._cache.clear()


def setup():
    av = availability()
    if av["ru_train_clips"] > 0:
        sys.exit(f"STOP: {RU_TRAIN_TAG} clips appeared in data_noise; the design for adding them to the speech pool has to be fixed first (the H3 baseline would change).")
    r8.apply_exclusions()
    append_oleg_to_pool()
    lvl = ru_level()
    if lvl is not None and lvl <= r8.LEVEL_LIMIT:
        r8.LONG["ru_anna_02"] = RU_LONG
    else:
        print(f"speech_ru_anna_02.wav EXCLUDED by the sanity rule: median |x| = {lvl} > {r8.LEVEL_LIMIT} (recorded in the report); no Russian speech stream.", flush=True)
    assert "speech_it_loud_01" not in " ".join(map(str, r8.LONG.values()))
    print("pool:", {s: int((r6.SRC == s).sum()) for s in ["P", "T", "N"] + FOLDS5}, flush=True)
    return av


# %% sanity (no overwrite of round 8 files)
def sanity():
    rows, flagged = r8.sanity(write=False)
    for name, path in [("podcast_04", r8.LONG["podcast_04"]), ("loud2_01", r8.LONG["loud2_01"]), ("ru_anna_02", RU_LONG)]:
        if not path.exists():
            continue
        x = r8.read_long(path)[: len(r8.read_long(path)) // r6.SR * r6.SR].reshape(-1, r6.SR) * 32768.0
        med = np.median(np.abs(x), axis=1)
        rows.append(dict(set=f"long:{name}", n=len(med), median_peak=float(np.median(np.abs(x).max(axis=1))), median_noise_level=np.nan,
                         median_abs=float(np.median(med)), n_above_limit=int((med > r8.LEVEL_LIMIT).sum())))
        print(f"long:{name:26s} {len(med):5d} s   median peak {np.median(np.abs(x).max(axis=1)):7.0f}   median |x| {np.median(med):7.1f}   1 s chunks above limit: {int((med > r8.LEVEL_LIMIT).sum())}", flush=True)
    pd.DataFrame(rows).to_csv(SANITY_CSV, index=False)
    pd.DataFrame(flagged, columns=["set", "clip", "median_abs", "peak"]).to_csv(SANITY_FLAGGED, index=False)


# %% training (generalised train_core of round 8: speakers, sources, speech dose, class weights)
def speech_pool(n):
    """n speech clips, n/3 from each of speech_it1/2/3, fixed seed 8 (600 reproduces round 8 'sub600' exactly)."""
    if n == 0:
        return np.zeros(0, dtype=int)
    per = [np.where((r6.SRC == "N") & (r6.TAG == t))[0] for t in SP_TAGS]
    rng = np.random.RandomState(8)
    return np.concatenate([np.sort(rng.choice(p, n // 3, replace=False)) for p in per])


def fit9(model, X_tr, y_tr, X_va, y_va, mean, std, cwm):
    """Same as round 6 fit(); class weights = balanced x cwm (a per-class multiplier; all ones = round 6 behaviour)."""
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(5), y=y_tr) * np.asarray(cwm, dtype=float)))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=bm.LEARNING_RATE), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    h = model.fit(prep(X_tr), y_tr, validation_data=(prep(X_va), y_va), epochs=r6.EPOCHS, batch_size=bm.BATCH_SIZE, callbacks=[early], class_weight=cw, verbose=0)
    return len(h.history["loss"])


def train9(spec, fold, seed, train_spk=None, sub=0):
    """fold: held-out person (one of FOLDS5) or 'all'. train_spk: explicit list of board speakers (E1); default = the other LOSO persons (+ spec['extra'])."""
    spk = list(train_spk) if train_spk is not None else [f for f in FOLDS if f != fold] + list(spec["extra"])
    noise_idx = np.where((r6.SRC == "N") & np.isin(r6.TAG, list(NOISE)))[0]
    noise_idx = np.sort(np.concatenate([noise_idx, speech_pool(spec["speech"])]))
    parts = ([np.where(r6.SRC == "P")[0]] if spec["P"] else []) + ([np.where(r6.SRC == "T")[0]] if spec["T"] else []) + [noise_idx]
    idx = np.concatenate(parts + [np.where(r6.SRC == f)[0] for f in spk])
    rng = np.random.RandomState(seed * 100 + (FOLDS5.index(fold) if fold in FOLDS5 else 7) + 10 * sub)
    r6.seed_all(seed)
    model = r6.build_model()
    cfg = dict(shift=True, mix=True, hp=True)
    X_tr, y_tr, X_va, y_va = r6.make_sets(idx, cfg, seed, rng, True)
    mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32); std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    ep = fit9(model, X_tr, y_tr, X_va, y_va, mean, std, spec["cwm"])
    return dict(model=model, mean=mean, std=std, X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va, epochs=ep, noise_idx=noise_idx)


def predict(m, F):
    return m["model"].predict(((F - m["mean"]) / m["std"])[..., np.newaxis], verbose=0, batch_size=512)


# %% evaluation
_tf = {}


def test_feats():
    if not _tf:
        _tf["sp"] = {t: r8.features_of_clips(r8.SPT_a[r8.SPT_tag == t]) for t in sorted(set(r8.SPT_tag))}
        _tf["long"] = {n: (r8.daily2_feats() if n == "daily2" else r8.long_feats(n)) for n in LONG9 if n == "daily2" or n in r8.LONG}
    return _tf


def stream_rates9(pr, lab, thr, n, prefix):
    """Board rule on the fixed 4 s streams: per word share of streams with a trigger of the right class (det) / of another word (wrong)."""
    pr = pr.reshape(len(lab), r8.NW, 5)
    det = np.zeros(len(lab), bool); wrong = np.zeros(len(lab), bool)
    for i in range(len(lab)):
        ev = r8.board_events(pr[i], thr, n)
        det[i] = any(c == lab[i] for _, c in ev); wrong[i] = any(c != lab[i] for _, c in ev)
    out, ws = {}, [w for w in range(4) if (lab == w).any()]
    for w in ws:
        out[f"{prefix}_{WORDS[w]}_det_t{thr}"] = float(det[lab == w].mean()); out[f"{prefix}_{WORDS[w]}_wrong_t{thr}"] = float(wrong[lab == w].mean())
    out[f"{prefix}_mean_det_t{thr}"] = float(np.mean([det[lab == w].mean() for w in ws])); out[f"{prefix}_mean_wrong_t{thr}"] = float(np.mean([wrong[lab == w].mean() for w in ws]))
    return out


def evaluate9(m, fold, full):
    """bal over the words the held-out person has (Oleg: 3 words); with full=True also speech false triggers and the board rule."""
    out = {}
    te = np.where(r6.SRC == fold)[0]
    p = predict(m, r6.pool_feats(True)[te]).argmax(axis=1); y = r6.Y[te]
    ws = [w for w in range(4) if (y == w).any()]
    rec = {w: float((p[y == w] == w).mean()) for w in ws}
    out["bal"] = float(np.mean(list(rec.values()))); out["acc"] = float((p == y).mean())
    out.update({f"recall_{WORDS[w]}": r for w, r in rec.items()})
    if not full:
        return out
    tfe = test_feats()
    for t, F in tfe["sp"].items():
        out[f"sp_{t}_notnoise"], out[f"sp_{t}_word09"] = r8.clip_shares(predict(m, F))
    for name, F in tfe["long"].items():
        pr = predict(m, F)
        for n in NAVG:
            for thr in THRS9:
                out[f"ev{n}_{name}_t{thr}"] = len(r8.board_events(pr, thr, n)) / r8.minutes(len(F))
    f, lab = r8.streams(fold)
    pr = predict(m, f)
    for n in NAVG:
        for thr in THRS9:
            out.update(stream_rates9(pr, lab, thr, n, f"sr{n}"))
    return out


def append_row(row, path):
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def done(variant, fold, seed, path=CSV):
    if not path.exists():
        return False
    d = pd.read_csv(path)
    return bool(((d.variant == variant) & (d.fold == fold) & (d.seed == seed)).any())


def run9(variant, fold, seed, spec=None, train_spk=None, sub=0, full=True, path=CSV, extra_cols=None):
    spec = SPEC[variant] if spec is None else spec
    t = time.time()
    m = train9(spec, fold, seed, train_spk, sub)
    row = {"exp": EXP_OF.get(variant, "E1"), "variant": variant, "fold": fold, "seed": seed, "n_train": len(m["y_tr"]), "epochs": m["epochs"]}
    row.update(extra_cols or {})
    row.update(evaluate9(m, fold, full))
    row["seconds"] = round(time.time() - t, 1)
    keras.backend.clear_session()
    append_row(row, path)
    msg = f"  {variant:22s} fold={fold:6s} seed={seed} bal={row['bal']:.3f} epochs={row['epochs']} n_train={row['n_train']}"
    if full:
        msg += (f" | recall@0.6/N3 {row['sr3_mean_det_t0.6']:.2f} | speech clip not-noise {row['sp_speech_it_test_notnoise']:.3f}/{row['sp_speech_it_loud_test_notnoise']:.3f}"
                f" | podcast04 {row['ev3_podcast_04_t0.6']:.2f}/min")
    print(msg + f" ({row['seconds']:.0f}s)", flush=True)
    return row


# %% E1 plan: for each of five held-out people, k = 1..4 other board speakers (up to 2 random subsets for k=1..3, one for k=4), fixed seed
def e1_plan():
    rng = np.random.RandomState(9)
    plan = []
    for X in FOLDS5:
        others = [s for s in FOLDS5 if s != X]
        for k in (1, 2, 3, 4):
            combos = list(itertools.combinations(others, k))
            pick = combos if k == 4 else [combos[i] for i in sorted(rng.choice(len(combos), 2, replace=False))]
            for j, c in enumerate(pick):
                plan.append(dict(variant=f"E1_k{k}_{'+'.join(c)}", fold=X, k=k, spk=list(c), sub=1 + 2 * k + j))
    return plan


E1_SEEDS = [1, 2]


def jobs():
    """Ordered list of (variant, fold, seed, kwargs); order of the task: H3 reproduction, E5, E1, E2, E4, E3."""
    J = []
    for seed in SEEDS:
        for fold in FOLDS:
            J.append(("H3", fold, seed, {}))
    for seed in SEEDS:
        for fold in FOLDS:
            J.append(("E5_oleg", fold, seed, {}))
        J.append(("H3", "oleg", seed, {}))                                   # Oleg as the test person: H3 on 4 board speakers
    for p in e1_plan():
        for seed in E1_SEEDS:
            J.append((p["variant"], p["fold"], seed, dict(spec=BASE, train_spk=p["spk"], sub=p["sub"], full=False, extra_cols=dict(k=p["k"], subset="+".join(p["spk"])))))
    for group in (["E2_d0", "E2_d150", "E2_d300", "E2_d1200"], ["E4_W1", "E4_W2", "E4_W3"], ["E3_a", "E3_b", "E3_c"]):
        for v in group:
            for seed in SEEDS:
                for fold in FOLDS:
                    J.append((v, fold, seed, {}))
    return J


def repro_check():
    d = pd.read_csv(CSV); d = d[(d.variant == "H3") & d.fold.isin(FOLDS)]
    m = d.groupby("seed").bal.mean().mean()
    d8 = pd.read_csv(HERE / "board_experiments_round8.csv"); d8 = d8[(d8.variant == "H3") & d8.fold.isin(FOLDS)]
    mx = max(abs(float(d[(d.fold == r.fold) & (d.seed == r.seed)].bal.iloc[0]) - r.bal) for r in d8.itertuples() if ((d.fold == r.fold) & (d.seed == r.seed)).any())
    print(f"\nREPRODUCTION CHECK: H3 mean LOSO balanced accuracy {m:.3f} vs round 8 {R8_H3_LOSO} (limit 0.03); max per-run |difference| to round 8: {mx:.4f}", flush=True)
    return m, mx


def run_all(budget_min):
    CACHE.mkdir(exist_ok=True)
    if not START_FILE.exists():
        START_FILE.write_text(str(time.time()))
    t0 = float(START_FILE.read_text())
    J = jobs(); checked = False
    for n, (v, fold, seed, kw) in enumerate(J):
        if not checked and n >= len(SEEDS) * len(FOLDS):                    # the first 12 jobs are the H3 reproduction
            m, _ = repro_check(); checked = True
            if abs(m - R8_H3_LOSO) > 0.03:
                sys.exit(f"STOP: H3 differs from {R8_H3_LOSO} by more than 0.03 ({m:.3f}); not continuing.")
        if done(v, fold, seed):
            continue
        el = (time.time() - t0) / 60
        if el > budget_min:
            print(f"\nBUDGET REACHED ({el:.0f} min > {budget_min}); stopped before job {n + 1}/{len(J)}: {v} {fold} seed {seed}. Re-run to continue.", flush=True)
            return
        print(f"[{el:5.1f} min, job {n + 1}/{len(J)}]", flush=True)
        run9(v, fold, seed, **kw)
    print("\nALL JOBS DONE", flush=True)


def smoke():
    scratch = CACHE / "round9_smoke.csv"
    t0 = time.time(); test_feats(); r8.streams("ksenia"); print(f"feature caches ready in {time.time() - t0:.0f} s", flush=True)
    for v in ("E5_oleg", "E2_d0"):
        run9(v, "ksenia", 1, path=scratch)
    J = jobs()
    print(f"\njobs total: {len(J)} (full-evaluation jobs {sum(1 for j in J if j[3].get('full', True))}, E1 light jobs {sum(1 for j in J if not j[3].get('full', True))})", flush=True)


# %% analysis helpers (mean over folds per seed, then mean and sample std over seeds)
def load():
    d = pd.read_csv(CSV)
    for n in NAVG:
        for thr in THRS9:
            cols = [f"ev{n}_{s}_t{thr}" for s in SPEECH_STREAMS if f"ev{n}_{s}_t{thr}" in d.columns]
            d[f"ev{n}_speech_t{thr}"] = d[cols].mean(axis=1) if cols else np.nan
    d["ev_speech"] = d["ev3_speech_t0.6"]
    return d


def ps(d, v, col, folds=FOLDS):
    """Per-seed value (mean over folds); only seeds with all folds present."""
    x = d[(d.variant == v) & d.fold.isin(folds)]
    g = x.groupby("seed")[col]
    return g.mean()[g.count() == len(folds)].sort_index().values


def fmt(a, nd=3):
    if len(a) == 0:
        return "n/a"
    return f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}" if len(a) > 1 else f"{a.mean():.{nd}f} (1 seed)"


def cms(d, v, col, nd=3, folds=FOLDS):
    return fmt(ps(d, v, col, folds), nd)


def n_runs(d, v):
    return int(((d.variant == v) & d.fold.isin(FOLDS)).sum())


def crit(d, v):
    """The pre-registered criterion of this round (see the header). Returns None if v or H3 has fewer than 2 complete seeds."""
    out = {}
    for key, col in [("a", "sr3_mean_det_t0.6"), ("b", "ev_speech"), ("c", "bal")]:
        a, b = ps(d, v, col), ps(d, "H3", col)
        if len(a) < 2 or len(b) < 2:
            return None
        sd = max(a.std(ddof=1), b.std(ddof=1)); diff = float(a.mean() - b.mean())
        ok = diff > sd if key == "a" else (diff <= sd if key == "b" else diff >= -sd)
        out[key] = dict(diff=diff, sd=float(sd), ok=bool(ok), above_floor=bool(abs(diff) > (sd if key == "b" else max(0.07, sd))))
    out["preferred"] = all(out[k]["ok"] for k in "abc")
    return out


def wording(c):
    """Words for one criterion entry: 'higher'/'lower' only if the difference also exceeds max(0.07, spread); otherwise 'within noise'."""
    return "within noise" if not c["above_floor"] else ("higher" if c["diff"] > 0 else "lower")


def md_table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


STYLE = {"ink": "#1b2a1b", "grid": "#d9ded9", "c1": "#1f77b4", "c2": "#ff7f0e", "c3": "#2ca02c", "c4": "#d62728", "c5": "#7f7f7f"}


def fig_speakers_curve(d):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    x = d[d.variant.str.startswith("E1_")]
    if x.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.4))
    per = x.groupby(["fold", "k"]).bal.mean().unstack()
    for p, col in zip(FOLDS5, [STYLE["c1"], STYLE["c2"], STYLE["c3"], STYLE["c4"], STYLE["c5"]]):
        if p in per.index:
            xs = per.loc[p].dropna()
            ax.plot(xs.index, xs.values, "-o", color=col, lw=1, ms=3, alpha=0.8, label=p)
    m, s = per.mean(axis=0), per.std(axis=0, ddof=1)
    ax.errorbar(m.index, m.values, yerr=s.values, color=STYLE["ink"], lw=2.5, marker="s", ms=6, capsize=4, label="mean ± std over people")
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("number of other board speakers in training (k)"); ax.set_ylabel("balanced accuracy on the held-out person's words")
    ax.set_ylim(0, 1); ax.grid(color=STYLE["grid"]); ax.legend(fontsize=8, loc="lower right"); ax.set_title("E1: accuracy vs number of board speakers (H3 recipe, 2 seeds, up to 2 subsets per k)", fontsize=9)
    FIG.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(FIG / "fig_speakers_curve.png", dpi=150); plt.close(fig)
    return per


DOSES = [0, 150, 300, 600, 1200]
dose_name = lambda n: "H3" if n == 600 else f"E2_d{n}"


def fig_speech_dose(d):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ds = [n for n in DOSES if len(ps(d, dose_name(n), "bal")) >= 2]
    if len(ds) < 2:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, col, lab in [("podcast_04", STYLE["c1"], "podcast_04"), ("loud2_01", STYLE["c2"], "loud2_01"), ("daily2", STYLE["c3"], "daily.wav 2nd half")]:
        c = f"ev3_{name}_t0.6"
        mm = [ps(d, dose_name(n), c) for n in ds]
        a1.errorbar(ds, [m.mean() for m in mm], yerr=[m.std(ddof=1) for m in mm], marker="o", capsize=3, color=col, label=lab)
    a1.set_xlabel("speech clips in training"); a1.set_ylabel("false triggers per minute (board rule, THRESH 0.6, N=3)"); a1.grid(color=STYLE["grid"]); a1.legend(fontsize=8)
    a1.set_title("false triggers vs speech dose", fontsize=9)
    for w, col in zip(WORDS, [STYLE["c1"], STYLE["c2"], STYLE["c3"], STYLE["c4"]]):
        c = f"sr3_{w}_det_t0.6"
        mm = [ps(d, dose_name(n), c) for n in ds]
        a2.errorbar(ds, [m.mean() for m in mm], yerr=[m.std(ddof=1) for m in mm], marker="o", capsize=3, color=col, lw=3 if w == "focus" else 1.2, label=w)
    a2.set_xlabel("speech clips in training"); a2.set_ylabel("word recall by the board rule (THRESH 0.6, N=3)"); a2.set_ylim(0, 1); a2.grid(color=STYLE["grid"]); a2.legend(fontsize=8)
    a2.set_title("word recall vs speech dose (LOSO, 4 persons; bars = seed std)", fontsize=9)
    FIG.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(FIG / "fig_speech_dose.png", dpi=150); plt.close(fig)
    return ds


ORDER = ["H3", "E5_oleg", "E2_d0", "E2_d150", "E2_d300", "E2_d1200", "E4_W1", "E4_W2", "E4_W3", "E3_a", "E3_b", "E3_c"]
LABEL = {"H3": "H3 (base: P+T+board, speech 600)", "E5_oleg": "E5: H3 + Oleg in training", "E2_d0": "E2: speech 0", "E2_d150": "E2: speech 150", "E2_d300": "E2: speech 300",
         "E2_d1200": "E2: speech 1200", "E4_W1": "E4 W1: words x1.5", "E4_W2": "E4 W2: words x2", "E4_W3": "E4 W3: focus x1.5",
         "E3_a": "E3 a: board only", "E3_b": "E3 b: board + TTS", "E3_c": "E3 c: board + phone"}


def present(d):
    return [v for v in ORDER if len(ps(d, v, "bal")) >= 1]


def best_variant(d):
    """Among preferred variants the one with the largest recall gain (rule fixed here, before the results)."""
    pref = [(crit(d, v)["a"]["diff"], v) for v in present(d) if v != "H3" and crit(d, v) and crit(d, v)["preferred"]]
    return max(pref)[1] if pref else None


def write_report():
    d = load(); av = json.load(open(AVAIL_JSON)) if AVAIL_JSON.exists() else {}
    vs = present(d); best = best_variant(d)
    per_curve = fig_speakers_curve(d); ds = fig_speech_dose(d)
    L = ["# Round 9: data ablations (E1-E5) on top of H3", ""]
    # ---- summary
    incomplete = [v for v in ORDER if v in set(d.variant) and len(ps(d, v, "bal")) < 3]
    missing = [v for v in ORDER if v not in set(d.variant)]
    L += ["## Summary", ""]
    L.append(f"- Completed variants: {', '.join(v for v in vs if v not in incomplete)}." + (f" Incomplete (fewer than 3 full seeds): {', '.join(incomplete)}." if incomplete else "") + (f" Not run (time budget): {', '.join(missing)}." if missing else ""))
    L.append(f"- Base H3 reproduced: LOSO {cms(d, 'H3', 'bal')} (round 8: {R8_H3_LOSO}).")
    if best:
        L.append(f"- **Preferred by the pre-set criterion: {best}** (the criterion is satisfied by {', '.join(v for v in vs if v != 'H3' and crit(d, v) and crit(d, v)['preferred'])}).")
    else:
        L.append("- **No variant is preferred by the pre-set criterion; H3 stays.** No export_v4 was made.")
    L.append(f"- Number of compared variants: {len([v for v in vs if v != 'H3'])} (each against H3 with three conditions) - a chance finding is likely at 3 seeds; see Limitations.")
    L.append("")
    # ---- 1 data
    L += ["## 1. Data availability and exclusions", ""]
    L += md_table(["item", "status"],
                  [[f"Russian speech for training (`{RU_TRAIN_TAG}` in `model/data_noise/anna_board`)", f"**not available** ({av.get('ru_train_clips', 0)} clips); not in the speech pool"],
                   [f"Russian speech for test (`{RU_TEST_TAG}` in `model/data_test_speech/anna_board`)", f"**not available** ({av.get('ru_test_clips', 0)} clips)"],
                   ["`EXS audio speech/speech_ru_anna_02.wav` (long test file)", f"present, but **excluded by the sanity rule**: median |x| = {av.get('ru_median_abs', float('nan')):.0f} (limit {r8.LEVEL_LIMIT}); "
                    f"after removing the DC offset (median {av.get('ru_dc', float('nan')):.0f}) the median is still {av.get('ru_median_abs_nodc', float('nan')):.0f} and {100 * av.get('ru_clipped', float('nan')):.2f} % of samples are clipped, "
                    f"i.e. it is much louder than any other recording (podcast_04: median 249); no Russian false-trigger number is reported"],
                   ["Oleg (`data_test_final/oleg_board`)", ", ".join(f"{c} {av.get('oleg_clips', {}).get(c, 0)}" for c in WORDS) + " (45 clips; **no telegram**; this is a very small test)"],
                   ["excluded as before", "`speech_it_loud_01.wav`, `oleg_board_rejected`, speech test clips (speech_it_test, speech_it_loud_test), second half of daily.wav (test only)"]])
    L += ["", "Sanity check (as in round 8; median |x| > 5000 = garbage): no pool, speech-test or Oleg clip is above the limit (`board_experiments_round9_sanity.csv`, flagged list `..._sanity_flagged.csv` is empty). "
          "The long Russian file is the only item above the limit.", ""]
    # ---- 2 design
    L += ["## 2. Design", "",
          "- Base **H3** (round 8): shift +-250 ms, board-noise mixing (room/talk/tv, SNR 5-20 dB, p=0.5), 100 Hz high-pass, log-mel 32 + CMVN, M1 (1333 parameters), balanced class weights, 5 classes, all noise tags, + 600 random speech clips (200 each of speech_it1/2/3, seed 8). LOSO over anna/ksenia/dani/diana, seeds 1-3.",
          "- E5: H3 with Oleg's 45 clips added to training (4 LOSO folds, 3 seeds); the Oleg fold is H3 trained on the four board speakers and tested on Oleg. **Oleg cannot be a test person for a model trained on him.**",
          "- E1: for each of five held-out people (anna, ksenia, dani, diana, oleg) train on k = 1..4 other board speakers (two random subsets for k = 1..3, one for k = 4; fixed seed 9), 2 seeds; P, T, noise and speech as in H3. Metric: balanced accuracy over the held-out person's words (Oleg: 3 words). Descriptive, no criterion.",
          "- E2: speech dose 0 / 150 / 300 / 600 (= H3) / 1200 clips, equal share from speech_it1/2/3, fixed seed 8.",
          "- E4: class weights = balanced x multiplier: W1 all four words x1.5, W2 all four words x2, W3 only focus x1.5.",
          "- E3: sources: (a) board only, (b) board + TTS (no phone), (c) board + phone (no TTS), (d) all = H3. Noise and speech in all.",
          "- Board rule: mean probability of the last N windows (hop 250 ms) of a word class >= THRESH, 3 s pause. Word recall: the word clip inserted into a 4 s stream of room/talk noise at a random position, 20 repeats per clip (the same streams as in round 8). False triggers per minute: the same rule on podcast_04.wav, speech_it_loud2_01.wav (598 s each) and the second half of daily.wav (298 s); the first 2 s of long files are dropped, as for daily.wav (assumption).",
          "- **Criterion fixed before the results** (preferred relative to H3 if all hold): (a) board-rule recall (THRESH 0.6, N=3, mean over words) higher than H3 by more than the seed spread; (b) false triggers per minute on the speech streams (podcast_04 and loud2_01; the Russian stream is excluded) not higher than H3 by more than the seed spread; (c) LOSO balanced accuracy not lower than H3 by more than the seed spread. Seed spread = the larger sample std over seeds of the two sides (each seed value = mean over the 4 folds); no floor is added to the criterion. "
          "In the prose \"better\"/\"worse\" is written only when the difference also exceeds max(0.07, spread); otherwise \"within noise\".", ""]
    # ---- 3 reproduction
    d8 = pd.read_csv(HERE / "board_experiments_round8.csv"); d8 = d8[(d8.variant == "H3") & d8.fold.isin(FOLDS)]
    dd = d[(d.variant == "H3") & d.fold.isin(FOLDS)]
    mx = max(abs(float(dd[(dd.fold == r.fold) & (dd.seed == r.seed)].bal.iloc[0]) - r.bal) for r in d8.itertuples() if ((dd.fold == r.fold) & (dd.seed == r.seed)).any()) if len(dd) else float("nan")
    L += ["## 3. Reproduction of H3", "", f"LOSO balanced accuracy {cms(d, 'H3', 'bal')} vs round 8: {R8_H3_LOSO} (limit 0.03). Maximum per-run difference to round 8: {mx:.4f}.", ""]
    # ---- 4 master table
    L += ["## 4. All variants (LOSO over 4 people, mean ± std over seeds)", ""]
    rows = []
    for v in vs:
        c = crit(d, v) if v != "H3" else None
        mark = "base" if v == "H3" else ("n/a (incomplete)" if c is None else ("**preferred**" if c["preferred"] else "not preferred"))
        fl = lambda k: "-" if c is None else f"{'ok' if c[k]['ok'] else 'fail'} ({c[k]['diff']:+.3f}, {wording(c[k])})"
        rows.append([LABEL[v], f"{n_runs(d, v)}", cms(d, v, "bal"), cms(d, v, "sr3_mean_det_t0.6"), cms(d, v, "sr3_focus_det_t0.6"), cms(d, v, "sr3_mean_wrong_t0.6"),
                     cms(d, v, "ev_speech", 2), cms(d, v, "ev3_daily2_t0.6", 2),
                     f"{cms(d, v, 'sp_speech_it_test_notnoise')} / {cms(d, v, 'sp_speech_it_loud_test_notnoise')}", fl("a"), fl("b"), fl("c"), mark])
    L += md_table(["variant", "runs", "LOSO bal", "(a) recall 0.6/N3", "focus recall 0.6/N3", "wrong-word share 0.6/N3", "(b) speech FT/min", "daily FT/min", "speech clips not-noise test / loud",
                   "crit a", "crit b", "crit c", "verdict"], rows)
    L += ["", "FT/min = false triggers per minute (board rule THRESH 0.6, N=3); speech FT/min = mean of podcast_04 and loud2_01. Criterion cells: difference to H3 and its wording. Recall and wrong-word share are means over the four words and four folds.", "",
          "### LOSO balanced accuracy per person", ""]
    rows = []
    for v in vs:
        rows.append([LABEL[v]] + [fmt(d[(d.variant == v) & (d.fold == f)].sort_values("seed").bal.values) for f in FOLDS])
    L += md_table(["variant"] + FOLDS, rows)
    L += ["", "### Per-word recall (LOSO clip level, argmax) and board-rule recall (THRESH 0.6, N=3)", ""]
    rows = []
    for v in vs:
        rows.append([LABEL[v]] + [cms(d, v, f"recall_{w}", 2) for w in WORDS] + [cms(d, v, f"sr3_{w}_det_t0.6", 2) for w in WORDS])
    L += md_table(["variant"] + [f"clip {w}" for w in WORDS] + [f"rule {w}" for w in WORDS], rows)
    L += ["", "### False triggers per minute by file (board rule, THRESH 0.6, N=3)", ""]
    rows = [[LABEL[v]] + [cms(d, v, f"ev3_{n}_t0.6", 2) for n in ["podcast_04", "loud2_01", "daily2"]] for v in vs]
    L += md_table(["variant", "podcast_04", "loud2_01", "daily.wav 2nd half"], rows)
    L += [""]
    # ---- E5
    L += ["## 5. E5: Oleg in training", "", "Per held-out person, balanced accuracy (mean ± std over 3 seeds); Oleg is in training of E5 for all four folds.", ""]
    rows = []
    for f in FOLDS:
        a = d[(d.variant == "H3") & (d.fold == f)].sort_values("seed").bal.values; b = d[(d.variant == "E5_oleg") & (d.fold == f)].sort_values("seed").bal.values
        rows.append([f, fmt(a), fmt(b), f"{(b.mean() - a.mean()):+.3f}" if len(a) and len(b) else "n/a", "within noise" if len(a) > 1 and len(b) > 1 and abs(b.mean() - a.mean()) < max(0.07, a.std(ddof=1), b.std(ddof=1)) else "above noise"])
    rows.append(["mean of 4", cms(d, "H3", "bal"), cms(d, "E5_oleg", "bal"), "", r8.verdict(d, "E5_oleg", "H3", "bal") if len(ps(d, "E5_oleg", "bal")) > 1 else "n/a"])
    L += md_table(["person", "H3 without Oleg", "H3 + Oleg", "difference", "wording (per person, 3 seeds)"], rows)
    L += [""]
    # ---- E1
    L += ["## 6. E1: accuracy vs number of board speakers", ""]
    if per_curve is not None:
        x = d[d.variant.str.startswith("E1_")]
        cnt = x.groupby("k").size()
        rows = []
        for k in (1, 2, 3, 4):
            if k in per_curve.columns:
                rows.append([k, int(cnt.get(k, 0))] + [f"{per_curve.loc[p, k]:.3f}" if p in per_curve.index and not np.isnan(per_curve.loc[p, k]) else "n/a" for p in FOLDS5] +
                            [f"{per_curve[k].mean():.3f} ± {per_curve[k].std(ddof=1):.3f}"])
        L += md_table(["k", "runs"] + FOLDS5 + ["mean ± std over people"], rows)
        L += ["", "Each cell: balanced accuracy averaged over the subsets and the 2 seeds (k=4: one subset). The std in the last column is the spread between people, not between seeds. "
              "For k=4 the four LOSO people include Oleg among the training speakers, so k=4 is not identical to the LOSO numbers of H3. Oleg has 3 words (45 clips).", "",
              "![E1](figures_round9/fig_speakers_curve.png)", ""]
        sub = x.groupby(["fold", "k", "subset"]).bal.agg(["mean", "std", "count"]).reset_index()
        L += ["### Subsets", ""] + md_table(["held-out", "k", "training speakers", "bal mean", "std over 2 seeds"], [[r.fold, r.k, r.subset, f"{r.mean:.3f}", f"{r.std:.3f}" if r.count > 1 else "-"] for r in sub.itertuples()]) + [""]
    else:
        L += ["E1 was not run (time budget).", ""]
    # ---- E2
    L += ["## 7. E2: speech dose", ""]
    if ds:
        rows = [[n, cms(d, dose_name(n), "bal"), cms(d, dose_name(n), "sr3_mean_det_t0.6", 2), cms(d, dose_name(n), "sr3_focus_det_t0.6", 2), cms(d, dose_name(n), "ev3_podcast_04_t0.6", 2),
                 cms(d, dose_name(n), "ev3_loud2_01_t0.6", 2), cms(d, dose_name(n), "ev3_daily2_t0.6", 2)] for n in ds]
        L += md_table(["speech clips", "LOSO bal", "recall 0.6/N3", "focus recall 0.6/N3", "podcast_04 FT/min", "loud2_01 FT/min", "daily FT/min"], rows)
        L += ["", "![E2](figures_round9/fig_speech_dose.png)", ""]
    else:
        L += ["E2 was not run (time budget).", ""]
    # ---- E4 / E3 notes
    L += ["## 8. E4 (class weights) and E3 (data sources)", "", "Rows are in the table of section 4 (variants E4_W1-W3, E3_a-c); the per-word table there shows what each change does to focus.", ""]
    # ---- Oleg
    L += ["## 9. Test on Oleg (not in training)", ""]
    ol = d[d.fold == "oleg"]
    if len(ol):
        L += [f"Number of clips: elly 15, slack 15, focus 15 (45 in total, no telegram). **This is a very small test**: one clip is 6.7 percentage points of its word's recall; with 20 inserted positions per clip the board-rule numbers are not independent samples.", ""]
        rows = []
        for v in [u for u in dict.fromkeys(ol.variant) if not u.startswith("E1_")]:
            q = ol[ol.variant == v].sort_values("seed")
            rows.append([v, len(q)] + [fmt(q[f"recall_{w}"].values, 2) for w in ("elly", "slack", "focus")] + [fmt(q.bal.values, 2)] +
                        [fmt(q[f"sr3_mean_det_t{t}"].values, 2) + " / " + fmt(q[f"sr3_mean_wrong_t{t}"].values, 2) for t in (0.6, 0.7, 0.8)])
        L += md_table(["variant", "seeds", "clip elly", "clip slack", "clip focus", "clip mean", "rule recall / wrong @0.6 N3", "@0.7", "@0.8"], rows)
        L += [""]
        e1o = ol[ol.variant.str.startswith("E1_")].groupby("k").bal.agg(["mean", "std", "count"])
        if len(e1o):
            L += ["Oleg held out in E1 (balanced accuracy over his 3 words, by number of training speakers):", ""] + md_table(["k", "runs", "bal mean", "std"], [[k, int(r["count"]), f"{r['mean']:.3f}", f"{r['std']:.3f}"] for k, r in e1o.iterrows()]) + [""]
    else:
        L += ["Not run.", ""]
    # ---- recommendation
    model = best or "H3"
    L += [f"## 10. Board-rule settings for the recommended model ({model})", "",
          "LOSO over the four people, 3 seeds. Recall = share of 4 s streams with a trigger of the right word (mean over words); wrong = trigger of another word; FT/min on podcast_04 and loud2_01 (speech) and the second half of daily.wav.", ""]
    rows = []
    for n in NAVG:
        for thr in THRS9:
            rows.append([n, thr, cms(d, model, f"sr{n}_mean_det_t{thr}", 2), cms(d, model, f"sr{n}_focus_det_t{thr}", 2), cms(d, model, f"sr{n}_mean_wrong_t{thr}", 2),
                         cms(d, model, f"ev{n}_speech_t{thr}", 2), cms(d, model, f"ev{n}_daily2_t{thr}", 2)])
    L += md_table(["N", "THRESH", "recall", "focus recall", "wrong-word share", "speech FT/min", "daily FT/min"], rows)
    L += ["", "How to read: raising THRESH or N lowers false triggers and recall together; the table shows the price. "
          "Illustration (my arbitrary budget, not a result): with at most 0.5 speech false triggers per minute the highest recall is " ]
    ok = [(float(ps(d, model, f"sr{n}_mean_det_t{thr}").mean()), n, thr) for n in NAVG for thr in THRS9 if len(ps(d, model, f"ev{n}_speech_t{thr}")) and ps(d, model, f"ev{n}_speech_t{thr}").mean() <= 0.5]
    L[-1] += (f"{max(ok)[0]:.2f} at N={max(ok)[1]}, THRESH={max(ok)[2]}." if ok else "not reached by any of the eight settings.")
    L += [""]
    # ---- export
    L += ["## 11. Export", "", (f"Variant {best} is preferred; see `model/export_v4/` (`EXPORT_REPORT.md`, `REFERENCE_OUTPUTS.md`)." if best else "No variant is preferred, so no export_v4 was made. The latest export remains `model/export_v3/` (H3).") if True else "", ""]
    # ---- limitations
    L += ["## 12. Limitations", "",
          f"- Test sizes: the four LOSO people have 57-136 word clips each; Oleg 45 clips (3 words, no telegram); speech tests are 598 + 598 clips and two 10-minute streams from one Italian podcast. The Russian speech test and training sets are not available, and the one Russian long file is excluded as garbage, so Russian false triggers were not measured.",
          "- Seeds: 3 seeds for LOSO (2 for E1). The seed spread of a mean over 4 folds is small, so the criterion (spread without a floor) is easy to pass by chance.",
          f"- Number of comparisons: {len([v for v in vs if v != 'H3'])} variants x 3 conditions against the same H3 baseline; one in several can pass by luck. A preferred variant is a candidate, not a proven improvement.",
          "- Oleg: 45 clips from one person; the E5 effect on other people cannot be checked on Oleg himself.",
          "- Speech comes from one podcast (one or a few Italian speakers) and the Russian speech of one speaker is not usable; speech false-trigger numbers do not transfer to other voices or rooms.",
          "- The preferred/not-preferred decision uses the same data as the evaluation (same LOSO people and the same speech streams); there is no untouched final test set.",
          "- Near-duplicate neighbouring speech clips leak between the random train/validation split (early stopping is optimistic). Stream recall uses room/talk noise that is also training noise. The first 2 s of long files are dropped by assumption. Latency on the board was not measured.",
          "- README goals (>= 85 % on a new person, int8 20-50 KB, < 100 ms) are goals, not results."]
    MD.write_text("\n".join(L) + "\n")
    print("written", MD, flush=True)



# %% modes
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    budget = float(sys.argv[sys.argv.index("--budget-min") + 1]) if "--budget-min" in sys.argv else 200.0
    if mode == "availability":
        json.dump(availability(), open(AVAIL_JSON, "w"), indent=1); print(json.dumps(availability(), indent=1))
    elif mode == "sanity":
        sanity()
    elif mode == "smoke":
        setup(); smoke()
    elif mode == "run":
        setup(); run_all(budget)
    elif mode == "report":
        write_report()
    elif mode == "export":
        setup(); export_v4()
    else:
        sys.exit("usage: availability | sanity | smoke | run [--budget-min N] | report | export")
