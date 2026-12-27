# %% [markdown]
# Round 9b: adapting H3 to a new person with pseudo-labels (E6) and with a few labelled clips (E7).
# Usage (from the project root, project venv):
#   .venv/bin/python -u model/board_experiments_round9b.py smoke              # 1 person, 1 split, 1 seed: S0, S1a, S2, R8 (scratch csv) + time estimate
#   .venv/bin/python -u model/board_experiments_round9b.py run [--budget-min N]   # everything, resumable
#   .venv/bin/python -u model/board_experiments_round9b.py report             # writes board_experiments_round9b.md
# Every evaluated model appends one row to model/board_experiments_round9b.csv.
#
# Protocol. For a person X (anna, ksenia, dani, diana) the base model is H3 of round 8 trained WITHOUT X (the same recipe and seeds as round 8/9, i.e. the LOSO model).
# X's word clips are split at random, stratified by word, into a POOL (labels hidden) and a TEST half; 2 different random splits, 2 seeds (1, 2).
#   S0   the base model unchanged
#   S1a  the base model labels the pool; clips with max word probability >= 0.9 and argmax != noise are added with the PSEUDO-labels; retrain from scratch
#   S1b  the same with threshold 0.7
#   S2   oracle: the whole pool with the true labels; retrain from scratch
#   R4/R8/R16  B random pool clips with true labels; retrain from scratch
#   U4/U8/U16  the B pool clips with the lowest max probability of the base model, true labels; retrain from scratch
# "Retrain from scratch" = the H3 recipe (same seed, same data as the base model, same augmentation) plus X's added clips. Added clips are repeated x3 in the training set
# (after the train/validation split of the base data: they are never in the validation part) and, being word clips, every repetition also gets the usual 2 augmented copies.
# Test half of X is never used for anything but evaluation. Oleg is skipped: it needs >= 16 clips per word (pool + test halves of >= 8) and Oleg has 15 per word, no telegram.
# Metrics on the test half: (1) balanced accuracy over words (clip level, argmax); (2) board-rule word recall (clip inserted in a 4 s noise stream, 20 random positions per clip,
# THRESH 0.6, N=3, 3 s pause; the same fixed streams as in rounds 8/9); (3) false triggers on speech (clip share argmax != noise on speech_it_test / speech_it_loud_test;
# board-rule triggers per minute on podcast_04, loud2_01 (speech) and the second half of daily.wav at THRESH 0.6, N=3). Must not grow compared with S0.
# "within noise": the difference to S0 is smaller than max(std of S0, std of the variant) over the (split, seed) runs of that person (no 0.07 floor, as in round 9).

# %%
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow import keras

import board_experiments_round9 as r9

r8, r7, r6, bm = r9.r8, r9.r7, r9.r6, r9.bm
HERE, ROOT, CACHE = r9.HERE, r9.ROOT, r9.CACHE
CSV = HERE / "board_experiments_round9b.csv"
MD = HERE / "board_experiments_round9b.md"
FOLDS, WORDS, CLASSES = r9.FOLDS, r9.WORDS, r9.CLASSES
SEEDS_B, SPLITS = [1, 2], [0, 1]
REPEAT = 3                                              # added clips are repeated x3
BUDGETS = [4, 8, 16]
VARIANTS = ["S0", "S1a", "S1b", "S2"] + [f"R{b}" for b in BUDGETS] + [f"U{b}" for b in BUDGETS]
START_FILE = CACHE / "round9b_start.txt"
MIN_PER_WORD = 16                                       # Oleg (15 per word) is skipped by this rule


# %% data split
def split_person(X, j):
    """Stratified random half/half split of X's word clips (positions within the person's block of the pool): returns (pool, test) position arrays."""
    y = r6.Y[r6.SRC == X]
    rng = np.random.RandomState(100 + j + 7 * FOLDS.index(X))
    pool, test = [], []
    for w in range(4):
        p = rng.permutation(np.where(y == w)[0]); h = len(p) // 2
        pool += list(p[:h]); test += list(p[h:])
    return np.sort(pool), np.sort(test)


# %% base model (cached on disk) and adaptive retraining
def base_model(X, seed):
    """H3 trained without X (identical to the round 8/9 LOSO model); weights cached in .round8_cache."""
    p = CACHE / f"base9b_{X}_{seed}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True); m = dict(model=r6.build_model(), mean=z["mean"], std=z["std"])
        m["model"].set_weights([z[f"w{i}"] for i in range(int(z["n"]))]); return m
    m = r9.train9(r9.BASE, X, seed)
    w = m["model"].get_weights()
    np.savez(p, n=len(w), mean=m["mean"], std=m["std"], **{f"w{i}": a for i, a in enumerate(w)})
    return m


def train_adapt(X, seed, add_idx, add_lab):
    """H3 recipe without X plus X's clips add_idx (pool indices) with labels add_lab (true or pseudo), each repeated x3 in the training part only."""
    spec = r9.BASE
    noise_idx = np.where((r6.SRC == "N") & np.isin(r6.TAG, list(r9.NOISE)))[0]
    noise_idx = np.sort(np.concatenate([noise_idx, r9.speech_pool(spec["speech"])]))
    spk = [f for f in FOLDS if f != X]
    idx = np.concatenate([np.where(r6.SRC == "P")[0], np.where(r6.SRC == "T")[0], noise_idx] + [np.where(r6.SRC == f)[0] for f in spk])
    rng = np.random.RandomState(seed * 100 + FOLDS.index(X))
    r6.seed_all(seed)
    model = r6.build_model()
    pos_tr, pos_va = train_test_split(np.arange(len(idx)), test_size=0.15, stratify=r6.Y[idx], random_state=seed)
    tr, va = idx[pos_tr], idx[pos_va]
    F = r6.pool_feats(True)
    tr_all = np.concatenate([tr, np.tile(np.asarray(add_idx, dtype=int), REPEAT)]).astype(int)
    y_all = np.concatenate([r6.Y[tr], np.tile(np.asarray(add_lab, dtype=np.int64), REPEAT)])
    X_tr, y_tr = F[tr_all], y_all
    cfg = dict(shift=True, mix=True, hp=True)
    pool_noise = r6.AUD[(r6.SRC == "N") & np.isin(r6.TAG, r6.MIX_TAGS)]
    src = np.where(y_all < 4)[0]                                         # word clips (also the added ones): K augmented copies each
    copies = [r6.aug_clip(r6.AUD[tr_all[i]], cfg, rng, pool_noise) for i in src for _ in range(r6.K_COPIES)]
    X_tr = np.concatenate([X_tr, r6.feat(np.stack(copies), True)])
    y_tr = np.concatenate([y_tr, np.repeat(y_all[src], r6.K_COPIES)])
    mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32); std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    ep = r9.fit9(model, X_tr, y_tr, F[va], r6.Y[va], mean, std, r9.BASE["cwm"])
    return dict(model=model, mean=mean, std=std, epochs=ep, y_tr=y_tr)


# %% evaluation on the test half
def evaluate_half(m, X, test_pos):
    """Metrics on the test half of X (positions in X's block). Includes the false-trigger metrics (speech and daily)."""
    out = {}
    te = np.where(r6.SRC == X)[0][test_pos]
    p = r9.predict(m, r6.pool_feats(True)[te]).argmax(axis=1); y = r6.Y[te]
    rec = {w: float((p[y == w] == w).mean()) for w in range(4) if (y == w).any()}
    out["bal"] = float(np.mean(list(rec.values()))); out["acc"] = float((p == y).mean())
    out.update({f"recall_{WORDS[w]}": r for w, r in rec.items()})
    f, lab = r8.streams(X)
    rows = (np.asarray(test_pos)[:, None] * r8.REPS * r8.NW + np.arange(r8.REPS * r8.NW)[None, :]).reshape(-1)        # stream windows of the test clips
    out.update(r9.stream_rates9(r9.predict(m, f[rows]), np.repeat(r6.Y[te], r8.REPS), 0.6, 3, "sr3"))
    tfe = r9.test_feats()
    for t, F in tfe["sp"].items():
        out[f"sp_{t}_notnoise"], out[f"sp_{t}_word09"] = r8.clip_shares(r9.predict(m, F))
    for name, F in tfe["long"].items():
        out[f"ev3_{name}_t0.6"] = len(r8.board_events(r9.predict(m, F), 0.6, 3)) / r8.minutes(len(F))
    return out


def selection(variant, pr_pool, pool_y, rng_key):
    """Returns (pool positions added, labels, info) for a variant, given the base model's probabilities on the pool clips."""
    if variant in ("S1a", "S1b"):
        thr = 0.9 if variant == "S1a" else 0.7
        keep = np.where((pr_pool[:, :4].max(axis=1) >= thr) & (pr_pool.argmax(axis=1) < 4))[0]
        lab = pr_pool[keep].argmax(axis=1)
        return keep, lab, dict(n_added=len(keep), pseudo_acc=float((lab == pool_y[keep]).mean()) if len(keep) else np.nan)
    if variant == "S2":
        k = np.arange(len(pool_y)); return k, pool_y, dict(n_added=len(k))
    B = int(variant[1:])
    if variant[0] == "R":
        k = np.sort(np.random.RandomState(rng_key + B).choice(len(pool_y), B, replace=False))
    else:
        k = np.sort(np.argsort(pr_pool.max(axis=1), kind="stable")[:B])         # lowest max probability = most uncertain
    return k, pool_y[k], dict(n_added=len(k), **{f"sel_{WORDS[w]}": int((pool_y[k] == w).sum()) for w in range(4)})


def done(person, split, seed, variant, path=CSV):
    if not path.exists():
        return False
    d = pd.read_csv(path)
    return bool(((d.person == person) & (d.split == split) & (d.seed == seed) & (d.variant == variant)).any())


def run_unit(X, j, seed, variants=VARIANTS, path=CSV, t_start=None, budget_min=None):
    """One (person, split, seed) unit: S0 and all adaptive variants."""
    t = time.time()
    pool_pos, test_pos = split_person(X, j)
    base = base_model(X, seed)
    te_all = np.where(r6.SRC == X)[0]
    pool_idx, pool_y = te_all[pool_pos], r6.Y[te_all[pool_pos]]
    pr_pool = r9.predict(base, r6.pool_feats(True)[pool_idx])
    key = 1000003 * (FOLDS.index(X) + 1) + 1009 * j + 31 * seed
    info0 = dict(person=X, split=j, seed=seed, n_pool=len(pool_pos), n_test=len(test_pos))
    for v in variants:
        if done(X, j, seed, v, path):
            continue
        if budget_min is not None and (time.time() - t_start) / 60 > budget_min:
            print(f"BUDGET REACHED, stopped inside unit {X} split {j} seed {seed} before {v}", flush=True); return False
        tv = time.time()
        row = dict(info0, variant=v)
        if v == "S0":
            m = base; row.update(n_added=0)
        else:
            k, lab, info = selection(v, pr_pool, pool_y, key)
            row.update(info)
            if len(k) == 0:                                              # nothing added: the retrained model would equal the base model
                m = base; row["note"] = "no clips added; base model"
            else:
                m = train_adapt(X, seed, pool_idx[k], lab); row["epochs"] = m["epochs"]
        row.update(evaluate_half(m, X, test_pos))
        row["seconds"] = round(time.time() - tv, 1)
        if m is not base:
            keras.backend.clear_session()
        r9.append_row(row, path)
        print(f"  {X:7s} split={j} seed={seed} {v:4s} added={row['n_added']:3d} bal={row['bal']:.3f} rule recall {row['sr3_mean_det_t0.6']:.2f} podcast04 {row['ev3_podcast_04_t0.6']:.2f}/min "
              f"speech not-noise {row['sp_speech_it_test_notnoise']:.3f}/{row['sp_speech_it_loud_test_notnoise']:.3f} ({row['seconds']:.0f}s)", flush=True)
    print(f"  unit {X} split {j} seed {seed}: {time.time() - t:.0f}s", flush=True)
    return True


def eligible():
    """The four LOSO persons always take part. Oleg (15 clips per word, no telegram) fails MIN_PER_WORD and is skipped."""
    assert not all((r6.Y[r6.SRC == "oleg"] == w).sum() >= MIN_PER_WORD for w in range(4)), "Oleg would qualify: extend the script"
    return list(FOLDS)


def smoke():
    scratch = CACHE / "round9b_smoke.csv"
    t0 = time.time(); r9.test_feats(); r8.streams("ksenia"); print(f"feature caches ready in {time.time() - t0:.0f} s", flush=True)
    t1 = time.time(); base_model("ksenia", 1); tb = time.time() - t1; print(f"base model (train or cache load): {tb:.0f} s", flush=True)
    ts = time.time()
    run_unit("ksenia", 0, 1, ["S0", "S1a", "S2", "R8"], scratch)
    d = pd.read_csv(scratch)
    for v in ["S1a", "S2", "R8"]:
        r = d[d.variant == v].iloc[0]; print(f"  {v}: added {int(r.n_added)}, pool {int(r.n_pool)}, test {int(r.n_test)}, seconds {r.seconds}", flush=True)
    t_adapt = float(d[d.variant != "S0"].seconds.mean())
    persons = eligible(); n_units = len(persons) * len(SPLITS) * len(SEEDS_B)
    est = len(persons) * len(SEEDS_B) * tb + n_units * 9 * t_adapt
    print(f"\nmean adaptive run {t_adapt:.0f} s; base {tb:.0f} s; persons {persons}; units {n_units} x 9 retrainings + {len(persons) * len(SEEDS_B)} base trainings "
          f"=> estimate {est / 60:.0f} min (budget 180 min)", flush=True)


def run_all(budget_min):
    CACHE.mkdir(exist_ok=True)
    if not START_FILE.exists():
        START_FILE.write_text(str(time.time()))
    t0 = float(START_FILE.read_text())
    for j in SPLITS:
        for seed in SEEDS_B:
            for X in eligible():
                if not run_unit(X, j, seed, t_start=t0, budget_min=budget_min):
                    return
    print("\nALL UNITS DONE", flush=True)


# %% report
def ms(a, nd=3):
    a = np.asarray(a, dtype=float); a = a[~np.isnan(a)]
    return "n/a" if len(a) == 0 else (f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}" if len(a) > 1 else f"{a.mean():.{nd}f}")


def noise_word(v, s0):
    """Difference to S0 (paired by person/split/seed) and the wording: 'within noise' if |mean diff| < max(std of both)."""
    v, s0 = np.asarray(v, float), np.asarray(s0, float)
    if len(v) < 2:
        return "n/a"
    diff = v.mean() - s0.mean(); sd = max(v.std(ddof=1), s0.std(ddof=1))
    return f"{diff:+.3f}, within noise" if abs(diff) < sd else f"{diff:+.3f}, above noise"


def write_report():
    d = pd.read_csv(CSV)
    persons = [X for X in FOLDS if X in set(d.person)]
    complete = {X: sorted(set(map(tuple, d[(d.person == X)][["split", "seed"]].drop_duplicates().values)))
                for X in persons}
    vs = [v for v in VARIANTS if v in set(d.variant)]
    METR = [("bal", "balanced accuracy (test half)", 3), ("sr3_mean_det_t0.6", "board-rule word recall (0.6, N=3)", 3), ("sr3_mean_wrong_t0.6", "board-rule wrong-word share", 3)]
    FT = [("ev3_podcast_04_t0.6", "podcast_04 FT/min", 2), ("ev3_loud2_01_t0.6", "loud2_01 FT/min", 2), ("ev3_daily2_t0.6", "daily 2nd half FT/min", 2),
          ("sp_speech_it_test_notnoise", "speech_it_test not-noise", 3), ("sp_speech_it_loud_test_notnoise", "speech_it_loud_test not-noise", 3)]
    def table(col, nd):
        rows = []
        for v in vs:
            r = [v]
            for X in persons:
                q = d[(d.person == X) & (d.variant == v)]; r.append(ms(q[col], nd))
            allq = d[d.variant == v].groupby(["split", "seed"])[col].mean()          # mean over persons per (split, seed)
            s0 = d[d.variant == "S0"].groupby(["split", "seed"])[col].mean()
            common = allq.index.intersection(s0.index)
            r += [ms(allq, nd), noise_word(allq[common], s0[common]) if v != "S0" else "-"]
            rows.append(r)
        return r9.md_table(["variant"] + persons + ["mean of persons", "difference to S0"], rows)
    L = ["# Round 9b: pseudo-labels (E6) and active learning (E7) as adaptation to a new person", ""]
    L += ["## Summary", ""]
    n_runs = len(d)
    L.append(f"- Evaluated rows: {n_runs}; persons: {', '.join(persons)}; (split, seed) units finished per person: " + ", ".join(f"{X} {len(complete[X])}/4" for X in persons) + ".")
    L.append("- Oleg was skipped: 15 clips per word and no telegram (rule: at least 16 clips per word so that pool and test halves have >= 8).")
    L.append("- Russian speech test (`speech_ru_anna_test`) is not available (see round 9); speech false triggers are measured on speech_it_test, speech_it_loud_test, podcast_04, loud2_01 and the second half of daily.wav.")
    bal = d.groupby("variant").bal.mean()
    L.append("- Mean balanced accuracy over persons and runs: " + ", ".join(f"{v} {bal[v]:.3f}" for v in vs) + " (see the tables for the spread and the wording).")
    L += ["", "## 1. Protocol", "",
          "Base model: H3 of round 8 trained without the person (the LOSO model; seeds 1 and 2). The person's word clips are split at random, stratified by word, into a pool (labels hidden) and a test half; two different splits per person. "
          "Retraining means the H3 recipe from scratch plus the added clips; added clips are repeated **x3** in the training part (never in validation), and every repetition gets the usual 2 augmented copies (so a clip is 3 originals + 6 augmented). "
          "Variants: S0 base; S1a / S1b pseudo-labels with max word probability >= 0.9 / 0.7 and argmax != noise; S2 oracle (whole pool, true labels); R4/R8/R16 random B clips; U4/U8/U16 the B most uncertain clips (lowest max probability of the base model). "
          "Each cell is the mean ± std over the (split, seed) runs of that person (4 runs); the last two columns use the mean over persons per (split, seed). "
          "\"within noise\" = the difference to S0 is smaller than the larger of the two stds. Test halves have about 14-34 clips; one clip is 3-7 points of a word's recall.", ""]
    for col, title, nd in METR:
        L += [f"## 2. {title}", ""] + table(col, nd) + [""]
    L += ["## 3. False triggers (must not grow compared with S0)", ""]
    for col, title, nd in FT:
        L += [f"### {title}", ""] + table(col, nd) + [""]
    L += ["## 4. E6: added pseudo-labelled clips", ""]
    rows = []
    for v in ["S1a", "S1b", "S2"]:
        if v not in vs:
            continue
        for X in persons:
            q = d[(d.person == X) & (d.variant == v)]
            rows.append([v, X, ms(q.n_pool, 1), ms(q.n_added, 1), ms(q.pseudo_acc, 3) if v != "S2" else "1.000 (true)"])
    L += r9.md_table(["variant", "person", "pool size", "added clips", "share of correct pseudo-labels"], rows)
    L += ["", "Pseudo-label accuracy = share of added clips whose pseudo-label equals the true label (computed against the hidden labels after the fact; they were not used in selection).", ""]
    L += ["## 5. E7: words chosen by the selection (sum over the runs of a person)", ""]
    rows = []
    for v in [u for u in vs if u[0] in "RU"]:
        for X in persons:
            q = d[(d.person == X) & (d.variant == v)]
            rows.append([v, X, len(q)] + [int(q[f"sel_{w}"].sum()) for w in WORDS])
    L += r9.md_table(["variant", "person", "runs"] + WORDS, rows)
    L += ["", "R = random, U = uncertainty. A perfectly balanced selection has the same count in each word column.", ""]
    L += ["## 6. Limitations", "",
          "- **Pool and test come from the same recording of the same person**, so the gain is overstated relative to real use the next day (same room, same microphone position, same voice state, neighbouring clips of one session are near-duplicates). The experiment shows adaptation within a session; it does not show that the gain survives to another day.",
          "- Small tests: a person's test half has about 14-34 word clips; 2 random splits and 2 seeds (4 runs per cell). The spread between runs is large; most differences will be within noise and differences between nearby variants (R vs U, S1a vs S1b) cannot be resolved.",
          "- What **cannot** be concluded: that adaptation works for a new person on another day; that U beats R or pseudo-labelling helps in general (many comparisons, same small data); that false triggers on other speech or rooms stay unchanged (measured on one Italian podcast and the daily.wav second half only); anything about Russian speech (no usable Russian test); anything about Oleg (skipped).",
          "- The base model, the pool and the test come from the same pool of persons as rounds 8 and 9; the choice of H3 as the base was made on the same data. README goals are goals, not results.",
          "- If the time budget stopped the run, only finished (split, seed) units are included; the first line of the summary shows how many per person."]
    MD.write_text("\n".join(L) + "\n"); print("written", MD, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    budget = float(sys.argv[sys.argv.index("--budget-min") + 1]) if "--budget-min" in sys.argv else 165.0
    if mode == "smoke":
        r9.setup(); smoke()
    elif mode == "run":
        r9.setup(); run_all(budget)
    elif mode == "report":
        write_report()
    else:
        sys.exit("usage: smoke | run [--budget-min N] | report")
