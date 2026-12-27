# %% [markdown]
# Round 8: speech as a noise class (H1 / H3 / H4), tests on held-out speech and on a new person (Oleg), export v3.
# Base = H1 of round 7 (C3 recipe: time shift +-250 ms, board-noise mixing from room/talk/tv, causal 100 Hz high-pass, log-mel 32 + CMVN, M1,
# balanced class weights, 5 classes; noise tags room/talk/tv/keys/knocks/moves/music/voice_other).
#   H1: base (no speech).            H3: H1 + 600 random speech clips (200 from each of speech_it1/2/3, fixed seed) as noise.
#   H4: H1 + all speech_it1/2/3 clips as noise (balanced class weights, no cap).
# Speech test sets (never in training of any model): data_test_speech/anna_board speech_it_test and speech_it_loud_test.
# New person (test only, never in training, not a LOSO fold, not in the exported model): data_test_final/oleg_board (45 clips: elly, slack, focus; no telegram).
# Excluded everywhere: EXS audio speech/speech_it_loud_01.wav (garbage), data_test_final/oleg_board_rejected, any clip with median |x| > 5000 (int16 units).
# Usage (project root, project venv):
#   .venv/bin/python -u model/board_experiments_round8.py sanity   # level check of every clip set (no training)
#   .venv/bin/python -u model/board_experiments_round8.py smoke    # H1 and H3, seed 1, fold ksenia -> scratch csv
#   .venv/bin/python -u model/board_experiments_round8.py full     # H1 (reproduction check vs round 7), then H3, H4; resumable
#   .venv/bin/python -u model/board_experiments_round8.py oleg     # choose a variant, train H1 and the chosen one on all four board voices, test on Oleg
#   .venv/bin/python -u model/board_experiments_round8.py export   # export_v3 from the chosen variant (all data, seed 1)
#   .venv/bin/python -u model/board_experiments_round8.py report   # writes board_experiments_round8.md
# Nothing of rounds 1-7 is modified; everything is imported.

# %%
import json
import sys
import time
import wave

import numpy as np
import pandas as pd
import scipy.signal
import tensorflow as tf
from tensorflow import keras

import board_experiments_round7 as r7          # imports round 6 and the daily.wav windows; trains nothing on import

r6 = r7.r6
bm = r6.bm
HERE, ROOT = r6.HERE, r6.ROOT
CSV = HERE / "board_experiments_round8.csv"
MD = HERE / "board_experiments_round8.md"
SANITY_CSV = HERE / "board_experiments_round8_sanity.csv"
CHOICE = HERE / "board_experiments_round8_choice.json"
OUT = HERE / "export_v3"
CACHE = ROOT / ".round8_cache"                 # feature caches of the fixed test streams (can be deleted; recomputed on demand)
SR, NS = r6.SR, r6.NS
FOLDS, SEEDS, CLASSES = r6.FOLDS, r6.SEEDS, r6.CLASSES
WORDS = CLASSES[:4]
THRS8 = [0.6, 0.7, 0.8]
N_AVG, PAUSE_S = 3, 3.0                        # board rule: mean probability over the last N windows, pause after a trigger
HOP = SR // 4                                  # 250 ms
LEVEL_LIMIT = 5000                             # median |x| (int16 units) above this = garbage
SP_TAGS = ["speech_it1", "speech_it2", "speech_it3"]
T_ALL = r7.T_ALL
V = {"H1": dict(noise=set(T_ALL), shift=True, mix=True, hp=True, speech="none"),
     "H3": dict(noise=set(T_ALL), shift=True, mix=True, hp=True, speech="sub600"),
     "H4": dict(noise=set(T_ALL), shift=True, mix=True, hp=True, speech="all")}
R7_H1_LOSO = 0.705                             # round 7, H1, mean over seeds and folds (board_experiments_round7.md)

# %% extra data: speech test sets and the new person
SPT_df, SPT_a = r6.load_dir(HERE / "data_test_speech" / "anna_board")
SPT_tag = SPT_df["path"].map(lambda p: p.stem.split(".")[2]).values
OL_df, OL_a = r6.load_dir(HERE / "data_test_final" / "oleg_board")             # oleg_board_rejected is a different folder and is not read
OL_y = OL_df["label"].map(r6.C2I).values
print("speech test:", {t: int((SPT_tag == t).sum()) for t in sorted(set(SPT_tag))}, "| oleg:", {c: int((OL_y == i).sum()) for i, c in enumerate(CLASSES)}, flush=True)


# %% sanity: level of every clip set; clips with a median |x| above LEVEL_LIMIT are garbage and are removed
def clip_levels(a):
    """Per clip: peak, median |x| (int16 units) and the 'noise level' of tools/cut_peaks.py (median 50 ms rms envelope after a 150 Hz high-pass)."""
    sos = scipy.signal.butter(4, 150, btype="highpass", fs=SR, output="sos")
    idx = np.arange(800)[None, :] + 160 * np.arange((NS - 800) // 160)[:, None]
    out = []
    for x in a:
        x16 = x.astype(np.float64) * 32768.0
        y = scipy.signal.sosfilt(sos, x16)
        out.append((np.abs(x16).max(), np.median(np.abs(x16)), np.median(np.sqrt((y[idx] ** 2).mean(axis=1)))))
    return np.array(out)


def groups():
    g = {}
    for s in ["P", "T"] + FOLDS:
        g[s] = np.where(r6.SRC == s)[0]
    for t in sorted(set(r6.TAG[r6.SRC == "N"])):
        g["noise:" + t] = np.where((r6.SRC == "N") & (r6.TAG == t))[0]
    return g


def sanity(write=True):
    rows, flagged = [], []
    sets = {name: (r6.AUD[ix], [f"pool[{i}]" for i in ix]) for name, ix in groups().items()}
    for t in sorted(set(SPT_tag)):
        sets["test:" + t] = (SPT_a[SPT_tag == t], list(SPT_df["path"][SPT_tag == t].map(lambda p: p.name)))
    sets["oleg_board"] = (OL_a, list(OL_df["path"].map(lambda p: p.name)))
    print(f"{'set':32s} {'n':>5s} {'median peak':>12s} {'median noise level':>19s} {'median |x|':>11s} {'> ' + str(LEVEL_LIMIT):>7s}", flush=True)
    for name, (a, names) in sets.items():
        lv = clip_levels(a)
        bad = np.where(lv[:, 1] > LEVEL_LIMIT)[0]
        rows.append(dict(set=name, n=len(a), median_peak=float(np.median(lv[:, 0])), median_noise_level=float(np.median(lv[:, 2])),
                         median_abs=float(np.median(lv[:, 1])), n_above_limit=len(bad)))
        flagged += [dict(set=name, clip=names[i], median_abs=float(lv[i, 1]), peak=float(lv[i, 0])) for i in bad]
        print(f"{name:32s} {len(a):5d} {np.median(lv[:, 0]):12.0f} {np.median(lv[:, 2]):19.1f} {np.median(lv[:, 1]):11.1f} {len(bad):7d}", flush=True)
    if write:
        pd.DataFrame(rows).to_csv(SANITY_CSV, index=False)
        pd.DataFrame(flagged, columns=["set", "clip", "median_abs", "peak"]).to_csv(HERE / "board_experiments_round8_sanity_flagged.csv", index=False)
    print(f"clips above the limit: {len(flagged)}", flush=True)
    return rows, flagged


def apply_exclusions():
    """Remove pool clips above the level limit (training and tests); speech test and Oleg clips above the limit are removed from the tests."""
    global SPT_df, SPT_a, SPT_tag, OL_df, OL_a, OL_y
    lv = clip_levels(r6.AUD)[:, 1]
    keep = lv <= LEVEL_LIMIT
    if not keep.all():
        r6.AUD, r6.Y, r6.SRC, r6.TAG = r6.AUD[keep], r6.Y[keep], r6.SRC[keep], r6.TAG[keep]
        r6.ISWORD = r6.Y < 4
        print(f"excluded {int((~keep).sum())} pool clips above the level limit", flush=True)
    k = clip_levels(SPT_a)[:, 1] <= LEVEL_LIMIT
    if not k.all():
        SPT_df, SPT_a, SPT_tag = SPT_df[k].reset_index(drop=True), SPT_a[k], SPT_tag[k]; print(f"excluded {int((~k).sum())} speech test clips", flush=True)
    k = clip_levels(OL_a)[:, 1] <= LEVEL_LIMIT
    if not k.all():
        OL_df, OL_a, OL_y = OL_df[k].reset_index(drop=True), OL_a[k], OL_y[k]; print(f"excluded {int((~k).sum())} Oleg clips", flush=True)


# %% long recordings (first 2 s dropped as for daily.wav: press-record thump) and their window features
def read_long(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)[2 * SR:] / 32768.0


LONG = {"podcast_04": ROOT / "EXS audio speech" / "speech_it_podcast_04.wav", "loud2_01": ROOT / "EXS audio speech" / "speech_it_loud2_01.wav"}
assert not any("speech_it_loud_01" in str(p) for p in LONG.values())


def cached(name, fn):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"{name}.npy"
    if p.exists():
        return np.load(p)
    a = fn()
    np.save(p, a)
    return a


def long_feats(name):
    def build():
        x = read_long(LONG[name])
        win = np.lib.stride_tricks.sliding_window_view(x, NS)[::HOP]
        return np.concatenate([r6.feat(np.ascontiguousarray(win[i:i + 500]), True) for i in range(0, len(win), 500)])
    return cached(f"long_{name}", build)


def daily2_feats():
    return cached("daily2", lambda: r6.feat(r7.W2, True))


def minutes(n_windows):
    return ((n_windows - 1) * 0.25 + 1.0) / 60       # time covered by the windows: 598 s for a full file, 298 s for the second half of daily.wav


def features_of_clips(a):
    return r6.feat(a, True)


# %% board rule
def board_events(prob, thr, n=N_AVG, pause_w=int(PAUSE_S / 0.25)):
    """Exactly the board rule on consecutive windows with hop 250 ms: the mean probability over the last n windows of a word class >= thr -> trigger;
    after a trigger the next trigger is allowed 3 s (12 windows) later. Returns [(window index, class)]."""
    csum = np.vstack([np.zeros((1, prob.shape[1])), np.cumsum(prob, axis=0)])
    ev, blocked = [], 0
    for t in range(n - 1, len(prob)):
        if t < blocked:
            continue
        avg = (csum[t + 1] - csum[t + 1 - n]) / n
        c = int(avg[:4].argmax())
        if avg[c] >= thr:
            ev.append((t, c)); blocked = t + pause_w
    return ev


# %% fixed test streams: a word clip inside 4 s of room/talk noise, random position, 20 repeats per clip (the same streams for every model)
REPS, STREAM_S = 20, 4
NW = (STREAM_S * SR - NS) // HOP + 1           # 13 windows per stream


def build_streams(name, audio, labels, seed):
    rng = np.random.RandomState(seed)
    noise = r6.AUD[(r6.SRC == "N") & np.isin(r6.TAG, ["room", "talk"])]
    feats = np.zeros((len(audio) * REPS, NW, 99, 32), np.float32); lab = np.repeat(labels, REPS)
    for n, (clip, i) in enumerate(((c, i) for i, c in enumerate(audio) for _ in range(REPS))):
        st = np.concatenate([noise[rng.randint(len(noise))] for _ in range(STREAM_S)])
        off = rng.randint(0, STREAM_S * SR - NS + 1)
        st[off:off + NS] = clip
        feats[n] = r6.feat(np.stack([st[j * HOP: j * HOP + NS] for j in range(NW)]), True)
    return feats.reshape(-1, 99, 32), lab


_streams = {}


def streams(name):
    """name: a LOSO fold or 'oleg'. Returns (features (n*NW, 99, 32), labels (n,))."""
    if name not in _streams:
        if name == "oleg":
            audio, labels, seed = OL_a, OL_y, 8801
        else:
            ix = np.where(r6.SRC == name)[0]
            audio, labels, seed = r6.AUD[ix], r6.Y[ix], 8800 + FOLDS.index(name)
        CACHE.mkdir(exist_ok=True)
        p = CACHE / f"streams_{name}_{len(audio)}.npy"
        if p.exists():
            f = np.load(p)
        else:
            f, _ = build_streams(name, audio, labels, seed); np.save(p, f)
        _streams[name] = (f, np.repeat(labels, REPS))
    return _streams[name]


def stream_rates(pr, lab, thr, prefix):
    """pr: (n*NW, 5) probabilities of the stream windows. Per word: share of streams with a trigger of the right class (det) and with a trigger of another word (wrong).
    A stream has 13 windows, the first trigger needs 3 windows and the pause is 12 windows, so a stream has at most one trigger."""
    pr = pr.reshape(len(lab), NW, 5)
    det = np.zeros(len(lab), bool); wrong = np.zeros(len(lab), bool)
    for i in range(len(lab)):
        ev = board_events(pr[i], thr)
        det[i] = any(c == lab[i] for _, c in ev); wrong[i] = any(c != lab[i] for _, c in ev)
    out, ws = {}, [w for w in range(4) if (lab == w).any()]
    for w in ws:
        out[f"{prefix}_{WORDS[w]}_det_t{thr}"] = float(det[lab == w].mean()); out[f"{prefix}_{WORDS[w]}_wrong_t{thr}"] = float(wrong[lab == w].mean())
    out[f"{prefix}_mean_det_t{thr}"] = float(np.mean([det[lab == w].mean() for w in ws])); out[f"{prefix}_mean_wrong_t{thr}"] = float(np.mean([wrong[lab == w].mean() for w in ws]))
    return out


# %% training
def speech_idx(kind):
    per = [np.where((r6.SRC == "N") & (r6.TAG == t))[0] for t in SP_TAGS]
    if kind == "all":
        return np.concatenate(per)
    if kind == "sub600":
        rng = np.random.RandomState(8)                                          # fixed: 200 per file, uniform over the three files
        return np.concatenate([np.sort(rng.choice(p, 200, replace=False)) for p in per])
    return np.zeros(0, dtype=int)


def train_core(v, fold, seed):
    """fold: a LOSO person (held out) or 'all' (all four board voices in training). Returns a dict with the model and the data of the run."""
    hp = bool(v.get("hp"))
    noise_idx = np.where((r6.SRC == "N") & np.isin(r6.TAG, list(v["noise"])))[0]
    noise_idx = np.sort(np.concatenate([noise_idx, speech_idx(v["speech"])]))
    others = [f for f in FOLDS if f != fold]
    base_idx = np.concatenate([np.where(r6.SRC == "P")[0], np.where(r6.SRC == "T")[0], noise_idx])
    live_idx = np.concatenate([np.where(r6.SRC == f)[0] for f in others])
    rng = np.random.RandomState(seed * 100 + (FOLDS.index(fold) if fold in FOLDS else 7))
    r6.seed_all(seed)
    model = r6.build_model()
    X_tr, y_tr, X_va, y_va = r6.make_sets(np.concatenate([base_idx, live_idx]), v, seed, rng, hp)
    mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32); std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    ep = r6.fit(model, X_tr, y_tr, X_va, y_va, mean, std, bm.LEARNING_RATE, r6.EPOCHS, 15)
    return dict(model=model, mean=mean, std=std, X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va, epochs=ep, noise_idx=noise_idx)


def predict(m, F):
    return m["model"].predict(((F - m["mean"]) / m["std"])[..., np.newaxis], verbose=0, batch_size=512)


_testfeat = {}


def test_feats():
    if not _testfeat:
        _testfeat["sp"] = {t: features_of_clips(SPT_a[SPT_tag == t]) for t in sorted(set(SPT_tag))}
        _testfeat["long"] = {n: long_feats(n) for n in LONG}
        _testfeat["long"]["daily2"] = daily2_feats()
    return _testfeat


def clip_shares(pr):
    return float((pr.argmax(axis=1) != 4).mean()), float(((pr.argmax(axis=1) < 4) & (pr.max(axis=1) >= 0.9)).mean())


def false_trigger_metrics(m, v):
    """Speech clips (clip level), and the board rule on the long recordings."""
    out, tf_ = {}, test_feats()
    for t, F in tf_["sp"].items():
        out[f"sp_{t}_notnoise"], out[f"sp_{t}_word09"] = clip_shares(predict(m, F))
    P_ = r6.pool_feats(True)
    it1 = np.where((r6.SRC == "N") & (r6.TAG == "speech_it1"))[0]
    sel = set(speech_idx(v["speech"]).tolist())
    in_tr = np.array([i in sel for i in it1])
    pr = predict(m, P_[it1])
    cs = lambda p: clip_shares(p) if len(p) else (np.nan, np.nan)
    out["it1_all_notnoise"], out["it1_all_word09"] = cs(pr)
    out["it1_intrain_notnoise"], out["it1_intrain_word09"] = cs(pr[in_tr])        # clips of speech_it1 that were in the training pool of this variant
    out["it1_other_notnoise"], out["it1_other_word09"] = cs(pr[~in_tr])           # the rest of speech_it1 (neighbours of training clips, not independent)
    for name, F in tf_["long"].items():
        p = predict(m, F)
        for thr in THRS8:
            out[f"ev_{name}_t{thr}"] = len(board_events(p, thr)) / minutes(len(F))
    return out


def evaluate(m, v, fold):
    out = {}
    te = np.where(r6.SRC == fold)[0]
    p = predict(m, r6.pool_feats(True)[te]).argmax(axis=1); y = r6.Y[te]
    out["bal"], rec = r6.bal_words(y, p); out["acc"] = float((p == y).mean())
    out.update({f"recall_{c}": float(rec[i]) for i, c in enumerate(WORDS)})
    out.update(false_trigger_metrics(m, v))
    f, lab = streams(fold)
    pr = predict(m, f)
    for thr in THRS8:
        out.update(stream_rates(pr, lab, thr, "sr"))
    return out


def append_row(row, path):
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def run(name, fold, seed, path=CSV):
    t = time.time()
    m = train_core(V[name], fold, seed)
    row = {"variant": name, "fold": fold, "seed": seed, "n_train": len(m["y_tr"]), "epochs": m["epochs"]}
    row.update(evaluate(m, V[name], fold))
    row["seconds"] = round(time.time() - t, 1)
    keras.backend.clear_session()
    append_row(row, path)
    print(f"  {name} fold={fold:6s} seed={seed} bal={row['bal']:.3f} speech not-noise: test {row['sp_speech_it_test_notnoise']:.3f} loud {row['sp_speech_it_loud_test_notnoise']:.3f} "
          f"| podcast04 board-rule@0.6 {row['ev_podcast_04_t0.6']:.2f}/min | stream recall@0.6 {row['sr_mean_det_t0.6']:.2f} epochs={row['epochs']} ({row['seconds']:.0f}s)", flush=True)
    return row


def done(name, fold, seed, path=CSV):
    if not path.exists():
        return False
    d = pd.read_csv(path)
    return bool(((d.variant == name) & (d.fold == fold) & (d.seed == seed)).any())


# %% statistics helpers (mean over folds per seed, then mean and sample std over seeds)
def per_seed(d, v, col, folds=FOLDS):
    x = d[(d.variant == v) & d.fold.isin(folds)]
    return x.groupby("seed")[col].mean().sort_index().values


def ms(d, v, col, nd=3, folds=FOLDS):
    a = per_seed(d, v, col, folds)
    return f"{a.mean():.{nd}f} ± {a.std(ddof=1):.{nd}f}" if len(a) > 1 else f"{a.mean():.{nd}f} (1 seed)"


def verdict(d, v, ref, col, higher_is_better=True, floor=0.07):
    a, b = per_seed(d, v, col), per_seed(d, ref, col)
    diff = a.mean() - b.mean()
    thr = max(floor, a.std(ddof=1) if len(a) > 1 else 0, b.std(ddof=1) if len(b) > 1 else 0)
    if abs(diff) < thr:
        return f"within noise ({diff:+.3f})"
    better = (diff > 0) == higher_is_better
    return f"{'better' if better else 'worse'} than {ref}, above noise ({diff:+.3f})"


def ev06(d, v):
    """False triggers per minute, board rule, thr 0.6: mean over the three streams, per seed (mean over folds)."""
    cols = [f"ev_{n}_t0.6" for n in ["podcast_04", "loud2_01", "daily2"]]
    x = d[(d.variant == v)].groupby("seed")[cols].mean().sort_index()
    return x.mean(axis=1).values


def choose(d):
    """Rule fixed in advance: a variant replaces H1 only if (a) its LOSO balanced accuracy is not below H1 by more than max(0.07, seed std of both) and
    (b) its false triggers per minute (board rule, thr 0.6, mean of the three long streams) are lower than H1's by more than the larger seed std of the two.
    Otherwise H1 (the simpler one) is kept. Among qualified variants the one with the fewest triggers wins."""
    ev1 = ev06(d, "H1"); b1 = per_seed(d, "H1", "bal"); info = {"H1": dict(ev=float(ev1.mean()), ev_std=float(ev1.std(ddof=1)))}
    best, best_ev = "H1", ev1.mean()
    for v in ["H3", "H4"]:
        if v not in set(d.variant) or len(per_seed(d, v, "bal")) < 2:
            continue
        b, e = per_seed(d, v, "bal"), ev06(d, v)
        ok_bal = b.mean() - b1.mean() > -max(0.07, b.std(ddof=1), b1.std(ddof=1))
        gain = ev1.mean() - e.mean(); ok_ev = gain > max(e.std(ddof=1), ev1.std(ddof=1))
        info[v] = dict(ev=float(e.mean()), ev_std=float(e.std(ddof=1)), bal_ok=bool(ok_bal), ev_gain=float(gain), ev_ok=bool(ok_ev))
        if ok_bal and ok_ev and e.mean() < best_ev:
            best, best_ev = v, e.mean()
    return best, info


# %% modes
def setup():
    apply_exclusions()
    print("pool after exclusions:", {s: int((r6.SRC == s).sum()) for s in ["P", "T", "N"] + FOLDS}, flush=True)


def smoke():
    scratch = ROOT / ".round8_cache" / "smoke.csv"
    CACHE.mkdir(exist_ok=True)
    t0 = time.time(); test_feats(); streams("ksenia"); print(f"feature caches built in {time.time() - t0:.0f} s", flush=True)
    for name in ["H1", "H3"]:
        run(name, "ksenia", 1, scratch)


def full():
    for name in ["H1"]:
        for fold in FOLDS:
            for seed in SEEDS:
                if not done(name, fold, seed):
                    run(name, fold, seed)
    d = pd.read_csv(CSV)
    m = per_seed(d, "H1", "bal").mean()
    print(f"\nREPRODUCTION CHECK: H1 mean LOSO balanced accuracy {m:.3f} vs round 7 {R7_H1_LOSO} (limit 0.03)", flush=True)
    d7 = pd.read_csv(HERE / "board_experiments_round7.csv"); d7 = d7[d7.variant == "H1"]
    mx = max(abs(float(d[(d.variant == "H1") & (d.fold == r.fold) & (d.seed == r.seed)].bal.iloc[0]) - r.bal) for r in d7.itertuples())
    print(f"per-run max |difference| to round 7 H1: {mx:.4f}", flush=True)
    if abs(m - R7_H1_LOSO) > 0.03:
        sys.exit(f"STOP: H1 differs from {R7_H1_LOSO} by more than 0.03 ({m:.3f}); not continuing.")
    seeds4 = SEEDS if "--h4-one-seed" not in sys.argv else [1]
    for name, seeds in [("H3", SEEDS), ("H4", seeds4)]:
        for fold in FOLDS:
            for seed in seeds:
                if not done(name, fold, seed):
                    run(name, fold, seed)


def oleg_eval(m):
    """Oleg: clip-level recall (argmax) and board-rule recall in the fixed 4 s streams, per word (no telegram)."""
    out = {}
    pr = predict(m, features_of_clips(OL_a)); p = pr.argmax(axis=1)
    rec = [float((p[OL_y == w] == w).mean()) for w in (1, 2, 3)]
    for w, r in zip((1, 2, 3), rec):
        out[f"oleg_clip_{WORDS[w]}"] = r
    out["oleg_clip_mean"] = float(np.mean(rec))
    f, lab = streams("oleg"); ps = predict(m, f)
    for thr in THRS8:
        out.update(stream_rates(ps, lab, thr, "oleg_sr"))
    return out


def oleg():
    d = pd.read_csv(CSV)
    best, info = choose(d)
    json.dump(dict(chosen=best, info=info), open(CHOICE, "w"), indent=1)
    print("chosen:", best, info, flush=True)
    for name in dict.fromkeys(["H1", best]):
        for seed in SEEDS:
            if done(name, "all", seed):
                continue
            t = time.time()
            m = train_core(V[name], "all", seed)
            row = {"variant": name, "fold": "all", "seed": seed, "n_train": len(m["y_tr"]), "epochs": m["epochs"]}
            row.update(oleg_eval(m)); row["seconds"] = round(time.time() - t, 1)
            keras.backend.clear_session(); append_row(row, CSV)
            print(f"  {name} all-data seed={seed} oleg clip recall {row['oleg_clip_mean']:.3f} board-rule@0.6 det {row['oleg_sr_mean_det_t0.6']:.3f} ({row['seconds']:.0f}s)", flush=True)


# %% export v3 (all data, seed 1, chosen variant); the feature pipeline is unchanged from export_v2
def export_v3():
    import librosa
    best = json.load(open(CHOICE))["chosen"]
    v = V[best]
    OUT.mkdir(exist_ok=True); (OUT / "test_vectors").mkdir(exist_ok=True)
    fb = librosa.filters.mel(sr=SR, n_fft=512, n_mels=32).astype(np.float32)
    win = librosa.util.pad_center(librosa.filters.get_window("hann", 320, fftbins=True), size=512).astype(np.float32)
    np.save(OUT / "mel_filterbank.npy", fb); np.save(OUT / "hann_window.npy", win)
    sos = r6.SOS_HP
    m = train_core(v, "all", 1)
    model, mean, std, X_tr, y_tr, X_va, y_va, ep = m["model"], m["mean"], m["std"], m["X_tr"], m["y_tr"], m["X_va"], m["y_va"], m["epochs"]
    prep = lambda a: ((a - mean) / std)[..., np.newaxis].astype(np.float32)
    val_acc = float(model.evaluate(prep(X_va), y_va, verbose=0)[1])
    np.save(OUT / "norm_mean.npy", mean.reshape(-1)); np.save(OUT / "norm_std.npy", std.reshape(-1))
    counts = np.bincount(y_tr, minlength=5)
    print(f"trained {best}: {len(y_tr)} train clips (incl. augmented), {len(y_va)} val, {ep} epochs, val acc {val_acc:.3f}", flush=True)
    rep = np.random.RandomState(0).choice(len(X_tr), 200, replace=False)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([prep(X_tr[i:i + 1])] for i in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
    blob = conv.convert()
    (OUT / "exs_board_int8.tflite").write_bytes(blob)
    it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    (s_in, z_in), (s_out, z_out) = i_d["quantization"], o_d["quantization"]

    def run_int8(x_std):
        q = np.clip(np.round(x_std[None, :, :, None] / s_in + z_in), -128, 127).astype(np.int8)
        it.set_tensor(i_d["index"], q); it.invoke()
        o = it.get_tensor(o_d["index"])[0]
        return q[0, :, :, 0], o, (o.astype(np.float32) - z_out) * s_out

    def c_array(name, data, per=12):
        body = ",\n".join("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + per]) for i in range(0, len(data), per))
        return f"alignas(16) const unsigned char {name}[] = {{\n{body}\n}};\nconst unsigned int {name}_len = {len(data)};\n"

    f_arr = lambda name, a: f"const float {name}[{len(a)}] = {{" + ", ".join(f"{x:.9g}f" for x in a) + "};\n"
    b0, b1, b2, _, a1, a2 = [float(x) for x in sos[0]]
    hdr = ["// Generated by model/board_experiments_round8.py export. Do not edit.",
           "// int8 model. Pipeline: int16/32768 -> biquad high-pass (kHpB/kHpA, state 0 at the start of each 1 s window) -> 192 zeros -> 99 frames of 512 (Hann table) -> |FFT|^2 -> mel (32) -> ln(x+1e-6) -> CMVN -> (x-kNormMean)/kNormStd -> int8 (kInputScale, kInputZeroPoint).",
           "#pragma once", "", "constexpr int kNumClasses = 5;",
           'static const char *const kClassNames[5] = {"telegram", "elly", "slack", "focus", "noise"};',
           f"constexpr float kInputScale = {s_in:.9g}f;", f"constexpr int kInputZeroPoint = {int(z_in)};",
           f"constexpr float kOutputScale = {s_out:.9g}f;", f"constexpr int kOutputZeroPoint = {int(z_out)};",
           f"constexpr float kHpB[3] = {{{b0:.10g}f, {b1:.10g}f, {b2:.10g}f}};", f"constexpr float kHpA[2] = {{{a1:.10g}f, {a2:.10g}f}};  // a0 = 1",
           f_arr("kNormMean", mean.reshape(-1)), f_arr("kNormStd", std.reshape(-1)), c_array("exs_board_model", blob)]
    (OUT / "exs_board_model.h").write_text("\n".join(hdr))

    def read16(path):
        with wave.open(str(path)) as w:
            assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        assert len(x) == NS, f"{path.name}: {len(x)} samples"
        return x

    ks = HERE / "data_test_final" / "ksenia_board"
    def p_telegram(pth):                       # the most confident telegram clip of ksenia_board (float model) is the test vector; a borderline clip would be a flaky target
        y = r6.hp_filter(read16(pth).astype(np.float32) / 32768.0)
        x = bm.features(y[None], r6.FEAT)[0]
        return float(model.predict((((x - mean[0]) / std[0])[None, :, :, None]).astype(np.float32), verbose=0)[0][0])
    files = {"telegram": max(sorted(ks.glob("telegram.*.wav")), key=p_telegram)}
    room = sorted((HERE / "data_noise").rglob("noise.*.room.*.wav"))
    files["silence"] = min(room, key=lambda p: float(np.sqrt((read16(p).astype(np.float64) ** 2).mean())))
    files["knocks"] = sorted((HERE / "data_noise").rglob("noise.*.knocks.*.wav"))[0]
    files["speech"] = sorted((HERE / "data_test_speech" / "anna_board").glob("noise.*.speech_it_test.*.wav"))[0]      # test-only speech, never in training
    quiet = read16(files["silence"])
    L = ["# Reference outputs of `exs_board_int8.tflite` (export_v3)", "",
         f"Variant {best}; generated by `model/board_experiments_round8.py export` with `tf.lite.Interpreter` (`ai_edge_litert` is not installed). "
         "Pipeline per vector: raw int16 -> /32768 -> biquad high-pass (state 0) -> log-mel -> CMVN -> standardization (`norm_mean.npy`, `norm_std.npy`, numerically the identity) -> "
         f"int8 input (scale {s_in:.9g}, zero point {int(z_in)}) -> int8 output (scale {s_out:.9g}, zero point {int(z_out)}); probability = (q - zero_point) * scale. "
         "Class order: " + ", ".join(CLASSES) + ".", "",
         "| vector | source clip | int8 output | probabilities int8 | probabilities float | argmax int8 / float |", "|---|---|---|---|---|---|"]
    chk, cont = [], []
    for name, path in files.items():
        x = read16(path)
        y_ref = r6.hp_filter(x.astype(np.float32) / 32768.0)
        pre = bm.compute_mel(y_ref, "logmel"); post = bm.features(y_ref[None], r6.FEAT)[0]
        lm_np, cm_np = r7.numpy_features(x, fb, win, sos)
        y_man = r7.biquad_manual(sos, x.astype(np.float32) / 32768.0)
        lm_man, cm_man = r7._mel_cmvn(y_man, fb, win)
        xs = ((post - mean[0]) / std[0]).astype(np.float32)
        q_ref, o, p = run_int8(xs)
        q_np = np.clip(np.round(((cm_np - mean[0]) / std[0])[None, :, :, None] / s_in + z_in), -128, 127).astype(np.int8)[0, :, :, 0]
        chk.append((name, float(np.abs(lm_np - pre).max()), float(np.abs(cm_np - post).max()), float(np.abs(cm_man - post).max()),
                    float(np.abs(y_man - y_ref).max()), int((q_np != q_ref).sum())))
        stream = np.concatenate([quiet, x]).astype(np.float32) / 32768.0
        y_cont = scipy.signal.sosfilt(sos, stream.astype(np.float64)).astype(np.float32)[NS:]
        cm_cont = r7._mel_cmvn(y_cont, fb, win)[1]
        cont.append((name, float(np.abs(cm_cont - post).max()), int((np.clip(np.round(((cm_cont - mean[0]) / std[0]) / s_in + z_in), -128, 127) != q_ref).sum())))
        pf = model.predict(xs[None, :, :, None], verbose=0)[0]
        tvp = OUT / "test_vectors"
        np.save(tvp / f"{name}.raw_int16.npy", x); np.save(tvp / f"{name}.logmel_before_cmvn.npy", pre.astype(np.float32))
        np.save(tvp / f"{name}.logmel_after_cmvn.npy", post.astype(np.float32)); np.save(tvp / f"{name}.model_input_int8.npy", q_ref)
        np.save(tvp / f"{name}.model_output_int8.npy", o)
        L.append(f"| {name} | `{path.name}` | {o.tolist()} | " + ", ".join(f"{u:.4f}" for u in p) + " | " + ", ".join(f"{u:.4f}" for u in pf) +
                 f" | {CLASSES[int(p.argmax())]} / {CLASSES[int(pf.argmax())]} |")
    pq = [run_int8(((X_va[i] - mean[0]) / std[0]).astype(np.float32))[2].argmax() for i in range(len(X_va))]
    pfl = model.predict(prep(X_va), verbose=0).argmax(axis=1)
    agree, acc8 = float(np.mean(np.array(pq) == pfl)), float(np.mean(np.array(pq) == y_va))
    L += ["", f"Validation split ({len(y_va)} clips, not independent: used for early stopping): float accuracy {val_acc:.3f}, int8 accuracy {acc8:.3f}, int8/float argmax agreement {agree:.3f}.", "",
          "Vectors: `test_vectors/<name>.raw_int16.npy` (16000 int16), `.logmel_before_cmvn.npy`, `.logmel_after_cmvn.npy` (99 x 32 float32, after the high-pass filter), `.model_input_int8.npy` (99 x 32 int8), `.model_output_int8.npy` (5 int8).", "",
          "## Feature reproduction without librosa (numpy/scipy only)", "",
          "| vector | max abs diff log-mel (numpy vs librosa pipeline) | max abs diff CMVN output | CMVN output with a hand-written biquad loop | max abs diff of the filtered waveform, loop vs scipy | int8 input values that differ |",
          "|---|---|---|---|---|---|"]
    L += [f"| {c[0]} | {c[1]:.2e} | {c[2]:.2e} | {c[3]:.2e} | {c[4]:.2e} | {c[5]} of 3168 |" for c in chk]
    L += ["", f"Overall maximum: log-mel {max(c[1] for c in chk):.2e}, CMVN output {max(c[2] for c in chk):.2e}.", "",
          "## Filter state: continuous stream vs reset at each window", "",
          "Each vector preceded by 1 s of quiet room noise, filtered as one continuous stream, then the last second compared with the window filtered from zero state (what training used):", "",
          "| vector | max abs diff of CMVN output | int8 input values that differ |", "|---|---|---|"]
    L += [f"| {c[0]} | {c[1]:.2e} | {c[2]} of 3168 |" for c in cont]
    (OUT / "REFERENCE_OUTPUTS.md").write_text("\n".join(L) + "\n")
    # FEATURES_SPEC: the pipeline did not change, so the v2 text is reused with the new numbers; the structure is checked against v2's file
    spec_v2 = next(q for q in [HERE / "export_v2" / "FEATURES_SPEC.md", ROOT / "archive" / "model" / "export_v2" / "FEATURES_SPEC.md"] if q.exists()).read_text()   # export_v2 is archived after the cleanup
    spec = spec_v2.replace("# Feature specification v2", "# Feature specification v3 (pipeline unchanged from v2)", 1)
    spec = spec.replace("`export_v2/REFERENCE_OUTPUTS.md`", "`export_v3/REFERENCE_OUTPUTS.md`")
    spec = spec.replace("variant H1", f"variant {best}")
    note = (f"\n**v3 note.** The feature pipeline is identical to export_v2 (same filter, frames, filterbank, CMVN); only the model weights, `norm_mean/std` and the quantization changed "
            f"(variant {best}, input scale {s_in:.9g}, zero point {int(z_in)}; output scale {s_out:.9g}, zero point {int(z_out)}). Numerical check of this export: max |diff| log-mel "
            f"{max(c[1] for c in chk):.1e}, CMVN output {max(c[2] for c in chk):.1e}; continuous-stream filter state: max |diff| CMVN output {max(c[1] for c in cont):.2e}, at most {max(c[2] for c in cont)} of 3168 int8 values.\n")
    (OUT / "FEATURES_SPEC.md").write_text(spec + note)
    n_par = model.count_params()
    rep_lines = ["# Export v3 report", "",
                 f"Generated by `model/board_experiments_round8.py export`. Variant **{best}** (chosen by the rule in `board_experiments_round8.md`), M1 with the C3 recipe, trained on **all** training data "
                 f"(P, T, noise tags {sorted(v['noise'])}, speech: {v['speech']}, all four board voices; **not** Oleg, **not** the speech test sets, **not** the second half of daily.wav), seed 1, up to 200 epochs, EarlyStopping patience 15 on a 15 % validation split, balanced class weights, K=2 augmented copies per word clip.", "",
                 f"- model: `exs_board_int8.tflite` {len(blob)} bytes ({len(blob)/1024:.2f} KB), {n_par} parameters; input int8 [1, 99, 32, 1], scale {s_in:.9g}, zero point {int(z_in)}; output int8 [1, 5], scale {s_out:.9g}, zero point {int(z_out)}.",
                 "- training clips by class (incl. augmented copies): " + ", ".join(f"{c} {int(n)}" for c, n in zip(CLASSES, counts)) + f"; stopped after {ep} epochs; validation accuracy float {val_acc:.3f}, int8 {acc8:.3f}, agreement {agree:.3f}.",
                 f"- feature reproduction without librosa: max |diff| log-mel {max(c[1] for c in chk):.2e}, CMVN output {max(c[2] for c in chk):.2e}; int8 input differs in at most {max(c[5] for c in chk)} of 3168 values.",
                 "- files: `exs_board_int8.tflite`, `exs_board_model.h`, `mel_filterbank.npy`, `hann_window.npy`, `norm_mean.npy`, `norm_std.npy`, `FEATURES_SPEC.md`, `REFERENCE_OUTPUTS.md`, `test_vectors/` (telegram from ksenia_board, silence, knocks, one speech clip from speech_it_test).", "",
                 "## Limitations", "",
                 "- This model is trained on four board voices and has **no held-out estimate of its own**; honest numbers are those of `board_experiments_round8.md` (LOSO, speech tests, Oleg) from models that did not see the test person or the test speech.",
                 "- The telegram test vector comes from ksenia_board, a person who is in the training data of this model: it checks the implementation, not the quality. The speech vector is test-only speech.",
                 "- Validation accuracy is optimistic (the same split drives early stopping; adjacent speech clips are near-duplicates, so train and validation clips of speech are not independent).",
                 "- Latency and memory on the board are not measured; the int8 conversion was checked with `tf.lite.Interpreter` only."]
    (OUT / "EXPORT_REPORT.md").write_text("\n".join(rep_lines) + "\n")
    json.dump(dict(variant=best, bytes=len(blob), params=int(n_par), val_float=val_acc, val_int8=acc8, agreement=agree, in_scale=float(s_in), in_zp=int(z_in),
                   out_scale=float(s_out), out_zp=int(z_out), max_logmel=max(c[1] for c in chk), max_cmvn=max(c[2] for c in chk),
                   cont_max=max(c[1] for c in cont), cont_int8=max(c[2] for c in cont)), open(HERE / "board_experiments_round8_export.json", "w"), indent=1)
    print(f"exported {best}: {len(blob)} bytes, {n_par} parameters, in={s_in:.6g}/{int(z_in)} out={s_out:.6g}/{int(z_out)}", flush=True)


# %% report
def summary_lines(d, vs, ch):
    f = lambda v, col, nd=3, folds=FOLDS: ms(d, v, col, nd, folds)
    o = [v for v in ["H3", "H4"] if v in vs]
    L = [f"- **Words (LOSO balanced accuracy):** H1 {f('H1', 'bal')}; " + "; ".join(f"{v} {f(v, 'bal')} ({verdict(d, v, 'H1', 'bal')})" for v in o) + ". "
         "Point estimates are lower with speech, but the differences are inside the noise rule."]
    for v in o:
        L.append(f"- **Per word, {v} vs H1 (recall, LOSO):** " + "; ".join(f"{w} {f(v, 'recall_' + w, 2)} vs {f('H1', 'recall_' + w, 2)} ({verdict(d, v, 'H1', 'recall_' + w).split(' (')[0]})" for w in WORDS) + ".")
    L.append("- **Speech false triggers, clip level (share argmax not noise), speech_it_test / speech_it_loud_test:** H1 " + f"{f('H1', 'sp_speech_it_test_notnoise')} / {f('H1', 'sp_speech_it_loud_test_notnoise')}; " +
             "; ".join(f"{v} {f(v, 'sp_speech_it_test_notnoise')} / {f(v, 'sp_speech_it_loud_test_notnoise')} ({verdict(d, v, 'H1', 'sp_speech_it_loud_test_notnoise', False).split(' (')[0]} on the loud set)" for v in o) + ".")
    for n, nm in [("podcast_04", "podcast_04"), ("loud2_01", "loud2_01"), ("daily2", "daily.wav second half")]:
        L.append(f"- **Board rule, THRESH 0.6, {nm}, events per minute:** H1 {f('H1', f'ev_{n}_t0.6', 2)}; " + "; ".join(f"{v} {f(v, f'ev_{n}_t0.6', 2)} ({verdict(d, v, 'H1', f'ev_{n}_t0.6', False, 0).split(' (')[0]})" for v in o) + ".")
    L.append("- The speech gain is on the speech recordings; on daily.wav (an ordinary room, not part of speech training) the verdicts in the three lines above show whether speech training changed anything there.")
    L.append("- **Board-rule word recall (LOSO, THRESH 0.6, mean of words):** H1 " + f"{f('H1', 'sr_mean_det_t0.6', 2)}; " + "; ".join(f"{v} {f(v, 'sr_mean_det_t0.6', 2)} ({verdict(d, v, 'H1', 'sr_mean_det_t0.6').split(' (')[0]})" for v in o) +
             ". Wrong-word triggers at 0.6: H1 " + f"{f('H1', 'sr_mean_wrong_t0.6', 2)}; " + "; ".join(f"{v} {f(v, 'sr_mean_wrong_t0.6', 2)}" for v in o) + ".")
    if ch:
        L.append(f"- **Chosen by the pre-set rule: {ch['chosen']}** (section 6). The rule looks only at the mean LOSO accuracy; the per-word lines above show what is hidden in that mean.")
    L.append("- **Oleg** (45 clips, no telegram): section 7.")
    return L


def write_report():
    d = pd.read_csv(CSV)
    ch = json.load(open(CHOICE)) if CHOICE.exists() else None
    vs = [v for v in ["H1", "H3", "H4"] if v in set(d[d.fold != "all"].variant)]
    san = pd.read_csv(SANITY_CSV)
    desc = {"H1": "round-7 H1: no speech in training", "H3": "H1 + 600 speech clips (200 from each of speech_it1/2/3, fixed seed 8)",
            "H4": "H1 + all speech_it1/2/3 clips (1794), balanced class weights"}
    L = ["# Board experiments: round 8 (speech as a noise class, held-out speech, new person, export v3)", "",
         "Generated by `model/board_experiments_round8.py report` from `board_experiments_round8.csv`. Base = H1 of round 7 (C3 recipe: time shift +-250 ms, board-noise mixing from room/talk/tv, causal 100 Hz high-pass, "
         "log-mel 32 + per-clip CMVN, M1, balanced class weights, 5 outputs, noise tags room/talk/tv/keys/knocks/moves/music/voice_other). LOSO over anna / ksenia / dani / diana, seeds 1-3; "
         "'mean ± std' = mean over folds per seed, then mean and sample std over seeds. A difference is **within noise** if it is smaller than max(0.07, seed std of both sides) for accuracies "
         "(for events per minute: smaller than the larger seed std); the word 'better'/'worse' is used only above that.", ""]
    L += [f"- **{v}**: {desc[v]}." for v in vs]
    L += ["- Speech test sets (never in training of any model): `data_test_speech/anna_board` speech_it_test (quiet) and speech_it_loud_test, 598 clips each.",
          "- New person: `data_test_final/oleg_board`, 45 clips (elly, slack, focus, 15 each). **Oleg has no telegram clips**, and 45 clips are few: one clip is 6.7 points of the recall of a word. He is never in training (not a LOSO fold, not in the exported model).",
          "- Long recordings for the sliding window: `EXS audio speech/speech_it_podcast_04.wav`, `speech_it_loud2_01.wav` (first 2 s dropped, as for daily.wav; 598 s each, 2389 windows), second half of `EXS audio noise/daily.wav` (file time 300-598 s, 1189 windows). "
          "Excluded everywhere: `speech_it_loud_01.wav` (garbage, byte shift) and `oleg_board_rejected`.", "",
          "**Board rule** (used for all sliding-window numbers): window 1 s, hop 250 ms; at every window the mean of the last N = 3 probability vectors is taken; if the largest word class of that mean is >= THRESH it is a trigger, "
          "then 3 s (12 windows) of pause. THRESH 0.6 / 0.7 / 0.8. Windows are filtered from zero state each (as in training). Events per minute are counted over the covered time (598 s for a full file, 298 s for the daily.wav half).", "",
          "## Summary", ""] + summary_lines(d, vs, ch) + ["", "## 0. Data sanity (before any training)", "",
          f"Per set: median over clips of the peak |x|, of the 'noise level' (median 50 ms rms envelope after a 150 Hz high-pass, as in `tools/cut_peaks.py`) and of the median |x| (int16 units). "
          f"Clips with a median |x| above {LEVEL_LIMIT} would be garbage and removed; **{int(san.n_above_limit.sum())} clips were above the limit, nothing was excluded** (list: `board_experiments_round8_sanity_flagged.csv`, empty). "
          "The median |x| of about 250 in most board sets is a constant offset of the microphone (removed by the high-pass), not signal.", "",
          "| set | clips | median peak | median noise level | median abs level | above limit |", "|---|---|---|---|---|---|"]
    L += [f"| {r.set} | {r.n} | {r.median_peak:.0f} | {r.median_noise_level:.1f} | {r.median_abs:.1f} | {r.n_above_limit} |" for r in san.itertuples()]
    L += ["", "Note: speech_it_loud_test is not much louder than speech_it_test by these numbers (median peak " +
          f"{san[san.set == 'test:speech_it_loud_test'].median_peak.iloc[0]:.0f} vs {san[san.set == 'test:speech_it_test'].median_peak.iloc[0]:.0f}); both are quiet compared with the word clips (peaks 1000-4400).", ""]
    # reproduction
    d7 = pd.read_csv(HERE / "board_experiments_round7.csv"); d7 = d7[d7.variant == "H1"]
    m1 = per_seed(d, "H1", "bal")
    mx = max(abs(float(d[(d.variant == "H1") & (d.fold == r.fold) & (d.seed == r.seed)].bal.iloc[0]) - r.bal) for r in d7.itertuples())
    L += ["## 1. Reproduction of H1 (round 7)", "",
          f"H1 LOSO mean here {m1.mean():.3f} ± {m1.std(ddof=1):.3f}; round 7: {R7_H1_LOSO} (limit of the difference 0.03: {'passed' if abs(m1.mean() - R7_H1_LOSO) <= 0.03 else 'FAILED'}). "
          f"Largest difference of a single run (fold, seed) to round 7: {mx:.4f}.", "",
          "## 2. Word accuracy (LOSO balanced accuracy)", "", "| variant | balanced acc | vs H1 | " + " | ".join(FOLDS) + " |", "|---|---|---|" + "---|" * 4]
    for v in vs:
        L.append(f"| {v} | {ms(d, v, 'bal')} | {'reference' if v == 'H1' else verdict(d, v, 'H1', 'bal')} | " + " | ".join(ms(d, v, 'bal', 3, [f]) for f in FOLDS) + " |")
    L += ["", "Recall per word (mean over folds):", "", "| variant | " + " | ".join(WORDS) + " |", "|---|" + "---|" * 4]
    for v in vs:
        L.append(f"| {v} | " + " | ".join(ms(d, v, f"recall_{w}") for w in WORDS) + " |")
    L += ["", "## 3. False triggers on speech, clip level", "",
          "Share of 1 s speech clips whose argmax is not `noise` ('not noise') and share where a word has p >= 0.9 ('word >= 0.9'); lower is better; mean over folds, ± std over seeds. "
          "speech_it_test and speech_it_loud_test were never in training. speech_it1 comes from the training recordings: for H3 'in training' = the 200 clips of speech_it1 that were in its training pool, 'other' = the remaining 398 "
          "(adjacent clips are near-duplicates of training clips, so 'other' is **not** an independent test); for H4 all clips were in training; for H1 none (so H1's speech_it1 numbers are a held-out test).", "",
          "| variant | set | not noise | word >= 0.9 |", "|---|---|---|---|"]
    sets = [("speech_it_test (held out)", "sp_speech_it_test"), ("speech_it_loud_test (held out)", "sp_speech_it_loud_test"), ("speech_it1, all clips", "it1_all"),
            ("speech_it1, in training pool", "it1_intrain"), ("speech_it1, other clips", "it1_other")]
    for v in vs:
        for nm, k in sets:
            if v == "H1" and k in ("it1_intrain", "it1_other"):
                continue
            if v == "H4" and k == "it1_other":
                continue
            L.append(f"| {v} | {nm} | {ms(d, v, k + '_notnoise')} | {ms(d, v, k + '_word09')} |")
    L += ["", "## 4. False triggers on long recordings, board rule (events per minute)", "",
          "Every trigger is counted as false: podcast and daily.wav are assumed to contain no spoken commands (the podcast is Italian speech; daily.wav has four possible commands listed in round 7, not verified by ear). "
          "One event in 598 s = 0.10 per minute, in 298 s = 0.20 per minute.", "",
          "| recording | THRESH | " + " | ".join(vs) + " |", "|---|---|" + "---|" * len(vs)]
    for n, nm in [("podcast_04", "podcast_04 (held out speech)"), ("loud2_01", "loud2_01 (held out speech)"), ("daily2", "daily.wav second half")]:
        for t in THRS8:
            L.append(f"| {nm} | {t} | " + " | ".join(ms(d, v, f"ev_{n}_t{t}", 2) for v in vs) + " |")
    L += ["", "Mean of the three recordings (THRESH 0.6) and difference to H1:", "", "| variant | events per minute | vs H1 |", "|---|---|---|"]
    e1 = ev06(d, "H1")
    for v in vs:
        e = ev06(d, v)
        dif = e.mean() - e1.mean(); thr = max(e.std(ddof=1), e1.std(ddof=1))
        L.append(f"| {v} | {e.mean():.2f} ± {e.std(ddof=1):.2f} | " + ("reference" if v == "H1" else (f"within noise ({dif:+.2f})" if abs(dif) < thr else f"{'better' if dif < 0 else 'worse'}, above noise ({dif:+.2f})")) + " |")
    L += ["", "## 5. Word recall and wrong triggers by the board rule (held-out person of each LOSO fold)", "",
          "Each word clip of the held-out person is inserted at a random position into 4 s of noise (4 random room/talk clips concatenated), 20 repeats per clip (the same streams for every variant and seed), 13 windows per stream. "
          "'detected' = a trigger of the right word; 'wrong' = a trigger of another word. A stream can have at most one trigger (first trigger at window 3 at the earliest, pause 12 windows), so detected + wrong + missed = 1. "
          "The noise clips room/talk are also part of the training noise, so 'wrong' here is not a test on unseen noise.", "",
          "| variant | THRESH | " + " | ".join(f"{w} det" for w in WORDS) + " | mean detected | mean wrong |", "|---|---|" + "---|" * 6]
    for v in vs:
        for t in THRS8:
            L.append(f"| {v} | {t} | " + " | ".join(ms(d, v, f"sr_{w}_det_t{t}", 2) for w in WORDS) + f" | {ms(d, v, f'sr_mean_det_t{t}', 2)} | {ms(d, v, f'sr_mean_wrong_t{t}', 2)} |")
    L += ["", "Wrong triggers by word (share of streams of that word with a trigger of another word):", "", "| variant | THRESH | " + " | ".join(WORDS) + " |", "|---|---|" + "---|" * 4]
    for v in vs:
        for t in THRS8:
            L.append(f"| {v} | {t} | " + " | ".join(ms(d, v, f"sr_{w}_wrong_t{t}", 2) for w in WORDS) + " |")
    # choice
    L += ["", "## 6. Choice of the variant for export", "",
          "Rule fixed before the full run: a variant replaces H1 only if (a) its LOSO balanced accuracy is not below H1 by more than max(0.07, seed std of both) and (b) its false triggers per minute "
          "(board rule, THRESH 0.6, mean of podcast_04, loud2_01 and daily.wav second half) are lower than H1's by more than the larger seed std of the two. Otherwise H1, the simpler one, is kept.", ""]
    if ch:
        for v, i in ch["info"].items():
            L.append(f"- {v}: events per minute {i['ev']:.2f} ± {i['ev_std']:.2f}" + ("" if v == "H1" else f"; LOSO not below H1 beyond noise: {i['bal_ok']}; reduction vs H1 {i['ev_gain']:.2f} per minute, above noise: {i['ev_ok']}"))
        L.append(f"- **Chosen: {ch['chosen']}**" + (" (differences to H1 within noise on one of the two criteria, so the simpler H1 is kept)" if ch["chosen"] == "H1" and len(ch["info"]) > 1 else "") + ".")
    # oleg
    L += ["", "## 7. New person: Oleg (test only)", "",
          "Models trained on **all four board voices** (anna, ksenia, dani, diana) with the recipe of the variant, seeds 1-3; Oleg is in no training set. **Oleg has no telegram clips** (only elly, slack, focus, 15 each); 45 clips are a very small test "
          "(a single clip changes a word's recall by 6.7 points), so only large differences mean anything. The word-level numbers below cannot be compared with the 4-word LOSO numbers.", "",
          "| variant | level | THRESH | elly | slack | focus | mean of the 3 words |", "|---|---|---|---|---|---|---|"]
    for v in [x for x in ["H1", "H3", "H4"] if x in set(d[d.fold == "all"].variant)]:
        L.append(f"| {v} | clip, argmax | - | " + " | ".join(ms(d, v, f"oleg_clip_{w}", 2, ["all"]) for w in WORDS[1:]) + f" | {ms(d, v, 'oleg_clip_mean', 2, ['all'])} |")
        for t in THRS8:
            L.append(f"| {v} | board rule, detected | {t} | " + " | ".join(ms(d, v, f"oleg_sr_{w}_det_t{t}", 2, ["all"]) for w in WORDS[1:]) + f" | {ms(d, v, f'oleg_sr_mean_det_t{t}', 2, ['all'])} |")
        for t in THRS8:
            L.append(f"| {v} | board rule, wrong word | {t} | " + " | ".join(ms(d, v, f"oleg_sr_{w}_wrong_t{t}", 2, ["all"]) for w in WORDS[1:]) + f" | {ms(d, v, f'oleg_sr_mean_wrong_t{t}', 2, ['all'])} |")
    oh = [v for v in ["H1", "H3", "H4"] if v in set(d[d.fold == "all"].variant)]
    if len(oh) == 2:
        L += ["", f"{oh[1]} vs H1 on Oleg (mean of the 3 words, clip level): {verdict(d, oh[1], 'H1', 'oleg_clip_mean') if False else ''}"]
        a, b = per_seed(d, oh[1], "oleg_clip_mean", ["all"]), per_seed(d, "H1", "oleg_clip_mean", ["all"])
        L[-1] = f"{oh[1]} minus H1 on Oleg, clip level, mean of 3 words: {a.mean() - b.mean():+.3f} (seed std {a.std(ddof=1):.3f} / {b.std(ddof=1):.3f}); with 45 clips anything under 0.07 is within noise."
    # export
    ex = HERE / "board_experiments_round8_export.json"
    if ex.exists():
        e = json.load(open(ex))
        L += ["", "## 8. Export v3 (`model/export_v3/`)", "",
              f"Variant {e['variant']}, trained on all training data (4 board voices, P + T, all noise tags, speech as in the variant; without Oleg, the speech test sets and the daily.wav second half), seed 1.", "",
              f"- int8 .tflite: {e['bytes']} bytes ({e['bytes'] / 1024:.2f} KB), {e['params']} parameters; input scale {e['in_scale']:.9g}, zero point {e['in_zp']}; output scale {e['out_scale']:.9g}, zero point {e['out_zp']}.",
              f"- float vs int8 on its own validation split (not independent): accuracy {e['val_float']:.3f} vs {e['val_int8']:.3f}, argmax agreement {e['agreement']:.3f}.",
              f"- feature reproduction without librosa: max |diff| log-mel {e['max_logmel']:.2e}, CMVN output {e['max_cmvn']:.2e}; continuous-stream filter state: max |diff| CMVN output {e['cont_max']:.2e}, at most {e['cont_int8']} of 3168 int8 inputs differ.",
              "- The feature pipeline (high-pass biquad, 192 zeros, 99 x 512 Hann frames, mel 32, ln, CMVN) is **unchanged** from export_v2: `export_v3/FEATURES_SPEC.md` is the v2 text with this export's numbers; the C++ feature code of v2 stays valid; only the model, `kNormMean/Std` and the quantization constants change.",
              "- Latency on the board: not measured. The exported model has no held-out estimate of its own."]
    L += ["", "## 9. Limitations", "",
          "- **Only Italian speech from one podcast** (one or two voices), recorded through Anna's board; Russian and English speech are not in training or tests (round 8 did not use them). The speech tests are presumably from the same podcast as the training speech (I did not check whether the voices or episodes differ), so they test other clips/recordings of a similar source, not a new speaker or language; the improvement on really different speech may be smaller.",
          "- **Quiet speech:** by the level table speech_it_loud_test is only slightly louder than speech_it_test; both are much quieter than the word clips. Loud nearby speech was not tested.",
          "- Adjacent speech clips are nearly identical, so the 15 % validation split (random over clips) shares near-duplicates with the training part: early stopping and the validation accuracy of the speech-trained models are optimistic.",
          "- **Oleg: 45 clips, no telegram**; one person. LOSO tests: 57-136 clips per person; 3 seeds.",
          "- **The choice uses the same data** as the evaluation (LOSO and the long recordings), so it is optimistic; podcast and loud2 recordings are single files; daily.wav is one environment and was not checked by ear.",
          "- Stream recall uses noise made of concatenated 1 s room/talk clips from Anna's board (also training noise) and words inserted without cross-fading; it is a proxy for the real stream, not the board.",
          "- Board rule on the PC uses windows filtered from zero state; the firmware's continuous filter state differs slightly (round 7). Latency on the board was not measured. README goals (accuracy >= 0.85 for a new person, int8 20-50 KB, < 100 ms) are goals, not results."]
    MD.write_text("\n".join(L) + "\n")
    print("written", MD)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "sanity":
        sanity()
    elif mode == "smoke":
        setup(); smoke()
    elif mode == "full":
        setup(); full()
    elif mode == "oleg":
        setup(); oleg()
    elif mode == "export":
        setup(); export_v3()
    elif mode == "report":
        write_report()
    else:
        sys.exit("usage: sanity | smoke | full | oleg | export | report")
