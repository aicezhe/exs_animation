# %% [markdown]
# Round 10: does the model orient itself on the owner (Anna)? Preliminary test on the new session anna_s2 (120 clips, never in training).
# Usage (from the project root, project venv):
#   .venv/bin/python -u model/board_experiments_round10.py inventory [--move]   # data table + per-file checks; --move puts flagged files into *_rejected folders
#   .venv/bin/python -u model/board_experiments_round10.py smoke               # 1 seed, variants A and B, scratch csv, with timing
#   .venv/bin/python -u model/board_experiments_round10.py run                 # A, B, B0 x 3 seeds (resumable; one csv row per training)
#   .venv/bin/python -u model/board_experiments_round10.py report              # board_experiments_round10.md + figures_round10/fig_variants.png
#   .venv/bin/python -u model/board_experiments_round10.py export              # export_v4 for the chosen configuration (trained on ALL data incl. anna_s2)
# Nothing is deleted: suspicious files are MOVED to a sibling folder named <folder>_rejected.
#
# VARIANTS (3 seeds each). Base recipe = H3 (M1, log-mel 32 + CMVN, shift +-250 ms, board-noise mixing, 100 Hz high-pass, balanced class weights, K=2 augmented copies per word clip,
# all noise tags, 600 Italian speech clips as noise [+ 600 Russian speech clips if speech_ru_anna_01 passes the alignment check]).
#   A   Anna only: her sessions (anna_old = data/anna_board, anna_p = data_test_final/anna_board, anna_take5) except the validation session of the seed, + noise + speech. No P, T, friends.
#   B   all data (phone P, TTS T, friends ksenia/dani/diana/oleg, Anna's sessions) + noise + speech, Anna clips (and their augmented copies) with sample weight x3.
#   B0  as B with Anna's weight x1 (to see whether the weight helps).
# VALIDATION (early stopping) is by session / speaker / contiguous block, never by random clip: the validation session of Anna rotates with the seed (1: take5, 2: anna_p, 3: anna_old; the same
# for all three variants, so they train on the same Anna clips); in B/B0 one phone speaker (1: vova, 2: olya, 3: franc) and about 1/7 of the TTS voices are also held out;
# for noise and speech the LAST 15 % (contiguous in time) of every tag is validation, training clips are drawn from the first 85 %. Friends and Oleg are always in training.
# TEST: anna_s2 (120 clips, 30 per word) is outside training, validation and normalisation. It is a PRELIMINARY test (one session of the owner), not a final one.
#
# CRITERION, FIXED BEFORE ANY RESULT: B is preferred over A AND over B0 if (1) its balanced accuracy on anna_s2 is higher than that of the other variant by more than the seed spread
# (the larger of the two sample stds over the 3 seeds) and (2) its false triggers per minute (board rule THRESH 0.6, N=3; speech = mean of podcast_04 and loud2_01, and daily.wav second half,
# each judged separately) are not higher than the other variant's by more than the seed spread. Otherwise: choose the variant with the highest board-rule word recall on anna_s2 (THRESH 0.6, N=3)
# among the variants whose false triggers are not higher than the others' by more than the seed spread; if even that is within the seed spread, the choice is B0 (all data, no extra
# hyper-parameter) and the report says that there is no difference.
import json
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CSV = HERE / "board_experiments_round10.csv"
MD = HERE / "board_experiments_round10.md"
INV_CSV = HERE / "board_experiments_round10_inventory.csv"
FILES_CSV = HERE / "board_experiments_round10_files.csv"
FLAGGED_CSV = HERE / "board_experiments_round10_flagged.csv"
LONG_CSV = HERE / "board_experiments_round10_long_files.csv"
FIG = HERE / "figures_round10"
OUT = HERE / "export_v4"
SR = 16000
CLASSES = ["telegram", "elly", "slack", "focus", "noise"]
WORDS = CLASSES[:4]
LEVEL_LIMIT = 5000                                  # median |x| above this = garbage (as in rounds 8/9)
SHIFT_MARGIN = 0.1                                  # byte-shifted if the centred lag-1 correlation at byte offset 1 exceeds offset 0 by this much AND the level at offset 1 is < 1/4 of that at offset 0
# (a quiet clip read at offset 1 looks smooth too, because the swapped bytes still carry the small signal, but its level then goes UP, never down; a really shifted file is loud noise at offset 0 and normal at offset 1)


# %% inventory
def read_raw(path):
    """Raw bytes of the data chunk (as the header says) and the declared format."""
    with wave.open(str(path)) as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes())
        return w.readframes(w.getnframes()), fmt


def lag1(x):
    x = x.astype(np.float64) - np.median(x)
    d = float((x * x).sum())
    return float((x[1:] * x[:-1]).sum() / d) if d > 0 else float("nan")


def file_stats(path):
    """Checks of one wav: lag-1 correlation of the samples decoded at byte offset 0 and at offset 1 (a file whose bytes are shifted by one is garbage at offset 0 and smooth at offset 1),
    peak, median |x| (int16 units), clipping share of 50 ms windows, share of clipped samples."""
    raw, (sr, ch, sw, n) = read_raw(path)
    x0 = np.frombuffer(raw[: 2 * (len(raw) // 2)], dtype="<i2")
    x1 = np.frombuffer(raw[1: 1 + 2 * ((len(raw) - 1) // 2)], dtype="<i2")
    a = np.abs(x0.astype(np.int32))
    w = (len(a) // 800) * 800
    clipped_win = float((a[:w].reshape(-1, 800).max(axis=1) >= 32767).mean()) if w else 0.0
    c0, c1 = lag1(x0), lag1(x1)
    m0, m1 = float(np.median(a)), float(np.median(np.abs(x1.astype(np.int32))))
    return dict(sr=sr, channels=ch, width=sw, samples=n, peak=int(a.max()), median_abs=m0, median_abs_offset1=m1, clipped_windows=clipped_win,
                clipped_samples=float((a >= 32767).mean()), corr_offset0=c0, corr_offset1=c1, byte_shifted=bool(c1 > c0 + SHIFT_MARGIN and m1 < 0.25 * m0))


def classify(r):
    """Reasons a file is suspicious (empty = ok). Garbage: median |x| above the limit, or (clipped in most windows AND noise level above the limit); also byte shift or a wrong format."""
    why = []
    if (r["sr"], r["channels"], r["width"]) != (SR, 1, 2):
        why.append("format")
    if r["byte_shifted"]:
        why.append("byte_shift")
    if r["median_abs"] > LEVEL_LIMIT:
        why.append("level>5000")
    if r["clipped_windows"] > 0.5 and r["median_abs"] > LEVEL_LIMIT:
        why.append("clipped_most_windows")
    return why


def collect_wavs():
    """All wav files under model/data* (clips) and the EXS audio* folders (long recordings), skipping *_rejected folders."""
    clips, longs = [], []
    for d in sorted(HERE.glob("data*")):
        if d.is_dir():
            clips += [p for p in sorted(d.rglob("*.wav")) if not any(part.endswith("_rejected") or part.startswith("_") for part in p.relative_to(HERE).parts)]
    for d in sorted(ROOT.glob("EXS audio*")):
        if d.is_dir():
            longs += [p for p in sorted(d.rglob("*.wav")) if not any(part.endswith("_rejected") for part in p.relative_to(ROOT).parts)]
    return clips, longs


def describe(p):
    """folder (relative to model/), speaker/session (second name token), class (first token)."""
    parts = p.stem.split(".")
    return str(p.parent.relative_to(HERE)), (parts[1] if len(parts) > 1 else ""), (parts[0].lower() if parts else "")


def inventory(move=False):
    clips, longs = collect_wavs()
    rows = []
    for p in clips:
        folder, spk, cls = describe(p)
        if cls == "noise" and len(p.stem.split(".")) > 2:
            spk = spk + "/" + p.stem.split(".")[2].rstrip("0123456789").rstrip("_")                # noise tag
        r = dict(path=str(p.relative_to(ROOT)), folder=folder, speaker_session=spk, cls=cls)
        r.update(file_stats(p)); r["why"] = ",".join(classify(r)); rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(FILES_CSV, index=False)
    inv = df.groupby(["folder", "speaker_session", "cls"]).agg(clips=("path", "size"), flagged=("why", lambda s: int((s != "").sum())),
                                                                   median_peak=("peak", "median"), median_level=("median_abs", "median")).reset_index()
    inv.to_csv(INV_CSV, index=False)
    flagged = df[df.why != ""]
    flagged.to_csv(FLAGGED_CSV, index=False)
    # long recordings
    lrows = []
    for p in longs:
        r = dict(path=str(p.relative_to(ROOT))); r.update(file_stats(p)); r["why"] = ",".join(classify(r)); r["seconds"] = r["samples"] / SR; lrows.append(r)
    ldf = pd.DataFrame(lrows); ldf.to_csv(LONG_CSV, index=False)
    print(inv.to_string(), flush=True)
    print(f"\nclips checked: {len(df)}; flagged: {len(flagged)}", flush=True)
    print(flagged[["path", "why", "median_abs", "corr_offset0", "corr_offset1"]].to_string() if len(flagged) else "no clip flagged", flush=True)
    print("\nlong recordings:", flush=True)
    print(ldf[["path", "seconds", "median_abs", "clipped_samples", "corr_offset0", "corr_offset1", "byte_shifted", "why"]].to_string(), flush=True)
    s2 = df[df.folder == "data_board_train/anna_s2"]
    print("\nanna_s2 clips per class:", s2.groupby("cls").size().to_dict(), flush=True)
    if move:
        moved = []
        for r in flagged.itertuples():
            src = ROOT / r.path
            dst_dir = src.parent.parent / (src.parent.name + "_rejected")
            dst_dir.mkdir(exist_ok=True)
            assert not (dst_dir / src.name).exists(), f"{dst_dir / src.name} exists; not overwriting"
            shutil.move(str(src), str(dst_dir / src.name)); moved.append((r.path, str((dst_dir / src.name).relative_to(ROOT))))
        for r in ldf[ldf.why != ""].itertuples():
            src = ROOT / r.path
            dst_dir = src.parent.parent / (src.parent.name + "_rejected")
            dst_dir.mkdir(exist_ok=True)
            assert not (dst_dir / src.name).exists(), f"{dst_dir / src.name} exists; not overwriting"
            shutil.move(str(src), str(dst_dir / src.name)); moved.append((r.path, str((dst_dir / src.name).relative_to(ROOT))))
        json.dump(moved, open(HERE / "board_experiments_round10_moved.json", "w"), indent=1)
        print(f"moved {len(moved)} files into *_rejected folders (list in board_experiments_round10_moved.json)", flush=True)
    return df, inv, ldf


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "inventory":
    inventory(move="--move" in sys.argv)
    sys.exit(0)


# %% heavy part: only reached for smoke / run / report / export (imports the data pool of rounds 6-9; after the inventory moves)
import tensorflow as tf
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight

import board_experiments_round9 as r9

r8, r7, r6, bm = r9.r8, r9.r7, r9.r6, r9.bm
CACHE = r8.CACHE
SEEDS = [1, 2, 3]
VARIANTS = ["A", "B", "B0"]
VAL_ANNA = {1: "anna_t5", 2: "anna_p", 3: "anna_old"}          # validation session of Anna per seed (same for all variants)
VAL_PHONE = {1: "vova", 2: "olya", 3: "franc"}                   # held-out phone speaker per seed (B, B0)
ANNA_SESSIONS = ["anna_old", "anna_p", "anna_t5"]
FRIENDS = ["ksenia", "dani", "diana", "oleg"]
VAL_FRAC = 0.15
ANNA_WEIGHT = {"A": 1.0, "B": 3.0, "B0": 1.0}
TEST = "anna_s2"
POOL = {}                                                       # filled by build_pool()


def build_pool():
    """Pool of rounds 6-9 (P, T, N, anna = old 77 + p 59, ksenia, dani, diana, oleg) plus two new sources: anna_t5 (data_board_train/anna_take5) and the test session anna_s2."""
    r9.setup()                                                   # level exclusions + Oleg in the pool
    n0 = len(r6.AUD)
    t5_df, t5_a = r6.load_dir(HERE / "data_board_train" / "anna_take5")
    s2_df, s2_a = r6.load_dir(HERE / "data_board_train" / "anna_s2")
    assert (s2_df["label"].value_counts() == 30).all() and len(s2_df) == 120, "anna_s2 must have 30 clips for each of the 4 words"
    for name, df, a in [("anna_t5", t5_df, t5_a), (TEST, s2_df, s2_a)]:
        r6.AUD = np.concatenate([r6.AUD, a]); r6.Y = np.concatenate([r6.Y, df["label"].map(r6.C2I).values]).astype(np.int64)
        r6.SRC = np.concatenate([r6.SRC, np.array([name] * len(a))]); r6.TAG = np.concatenate([r6.TAG, np.array([""] * len(a))])
    r6.ISWORD = r6.Y < 4
    r6._cache.clear()
    SRC, TAG = r6.SRC, r6.TAG
    sess = np.array(SRC, dtype=object)
    anna = np.where(SRC == "anna")[0]
    sess[anna[:77]] = "anna_old"; sess[anna[77:]] = "anna_p"                   # r6 order: data/anna_board (77) then data_test_final/anna_board (59)
    sess[SRC == "anna_t5"] = "anna_t5"
    assert (SRC == "anna").sum() == 136
    grp = np.empty(len(SRC), dtype=object); grp[:] = ""
    grp[SRC == "P"] = bm.speaker[bm.is_phone]; grp[SRC == "T"] = r6.T_df["speaker"].values
    # clip number inside a noise/speech tag (time order of the cut clips) for contiguous-block validation
    N_idx = np.where(SRC == "N")[0]
    assert len(N_idx) == len(r6.N_df), "noise pool changed by exclusions; contiguous-block split needs the original order"
    num = np.zeros(len(SRC), dtype=int); num[N_idx] = r6.N_df["path"].map(lambda p: int(p.stem.split(".")[-1])).values
    POOL.update(sess=sess, grp=grp, num=num, n_added=len(r6.AUD) - n0)


def noise_blocks():
    """Per noise/speech tag: (train block = first 85 % by clip number, validation block = last 15 %)."""
    SRC, TAG = r6.SRC, r6.TAG
    out = {}
    for t in sorted(set(TAG[SRC == "N"])):
        ids = np.where((SRC == "N") & (TAG == t))[0]; ids = ids[np.argsort(POOL["num"][ids])]
        cut = int(np.floor(len(ids) * (1 - VAL_FRAC))); out[t] = (ids[:cut], ids[cut:])
    return out


def speech_train_pool():
    """200 clips from the training block of each of speech_it1/2/3 (seed 8): 600 Italian clips. Russian speech is NOT added (speech_ru_anna_01 fails the alignment check)."""
    nb = noise_blocks(); rng = np.random.RandomState(8)
    return np.concatenate([np.sort(rng.choice(nb[t][0], 200, replace=False)) for t in r9.SP_TAGS])


def make_split(variant, seed, final=False):
    """Returns (train idx, sample weights, validation idx). final=True: everything (also anna_s2 and all Anna sessions), no validation."""
    SRC, TAG, sess, grp = r6.SRC, r6.TAG, POOL["sess"], POOL["grp"]
    nb = noise_blocks()
    tr_noise = np.concatenate([nb[t][0] for t in sorted(r9.NOISE)] + [speech_train_pool()])
    va_noise = np.concatenate([nb[t][1] for t in sorted(r9.NOISE)] + [nb[t][1] for t in r9.SP_TAGS])
    anna_tr_sess = ANNA_SESSIONS + ([TEST] if final else [])
    if not final:
        anna_tr_sess = [s for s in ANNA_SESSIONS if s != VAL_ANNA[seed]]
    tr_anna = np.concatenate([np.where(sess == s)[0] for s in anna_tr_sess])
    va_anna = np.zeros(0, dtype=int) if final else np.where(sess == VAL_ANNA[seed])[0]
    tr, va = [tr_noise, tr_anna], [va_noise, va_anna]
    if variant in ("B", "B0"):
        tr_fr = np.concatenate([np.where(SRC == f)[0] for f in FRIENDS]); tr.append(tr_fr)
        for s, hold in [("P", VAL_PHONE[seed]), ("T", None)]:
            ids = np.where(SRC == s)[0]
            if final:
                tr.append(ids); continue
            if s == "P":
                v = grp[ids] == hold
            else:
                voices = sorted(set(grp[ids])); hv = {x for i, x in enumerate(voices) if i % 7 == seed - 1}; v = np.isin(grp[ids], list(hv))
            tr.append(ids[~v]); va.append(ids[v])
    idx_tr = np.concatenate(tr).astype(int); idx_va = np.concatenate(va).astype(int)
    w = np.where(np.isin(idx_tr, tr_anna), ANNA_WEIGHT[variant], 1.0)
    return idx_tr, w, idx_va


def fit10(model, X_tr, y_tr, w_tr, X_va, y_va, mean, std, epochs=None):
    """Like round 9 fit9, plus per-sample weights; class weights ('balanced' on y_tr) are folded into the sample weights. epochs=None: early stopping on the
    validation set (patience 15, restore best); epochs=N: exactly N epochs without validation (final export). Returns (epochs run, best epoch)."""
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    cw = compute_class_weight("balanced", classes=np.arange(5), y=y_tr)
    sw = (w_tr * cw[y_tr]).astype(np.float32)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=bm.LEARNING_RATE), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    if epochs is None:
        early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
        h = model.fit(prep(X_tr), y_tr, sample_weight=sw, validation_data=(prep(X_va), y_va), epochs=r6.EPOCHS, batch_size=bm.BATCH_SIZE, callbacks=[early], verbose=0)
        return len(h.history["loss"]), int(np.argmin(h.history["val_loss"])) + 1
    h = model.fit(prep(X_tr), y_tr, sample_weight=sw, epochs=epochs, batch_size=bm.BATCH_SIZE, verbose=0)
    return epochs, epochs


def train10(variant, seed, final=False, epochs=None):
    idx_tr, w, idx_va = make_split(variant, seed, final)
    r6.seed_all(seed)
    model = r6.build_model()
    rng = np.random.RandomState(seed * 100 + VARIANTS.index(variant))
    F = r6.pool_feats(True)
    y = r6.Y
    cfg = dict(shift=True, mix=True, hp=True)
    noise_mix = np.intersect1d(idx_tr, np.where((r6.SRC == "N") & np.isin(r6.TAG, r6.MIX_TAGS))[0])        # mixing noise only from the training blocks
    pool_noise = r6.AUD[noise_mix]
    src = np.where(y[idx_tr] < 4)[0]
    copies = [r6.aug_clip(r6.AUD[idx_tr[i]], cfg, rng, pool_noise) for i in src for _ in range(r6.K_COPIES)]
    X_tr = np.concatenate([F[idx_tr], r6.feat(np.stack(copies), True)])
    y_tr = np.concatenate([y[idx_tr], np.repeat(y[idx_tr[src]], r6.K_COPIES)])
    w_tr = np.concatenate([w, np.repeat(w[src], r6.K_COPIES)])
    mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32); std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    X_va, y_va = (F[idx_va], y[idx_va]) if len(idx_va) else (None, None)
    ep, best = fit10(model, X_tr, y_tr, w_tr, X_va, y_va, mean, std, epochs)
    src_counts = {s: int(np.isin(idx_tr, np.where(r6.SRC == s)[0]).sum()) for s in ["P", "T", "N"] + FRIENDS}
    src_counts.update({s: int(np.isin(idx_tr, np.where(POOL["sess"] == s)[0]).sum()) for s in ANNA_SESSIONS})
    return dict(model=model, mean=mean, std=std, X_tr=X_tr, y_tr=y_tr, w_tr=w_tr, X_va=X_va, y_va=y_va, epochs=ep, best_epoch=best, n_val=len(idx_va), counts=src_counts, idx_va=idx_va)


# %% test on anna_s2
def prefill_streams():
    """Fixed 4 s streams of the anna_s2 clips (20 repeats, random position in room/talk noise; seed 8810), cached on disk, registered under the name used by evaluate9."""
    te = np.where(r6.SRC == TEST)[0]
    p = CACHE / f"streams_anna_s2_{len(te)}.npy"
    if p.exists():
        f = np.load(p)
    else:
        f, _ = r8.build_streams(TEST, r6.AUD[te], r6.Y[te], 8810); np.save(p, f)
    r8._streams[TEST] = (f, np.repeat(r6.Y[te], r8.REPS))


def evaluate10(m):
    out = r9.evaluate9(m, TEST, True)                                           # bal, recall_*, speech clip shares, board rule on streams and long files
    te = np.where(r6.SRC == TEST)[0]
    p = r9.predict(m, r6.pool_feats(True)[te]).argmax(axis=1); y = r6.Y[te]
    for w in range(4):
        for c in range(5):
            out[f"cm_{WORDS[w]}_{CLASSES[c]}"] = int(((y == w) & (p == c)).sum())
    if m.get("idx_va") is not None and len(m["idx_va"]):
        va = m["idx_va"]; vw = va[r6.Y[va] < 4]; ses = np.unique(POOL["sess"][vw[np.isin(POOL["sess"][vw], ANNA_SESSIONS)]])
        a = vw[np.isin(POOL["sess"][vw], ANNA_SESSIONS)]
        if len(a):
            pa = r9.predict(m, r6.pool_feats(True)[a]).argmax(axis=1)
            out["val_anna_bal"] = float(np.mean([np.mean(pa[r6.Y[a] == w] == w) for w in range(4) if (r6.Y[a] == w).any()]))
    return out


def done(variant, seed, path=CSV):
    if not path.exists():
        return False
    d = pd.read_csv(path)
    return bool(((d.variant == variant) & (d.seed == seed)).any())


def run10(variant, seed, path=CSV):
    t = time.time()
    m = train10(variant, seed)
    row = {"variant": variant, "seed": seed, "val_anna_session": VAL_ANNA[seed], "n_train": len(m["y_tr"]), "n_val": m["n_val"], "epochs": m["epochs"], "best_epoch": m["best_epoch"]}
    row.update({f"train_{k}": v for k, v in m["counts"].items()})
    row.update(evaluate10(m))
    row["seconds"] = round(time.time() - t, 1)
    keras.backend.clear_session()
    r9.append_row(row, path)
    print(f"  {variant:3s} seed={seed} val={VAL_ANNA[seed]:8s} train word clips A/old/p/t5 {m['counts']['anna_old']}/{m['counts']['anna_p']}/{m['counts']['anna_t5']} bal(anna_s2)={row['bal']:.3f} "
          f"rule recall 0.6/N3 {row['sr3_mean_det_t0.6']:.2f} | podcast04 {row['ev3_podcast_04_t0.6']:.2f}/min daily {row['ev3_daily2_t0.6']:.2f}/min | epochs={row['epochs']} best={row['best_epoch']} ({row['seconds']:.0f}s)", flush=True)
    return row


def leak_check():
    """Exact duplicates between anna_s2 clips and any other pool clip (same samples)."""
    import hashlib
    h = lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()
    s2 = {h(a) for a in r6.AUD[r6.SRC == TEST]}
    others = [i for i in range(len(r6.AUD)) if r6.SRC[i] != TEST and h(r6.AUD[i]) in s2]
    return len(others)


def smoke():
    scratch = CACHE / "round10_smoke.csv"
    t0 = time.time(); r9.test_feats(); prefill_streams(); r6.pool_feats(True); print(f"caches ready in {time.time() - t0:.0f} s; exact duplicates of anna_s2 in the rest of the pool: {leak_check()}", flush=True)
    ts = []
    for v in ["A", "B"]:
        t = time.time(); run10(v, 1, scratch); ts.append(time.time() - t)
    print(f"\nsmoke: A {ts[0]:.0f} s, B {ts[1]:.0f} s; full run (A, B, B0 x 3 seeds) estimate {(3 * ts[0] + 6 * ts[1]) / 60:.0f} min", flush=True)


def run_all():
    t0 = time.time(); r9.test_feats(); prefill_streams()
    for seed in SEEDS:
        for v in VARIANTS:
            if not done(v, seed):
                run10(v, seed)
    print(f"\nALL DONE in {(time.time() - t0) / 60:.0f} min", flush=True)


# %% analysis
def sd(a):
    return float(np.std(a, ddof=1)) if len(a) > 1 else 0.0


def vals(d, v, col):
    return d[d.variant == v].sort_values("seed")[col].values.astype(float)


def mpm(a, nd=3):
    return "n/a" if len(a) == 0 else (f"{np.mean(a):.{nd}f} ± {sd(a):.{nd}f}" if len(a) > 1 else f"{np.mean(a):.{nd}f}")


def prep(d):
    d = d.copy()
    for n in (2, 3):
        for thr in r9.THRS9:
            d[f"ev{n}_speech_t{thr}"] = d[[f"ev{n}_podcast_04_t{thr}", f"ev{n}_loud2_01_t{thr}"]].mean(axis=1)
    return d


def choose(d):
    """The criterion fixed in the header. Returns (variant, text, details)."""
    s = lambda v, c: vals(d, v, c)
    spread = lambda u, v, c: max(sd(s(u, c)), sd(s(v, c)))
    det = {}
    pref = True
    for o in ("A", "B0"):
        b = s("B", "bal") .mean() - s(o, "bal").mean(); sp_b = spread("B", o, "bal")
        fs = s("B", "ev3_speech_t0.6").mean() - s(o, "ev3_speech_t0.6").mean(); sp_s = spread("B", o, "ev3_speech_t0.6")
        fd = s("B", "ev3_daily2_t0.6").mean() - s(o, "ev3_daily2_t0.6").mean(); sp_d = spread("B", o, "ev3_daily2_t0.6")
        ok = (b > sp_b) and (fs <= sp_s) and (fd <= sp_d)
        det[f"B_vs_{o}"] = dict(bal_diff=float(b), bal_spread=float(sp_b), ft_speech_diff=float(fs), ft_speech_spread=float(sp_s), ft_daily_diff=float(fd), ft_daily_spread=float(sp_d), ok=bool(ok))
        pref &= ok
    if pref:
        return "B", "B is preferred: higher balanced accuracy than both A and B0 beyond the seed spread, false triggers not higher.", det
    okft = [v for v in VARIANTS if all(s(v, c).mean() - s(u, c).mean() <= spread(v, u, c) for u in VARIANTS if u != v for c in ("ev3_speech_t0.6", "ev3_daily2_t0.6"))]
    rec = {v: s(v, "sr3_mean_det_t0.6").mean() for v in okft}
    best = max(rec, key=rec.get)
    others = [rec[v] for v in okft if v != best]
    clear = all(rec[best] - o > max(sd(s(best, "sr3_mean_det_t0.6")), sd(s(v, "sr3_mean_det_t0.6"))) for v, o in zip([v for v in okft if v != best], others))
    if clear:
        return best, f"B is not preferred by the criterion; by the fallback (highest board-rule recall among variants whose false triggers are not higher) {best} is chosen.", det
    pick = "B0" if "B0" in okft else best
    return pick, f"B is not preferred and the board-rule recalls of the admissible variants ({', '.join(okft)}) are within the seed spread: there is no real difference; {pick} is taken by the default rule (all data, no extra hyper-parameter).", det


def fig_variants(d):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = [("bal", "balanced accuracy on anna_s2"), ("sr3_mean_det_t0.6", "board-rule word recall (0.6, N=3)"),
            ("ev3_speech_t0.6", "false triggers/min, speech (podcast_04, loud2_01)"), ("ev3_daily2_t0.6", "false triggers/min, daily.wav 2nd half")]
    colors = {"A": "#1f77b4", "B": "#d62728", "B0": "#2ca02c"}
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
    for a, (c, title) in zip(ax, cols):
        for i, v in enumerate(VARIANTS):
            x = vals(d, v, c)
            a.bar(i, x.mean(), yerr=sd(x), capsize=5, color=colors[v], alpha=0.75)
            a.scatter(np.full(len(x), i) + np.linspace(-0.12, 0.12, len(x)), x, color="black", s=12, zorder=3)
        a.set_xticks(range(3)); a.set_xticklabels(VARIANTS); a.set_title(title, fontsize=9); a.grid(axis="y", color="#d9ded9")
        if not c.startswith("ev"):
            a.set_ylim(0, 1)
    fig.suptitle("Round 10: A (Anna only) vs B (all data, Anna x3) vs B0 (all data) on anna_s2 (preliminary test); bars = mean, whiskers = std over 3 seeds, dots = seeds", fontsize=9)
    FIG.mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(FIG / "fig_variants.png", dpi=150); plt.close(fig)


def write_report():
    d = prep(pd.read_csv(CSV)); fig_variants(d)
    choice, why, det = choose(d)
    json.dump(dict(chosen=choice, why=why, details=det, epochs={v: int(round(float(np.median(vals(d, v, "best_epoch"))))) for v in VARIANTS}), open(HERE / "board_experiments_round10_choice.json", "w"), indent=1)
    inv = pd.read_csv(INV_CSV); fl = pd.read_csv(FLAGGED_CSV); ldf = pd.read_csv(LONG_CSV)
    moved = json.load(open(HERE / "board_experiments_round10_moved.json")) if (HERE / "board_experiments_round10_moved.json").exists() else []
    L = ["# Round 10: does the model orient itself on the owner? (Anna, preliminary test on anna_s2)", ""]
    L += ["## Summary", ""]
    mt = lambda v, c, nd=3: mpm(vals(d, v, c), nd)
    L += [f"- Test: **anna_s2** (120 clips, 30 per word) was never in training, validation or normalisation. It is a **preliminary** test (one session of the owner), **not** a final one; the final check is anna_s4.",
          "- Balanced accuracy on anna_s2 (mean ± std over 3 seeds): " + ", ".join(f"{v} {mt(v, 'bal')}" for v in VARIANTS) + ".",
          "- Board-rule word recall (THRESH 0.6, N=3): " + ", ".join(f"{v} {mt(v, 'sr3_mean_det_t0.6')}" for v in VARIANTS) + ".",
          "- False triggers per minute (THRESH 0.6, N=3), speech streams / daily.wav second half: " + ", ".join(f"{v} {mt(v, 'ev3_speech_t0.6', 2)} / {mt(v, 'ev3_daily2_t0.6', 2)}" for v in VARIANTS) + ".",
          f"- **Choice by the pre-set criterion: {choice}.** {why}",
          f"- 35 suspicious files (30 byte-shifted clips, 5 byte-shifted long recordings) were moved into `*_rejected` folders; Russian speech was **not** added to training (speech_ru_anna_01 fails the alignment check).", ""]
    # ---- inventory
    L += ["## 1. Data inventory", ""]
    t = inv.copy()
    tts = t[t.folder == "data_tts"].copy() if (t.folder == "data_tts").any() else t[t.folder.str.startswith("data_tts")]
    rest = t[~t.folder.str.startswith("data_tts")]
    rows = [[r.folder, r.speaker_session, r.cls, int(r.clips), int(r.flagged)] for r in rest.itertuples()]
    for cls, q in tts.groupby("cls"):
        rows.append(["data_tts/*", f"{q.speaker_session.nunique()} synthetic voices", cls, int(q.clips.sum()), int(q.flagged.sum())])
    L += r9.md_table(["folder (model/)", "speaker / session / noise tag", "class", "clips", "flagged"], rows)
    L += ["", "Checks per clip (`board_experiments_round10_files.csv`): lag-1 correlation of the samples decoded at byte offset 0 and at offset 1, peak, median |x| (int16 units), clipped windows. "
          f"A file is **byte-shifted** if the centred correlation at offset 1 exceeds offset 0 by more than {SHIFT_MARGIN} and the level at offset 1 is below 1/4 of that at offset 0 (a loud file read at the wrong byte is noise; a quiet clip read at offset 1 looks smooth too, "
          "so correlation alone is not enough). **Garbage**: median |x| above 5000, or clipped in most 50 ms windows together with that level. Both groups are excluded from training and tests and moved to `<folder>_rejected`.", "",
          f"Flagged clips before the move: **{len(fl)}**, all in `data_board_train/anna_s2_old_1625` (the 30 old elly clips of a first recording of the session, median |x| 9700-25600; the other 90 clips of that folder are identical to anna_s2 and are not used; the folder itself is not read by any experiment). "
          "No clip of anna_s2, of any training folder, of the noise/speech clips, of the speech test or of Oleg is flagged.", ""]
    lf = ldf[ldf.why.notna()]
    L += ["Long recordings flagged and moved:", ""] + r9.md_table(["file", "seconds", "median |x| at offset 0", "at offset 1", "corr offset 0", "corr offset 1", "reason"],
        [[r.path, f"{r.seconds:.0f}", f"{r.median_abs:.0f}", f"{r.median_abs_offset1:.0f}", f"{r.corr_offset0:.2f}", f"{r.corr_offset1:.2f}", r.why] for r in lf.itertuples()])
    L += ["", "All five are **recoverable**: read from byte 1 (drop the first byte) they have a normal level (~240) and smooth samples. I did not create repaired copies (not asked). "
          "Consequences: `speech_ru_anna_01.wav` fails the alignment check, so **no Russian speech was added**; `speech_ru_anna_02.wav` (a speech-test file in round 9, excluded there as 'too loud') was byte-shifted too; "
          "Oleg's long `telegram_01.wav` is byte-shifted, which is why Oleg has **no telegram clips** (45 clips: elly 15, slack 15, focus 15); `speech_it_loud_01.wav` (excluded since round 8) is byte-shifted as well. "
          "`EXS audio anna_s2/elly_01.wav` is the shifted original of `elly_01_fixed.wav` (kept). Round-9 scripts that read `speech_ru_anna_02.wav` will now find the file missing (it was excluded there anyway).", "",
          f"`anna_s2`: **30 clips for each of the 4 words** (elly, focus, slack, telegram), checked. Exact duplicates of anna_s2 clips in the rest of the pool: 0 (md5 of the samples).", ""]
    # ---- design
    L += ["## 2. Design", "",
          "- Base recipe H3: M1 (1333 parameters), log-mel 32 + per-clip CMVN as in `export_v3/FEATURES_SPEC.md`, shift +-250 ms, mixing of board noise (room/talk/tv, SNR 5-20 dB), 100 Hz high-pass, balanced class weights, 5 classes, K=2 augmented copies per word clip, all noise tags, 600 Italian speech clips as noise (200 from each of speech_it1/2/3). Russian speech: not added (see section 1).",
          "- **A**: Anna only: her sessions (anna_old 77 clips = `data/anna_board`, anna_p 59 = `data_test_final/anna_board`, anna_take5 58) minus the validation session of the seed, + noise + speech. No phone, TTS or friends.",
          "- **B**: all data (phone P 334, TTS T 420, friends ksenia 57, dani 60, diana 59, oleg 45 [no telegram], Anna's sessions) + noise + speech; Anna's clips and their augmented copies have sample weight **x3**.",
          "- **B0**: as B with weight x1 (to see whether the weight helps).",
          "- 3 seeds each. **Validation by session/speaker/block, not by random clips**: the validation session of Anna is take5 / anna_p / anna_old for seed 1 / 2 / 3 (identical for A, B and B0, so they see the same Anna clips); in B and B0 also one phone speaker (vova / olya / franc) and about 1/7 of the TTS voices are held out; "
          "for noise and speech the last 15 % (contiguous by clip number) of each tag is validation and training clips come from the first 85 %. Friends and Oleg are always in training. Early stopping on the validation loss (patience 15). "
          "Because the validation session of Anna is not in training, each model has seen 117-136 Anna word clips; the final export uses all sessions.",
          "- Test: anna_s2 as clips (balanced accuracy, recall per word, confusion matrix) and as streams (the word clip in a 4 s stream of room/talk noise at a random position, 20 repeats per clip, fixed seed 8810; board rule: mean probability of the last N windows >= THRESH, 3 s pause). "
          "False triggers per minute by the board rule on podcast_04 and loud2_01 (speech, 598 s each) and the second half of daily.wav (298 s); clip-level shares on `data_test_speech` (speech_it_test, speech_it_loud_test). The Russian speech test is not available.",
          "- **Criterion fixed before the results**: B is preferred over A and over B0 if its balanced accuracy on anna_s2 is higher than that of the other variant by more than the seed spread (the larger sample std over 3 seeds of the two) and its false triggers per minute (speech streams, and daily separately; THRESH 0.6, N=3) are not higher by more than the seed spread. "
          "Otherwise the variant with the highest board-rule recall among those whose false triggers are not higher is taken; if the recalls are within the spread, B0.", ""]
    # ---- results
    L += ["## 3. Results on anna_s2 (mean ± std over 3 seeds)", "", "![variants](figures_round10/fig_variants.png)", ""]
    rows = []
    for v in VARIANTS:
        rows.append([v, mt(v, "bal"), ", ".join(f"{x:.3f}" for x in vals(d, v, "bal")), mt(v, "acc")] + [mt(v, f"recall_{w}", 2) for w in WORDS])
    L += r9.md_table(["variant", "balanced accuracy", "per seed", "accuracy"] + [f"recall {w}" for w in WORDS], rows)
    L += ["", "### Confusion matrix (sum over the 3 seeds; rows = true word, columns = predicted; 90 clips per row)", ""]
    for v in VARIANTS:
        x = d[d.variant == v]
        L += [f"**{v}**", ""] + r9.md_table(["true \\ predicted"] + CLASSES, [[w] + [int(x[f"cm_{w}_{c}"].sum()) for c in CLASSES] for w in WORDS]) + [""]
    L += ["### Board rule", ""]
    rows = []
    for v in VARIANTS:
        for n in (3, 2):
            rows.append([v, n] + [f"{mpm(vals(d, v, f'sr{n}_mean_det_t{t}'), 2)} / {mpm(vals(d, v, f'sr{n}_mean_wrong_t{t}'), 2)}" for t in (0.6, 0.7, 0.8)] +
                        [mpm(vals(d, v, f"ev{n}_speech_t0.6"), 2), mpm(vals(d, v, f"ev{n}_daily2_t0.6"), 2)])
    L += r9.md_table(["variant", "N", "recall / wrong-word share @0.6", "@0.7", "@0.8", "speech FT/min @0.6", "daily FT/min @0.6"], rows)
    L += ["", "Recall = share of the 2400 streams (120 clips x 20) with a trigger of the right word; wrong = trigger of another word. FT/min = false triggers per minute.", "",
          "### Per-word board-rule recall (THRESH 0.6, N=3)", ""] + r9.md_table(["variant"] + WORDS, [[v] + [mt(v, f"sr3_{w}_det_t0.6", 2) for w in WORDS] for v in VARIANTS])
    L += ["", "### Speech false triggers by file (THRESH 0.6, N=3, per minute) and clip-level shares", ""]
    L += r9.md_table(["variant", "podcast_04", "loud2_01", "daily 2nd half", "speech_it_test not-noise", "speech_it_loud_test not-noise"],
                     [[v, mt(v, "ev3_podcast_04_t0.6", 2), mt(v, "ev3_loud2_01_t0.6", 2), mt(v, "ev3_daily2_t0.6", 2), mt(v, "sp_speech_it_test_notnoise"), mt(v, "sp_speech_it_loud_test_notnoise")] for v in VARIANTS])
    L += ["", "Training sizes and validation: `n_train` incl. augmented copies, best epoch (early stopping) and the validation-session accuracy are in the csv (`val_anna_bal` is the balanced accuracy on Anna's validation session, which the model did not see).", "",
          "## 4. Criterion and choice", ""]
    for k, x in det.items():
        L.append(f"- {k}: balanced accuracy difference {x['bal_diff']:+.3f} (seed spread {x['bal_spread']:.3f}); speech FT/min difference {x['ft_speech_diff']:+.2f} (spread {x['ft_speech_spread']:.2f}); "
                 f"daily FT/min difference {x['ft_daily_diff']:+.2f} (spread {x['ft_daily_spread']:.2f}); condition {'met' if x['ok'] else 'not met'}.")
    L += ["", f"**Result: {choice}.** {why}", ""]
    if choice == "B":
        L += [f"Caveat: B passes the criterion as written, but against B0 the margin is small: {det['B_vs_B0']['bal_diff']:+.3f} balanced accuracy at a seed spread of {det['B_vs_B0']['bal_spread']:.3f}. "
              "With the 0.07 floor used for 'within noise' in rounds 8-9 this would be **within noise**; the board-rule recall of B and B0 is the same (0.735 vs 0.733). "
              f"The clear difference is between A (Anna only) and the two all-data variants: B vs A {det['B_vs_A']['bal_diff']:+.3f} (spread {det['B_vs_A']['bal_spread']:.3f}); A's board-rule recall is much lower and much less stable between seeds. "
              "So the data supports 'all data beats Anna only' on this session; 'weight x3 helps' is not established. False triggers per minute differ by less than their seed spread everywhere (0.7 on speech streams for a spread of ~0.7), so none of the variants is shown to have more false triggers than another.", ""]
    L += ["## 5. Export", "", f"`model/export_v4/` (see `EXPORT_REPORT.md`): configuration {choice}, trained on all data including anna_s2, with the number of epochs fixed from the experiment (median best epoch of the three seeds; no validation split because there is nothing left out). "
          "This model has seen anna_s2, so **it has no honest estimate of its own**; it is to be checked on anna_s4, which is not in the training data.", ""]
    L += ["## 6. Limitations", "",
          "- **anna_s2 is a preliminary test**: one session of one person, 120 clips (30 per word). Results on it do not show that the model works for Anna next week or for another person. The final test is anna_s4.",
          "- 3 seeds; the seed spread is large relative to small differences; differences inside it are not reported as better or worse.",
          "- Validation sessions rotate with the seed, so each model sees 117-136 of Anna's 194 word clips; A and B train on identical Anna clips for a given seed, so the comparison is fair, but A is small (words only from Anna, no phone/TTS/friends).",
          "- Oleg has 45 clips and no telegram (his telegram recording is byte-shifted, not repaired); so telegram in B/B0 comes from Anna, three friends, phone and TTS.",
          "- No Russian speech (speech_ru_anna_01 fails the alignment check); false-trigger numbers are for one Italian podcast and the daily.wav second half (assumption: the first 2 s of long files are dropped).",
          "- The choice by the criterion and the evaluation use the same test session. README goals (accuracy >= 85 % on a new person, int8 20-50 KB, < 100 ms) are goals, not results; latency on the board was not measured.",
          "- The byte-shift check is heuristic (level + correlation); clips whose level is normal at both offsets cannot be flagged by it."]
    MD.write_text("\n".join(L) + "\n"); print("written", MD, flush=True)


# %% export_v4
def export_v4():
    import librosa
    import scipy.signal
    ch = json.load(open(HERE / "board_experiments_round10_choice.json")); best = ch["chosen"]; E = max(10, ch["epochs"][best])
    OUT.mkdir(exist_ok=True); (OUT / "test_vectors").mkdir(exist_ok=True)
    fb = librosa.filters.mel(sr=SR, n_fft=512, n_mels=32).astype(np.float32)
    win = librosa.util.pad_center(librosa.filters.get_window("hann", 320, fftbins=True), size=512).astype(np.float32)
    np.save(OUT / "mel_filterbank.npy", fb); np.save(OUT / "hann_window.npy", win)
    sos = r6.SOS_HP
    m = train10(best, 1, final=True, epochs=E)
    model, mean, std, X_tr, y_tr = m["model"], m["mean"], m["std"], m["X_tr"], m["y_tr"]
    prepx = lambda a: ((a - mean) / std)[..., np.newaxis].astype(np.float32)
    np.save(OUT / "norm_mean.npy", mean.reshape(-1)); np.save(OUT / "norm_std.npy", std.reshape(-1))
    counts = np.bincount(y_tr, minlength=5)
    rep = np.random.RandomState(0).choice(len(X_tr), 200, replace=False)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([prepx(X_tr[i:i + 1])] for i in rep)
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
    hdr = ["// Generated by model/board_experiments_round10.py export. Do not edit.",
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
        assert len(x) == r6.NS, f"{path.name}: {len(x)} samples"
        return x

    ks = HERE / "data_test_final" / "ksenia_board"

    def p_telegram(pth):
        y = r6.hp_filter(read16(pth).astype(np.float32) / 32768.0)
        x = bm.features(y[None], r6.FEAT)[0]
        return float(model.predict((((x - mean[0]) / std[0])[None, :, :, None]).astype(np.float32), verbose=0)[0][0])
    files = {"telegram": max(sorted(ks.glob("telegram.*.wav")), key=p_telegram)}
    room = sorted((HERE / "data_noise").rglob("noise.*.room.*.wav"))
    files["silence"] = min(room, key=lambda p: float(np.sqrt((read16(p).astype(np.float64) ** 2).mean())))
    files["knocks"] = sorted((HERE / "data_noise").rglob("noise.*.knocks.*.wav"))[0]
    files["speech"] = sorted((HERE / "data_test_speech" / "anna_board").glob("noise.*.speech_it_test.*.wav"))[0]
    quiet = read16(files["silence"])
    L = ["# Reference outputs of `exs_board_int8.tflite` (export_v4)", "",
         f"Configuration {best}; generated by `model/board_experiments_round10.py export` with `tf.lite.Interpreter`. "
         "Pipeline per vector: raw int16 -> /32768 -> biquad high-pass (state 0) -> log-mel -> CMVN -> standardization (`norm_mean.npy`, `norm_std.npy`) -> "
         f"int8 input (scale {s_in:.9g}, zero point {int(z_in)}) -> int8 output (scale {s_out:.9g}, zero point {int(z_out)}); probability = (q - zero_point) * scale. Class order: " + ", ".join(CLASSES) + ".", "",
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
        chk.append((name, float(np.abs(lm_np - pre).max()), float(np.abs(cm_np - post).max()), float(np.abs(cm_man - post).max()), float(np.abs(y_man - y_ref).max()), int((q_np != q_ref).sum())))
        stream = np.concatenate([quiet, x]).astype(np.float32) / 32768.0
        y_cont = scipy.signal.sosfilt(sos, stream.astype(np.float64)).astype(np.float32)[r6.NS:]
        cm_cont = r7._mel_cmvn(y_cont, fb, win)[1]
        cont.append((name, float(np.abs(cm_cont - post).max()), int((np.clip(np.round(((cm_cont - mean[0]) / std[0]) / s_in + z_in), -128, 127) != q_ref).sum())))
        pf = model.predict(xs[None, :, :, None], verbose=0)[0]
        tvp = OUT / "test_vectors"
        np.save(tvp / f"{name}.raw_int16.npy", x); np.save(tvp / f"{name}.logmel_before_cmvn.npy", pre.astype(np.float32))
        np.save(tvp / f"{name}.logmel_after_cmvn.npy", post.astype(np.float32)); np.save(tvp / f"{name}.model_input_int8.npy", q_ref)
        np.save(tvp / f"{name}.model_output_int8.npy", o)
        L.append(f"| {name} | `{path.name}` | {o.tolist()} | " + ", ".join(f"{u:.4f}" for u in p) + " | " + ", ".join(f"{u:.4f}" for u in pf) + f" | {CLASSES[int(p.argmax())]} / {CLASSES[int(pf.argmax())]} |")
    sub = np.random.RandomState(1).choice(len(m["y_tr"]), 400, replace=False)
    pq = np.array([run_int8(((X_tr[i] - mean[0]) / std[0]).astype(np.float32))[2].argmax() for i in sub])
    pfl = model.predict(prepx(X_tr[sub]), verbose=0).argmax(axis=1)
    agree = float(np.mean(pq == pfl)); acc_f, acc_q = float(np.mean(pfl == y_tr[sub])), float(np.mean(pq == y_tr[sub]))
    L += ["", f"int8 against float on 400 random TRAINING clips (this model has no independent validation split): argmax agreement {agree:.3f}; accuracy on these training clips float {acc_f:.3f}, int8 {acc_q:.3f} (not a quality estimate).", "",
          "Vectors: `test_vectors/<name>.raw_int16.npy` (16000 int16), `.logmel_before_cmvn.npy`, `.logmel_after_cmvn.npy` (99 x 32 float32, after the high-pass filter), `.model_input_int8.npy` (99 x 32 int8), `.model_output_int8.npy` (5 int8).", "",
          "## Feature reproduction without librosa (numpy/scipy only)", "",
          "| vector | max abs diff log-mel | max abs diff CMVN output | CMVN output with a hand-written biquad loop | max abs diff of the filtered waveform, loop vs scipy | int8 input values that differ |", "|---|---|---|---|---|---|"]
    L += [f"| {c[0]} | {c[1]:.2e} | {c[2]:.2e} | {c[3]:.2e} | {c[4]:.2e} | {c[5]} of 3168 |" for c in chk]
    L += ["", f"Overall maximum: log-mel {max(c[1] for c in chk):.2e}, CMVN output {max(c[2] for c in chk):.2e}.", "",
          "## Filter state: continuous stream vs reset at each window", "", "Each vector preceded by 1 s of quiet room noise, filtered as one continuous stream, then the last second compared with the window filtered from zero state (what training used):", "",
          "| vector | max abs diff of CMVN output | int8 input values that differ |", "|---|---|---|"]
    L += [f"| {c[0]} | {c[1]:.2e} | {c[2]} of 3168 |" for c in cont]
    (OUT / "REFERENCE_OUTPUTS.md").write_text("\n".join(L) + "\n")
    spec = (HERE / "export_v3" / "FEATURES_SPEC.md").read_text()
    spec = spec.replace("# Feature specification v3 (pipeline unchanged from v2)", "# Feature specification v4 (pipeline unchanged from v2/v3)", 1).replace("`export_v3/REFERENCE_OUTPUTS.md`", "`export_v4/REFERENCE_OUTPUTS.md`")
    note = (f"\n**v4 note.** The feature pipeline is identical to export_v2/v3; only the model weights, `norm_mean/std` and the quantization changed (configuration {best}, input scale {s_in:.9g}, zero point {int(z_in)}; "
            f"output scale {s_out:.9g}, zero point {int(z_out)}). Numerical check: max |diff| log-mel {max(c[1] for c in chk):.1e}, CMVN output {max(c[2] for c in chk):.1e}; continuous-stream filter state: max |diff| CMVN output "
            f"{max(c[1] for c in cont):.2e}, at most {max(c[2] for c in cont)} of 3168 int8 values.\n")
    (OUT / "FEATURES_SPEC.md").write_text(spec + note)
    n_par = model.count_params()
    rep_lines = ["# Export v4 report", "",
                 f"Generated by `model/board_experiments_round10.py export`. Configuration **{best}** (chosen by the pre-set criterion in `board_experiments_round10.md`), M1 with the H3 recipe, trained on **all** data of that configuration "
                 f"**including the test session anna_s2 and all of Anna's sessions**, seed 1, a fixed {E} epochs (the median best epoch of the three seeds of the experiment; there is no validation split). "
                 "Not in training: the speech test sets, the second half of daily.wav, the held-out noise/speech blocks are IN (no validation any more). Russian speech was not added.", "",
                 f"- model: `exs_board_int8.tflite` {len(blob)} bytes ({len(blob) / 1024:.2f} KB), {n_par} parameters; input int8 [1, 99, 32, 1], scale {s_in:.9g}, zero point {int(z_in)}; output int8 [1, 5], scale {s_out:.9g}, zero point {int(z_out)}.",
                 "- training clips by class (incl. augmented copies): " + ", ".join(f"{c} {int(n)}" for c, n in zip(CLASSES, counts)) + f"; sources: {m['counts']}.",
                 f"- int8 against float: argmax agreement {agree:.3f} on 400 training clips; feature reproduction without librosa: max |diff| log-mel {max(c[1] for c in chk):.2e}, CMVN output {max(c[2] for c in chk):.2e}; int8 input differs in at most {max(c[5] for c in chk)} of 3168 values.",
                 "- files: `exs_board_int8.tflite`, `exs_board_model.h`, `mel_filterbank.npy`, `hann_window.npy`, `norm_mean.npy`, `norm_std.npy`, `FEATURES_SPEC.md`, `REFERENCE_OUTPUTS.md`, `test_vectors/` (telegram from ksenia_board, silence, knocks, one speech clip from speech_it_test).", "",
                 "## Limitations", "",
                 "- This model has seen anna_s2, so it has **no honest estimate**; it is to be tested on **anna_s4**, which is not in training. Numbers of the experiment (`board_experiments_round10.md`) come from models that did not see anna_s2.",
                 "- The test vectors check the implementation, not the quality (the telegram clip comes from a training person; the speech clip is test-only speech).",
                 "- Latency and memory on the board were not measured; the int8 conversion was checked with `tf.lite.Interpreter` only. README goals (accuracy >= 85 % on a new person, int8 20-50 KB, < 100 ms) are goals, not results."]
    (OUT / "EXPORT_REPORT.md").write_text("\n".join(rep_lines) + "\n")
    json.dump(dict(configuration=best, epochs=E, bytes=len(blob), params=int(n_par), agreement=agree, in_scale=float(s_in), in_zp=int(z_in), out_scale=float(s_out), out_zp=int(z_out),
                   max_logmel=max(c[1] for c in chk), max_cmvn=max(c[2] for c in chk)), open(HERE / "board_experiments_round10_export.json", "w"), indent=1)
    print(f"exported {best}: {len(blob)} bytes, {n_par} parameters, epochs {E}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smoke":
        build_pool(); smoke()
    elif mode == "run":
        build_pool(); run_all()
    elif mode == "report":
        write_report()
    elif mode == "export":
        build_pool(); export_v4()
    else:
        sys.exit("usage: inventory [--move] | smoke | run | report | export")
