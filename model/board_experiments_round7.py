# %% [markdown]
# Round 7: hard negatives (H0/H1/H2) on top of C3, then export of the chosen variant to model/export_v2/.
# C3 = time shift +-250 ms + board-noise mixing (room/talk/tv) + causal 100 Hz high-pass + log-mel 32 + CMVN, M1, balanced class weights, 5 classes.
# Usage (project root, project venv):
#   .venv/bin/python -u model/board_experiments_round7.py part1     # detection of commands in daily.wav (first half), then H0/H1/H2 LOSO + leave-one-tag-out; resumable
#   .venv/bin/python -u model/board_experiments_round7.py report    # writes board_experiments_round7.md from the csv
#   .venv/bin/python -u model/board_experiments_round7.py export    # trains the chosen variant on ALL data, writes model/export_v2/
# H0: noise class = tags room, talk, tv.  H1: + keys, knocks, moves, music, voice_other.
# H2: H1 + first half of daily.wav (file time 2-299 s; 1 s windows, hop 0.5 s) as noise, minus windows that look like commands.
# Test of false triggers: second half of daily.wav (file time 300-598 s, hop 250 ms) - never in training for H0/H1/H2 in part 1.
# Everything is reused from board_experiments_round6.py (imported); nothing in it is modified.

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

import board_experiments_round6 as r6          # module level: loads data (nothing is trained on import)

bm = r6.bm
HERE, ROOT = r6.HERE, r6.ROOT
CSV = HERE / "board_experiments_round7.csv"
MD = HERE / "board_experiments_round7.md"
FLAGS = HERE / "board_experiments_round7_flags.json"
OUT = HERE / "export_v2"
SR, NS = r6.SR, r6.NS
FOLDS, SEEDS, CLASSES = r6.FOLDS, r6.SEEDS, r6.CLASSES
THRS = [0.7, 0.8, 0.9]
KS = [1, 3, 4]
T_ALL = {"room", "talk", "tv", "keys", "knocks", "moves", "music", "voice_other"}
V = {"H0": dict(noise={"room", "talk", "tv"}, shift=True, mix=True, hp=True),
     "H1": dict(noise=set(T_ALL), shift=True, mix=True, hp=True),
     "H2": dict(noise=T_ALL | {"daily1"}, shift=True, mix=True, hp=True)}
for t in ["keys", "knocks", "moves"]:
    V[f"H1-no-{t}"] = dict(noise=T_ALL - {t}, shift=True, mix=True, hp=True)

# %% daily.wav windows. r6.DAILY[0] is file time 2 s (the first 2 s are the press-record thump and are dropped)
DAILY = r6.DAILY


def windows(t_start, t_end, hop):
    """1 s windows [t, t+1] with t_start <= t and t+1 <= t_end (file time, seconds)."""
    ts = np.arange(t_start, t_end - 1 + 1e-9, hop)
    idx = np.round((ts - 2.0) * SR).astype(int)
    return ts, np.stack([DAILY[i:i + NS] for i in idx])


T1, W1 = windows(2.0, 299.0, 0.5)       # first half: training negatives for H2
T2, W2 = windows(300.0, 598.0, 0.25)    # second half: false-trigger test
MIN2 = (598.0 - 300.0) / 60.0
print(f"daily first half: {len(W1)} windows (hop 0.5 s); second half: {len(W2)} windows (hop 0.25 s, {MIN2:.2f} min)", flush=True)


def extend_pool(wins, tag):
    r6.AUD = np.concatenate([r6.AUD, wins.astype(np.float32)])
    r6.Y = np.concatenate([r6.Y, np.full(len(wins), 4, dtype=np.int64)])
    r6.SRC = np.concatenate([r6.SRC, np.array(["N"] * len(wins))])
    r6.TAG = np.concatenate([r6.TAG, np.array([tag] * len(wins))])
    r6.ISWORD = r6.Y < 4
    for hp in (True, False):
        r6._cache.pop(("pool", hp), None)


# %% metrics
def runs_events(prob, thr, k, minutes):
    pred, conf = prob.argmax(axis=1), prob.max(axis=1)
    vote = np.where((pred < 4) & (conf >= thr), pred, -1)
    if k == 1:
        return float((vote >= 0).sum() / minutes)
    ev, i = 0, 0
    while i < len(vote):
        j = i
        while j < len(vote) and vote[j] == vote[i]:
            j += 1
        ev += int(vote[i] >= 0 and j - i >= k); i = j
    return float(ev / minutes)


def fired(prob, label, thr, k):
    ok = (prob.argmax(axis=1) == label) & (prob.max(axis=1) >= thr)
    run = best = 0
    for o in ok:
        run = run + 1 if o else 0
        best = max(best, run)
    return best >= k


_d2 = {}


def daily2_feats():
    if "f" not in _d2:
        _d2["f"] = r6.feat(W2, True)
    return _d2["f"]


def evaluate(model, mean, std, fold):
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    pred = lambda F: model.predict(prep(F), verbose=0)
    te = np.where(r6.SRC == fold)[0]
    F = r6.pool_feats(True)
    p = pred(F[te]).argmax(axis=1); y = r6.Y[te]
    bal, rec = r6.bal_words(y, p)
    out = {"bal": bal, "acc": float((p == y).mean())}
    out.update({f"recall_{c}": float(rec[i]) for i, c in enumerate(CLASSES[:4])})
    for ms in r6.SHIFTS_MS:
        sh = np.stack([r6.shift_clip(r6.AUD[i], int(ms * SR / 1000)) for i in te])
        out[f"shift_{ms}"] = r6.bal_words(y, pred(r6.feat(sh, True)).argmax(axis=1))[0]
    # cost in word recall of a confidence threshold and a k-window rule: a clip is embedded in a 3 s stream of its own floor noise,
    # 1 s windows with hop 250 ms slide over it (9 windows); the word counts as detected if k consecutive windows give it with conf >= thr
    streams = [np.concatenate([r6.floor_fill(r6.AUD[i], NS), r6.AUD[i], r6.floor_fill(r6.AUD[i], NS)]) for i in te]
    wins = np.stack([s[j * (SR // 4): j * (SR // 4) + NS] for s in streams for j in range(9)])
    pw = pred(r6.feat(wins, True)).reshape(len(te), 9, 5)
    for thr in THRS:
        for k in KS:
            f = np.array([fired(pw[n], y[n], thr, k) for n in range(len(te))])
            for i, c in enumerate(CLASSES[:4]):
                out[f"cost_{c}_t{thr}_k{k}"] = float(f[y == i].mean())
            out[f"cost_mean_t{thr}_k{k}"] = float(np.mean([f[y == i].mean() for i in range(4)]))
    pd2 = pred(daily2_feats())
    for thr in THRS:
        for k in KS:
            out[f"d2_t{thr}_k{k}"] = runs_events(pd2, thr, k, MIN2)
    for tag in r6.UNSEEN_TAGS:
        idx = np.where((r6.SRC == "N") & (r6.TAG == tag))[0]
        out[f"tag_{tag}"] = float((pred(F[idx]).argmax(axis=1) != 4).mean())
    return out


def run(name, fold, seed):
    t = time.time()
    model, mean, std, n_train, ep, _ = r6.train_model(V[name], fold, seed)
    row = {"variant": name, "fold": fold, "seed": seed, "n_train": n_train, "epochs": ep}
    row.update(evaluate(model, mean, std, fold))
    row["seconds"] = round(time.time() - t, 1)
    keras.backend.clear_session()
    pd.DataFrame([row]).to_csv(CSV, mode="a", header=not CSV.exists(), index=False)
    print(f"  {name:10s} fold={fold:6s} seed={seed} bal={row['bal']:.3f} d2 run3@0.9={row['d2_t0.9_k3']:.2f}/min "
          f"tags={[round(row['tag_' + x], 2) for x in r6.UNSEEN_TAGS]} epochs={ep} ({row['seconds']:.0f}s)", flush=True)


def done(name, fold, seed):
    return CSV.exists() and bool(((lambda d: (d.variant == name) & (d.fold == fold) & (d.seed == seed))(pd.read_csv(CSV))).any())


def detect_commands():
    """Train H1 once (fold ksenia, seed 1) and list daily.wav windows where it gives a word at conf >= 0.9 (possible commands)."""
    if FLAGS.exists():
        return json.load(open(FLAGS))
    model, mean, std, *_ = r6.train_model(V["H1"], "ksenia", 1)
    prep = lambda a: ((a - mean) / std)[..., np.newaxis]
    out = {"model": "H1, fold ksenia, seed 1", "threshold": 0.9}
    for key, ts, W in [("first_half", T1, W1), ("second_half", T2, W2)]:
        pr = model.predict(prep(r6.feat(W, True)), verbose=0)
        hit = (pr.argmax(axis=1) < 4) & (pr.max(axis=1) >= 0.9)
        out[key] = [{"t": float(t), "word": CLASSES[int(a)], "conf": round(float(c), 3)} for t, a, c in zip(ts[hit], pr.argmax(axis=1)[hit], pr.max(axis=1)[hit])]
    keras.backend.clear_session()
    json.dump(out, open(FLAGS, "w"), indent=1)
    return out


def clean_windows(ts, W, flagged):
    """Drop windows that overlap (start within 1 s of) a flagged window."""
    ft = np.array([f["t"] for f in flagged])
    keep = np.array([not (len(ft) and np.abs(ft - t).min() < 1.0) for t in ts])
    return W[keep], keep


def part1():
    flags = detect_commands()
    print(f"detection: {len(flags['first_half'])} flagged windows in the first half, {len(flags['second_half'])} in the second half", flush=True)
    W1c, keep1 = clean_windows(T1, W1, flags["first_half"])
    print(f"first-half negatives for H2: {len(W1c)} of {len(W1)} windows kept", flush=True)
    extend_pool(W1c, "daily1")
    order = [("H0", FOLDS), ("H1", FOLDS), ("H2", FOLDS), ("H1-no-keys", ["ksenia"]), ("H1-no-knocks", ["ksenia"]), ("H1-no-moves", ["ksenia"])]
    for name, folds in order:
        for fold in folds:
            for seed in SEEDS:
                if not done(name, fold, seed):
                    run(name, fold, seed)


# %% selection and report
def loso_stats(d, v, col):
    x = d[d.variant == v].groupby("seed")[col].mean().values
    return float(x.mean()), float(x.std(ddof=1))


def fmt(d, v, col, nd=3):
    m, sd = loso_stats(d, v, col)
    return f"{m:.{nd}f} ± {sd:.{nd}f}"


def choose(d):
    """Best of H0/H1/H2: LOSO not below H0 by more than the noise, then the fewest triggers per minute (3 windows, conf >= 0.9)."""
    base_m, base_s = loso_stats(d, "H0", "bal")
    cands = []
    for v in ["H0", "H1", "H2"]:
        m, sd = loso_stats(d, v, "bal")
        if m - base_m > -max(0.07, sd, base_s):
            cands.append((loso_stats(d, v, "d2_t0.9_k3")[0], v))
    return min(cands)[1], cands


def write_report():
    d = pd.read_csv(CSV)
    flags = json.load(open(FLAGS))
    main = ["H0", "H1", "H2"]
    base_m, base_s = loso_stats(d, "H0", "bal")

    def verdict(v):
        m, sd = loso_stats(d, v, "bal")
        diff = m - base_m
        return "reference" if v == "H0" else (f"within noise ({diff:+.3f})" if abs(diff) < max(0.07, sd, base_s) else (f"above noise ({diff:+.3f})" if diff > 0 else f"below noise ({diff:+.3f})"))

    best, cands = choose(d)
    L = ["# Board experiments: round 7 (hard negatives)", "",
         "Generated by `model/board_experiments_round7.py report` from `board_experiments_round7.csv` (" + str(len(d)) + " training runs). Base: C3 of round 6 "
         "(time shift +-250 ms, board-noise mixing from room/talk/tv, causal 100 Hz high-pass, log-mel 32 + CMVN, M1, balanced class weights, 5 classes, K=2 augmented copies per word clip). "
         "LOSO over anna / ksenia / dani / diana, seeds 1-3; 'mean ± std' = mean over folds per seed, then mean and sample std over seeds. "
         "A difference is 'within noise' if smaller than max(0.07, seed std of both sides).", "",
         "- **H0**: noise class from tags room, talk, tv (as round 6).", "- **H1**: + keys, knocks, moves, music, voice_other as noise clips.",
         "- **H2**: H1 + first half of `daily.wav` (file time 2-299 s, 1 s windows, hop 0.5 s) as noise, without windows that overlap a possible command (below).",
         "- Test for false triggers: **second half of daily.wav** (file time 300-598 s, " + f"{len(W2)} windows, hop 250 ms, {MIN2:.2f} min); in part 1 it is never in training. "
         f"One event = {1/MIN2:.2f} per minute.", "",
         "## Possible commands in daily.wav (detector: H1, fold ksenia, seed 1, word at confidence >= 0.9)", "",
         f"First half: {len(flags['first_half'])} windows flagged; second half: {len(flags['second_half'])}. I could not listen to the file; the times below (file time, seconds; window = [t, t+1]) are for you to check by ear. "
         "Windows overlapping a flagged first-half window (start within 1 s) were removed from the H2 negatives (`" + str(len(W1) - len(clean_windows(T1, W1, flags['first_half'])[0])) + "` of " + str(len(W1)) + "). The file itself is untouched.", ""]
    for key in ["first_half", "second_half"]:
        L.append(f"- {key}: " + (", ".join(f"{f['t']:.2f} s ({f['word']}, {f['conf']})" for f in flags[key]) if flags[key] else "none"))
    L += ["", "If a flagged window of the second half is a real command, the triggers counted there are not false; the counts below treat every trigger as false.", "",
          "## 1c. Word accuracy (LOSO balanced accuracy, mean over 4 folds)", "", "| variant | balanced acc | vs H0 |", "|---|---|---|"]
    for v in main:
        L.append(f"| {v} | {fmt(d, v, 'bal')} | {verdict(v)} |")
    L += ["", "Per person:", "", "| variant | " + " | ".join(FOLDS) + " |", "|---|" + "---|" * 4]
    for v in main:
        L.append(f"| {v} | " + " | ".join(f"{d[(d.variant == v) & (d.fold == f)].bal.mean():.3f} ± {d[(d.variant == v) & (d.fold == f)].bal.std(ddof=1):.3f}" for f in FOLDS) + " |")
    L += ["", "Shift test (clip shifted in time, balanced accuracy, mean over folds):", "", "| variant | " + " | ".join(f"{m:+d} ms" for m in r6.SHIFTS_MS) + " |", "|---|" + "---|" * 5]
    for v in main:
        L.append(f"| {v} | " + " | ".join(fmt(d, v, f"shift_{m}") for m in r6.SHIFTS_MS) + " |")
    L += ["", "## 1b. False triggers on the second half of daily.wav (events per minute; mean over folds ± std over seeds)", "",
          "k = 1: every window with a command at confidence >= thr counts; k = 3 / 4: a run of >= 3 / 4 consecutive windows with the same command counts once.", "",
          "| variant | " + " | ".join(f"k={k}, >= {t}" for t in [0.7, 0.9] for k in KS) + " |", "|---|" + "---|" * 6]
    for v in main:
        L.append(f"| {v} | " + " | ".join(fmt(d, v, f"d2_t{t}_k{k}", 2) for t in [0.7, 0.9] for k in KS) + " |")
    L += ["", "## 1a. Leave-one-tag-out (fold ksenia, seeds 1-3): share of the tag's clips not classified as noise (lower is better)", "",
          "H0 never saw the tag either, but also none of the other impulsive noises; 'H1 minus tag' saw the other tags; 'H1' saw the tag itself.", "",
          "| tag | H0 (tag unseen) | H1 minus tag (tag unseen) | H1 (tag seen) |", "|---|---|---|---|"]
    for t in ["keys", "knocks", "moves"]:
        g = lambda v: (lambda x: f"{x.mean():.3f} ± {x.std(ddof=1):.3f}")(d[(d.variant == v) & (d.fold == "ksenia")].sort_values("seed")[f"tag_{t}"].values)
        L.append(f"| {t} | {g('H0')} | {g('H1-no-' + t)} | {g('H1')} |")
    L += ["", "Tags that H0 did not train on, over all folds (share not classified as noise): " + "; ".join(f"{t}: H0 {fmt(d, 'H0', 'tag_' + t)}" for t in ["keys", "knocks", "moves", "music", "voice_other"]) + ".", "",
          "## Cost in word recall of the threshold and the window rule", "",
          "A held-out word clip is embedded in a 3 s stream of its own floor noise; 1 s windows slide with hop 250 ms (9 windows); the word is detected when k consecutive windows give it with confidence >= thr. "
          "Recall per word, mean over folds and seeds (the last column is the mean of the four words; ± std over seeds).", "",
          "| variant | thr | k | telegram | elly | slack | focus | mean of words |", "|---|---|---|---|---|---|---|---|"]
    for v in main:
        for t in THRS:
            for k in KS:
                L.append(f"| {v} | {t} | {k} | " + " | ".join(f"{d[d.variant == v][f'cost_{c}_t{t}_k{k}'].mean():.2f}" for c in CLASSES[:4]) + f" | {fmt(d, v, f'cost_mean_t{t}_k{k}', 2)} |")
    L += ["", "Reference without any threshold or rule (argmax on the clip itself): mean recall " + ", ".join(f"{v} {fmt(d, v, 'bal', 2)}" for v in main) + ".", "",
          "## Choice for export", "",
          "Criteria: LOSO balanced accuracy not below H0 by more than the noise, then the fewest triggers per minute on the second half of daily.wav (k=3, confidence >= 0.9). "
          "Candidates (triggers per minute, variant): " + ", ".join(f"{c[1]} {c[0]:.2f}" for c in cands) + f". **Chosen: {best}.**", "",
          "## Limitations", "",
          "- Test sets are small (57-136 clips per person); 3 seeds; noise tests are 38-58 clips per tag from single recordings; leave-one-tag-out used a single fold (ksenia).",
          "- The same people and clips were used as tests in earlier rounds; the selection among H0/H1/H2 uses these LOSO results and the daily.wav second half, so it is somewhat optimistic.",
          "- daily.wav is one recording of one environment; it was assumed free of commands except for the windows listed above (not verified by ear). H2 trains on its first half and the test uses its second half, "
          "so the test is not independent of the environment of H2's training data (the same room/day): the improvement of H2 on the second half would overstate the improvement on a new environment.",
          "- Detection of commands in the first half used a single H1 model (confidence >= 0.9); commands below that confidence or missed would remain in the H2 negatives.",
          "- The exported final model is trained on all people and has no held-out estimate; the only honest numbers are the ones in this report.", ""]
    MD.write_text("\n".join(L))
    print("written", MD, "| chosen:", best)


# %% export
def ln(path, needle):
    for i, line in enumerate(open(path), 1):
        if needle in line:
            return i
    return -1


def numpy_features(x_int16, fb, win, sos):
    """Pure numpy/scipy reference: int16 -> /32768 -> biquad (scipy sosfilt) -> pad -> frames -> |rfft|^2 -> mel -> ln -> CMVN (before and after)."""
    y = scipy.signal.sosfilt(sos, (x_int16.astype(np.float32) / 32768.0).astype(np.float64)).astype(np.float32)
    return _mel_cmvn(y, fb, win)


def _mel_cmvn(y, fb, win):
    y = np.pad(y, (0, 192))
    fr = np.stack([y[t * 160: t * 160 + 512] * win for t in range(99)])
    lm = np.log(np.abs(np.fft.rfft(fr, axis=1)) ** 2 @ fb.T + 1e-6).astype(np.float32)
    return lm, ((lm - lm.mean(axis=0, keepdims=True)) / (lm.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)


def biquad_manual(sos, x):
    """Transposed direct form II, zero initial state: what the firmware runs."""
    b0, b1, b2, _, a1, a2 = [float(v) for v in sos[0]]
    z1 = z2 = 0.0
    y = np.empty(len(x), dtype=np.float64)
    for n, xn in enumerate(x.astype(np.float64)):
        yn = b0 * xn + z1
        z1 = b1 * xn - a1 * yn + z2
        z2 = b2 * xn - a2 * yn
        y[n] = yn
    return y.astype(np.float32)


def export_v2():
    import librosa
    d = pd.read_csv(CSV)
    best, _ = choose(d)
    flags = json.load(open(FLAGS))
    OUT.mkdir(exist_ok=True); (OUT / "test_vectors").mkdir(exist_ok=True)
    v = dict(V[best])
    if best == "H2":                          # both halves of daily.wav as noise, without the windows that may contain commands
        w1, _ = clean_windows(T1, W1, flags["first_half"])
        w2, _ = clean_windows(T2[::2], W2[::2], flags["second_half"])       # hop 0.5 s
        extend_pool(np.concatenate([w1, w2]), "daily1")
        print(f"H2 negatives: {len(w1)} (first half) + {len(w2)} (second half)", flush=True)
    # ---- tables
    fb = librosa.filters.mel(sr=SR, n_fft=512, n_mels=32).astype(np.float32)
    win = librosa.util.pad_center(librosa.filters.get_window("hann", 320, fftbins=True), size=512).astype(np.float32)
    np.save(OUT / "mel_filterbank.npy", fb); np.save(OUT / "hann_window.npy", win)
    sos = r6.SOS_HP
    # ---- training on ALL data (every person), seed 1
    seed = 1
    idx = np.concatenate([np.where(r6.SRC == s)[0] for s in ["P", "T"]] + [np.where((r6.SRC == "N") & np.isin(r6.TAG, list(v["noise"])))[0]] +
                         [np.where(r6.SRC == f)[0] for f in FOLDS])
    rng = np.random.RandomState(seed * 100 + 7)
    r6.seed_all(seed)
    model = r6.build_model()
    X_tr, y_tr, X_va, y_va = r6.make_sets(idx, v, seed, rng, True)
    mean = X_tr.mean(axis=(0, 1), keepdims=True).astype(np.float32); std = (X_tr.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    ep = r6.fit(model, X_tr, y_tr, X_va, y_va, mean, std, bm.LEARNING_RATE, r6.EPOCHS, 15)
    prep = lambda a: ((a - mean) / std)[..., np.newaxis].astype(np.float32)
    val_acc = float(model.evaluate(prep(X_va), y_va, verbose=0)[1])
    np.save(OUT / "norm_mean.npy", mean.reshape(-1)); np.save(OUT / "norm_std.npy", std.reshape(-1))
    counts = np.bincount(y_tr, minlength=5)
    print(f"trained {best}: {len(y_tr)} train clips (incl. augmented), {len(y_va)} val, {ep} epochs, val acc {val_acc:.3f}", flush=True)
    # ---- int8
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
    hdr = ["// Generated by model/board_experiments_round7.py export. Do not edit.",
           "// int8 model. Pipeline: int16/32768 -> biquad high-pass (kHpB/kHpA, state 0 at the start of each 1 s window) -> 192 zeros -> 99 frames of 512 (Hann table) -> |FFT|^2 -> mel (32) -> ln(x+1e-6) -> CMVN -> (x-kNormMean)/kNormStd -> int8 (kInputScale, kInputZeroPoint).",
           "#pragma once", "", "constexpr int kNumClasses = 5;",
           'static const char *const kClassNames[5] = {"telegram", "elly", "slack", "focus", "noise"};',
           f"constexpr float kInputScale = {s_in:.9g}f;", f"constexpr int kInputZeroPoint = {int(z_in)};",
           f"constexpr float kOutputScale = {s_out:.9g}f;", f"constexpr int kOutputZeroPoint = {int(z_out)};",
           f"constexpr float kHpB[3] = {{{b0:.10g}f, {b1:.10g}f, {b2:.10g}f}};", f"constexpr float kHpA[2] = {{{a1:.10g}f, {a2:.10g}f}};  // a0 = 1",
           f_arr("kNormMean", mean.reshape(-1)), f_arr("kNormStd", std.reshape(-1)), c_array("exs_board_model", blob)]
    (OUT / "exs_board_model.h").write_text("\n".join(hdr))
    # ---- test vectors
    def read16(path):
        with wave.open(str(path)) as w:
            assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        assert len(x) == NS, f"{path.name}: {len(x)} samples"
        return x

    ks = HERE / "data_test_final" / "ksenia_board"
    files = {w: sorted(ks.glob(f"{w}.*.wav"))[0] for w in ["telegram", "elly", "slack"]}
    room = sorted((HERE / "data_noise").rglob("noise.*.room.*.wav"))
    files["silence"] = min(room, key=lambda p: float(np.sqrt((read16(p).astype(np.float64) ** 2).mean())))
    files["knocks"] = sorted((HERE / "data_noise").rglob("noise.*.knocks.*.wav"))[0]
    quiet = read16(files["silence"])
    L = ["# Reference outputs of `exs_board_int8.tflite` (export_v2)", "",
         f"Variant {best}; generated by `model/board_experiments_round7.py export` with `tf.lite.Interpreter` (`ai_edge_litert` is not installed). "
         "Pipeline per vector: raw int16 -> /32768 -> biquad high-pass (state 0) -> log-mel -> CMVN -> standardization (`norm_mean.npy`, `norm_std.npy`, numerically the identity) -> "
         f"int8 input (scale {s_in:.9g}, zero point {int(z_in)}) -> int8 output (scale {s_out:.9g}, zero point {int(z_out)}); probability = (q - zero_point) * scale. "
         "Class order: " + ", ".join(CLASSES) + ".", "",
         "| vector | source clip | int8 output | probabilities int8 | probabilities float | argmax int8 / float |", "|---|---|---|---|---|---|"]
    chk, cont = [], []
    for name, path in files.items():
        x = read16(path)
        y_ref = r6.hp_filter(x.astype(np.float32) / 32768.0)
        pre = bm.compute_mel(y_ref, "logmel"); post = bm.features(y_ref[None], r6.FEAT)[0]       # librosa-based reference
        lm_np, cm_np = numpy_features(x, fb, win, sos)                                           # numpy/scipy only
        y_man = biquad_manual(sos, x.astype(np.float32) / 32768.0)
        lm_man, cm_man = _mel_cmvn(y_man, fb, win)
        xs = ((post - mean[0]) / std[0]).astype(np.float32)
        q_ref, o, p = run_int8(xs)
        q_np = np.clip(np.round(((cm_np - mean[0]) / std[0])[None, :, :, None] / s_in + z_in), -128, 127).astype(np.int8)[0, :, :, 0]
        chk.append((name, float(np.abs(lm_np - pre).max()), float(np.abs(cm_np - post).max()), float(np.abs(cm_man - post).max()),
                    float(np.abs(y_man - y_ref).max()), int((q_np != q_ref).sum())))
        # continuous filter state vs reset per window: the clip is preceded by 1 s of quiet room noise
        stream = np.concatenate([quiet, x]).astype(np.float32) / 32768.0
        y_cont = scipy.signal.sosfilt(sos, stream.astype(np.float64)).astype(np.float32)[NS:]
        cm_cont = _mel_cmvn(y_cont, fb, win)[1]
        cont.append((name, float(np.abs(cm_cont - post).max()), int((np.clip(np.round(((cm_cont - mean[0]) / std[0]) / s_in + z_in), -128, 127) != q_ref).sum())))
        pf = model.predict(xs[None, :, :, None], verbose=0)[0]
        tvp = OUT / "test_vectors"
        np.save(tvp / f"{name}.raw_int16.npy", x); np.save(tvp / f"{name}.logmel_before_cmvn.npy", pre.astype(np.float32))
        np.save(tvp / f"{name}.logmel_after_cmvn.npy", post.astype(np.float32)); np.save(tvp / f"{name}.model_input_int8.npy", q_ref)
        np.save(tvp / f"{name}.model_output_int8.npy", o)
        L.append(f"| {name} | `{path.name}` | {o.tolist()} | " + ", ".join(f"{u:.4f}" for u in p) + " | " + ", ".join(f"{u:.4f}" for u in pf) +
                 f" | {CLASSES[int(p.argmax())]} / {CLASSES[int(pf.argmax())]} |")
    agree = np.mean([int(run_int8(((X_va[i] - mean[0]) / std[0]).astype(np.float32))[2].argmax()) == int(model.predict(prep(X_va[i:i + 1]), verbose=0)[0].argmax()) for i in range(len(X_va))])
    acc8 = np.mean([int(run_int8(((X_va[i] - mean[0]) / std[0]).astype(np.float32))[2].argmax()) == y_va[i] for i in range(len(X_va))])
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
    # ---- FEATURES_SPEC.md
    r6f, bmf = HERE / "board_experiments_round6.py", HERE / "board_experiments.py"
    spec = f"""# Feature specification v2: high-pass 100 Hz -> log-mel 32 -> per-clip CMVN

Reproduces the model input in C++ without Python (variant {best}, trained with this front end). Source lines refer to `model/board_experiments_round6.py` (`r6`) and `model/board_experiments.py` (`bm`); librosa 1.0.0 internals as in `model/FEATURES_SPEC.md`.
Checked numerically with numpy/scipy only: `export_v2/REFERENCE_OUTPUTS.md` (max difference to the librosa-based pipeline: log-mel {max(c[1] for c in chk):.1e}, CMVN output {max(c[2] for c in chk):.1e}).

Order of operations: **int16 -> /32768 -> high-pass biquad -> append 192 zeros -> 99 frames x 512 (Hann) -> |FFT|^2 -> 32 mel bands -> ln(x + 1e-6) -> per-clip CMVN -> standardization (identity) -> int8**.

| # | Step | Value | Source |
|---|---|---|---|
| 1 | Input | mono 16 kHz, exactly 16000 samples (1 s); int16 / 32768.0 -> float, range [-1, 1) | `bm:63-72`, `r6:{ln(r6f, 'def feat(')}` |
| 2 | **High-pass filter** | Butterworth, order 2, 100 Hz, fs 16 kHz, ONE biquad, causal (no zero-phase). b0 = {b0:.10g}, b1 = {b1:.10g}, b2 = {b2:.10g}, a0 = 1, a1 = {a1:.10g}, a2 = {a2:.10g}. Transposed direct form II: `y = b0*x + z1; z1 = b1*x - a1*y + z2; z2 = b2*x - a2*y` (float32 is enough; the check used float64 in scipy and a hand loop) | `r6:{ln(r6f, 'SOS_HP =')}` (`scipy.signal.butter(2, 100, 'highpass', fs=16000, output='sos')`), `r6:{ln(r6f, 'def hp_filter')}` |
| 3 | Filter state | **zero at the start of every 1 s window**, applied to all 16000 samples of the window before anything else (training and tests did exactly this). The state is not carried between windows. A continuous stream (state kept across windows) gives a slightly different start of the window: measured max |difference| of the CMVN output {max(c[1] for c in cont):.2e} and at most {max(c[2] for c in cont)} of 3168 int8 input values changed (see `REFERENCE_OUTPUTS.md`); to reproduce the experiments exactly, re-filter each window from zero state (16000 samples per hop; with hop 250 ms this is cheap). | `r6:{ln(r6f, 'scipy.signal.sosfilt(SOS_HP')}` |
| 4 | Padding | 192 zeros appended **after** filtering: 16000 -> 16192 samples. Nothing is added at the start (`center=False`) | `bm:117`, `bm:119` |
| 5 | Frames | window 320 (periodic Hann, zero-padded in the centre to 512: 96 zeros, 320 values, 96 zeros = `hann_window.npy`), hop 160, FFT 512; frame t = padded samples [160t, 160t + 512); 99 frames | `bm:42-44`, `bm:118-119` |
| 6 | Spectrum | power |X|^2, 257 bins | librosa default `power=2.0` |
| 7 | Mel | 32 bands, Slaney scale, Slaney area normalization, fmin 0, fmax 8000 Hz: table `mel_filterbank.npy` (32 x 257 float32); `M = P @ fb.T` | `bm:118` |
| 8 | Log | natural log: `L = ln(M + 1e-6)`, float32, layout (99 frames, 32 bands) | `bm:121` |
| 9 | CMVN | per band over the 99 frames: `(L - mean) / (std + 1e-6)`, population std (divide by 99), eps added to the std | `bm:144-145` |
| 10 | Global standardization | `(C - kNormMean) / kNormStd`; the stored values are numerically the identity (mean ~1e-6, std ~1), can be skipped | `norm_mean.npy`, `norm_std.npy` |
| 11 | Int8 input | `q = clip(round(x / kInputScale) + kInputZeroPoint, -128, 127)`, scale {s_in:.9g}, zero point {int(z_in)}; shape (1, 99, 32, 1), band index changes fastest | `exs_board_model.h` |
| 12 | Output | int8 x 5 (telegram, elly, slack, focus, noise); probability = (q - {int(z_out)}) * {s_out:.9g} | `exs_board_model.h` |

Boundaries: the first samples of every window are affected by the filter's start-up (zero state), the last 192 zeros of the padding are not filtered. A window shorter than 16000 samples must be completed with zeros at the end before filtering (as `load_clip` does); the sliding window of the experiments had hop 250 ms.
"""
    (OUT / "FEATURES_SPEC.md").write_text(spec)
    # ---- EXPORT_REPORT.md
    n_par = model.count_params()
    rep_lines = ["# Export v2 report", "",
                 f"Generated by `model/board_experiments_round7.py export`. Variant **{best}** (chosen by the criteria in `board_experiments_round7.md`), M1 with the C3 recipe, trained on **all** data (P, T, noise tags {sorted(v['noise'])}, "
                 "all four board voices; with H2 also both halves of daily.wav as noise), seed 1, up to 200 epochs, EarlyStopping patience 15 on a 15 % validation split, balanced class weights, K=2 augmented copies per word clip.", "",
                 f"- model: `exs_board_int8.tflite` {len(blob)} bytes ({len(blob)/1024:.2f} KB), {n_par} parameters; input int8 [1, 99, 32, 1], scale {s_in:.9g}, zero point {int(z_in)}; output int8 [1, 5], scale {s_out:.9g}, zero point {int(z_out)}.",
                 f"- training clips by class (incl. augmented copies; before standardization): " + ", ".join(f"{c} {int(n)}" for c, n in zip(CLASSES, counts)) + f"; stopped after {ep} epochs; validation accuracy float {val_acc:.3f}, int8 {acc8:.3f}, agreement {agree:.3f}.",
                 f"- feature reproduction without librosa: max |diff| log-mel {max(c[1] for c in chk):.2e}, CMVN output {max(c[2] for c in chk):.2e}; int8 input differs in at most {max(c[5] for c in chk)} of 3168 values.",
                 "- files: `exs_board_int8.tflite`, `exs_board_model.h`, `mel_filterbank.npy`, `hann_window.npy`, `norm_mean.npy`, `norm_std.npy`, `FEATURES_SPEC.md`, `REFERENCE_OUTPUTS.md`, `test_vectors/` (telegram, elly, slack from ksenia_board; silence; knocks).", "",
                 "## Limitations", "",
                 "- This model is trained on every person (including ksenia, whose clips are the test vectors) and on all chosen noise; **it has no held-out estimate of its own**. The honest numbers are only those of part 1 in `board_experiments_round7.md` (LOSO and false triggers), obtained with models that did not see the test person (and, for H0/H1/H2, not the second half of daily.wav).",
                 "- If H2 was chosen, the second half of daily.wav is in training here, so false triggers on that file can no longer be measured.",
                 "- Latency and memory on the board are not measured; the int8 conversion was checked with `tf.lite.Interpreter` only.",
                 "- Validation accuracy is optimistic (the same split drives early stopping); the test vectors check the implementation, not the quality."]
    (OUT / "EXPORT_REPORT.md").write_text("\n".join(rep_lines) + "\n")
    print(f"exported {best}: {len(blob)} bytes, {n_par} parameters, in={s_in:.6g}/{int(z_in)} out={s_out:.6g}/{int(z_out)}; max diffs {max(c[1] for c in chk):.2e} {max(c[2] for c in chk):.2e}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "part1":
        part1()
    elif mode == "report":
        write_report()
    elif mode == "export":
        export_v2()
    else:
        sys.exit("usage: part1 | report | export")
