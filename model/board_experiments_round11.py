# %% [markdown]
# Round 11: evaluation of model/export_v4 on the new session anna_s4 (120 clips, 30 per word; one session; never in training; no training happens here except the re-creation of the float twin).
# Usage (from the project root, project venv):
#   .venv/bin/python -u model/board_experiments_round11.py        # writes board_experiments_round11.md / .csv / _clips.csv
#
# Two paths, same weights:
#   int8   = what the board runs, per FEATURES_SPEC.md: int16/32768 -> biquad high-pass (zero state per 1 s window) -> 192 zeros -> 99 Hann frames of 512 -> |rfft|^2 -> mel (export_v4/mel_filterbank.npy)
#            -> ln(x+1e-6) -> per-clip CMVN -> (x-norm_mean)/norm_std (export_v4/*.npy) -> int8 (scale, zero point of the tflite) -> exs_board_int8.tflite (tf.lite.Interpreter) -> (q-zp)*scale.
#            Pure numpy/scipy features, no librosa.
#   float  = the Keras model that the tflite was made from (librosa features). export_v4 stores only the int8 file, so the float twin is re-created by the same deterministic training
#            (configuration B, all data, seed 1, 59 epochs) and the re-created tflite is compared byte for byte with export_v4/exs_board_int8.tflite.
# Board rule: mean probability of the last N windows (hop 250 ms) of a word class >= THRESH, 3 s pause. Word recall on a STREAM: the anna_s4 clip is inserted into 4 s of room/talk noise at a random
# position (20 repeats per clip, fixed seed 8830). False triggers per minute: the same rule on podcast_04.wav and loud2_01.wav (speech, 598 s each, never in training) and the second half of daily.wav (298 s);
# clip-level shares on data_test_speech (speech_it_test, speech_it_loud_test; never in training).
import json
import sys
import time
import wave

import numpy as np
import pandas as pd
import scipy.signal
import tensorflow as tf

import board_experiments_round10 as r10

r9, r8, r7, r6, bm = r10.r9, r10.r8, r10.r7, r10.r6, r10.bm
HERE, ROOT, CACHE = r10.HERE, r10.ROOT, r10.CACHE
EXP = HERE / "export_v4"
S4 = HERE / "data_test_final" / "anna_s4"
CSV = HERE / "board_experiments_round11.csv"
CLIPS_CSV = HERE / "board_experiments_round11_clips.csv"
MD = HERE / "board_experiments_round11.md"
CLASSES, WORDS, SR, NS = r10.CLASSES, r10.WORDS, r10.SR, r6.NS
THRS, NAVG = [0.6, 0.7, 0.8], [2, 3]
REPS, NW, HOP = r8.REPS, r8.NW, r8.HOP
ROWS = []


def add(section, path, name, value):
    ROWS.append(dict(section=section, path=path, name=name, value=value))


# %% 1. clip check (byte shift, garbage); suspicious clips are excluded and moved to anna_s4_rejected
def check_clips():
    files = sorted(S4.glob("*.wav"))
    rows = []
    for p in files:
        r = r10.file_stats(p); r["why"] = ",".join(r10.classify(r)); r["file"] = p.name; rows.append(r)
    df = pd.DataFrame(rows)
    bad = df[df.why != ""]
    if len(bad):
        rej = S4.parent / "anna_s4_rejected"; rej.mkdir(exist_ok=True)
        for f in bad.file:
            assert not (rej / f).exists()
            (S4 / f).rename(rej / f)
    return df, bad


# %% numpy (board) features and the int8 model
def load_export():
    fb, win = np.load(EXP / "mel_filterbank.npy"), np.load(EXP / "hann_window.npy")
    mean, std = np.load(EXP / "norm_mean.npy"), np.load(EXP / "norm_std.npy")
    it = tf.lite.Interpreter(model_path=str(EXP / "exs_board_int8.tflite")); it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    hdr = (EXP / "exs_board_model.h").read_text()
    import re
    b = [float(x.rstrip("f")) for x in re.search(r"kHpB\[3\] = \{([^}]*)\}", hdr).group(1).split(",")]
    a = [float(x.rstrip("f")) for x in re.search(r"kHpA\[2\] = \{([^}]*)\}", hdr).group(1).split(",")]
    sos = r6.SOS_HP
    assert np.allclose(b, sos[0][:3], atol=1e-6) and np.allclose(a, sos[0][4:], atol=1e-6), "high-pass coefficients of the header differ from the training filter"
    return dict(fb=fb, win=win, mean=mean, std=std, it=it, i_d=i_d, o_d=o_d, sos=sos)


def np_features(E, w):
    """Board features for a batch of 1 s windows w (n, 16000), float in [-1, 1): returns CMVN output (n, 99, 32) float32. Same maths as r7.numpy_features, batched."""
    y = scipy.signal.sosfilt(E["sos"], w.astype(np.float32).astype(np.float64), axis=1).astype(np.float32)
    y = np.pad(y, ((0, 0), (0, 192)))
    fr = np.lib.stride_tricks.sliding_window_view(y, 512, axis=1)[:, ::160][:, :99] * E["win"]
    lm = np.log((np.abs(np.fft.rfft(fr, axis=2)) ** 2) @ E["fb"].T + 1e-6).astype(np.float32)
    return ((lm - lm.mean(axis=1, keepdims=True)) / (lm.std(axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def int8_probs(E, w, chunk=256):
    s_in, z_in = E["i_d"]["quantization"]; s_out, z_out = E["o_d"]["quantization"]
    out = []
    for i in range(0, len(w), chunk):
        x = (np_features(E, w[i:i + chunk]) - E["mean"]) / E["std"]
        q = np.clip(np.round(x / s_in + z_in), -128, 127).astype(np.int8)
        for k in range(len(q)):
            E["it"].set_tensor(E["i_d"]["index"], q[k][None, :, :, None]); E["it"].invoke()
            out.append((E["it"].get_tensor(E["o_d"]["index"])[0].astype(np.float32) - z_out) * s_out)
    return np.array(out)


def float_probs(M, w, chunk=512):
    out = []
    for i in range(0, len(w), chunk):
        F = r6.feat(w[i:i + chunk].astype(np.float32), True)
        out.append(M["model"].predict(((F - M["mean"]) / M["std"])[..., None], verbose=0, batch_size=512))
    return np.concatenate(out)


def both(E, M, w):
    return int8_probs(E, w), float_probs(M, w)


# %% float twin: the same deterministic training as the export
def float_twin(E):
    meta = json.load(open(HERE / "board_experiments_round10_export.json")); ep = int(meta["epochs"]); ch = json.load(open(HERE / "board_experiments_round10_choice.json"))["chosen"]
    r10.build_pool()
    m = r10.train10(ch, 1, final=True, epochs=ep)
    conv = tf.lite.TFLiteConverter.from_keras_model(m["model"])
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    prepx = lambda a: ((a - m["mean"]) / m["std"])[..., np.newaxis].astype(np.float32)
    rep = np.random.RandomState(0).choice(len(m["X_tr"]), 200, replace=False)
    conv.representative_dataset = lambda: ([prepx(m["X_tr"][i:i + 1])] for i in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8; conv.inference_output_type = tf.int8
    blob = conv.convert()
    same = blob == (EXP / "exs_board_int8.tflite").read_bytes()
    assert np.allclose(m["mean"].reshape(-1), E["mean"]) and np.allclose(m["std"].reshape(-1), E["std"]), "re-created normalisation differs from export_v4"
    return m, same, ch, ep


# %% streams of anna_s4 clips (audio, chunked)
def stream_probs(E, M, clips, labels, seed=8830):
    noise = r6.AUD[(r6.SRC == "N") & np.isin(r6.TAG, ["room", "talk"])]
    rng = np.random.RandomState(seed)
    P8, PF = [], []
    chunk, buf = 100, []
    items = [(c, i) for i, c in enumerate(clips) for _ in range(REPS)]
    for n, (clip, i) in enumerate(items):
        st = np.concatenate([noise[rng.randint(len(noise))] for _ in range(4)])
        off = rng.randint(0, 4 * SR - NS + 1)
        st[off:off + NS] = clip
        buf.append(np.stack([st[j * HOP: j * HOP + NS] for j in range(NW)]))
        if len(buf) == chunk or n == len(items) - 1:
            w = np.concatenate(buf); a, b = both(E, M, w); P8.append(a); PF.append(b); buf = []
    return np.concatenate(P8), np.concatenate(PF), np.repeat(labels, REPS)


def long_windows(path):
    x = r8.read_long(path)
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(x, NS)[::HOP])


def main():
    t0 = time.time()
    df, bad = check_clips()
    E = load_export()
    # sanity: the numpy/int8 path reproduces the stored reference vector of export_v4
    ref_in = np.load(EXP / "test_vectors" / "telegram.raw_int16.npy"); ref_out = np.load(EXP / "test_vectors" / "telegram.model_output_int8.npy")
    s_out, z_out = E["o_d"]["quantization"]
    chk = int8_probs(E, (ref_in.astype(np.float32) / 32768.0)[None])[0]
    assert np.allclose(chk, (ref_out.astype(np.float32) - z_out) * s_out), "int8 path does not reproduce the stored test vector"
    M, same_blob, chosen, epochs = float_twin(E)
    print(f"float twin trained ({chosen}, {epochs} epochs); re-created tflite identical to export_v4: {same_blob} ({time.time() - t0:.0f} s)", flush=True)
    add("setup", "-", "float_twin_tflite_identical", int(same_blob))
    d4, a4 = r6.load_dir(S4)
    y4 = d4["label"].map(r6.C2I).values
    names = [p.name for p in d4["path"]]
    add("setup", "-", "clips_found", len(df)); add("setup", "-", "clips_excluded", len(bad)); add("setup", "-", "clips_evaluated", len(a4))
    # ---- clip level
    p8, pf = both(E, M, a4)
    res = {}
    for path, P in [("int8", p8), ("float", pf)]:
        pred = P.argmax(axis=1)
        rec = {w: float((pred[y4 == w] == w).mean()) for w in range(4) if (y4 == w).any()}
        add("clips", path, "balanced_accuracy", float(np.mean(list(rec.values())))); add("clips", path, "accuracy", float((pred == y4).mean()))
        for w, r in rec.items():
            add("clips", path, f"recall_{WORDS[w]}", r)
        for w in range(4):
            for c in range(5):
                add("confusion", path, f"{WORDS[w]}->{CLASSES[c]}", int(((y4 == w) & (pred == c)).sum()))
        res[path] = dict(bal=float(np.mean(list(rec.values()))), rec=rec, pred=pred)
    add("clips", "int8_vs_float", "argmax_agreement", float((p8.argmax(1) == pf.argmax(1)).mean()))
    clips_df = pd.DataFrame(dict(file=names, true=[CLASSES[i] for i in y4], pred_int8=[CLASSES[i] for i in p8.argmax(1)], pred_float=[CLASSES[i] for i in pf.argmax(1)]))
    for c in range(5):
        clips_df[f"p8_{CLASSES[c]}"] = p8[:, c]; clips_df[f"pf_{CLASSES[c]}"] = pf[:, c]
    clips_df["conf_wrong_int8"] = np.where(p8.argmax(1) != y4, p8.max(axis=1), np.nan)
    clips_df.to_csv(CLIPS_CSV, index=False)
    # ---- streams
    S8, SF, lab = stream_probs(E, M, a4, y4)
    for path, P in [("int8", S8), ("float", SF)]:
        for n in NAVG:
            for thr in THRS:
                for k, v in r9.stream_rates9(P, lab, thr, n, f"N{n}").items():
                    add("stream_recall", path, k, v)
    # ---- long files and speech clips
    tfe = {n: long_windows(r8.LONG[n]) for n in ["podcast_04", "loud2_01"]}
    tfe["daily2"] = np.ascontiguousarray(r7.W2)
    mins = {n: r8.minutes(len(w)) for n, w in tfe.items()}
    for name, w in tfe.items():
        for path, P in zip(["int8", "float"], both(E, M, w)):
            for n in NAVG:
                for thr in THRS:
                    add("false_triggers_per_min", path, f"{name}_N{n}_t{thr}", len(r8.board_events(P, thr, n)) / mins[name])
    for t in sorted(set(r8.SPT_tag)):
        w = r8.SPT_a[r8.SPT_tag == t]
        for path, P in zip(["int8", "float"], both(E, M, w)):
            ns, w9 = r8.clip_shares(P)
            add("speech_clips", path, f"{t}_not_noise", ns); add("speech_clips", path, f"{t}_word_ge_0.9", w9); add("speech_clips", path, f"{t}_n", len(w))
    # ---- room clips and the silence vector
    room_i = np.where((r6.SRC == "N") & (r6.TAG == "room"))[0]
    nb = r10.noise_blocks()
    in_train = np.isin(room_i, nb["room"][0])
    w = r6.AUD[room_i]; lv = r8.clip_levels(w)[:, 2]
    r8_, rf_ = both(E, M, w)
    for path, P in [("int8", r8_), ("float", rf_)]:
        pr = P.argmax(1)
        add("room", path, "clips", len(w)); add("room", path, "not_noise_share", float((pr != 4).mean()))
        add("room", path, "not_noise_in_training_block", float((pr[in_train] != 4).mean())); add("room", path, "not_noise_held_out_block", float((pr[~in_train] != 4).mean()))
        for c in range(5):
            add("room", path, f"pred_{CLASSES[c]}", int((pr == c).sum()))
        order = np.argsort(lv); q = len(w) // 3
        add("room", path, "not_noise_quietest_third", float((pr[order[:q]] != 4).mean())); add("room", path, "not_noise_loudest_third", float((pr[order[-q:]] != 4).mean()))
        add("room", path, "mean_p_noise", float(P[:, 4].mean()))
    room_df = pd.DataFrame(dict(index=np.arange(len(w)), pool_index=room_i, level=lv, in_training_block=in_train, pred_int8=[CLASSES[i] for i in r8_.argmax(1)], pred_float=[CLASSES[i] for i in rf_.argmax(1)], p_noise_int8=r8_[:, 4], p_slack_int8=r8_[:, 2]))
    zeros = np.zeros((1, NS), np.float32); a0, b0 = both(E, M, zeros)
    sil_name = "noise.anna_board.room.06.wav"
    add("silence", "int8", "digital_zeros_pred", int(a0.argmax())); add("silence", "float", "digital_zeros_pred", int(b0.argmax()))
    # other noise tags for context
    tag_rows = []
    for t in sorted(set(r6.TAG[r6.SRC == "N"])):
        ii = np.where((r6.SRC == "N") & (r6.TAG == t))[0]
        a, b = both(E, M, r6.AUD[ii])
        trn = np.isin(ii, np.concatenate([nb[t][0]])) if t in nb else np.zeros(len(ii), bool)
        tag_rows.append(dict(tag=t, clips=len(ii), in_training_block=int(trn.sum()), not_noise_int8=float((a.argmax(1) != 4).mean()), not_noise_float=float((b.argmax(1) != 4).mean())))
        add("noise_tags", "int8", f"{t}_not_noise", tag_rows[-1]["not_noise_int8"]); add("noise_tags", "float", f"{t}_not_noise", tag_rows[-1]["not_noise_float"])
    pd.DataFrame(ROWS).to_csv(CSV, index=False)
    write_md(df, bad, clips_df, res, same_blob, chosen, epochs, room_df, pd.DataFrame(tag_rows), (a0, b0), len(a4), time.time() - t0)


# %% report
def g(section, path, name):
    r = [x["value"] for x in ROWS if x["section"] == section and x["path"] == path and x["name"] == name]
    return r[0]


def write_md(df, bad, clips_df, res, same_blob, chosen, epochs, room_df, tags, zeros, n_eval, secs):
    L = ["# Round 11: export_v4 on the new session anna_s4", ""]
    L += ["**anna_s4 is one session of one person (Anna), 120 clips (30 per word). It is a small test: one clip is 3.3 percentage points of its word's recall, and nothing here says how the model behaves on another day, room or person.** "
          "The clips were not in training, validation or normalisation of export_v4 and were not added to any training here.", ""]
    L += ["## Summary", "",
          f"- Clips: {len(df)} found, {len(bad)} excluded as suspicious, {n_eval} evaluated.",
          f"- Balanced accuracy on anna_s4: **int8 {res['int8']['bal']:.3f}**, float {res['float']['bal']:.3f} (argmax agreement int8/float {g('clips', 'int8_vs_float', 'argmax_agreement'):.3f}).",
          f"- Board rule on streams (THRESH 0.6): word recall N=3 int8 {g('stream_recall', 'int8', 'N3_mean_det_t0.6'):.3f}, N=2 {g('stream_recall', 'int8', 'N2_mean_det_t0.6'):.3f}; wrong-word share {g('stream_recall', 'int8', 'N3_mean_wrong_t0.6'):.3f} / {g('stream_recall', 'int8', 'N2_mean_wrong_t0.6'):.3f}.",
          "- False triggers per minute (int8, THRESH 0.6, N=3): " + ", ".join(f"{n} {g('false_triggers_per_min', 'int8', f'{n}_N3_t0.6'):.2f}" for n in ["podcast_04", "loud2_01", "daily2"]) + ".",
          f"- Room clips, share not classified as noise (int8): {g('room', 'int8', 'not_noise_share'):.3f} of {int(g('room', 'int8', 'clips'))}; see section 6.",
          "- README targets (accuracy >= 85 % on a new person, int8 20-50 KB, < 100 ms) are **goals**; nothing in this report is a claim that they are reached; latency was not measured.", ""]
    L += ["## 1. Clip check", "",
          f"Each clip: lag-1 correlation at byte offset 0 and 1, peak, median |x|, clipped windows (`board_experiments_round10.py` `file_stats`/`classify`: byte-shifted = correlation at offset 1 higher by > 0.1 and the level at offset 1 below 1/4; garbage = median |x| > 5000 or clipped in most windows with that level). "
          f"Result: **{len(bad)} suspicious clips** out of {len(df)}" + ("." if not len(bad) else ": " + ", ".join(bad.file) + " (moved to `data_test_final/anna_s4_rejected`, excluded).") +
          f" Counts per word after the check: " + ", ".join(f"{c} {int((clips_df.true == c).sum())}" for c in WORDS) + f". Median level of anna_s4 clips: |x| {df.median_abs.median():.0f}, median peak {df.peak.median():.0f}.", ""]
    L += ["## 2. Models", "",
          f"- **int8** (what the board runs): `export_v4/exs_board_int8.tflite` with the numpy features of `FEATURES_SPEC.md` (no librosa), `export_v4/*.npy`, input quantization from the tflite. The path reproduces the stored `test_vectors/telegram` output exactly (checked).",
          f"- **float**: the Keras model re-created by the same training (configuration {chosen}, all data, seed 1, {epochs} epochs; `export_v4` stores only the int8 file). The re-created tflite is "
          + ("**byte-identical** to `export_v4/exs_board_int8.tflite`, so the float model is exactly the one the int8 file was made from." if same_blob else "**not** byte-identical to `export_v4/exs_board_int8.tflite` (training is not bit-reproducible here), so the float column is a twin, not the exact original.") + "", ""]
    L += ["## 3. Clip-level results on anna_s4", ""]
    rows = [[p, f"{res[p]['bal']:.3f}", f"{float((res[p]['pred'] == np.array([CLASSES.index(t) for t in clips_df.true])).mean()):.3f}"] + [f"{res[p]['rec'][w]:.3f}" for w in range(4)] for p in ["int8", "float"]]
    L += r9.md_table(["model", "balanced accuracy", "accuracy"] + [f"recall {w}" for w in WORDS], rows) + [""]
    for p in ["int8", "float"]:
        L += [f"**Confusion matrix, {p}** (rows = true word, columns = predicted; each row is 30 clips)", ""]
        L += r9.md_table(["true \\ predicted"] + CLASSES, [[w] + [int(g("confusion", p, f"{w}->{c}")) for c in CLASSES] for w in WORDS]) + [""]
    # ---- board rule
    L += ["## 4. Board rule", "", "Word recall = share of the 2400 streams (120 clips x 20 random positions in 4 s of room/talk noise) with a trigger of the right word; wrong = a trigger of another word. FT/min = false triggers per minute.", ""]
    rows = []
    for p in ["int8", "float"]:
        for n in NAVG:
            for thr in THRS:
                rows.append([p, n, thr, f"{g('stream_recall', p, f'N{n}_mean_det_t{thr}'):.3f}", f"{g('stream_recall', p, f'N{n}_mean_wrong_t{thr}'):.3f}"] + [f"{g('stream_recall', p, f'N{n}_{w}_det_t{thr}'):.2f}" for w in WORDS] +
                            [f"{g('false_triggers_per_min', p, f'{u}_N{n}_t{thr}'):.2f}" for u in ["podcast_04", "loud2_01", "daily2"]])
    L += r9.md_table(["model", "N", "THRESH", "word recall", "wrong share"] + [f"{w}" for w in WORDS] + ["podcast_04 FT/min", "loud2_01 FT/min", "daily 2nd half FT/min"], rows)
    L += ["", "Speech clips of `data_test_speech` (never in training), clip level:", ""]
    rows = []
    for p in ["int8", "float"]:
        for t in sorted(set(r8.SPT_tag)):
            rows.append([p, t, int(g("speech_clips", p, f"{t}_n")), f"{g('speech_clips', p, f'{t}_not_noise'):.3f}", f"{g('speech_clips', p, f'{t}_word_ge_0.9'):.3f}"])
    L += r9.md_table(["model", "set", "clips", "share not classified as noise", "share a word with p >= 0.9"], rows)
    L += ["", "The long speech files (podcast_04, loud2_01) and the daily.wav second half are 598 s, 598 s and 298 s; one trigger = 0.1 per minute on a 598 s file and 0.2 per minute on 298 s, so the per-minute numbers are coarse. The first 2 s of long files are dropped (assumption, as in rounds 8-10).", ""]
    # ---- errors
    err = clips_df[clips_df.true != clips_df.pred_int8].copy()
    err = err.sort_values("conf_wrong_int8", ascending=False)
    L += ["## 5. Wrong clips to listen to (int8 argmax != true word; sorted by the probability of the predicted class)", "",
          f"{len(err)} of {n_eval} clips are wrong in the int8 model (float: {int((clips_df.true != clips_df.pred_float).sum())}). The 10 most confident errors (full list in `board_experiments_round11_clips.csv`; files are in `model/data_test_final/anna_s4/`):", ""]
    rows = []
    for r in err.head(10).itertuples():
        pr8 = ", ".join(f"{c} {getattr(r, 'p8_' + c):.2f}" for c in CLASSES)
        rows.append([r.file, r.true, r.pred_int8, pr8, f"{getattr(r, 'pf_' + r.pred_float):.2f} ({r.pred_float})"])
    L += r9.md_table(["file", "true", "int8 predicted", "int8 probabilities", "float: top class"], rows) + [""]
    # ---- room
    L += ["## 6. Quiet room clips and the `silence` test vector", "",
          "The `silence` vector of export_v4 (`noise.anna_board.room.06.wav`, the quietest room clip) is classified slack 0.45 against noise 0.33 (int8 and float). Check on all 58 `room` clips of `model/data_noise` (the tag is part of the training noise: the first 85 % by clip number were in training, the last 15 % were not; the export model did not see those, see below):", ""]
    rows = []
    for p in ["int8", "float"]:
        rows.append([p, int(g("room", p, "clips")), f"{g('room', p, 'not_noise_share'):.3f}", f"{g('room', p, 'not_noise_in_training_block'):.3f}", f"{g('room', p, 'not_noise_held_out_block'):.3f}",
                     ", ".join(f"{c} {int(g('room', p, f'pred_{c}'))}" for c in CLASSES), f"{g('room', p, 'not_noise_quietest_third'):.3f}", f"{g('room', p, 'not_noise_loudest_third'):.3f}", f"{g('room', p, 'mean_p_noise'):.3f}"])
    L += r9.md_table(["model", "clips", "share not-noise", "in training block", "held-out block", "predicted classes", "quietest third", "loudest third", "mean p(noise)"], rows)
    held = room_df[~room_df.in_training_block]
    L += ["", f"Held-out room clips ({len(held)}): int8 predictions: " + ", ".join(f"{k} {v}" for k, v in held.pred_int8.value_counts().items()) + ". "
          f"Digital silence (all-zero clip) is classified `{CLASSES[int(zeros[0].argmax())]}` (int8) / `{CLASSES[int(zeros[1].argmax())]}` (float): after CMVN a constant clip becomes all zeros, so this is a property of the pipeline, not of a recording.", "",
          "Other noise tags, share not classified as noise (context; the tag blocks differ in size):", ""]
    L += r9.md_table(["tag", "clips", "of them in the training block", "not-noise int8", "not-noise float"], [[r.tag, r.clips, r.in_training_block, f"{r.not_noise_int8:.3f}", f"{r.not_noise_float:.3f}"] for r in tags.itertuples()])
    L += ["", "The quietest clips are the hardest case for per-clip CMVN: with a tiny dynamic range the normalisation amplifies the microphone's own noise structure (`FEATURES_SPEC.md` notes this for silence). Whether the tendency is stronger for the quietest clips is in the 'quietest third' column; the evidence is 58 clips from one room.", ""]
    L += ["## 7. Limitations", "",
          "- One session (anna_s4), 120 clips, one person, one room and one microphone position; 3.3 points per clip. Differences of a few clips are noise.",
          "- No seeds: export_v4 is one trained model (seed 1); the spread between training runs (seen in rounds 8-10: several points) is not included here.",
          "- Stream recall uses room/talk noise from Anna's board that is also training noise, with the word inserted without cross-fading; it is a proxy for the real stream. False triggers on speech come from one Italian podcast and daily.wav; no Russian speech test is available.",
          "- The board features are computed per 1 s window with the filter state reset (as in training); the firmware's continuous filter state differs slightly (round 7: up to 55 of 3168 int8 inputs). Latency and memory on the board were not measured.",
          "- README goals (>= 85 % on a new person, int8 20-50 KB, < 100 ms) are goals, not results."]
    MD.write_text("\n".join(L) + "\n"); print("written", MD, f"({secs:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
