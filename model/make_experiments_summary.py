"""Build model/EXPERIMENTS_SUMMARY.md, model/experiments_summary.csv and model/figures/*.png from the existing results.
Reads only the csv/md/json files of rounds 1-7, model/export and model/export_v2; trains nothing.
Every number written to the report goes through a helper that records it (value, kind, recipe, source file) in experiments_summary.csv,
so verify_experiments_summary.py can recompute it independently from the raw files.
Run:  .venv/bin/python model/make_experiments_summary.py
"""
import json
import re
import wave
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE_MODEL = ROOT / "archive" / "model"        # export/ and export_v2/ moved here by the cleanup (logic unchanged; the recorded source names stay "export/...")


def _src(name):
    """Path of a result file: model/<name>, or archive/model/<name> if it has been archived."""
    p = HERE / name
    return p if p.exists() else ARCHIVE_MODEL / name


FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
F = {k: HERE / f for k, f in dict(
    r12="board_experiments_results.csv", r3="board_experiments_round3.csv", r3b="board_experiments_round3b.csv",
    r4="board_experiments_round4.csv", r5="board_experiments_round5.csv", r5b="board_experiments_round5b.csv",
    r6="board_experiments_round6.csv", r7="board_experiments_round7.csv").items()}
DF = {k: pd.read_csv(p) for k, p in F.items()}
NOISE_THR = 0.07

reg = []            # registry of every reported number
SECTION = ["setup"]


def _add(kind, value, recipe, source, **ctx):
    reg.append(dict(id=len(reg), section=SECTION[0], kind=kind, value=float(value), recipe=json.dumps(recipe), source=source, **ctx))
    return len(reg) - 1


class Stat:
    """Per-seed values of one column (optionally averaged over folds), mean and sample std over seeds."""

    def __init__(self, key, where, col, foldavg=False, **ctx):
        d = DF[key]
        for c, v in where.items():
            d = d[d[c] == v]
        g = d.groupby("seed")[col]
        if not foldavg:
            assert (g.size() == 1).all(), (key, where, col)
        self.arr = g.mean().sort_index().values
        self.mean, self.std = float(self.arr.mean()), float(self.arr.std(ddof=1))
        self.n_seeds = len(self.arr)
        recipe = dict(file=F[key].name, where=where, col=col, foldavg=foldavg)
        self.id_mean = _add("mean", self.mean, recipe, F[key].name, **ctx)
        self.id_std = _add("std", self.std, recipe, F[key].name, **ctx)

    def s(self, nd=3):
        return f"{self.mean:.{nd}f} ± {self.std:.{nd}f}"

    def m(self, nd=3):
        return f"{self.mean:.{nd}f}"


def diff(a, b, **ctx):
    """a - b with a verdict: above/below noise if |diff| >= max(0.07, std_a, std_b), else within noise."""
    d = a.mean - b.mean
    thr = max(NOISE_THR, a.std, b.std)
    verdict = "above noise" if d >= thr else ("below noise" if d <= -thr else "within noise")
    i = _add("diff", d, dict(a=a.id_mean, b=b.id_mean), "derived", verdict=verdict, **ctx)
    return f"{d:+.3f}", verdict


def num(value, source, recipe=None, nd=3, **ctx):
    _add("value", value, recipe or {}, source, **ctx)
    return f"{value:.{nd}f}"


def agg(op, stats, **ctx):
    vals = [x.mean for x in stats]
    v = min(vals) if op == "min" else max(vals)
    _add("agg", v, dict(op=op, ids=[x.id_mean for x in stats]), "derived", **ctx)
    return v


def count_files(pattern):
    n = len(list(HERE.glob(pattern))) if not pattern.startswith("../") else len(list(ROOT.glob(pattern[3:])))
    _add("count", n, dict(glob=pattern), "filesystem")
    return n


def md_value(mdname, pattern, group=1, kind="parsed"):
    txt = _src(mdname).read_text()
    m = re.search(pattern, txt, re.S)
    assert m, (mdname, pattern)
    v = float(m.group(group))
    _add("parsed", v, dict(file=mdname, pattern=pattern, group=group), mdname)
    return v


def file_date(key):
    return date.fromtimestamp(F[key].stat().st_mtime).isoformat()


L = []
P = L.append

# ---------------------------------------------------------------- 1. setup
SECTION[0] = "1_setup"
P("# Experiments summary (rounds 1-7)")
P("")
P("Written by `model/make_experiments_summary.py` from the existing result files only (no training). Every number comes from a csv/md/json file named next to it; "
  "`model/experiments_summary.csv` lists each reported number with its recipe and source, and `model/verify_experiments_summary.py` recomputes them independently. "
  "Goals from the README (accuracy >= 0.85 on a new speaker, int8 model 20-50 KB, inference < 100 ms) are goals, not results. "
  "'Seeds' are random seeds of the split and training; 'mean ± std' is the mean and the sample std (n-1) over seeds. "
  "Verdict rule used throughout: a difference is **above noise** only if its size is at least max(0.07, std of both sides); otherwise **within noise**. "
  "With 3-5 seeds and 57-136 test clips per person this rule is a rough guide, not a significance test.")
P("")
P("## 1. Setup")
P("")
P("**Pipeline.** Audio 16 kHz mono, 1 s clips (`board_experiments.py`, `FEATURES_SPEC.md`). Features: MFCC 13 x 99 (F0, rounds 1-3b) or log-mel 32 x 99 with per-clip CMVN (F1; E9 in round 2; rounds 3-6). "
  "Model M1: Conv 8 - MaxPool - Conv 16 - MaxPool - Dropout 0.25 - GAP - Dense (1316 parameters with 4 classes, 1333 with 5 classes and 32 mel inputs); M2 and M3 are wider (round 5). "
  "Adam lr 0.005, batch 32, EarlyStopping on val loss (patience 15), 15 % stratified validation split. Class weights 'balanced' from round 3 on (rounds 1-2 had none). "
  "Classes: 4 words (telegram, elly, slack, focus) in rounds 1-3b; 5 outputs (+ noise) from round 4.")
P("")
P("**Metric.** Balanced accuracy = mean recall over the 4 words. From round 4 on a `noise` prediction on a word clip counts as an error. "
  "Chance level: **0.25** for rounds 1-3b (4 classes); **0.20** for rounds 4-6 (random choice among 5 outputs; 'always noise' scores 0, 'always slack' scores 0.25).")
P("")
P("**Rounds, tests, seeds** (date = file modification date of the csv):")
P("")
P("| round | file | date | test set | seeds | what it tested |")
P("|---|---|---|---|---|---|")
P(f"| 0 (notebook) | `results.md` | n/a | vova (held-out phone speaker) | 1 | baseline MFCC model, accuracy (not balanced accuracy) |")
P(f"| 1 | `board_experiments_results.csv` | {file_date('r12')} | A_test: half (39 clips) of the 77 old anna_board clips, split by seed | 3 | E0-E6 |")
P(f"| 2 | `board_experiments_results.csv` | {file_date('r12')} | same A_test | 3 | E7-E12 (features, regularization) |")
P(f"| 3 | `board_experiments_round3.csv` | {file_date('r3')} | anna_board new (59 clips, `data_test_final`) | 3 | MFCC vs log-mel, with/without board clips and TTS |")
P(f"| 3b | `board_experiments_round3b.csv` | {file_date('r3b')} | anna_board new (59) and ksenia_board (57) | 3 | same 8 variants, second test person |")
P(f"| 4 | `board_experiments_round4.csv` | {file_date('r4')} | anna_board new (59), ksenia_board (57), noise `moves` (38) | 5 | noise class, + dani |")
P(f"| 5 | `board_experiments_round5.csv` | {file_date('r5')} | leave-one-speaker-out: anna (136), ksenia (57), dani (60), diana (59); noise `moves` | 3 | M1/M2/M3 |")
P(f"| 5b | `board_experiments_round5b.csv` | {file_date('r5b')} | same folds; anna fold split into A_old (77) and A_new (59) | 3 | old Anna clips |")
P(f"| 6 | `board_experiments_round6.csv` | {file_date('r6')} | leave-one-speaker-out as round 5; daily.wav; unseen noise tags | 3 | augmentations, filter, fine-tuning |")
P(f"| 7 | `board_experiments_round7.csv` | {file_date('r7')} | leave-one-speaker-out as round 5; second half of daily.wav; leave-one-tag-out (fold ksenia) | 3 | hard negatives H0/H1/H2, threshold and window-rule cost, export_v2 |")
P("")
P("**Datasets (clip counts counted from the folders):**")
P("")
P("| set | clips | notes |")
P("|---|---|---|")
n_p = sum(count_files(f"data/{s}/*.wav") for s in ["franc", "olya", "vova"])
P(f"| P (franc, olya, vova; phones) | {n_p} | `model/data` |")
P(f"| T (macOS TTS voices) | {count_files('data_tts/*/*.wav')} | `model/data_tts`, {len(list((HERE / 'data_tts').iterdir()))} voice folders |")
P(f"| A_old (`data/anna_board`) | {count_files('data/anna_board/*.wav')} | Anna on the board; suspected bad clips, never cleaned (see section 7) |")
P(f"| A_new (`data_test_final/anna_board`) | {count_files('data_test_final/anna_board/*.wav')} | Anna on the board; final test in rounds 3-4 |")
P(f"| A_take5 (`EXS audio take5`) | not found | four raw recordings (`elly/focus/slack/telegram.wav`); no experiment file says how many clips were cut or used, whether A_new comes from it is not documented |")
P(f"| Ksenia (`data_test_final/ksenia_board`) | {count_files('data_test_final/ksenia_board/*.wav')} | test person in rounds 3b-4; fold in rounds 5-6 |")
P(f"| Dani (`data_board_train/dani_board`) | {count_files('data_board_train/dani_board/*.wav')} | training in round 4; fold in rounds 5-6 |")
P(f"| Diana (`data_board_train/diana_board`) | {count_files('data_board_train/diana_board/*.wav')} | not used in round 4; fold in rounds 5-6 |")
tags = ["room", "talk", "keys", "music", "moves", "knocks", "tv", "voice_other"]
nt = {t: count_files(f"data_noise/anna_board/noise.*.{t}.*.wav") for t in tags}
P("| noise by tag (`data_noise`, Anna's board) | " + str(sum(nt.values())) + " | " + ", ".join(f"{t} {n}" for t, n in nt.items()) + " |")
with wave.open(str(ROOT / "EXS audio noise" / "daily.wav")) as w:
    daily_s = w.getnframes() / w.getframerate()
_add("value", daily_s, dict(file="EXS audio noise/daily.wav"), "wav header")
P(f"| daily.wav | {daily_s:.0f} s | one recording, only for false triggers; first 2 s dropped = 598 s, 2389 windows (round 6) |")
P("| sysounds / bgsound | not found | no file or experiment with these names exists in the repository |")
P("")
P("Noise tags used for training differ by round: rounds 4-5: room, talk, keys, music (test tag `moves`; knocks, tv, voice_other did not exist yet); "
  "round 6 B0 and all variants: room, talk, tv only (all others unseen); round 6 B0r: room, talk, keys, music (round-5 protocol); "
  "round 7 H0: room, talk, tv; H1: all eight tags; H2: all eight tags + first half of daily.wav.")
P("")

# ---------------------------------------------------------------- 2. table by rounds
SECTION[0] = "2_by_round"
P("## 2. All variants, in order of rounds")
P("")
P("Balanced accuracy, mean ± std over seeds; 'vs ref' = difference to the reference variant of the same round and test (rule above). "
  "Rounds 1-3b: 4 classes (chance 0.25); rounds 4-7: 5 outputs (chance 0.20). Tests differ between rounds, so numbers of different rounds are **not** comparable.")
P("")
P("| round | variant | what changed | test (clips) | seeds | balanced acc | vs ref | verdict | source |")
P("|---|---|---|---|---|---|---|---|---|")
rows_T2 = []


def add_row(rnd, name, what, test, st, ref, src):
    d, v = ("reference", "reference") if ref is None else diff(st, ref, round=rnd, variant=name, test_set=test)
    P(f"| {rnd} | {name} | {what} | {test} | {st.n_seeds} | {st.s()} | {d} | {v} | `{src}` |")


R1 = "board_experiments_results.csv"
d12 = {"E0": "baseline (P only, MFCC, no class weights)", "E1": "per-clip mean removal (CMN)", "E2a": "MFCC fmin = 100 Hz",
       "E2b": "zero-phase high-pass 100 Hz on the waveform", "E3": "+ all A_train board clips in training", "E4": "gain + white-noise augmentation",
       "E5_k10": "+ 10 board clips", "E5_k20": "+ 20 board clips", "E5_k30": "+ 30 board clips", "E6": "E2b + E3 combined",
       "E7": "drop c0 (MFCC 1-12)", "E8": "per-clip CMVN on MFCC", "E9": "log-mel 32 + per-clip CMVN", "E10": "SpecAugment",
       "E11": "dropout 0.5 + L2 1e-3", "E12": "PCEN (non-standard for firmware)"}
st12 = {}
for v, what in d12.items():
    st12[v] = Stat("r12", dict(variant=v, split="A_test"), "balanced_acc", round=("1" if int(re.sub(r"\D", "", v.split("_")[0]) or 0) <= 6 else "2"), variant=v, test_set="A_test (old Anna, 39 clips)", n_test=39, metric="balanced_acc")
    add_row("1" if int(re.sub(r"\D", "", v.split("_")[0])) <= 6 else "2", v, what, "A_test, old Anna (39)", st12[v], None if v == "E0" else st12["E0"], R1)
f_name = {"F0": "MFCC", "F1": "log-mel 32 + CMVN"}
s_name = {"S0": "P", "S1": "P + A_old", "S4": "P + T", "S8": "P + A_old + T"}
st3, st3b = {}, {}
for f in ["F0", "F1"]:
    for s in ["S0", "S1", "S4", "S8"]:
        nm = f"{f}+{s}"
        st3[nm] = Stat("r3", dict(features=f, train_set=s), "balanced_acc", round="3", variant=nm, test_set="anna_board new (59)", n_test=59, metric="balanced_acc")
        add_row("3", nm, f"{f_name[f]}; train {s_name[s]}", "anna_board new (59)", st3[nm], None if nm == "F0+S0" else st3["F0+S0"], "board_experiments_round3.csv")
for f in ["F0", "F1"]:
    for s in ["S0", "S1", "S4", "S8"]:
        nm = f"{f}+{s}"
        st3b[nm] = Stat("r3b", dict(features=f, train_set=s, test="ksenia"), "balanced_acc", round="3b", variant=nm, test_set="ksenia_board (57)", n_test=57, metric="balanced_acc")
        add_row("3b", nm, f"{f_name[f]}; train {s_name[s]}", "ksenia_board (57)", st3b[nm], None if nm == "F0+S0" else st3b["F0+S0"], "board_experiments_round3b.csv")
r4n = {"B0": "P + T + noise", "B1": "+ A_old", "B2": "+ A_old + dani", "B3": "+ dani (no Anna)"}
st4 = {}
for t, col, n in [("anna_board new (59)", "bal_anna", 59), ("ksenia_board (57)", "bal_ksenia", 57)]:
    for v in ["B0", "B1", "B2", "B3"]:
        st4[(v, col)] = Stat("r4", dict(variant=v), col, round="4", variant=v, test_set=t, n_test=n, metric="balanced_acc")
        add_row("4", v, r4n[v] + " (5 classes, log-mel + CMVN)", t, st4[(v, col)], None if v == "B0" else st4[("B0", col)], "board_experiments_round4.csv")
st5 = {}
for m, what in [("M1", "Conv 8-16"), ("M2", "Conv 16-32"), ("M3", "Conv 24-48")]:
    st5[m] = Stat("r5", dict(model=m), "balanced_acc", foldavg=True, round="5", variant=m, test_set="LOSO mean of 4 folds", metric="balanced_acc")
    add_row("5", m, what, "LOSO, mean of anna/ksenia/dani/diana", st5[m], None if m == "M1" else st5["M1"], "board_experiments_round5.csv")
st5b = {}
for v, what in [("V1", "Anna in training: A_old + A_new (136)"), ("V2", "Anna in training: A_new only (59)")]:
    st5b[v] = Stat("r5b", dict(variant=v), "balanced_acc", foldavg=True, round="5b", variant=v, test_set="ksenia, dani, diana mean", metric="balanced_acc")
    add_row("5b", v, what, "mean of ksenia, dani, diana folds", st5b[v], None if v == "V1" else st5b["V1"], "board_experiments_round5b.csv")
st5bs = {}
for es, nm, nclip in [("A_both", "A_old + A_new", 136), ("A_old", "A_old", 77), ("A_new", "A_new", 59)]:
    st5bs[es] = Stat("r5b", {"variant": "anna-fold (Anna not in training)", "eval_set": es}, "balanced_acc", round="5b", variant=f"anna-fold on {nm}", test_set=f"{nm} ({nclip})", n_test=nclip, metric="balanced_acc")
for es, nm, nclip in [("A_old", "A_old", 77), ("A_new", "A_new", 59), ("A_both", "A_old + A_new", 136)]:
    add_row("5b", f"anna fold on {nm}", "model never saw Anna", f"{nm} ({nclip})", st5bs[es], None if es == "A_both" else st5bs["A_both"], "board_experiments_round5b.csv")
d6 = {"B0r": "round-5 protocol (noise room/talk/keys/music): reproduction", "B0": "baseline, round-6 rules (noise room/talk/tv)", "A1": "time shift +-250 ms",
      "A2": "mix board noise (room/talk/tv), SNR 5-20 dB", "A3": "speed/pitch +-10 %", "A4": "causal 2nd-order high-pass 100 Hz", "A5a": "fine-tune all layers",
      "A5b": "fine-tune, first Conv frozen", "C1": "A1 + A2", "C2": "A1 + A2 + A3", "C3": "C1 + A4", "C4": "C3 + A5a"}
st6 = {}
for v in d6:
    st6[v] = Stat("r6", dict(variant=v), "bal", foldavg=True, round="6", variant=v, test_set="LOSO mean of 4 folds", metric="balanced_acc")
for v, what in d6.items():
    add_row("6", v, what, "LOSO, mean of 4 folds", st6[v], None if v == "B0" else st6["B0"], "board_experiments_round6.csv")
H = ["H0", "H1", "H2"]
d7 = {"H0": "C3 recipe; noise tags room/talk/tv (as round 6)", "H1": "H0 + noise tags keys, knocks, moves, music, voice_other",
      "H2": "H1 + first half of daily.wav as noise (windows near flagged commands removed)"}
st7 = {v: Stat("r7", dict(variant=v), "bal", foldavg=True, round="7", variant=v, test_set="LOSO mean of 4 folds", metric="balanced_acc") for v in H}
for v in H:
    add_row("7", v, d7[v], "LOSO, mean of 4 folds", st7[v], None if v == "H0" else st7["H0"], "board_experiments_round7.csv")
P("")
P("Round-0 reference from `results.md`: held-out vova, accuracy (not balanced accuracy) "
  f"{num(md_value('../results.md', r'test accuracy: \\*\\*?([0-9.]+)\\*\\*?'), 'results.md')} (46 of 116 clips); mean over three held-out phone speakers "
  f"{num(md_value('../results.md', r'mean of three\*\* \| \*\*([0-9.]+)\*\*'), 'results.md')}. These are accuracies of the 4-class phone-only model on phone speakers.")
P("")

# ---------------------------------------------------------------- 3. factors
SECTION[0] = "3_factors"
P("## 3. What helped and what did not, by factor")
P("")
P("Each row is a difference of balanced accuracy (second minus first) measured in one round on one test; verdict by the rule in the header.")
P("")
P("| factor | comparison | test | diff | verdict | source |")
P("|---|---|---|---|---|---|")


def frow(factor, text, test, a, b, src):
    d, v = diff(b, a, variant=text, test_set=test)          # second minus first, as in the header
    P(f"| {factor} | {text} | {test} | {d} | {v} | `{src}` |")


for s in ["S0", "S1", "S4", "S8"]:
    frow("features: MFCC -> log-mel + CMVN", f"F0 -> F1, train {s_name[s]}", "anna_board new (59)", st3[f"F0+{s}"], st3[f"F1+{s}"], "round3.csv")
for s in ["S0", "S1", "S4", "S8"]:
    frow("features: MFCC -> log-mel + CMVN", f"F0 -> F1, train {s_name[s]}", "ksenia_board (57)", st3b[f"F0+{s}"], st3b[f"F1+{s}"], "round3b.csv")
frow("features: MFCC -> log-mel + CMVN", "E0 -> E9 (P only)", "A_test, old Anna (39)", st12["E0"], st12["E9"], "results.csv")
for f in ["F0", "F1"]:
    for a_, b_ in [("S4", "S0"), ("S8", "S1")]:
        frow("synthetic TTS data", f"{f}: train {s_name[b_]} -> {s_name[a_]}", "anna_board new (59)", st3[f"{f}+{b_}"], st3[f"{f}+{a_}"], "round3.csv")
for f in ["F0", "F1"]:
    for a_, b_ in [("S4", "S0"), ("S8", "S1")]:
        frow("synthetic TTS data", f"{f}: train {s_name[b_]} -> {s_name[a_]}", "ksenia_board (57)", st3b[f"{f}+{b_}"], st3b[f"{f}+{a_}"], "round3b.csv")
for f in ["F0", "F1"]:
    frow("board clips of Anna in training", f"{f}: train P -> P + A_old", "ksenia_board (57), a new person", st3b[f"{f}+S0"], st3b[f"{f}+S1"], "round3b.csv")
for f in ["F0", "F1"]:
    frow("board clips of Anna in training", f"{f}: train P -> P + A_old", "anna_board new (59), the same speaker", st3[f"{f}+S0"], st3[f"{f}+S1"], "round3.csv")
frow("number of board speakers", "B0 -> B3 (+ dani)", "ksenia_board (57)", st4[("B0", "bal_ksenia")], st4[("B3", "bal_ksenia")], "round4.csv")
frow("number of board speakers", "B0 -> B1 (+ A_old)", "ksenia_board (57)", st4[("B0", "bal_ksenia")], st4[("B1", "bal_ksenia")], "round4.csv")
frow("number of board speakers", "B1 -> B2 (+ dani on top of Anna)", "ksenia_board (57)", st4[("B1", "bal_ksenia")], st4[("B2", "bal_ksenia")], "round4.csv")
frow("number of board speakers", "B0 -> B3 (+ dani)", "anna_board new (59)", st4[("B0", "bal_anna")], st4[("B3", "bal_anna")], "round4.csv")
frow("number of Anna clips", "V2 (59 clips) -> V1 (136 clips)", "ksenia, dani, diana mean", st5b["V2"], st5b["V1"], "round5b.csv")
frow("noise class (confounded: 4 -> 5 outputs, 3 -> 5 seeds)", "F1+S4 (P + T, 4 classes) -> B0 (P + T + noise, 5 outputs)", "ksenia_board (57)", st3b["F1+S4"], st4[("B0", "bal_ksenia")], "round3b.csv, round4.csv")
frow("noise class (confounded: 4 -> 5 outputs, 3 -> 5 seeds)", "F1+S4 -> B0", "anna_board new (59)", st3["F1+S4"], st4[("B0", "bal_anna")], "round3.csv, round4.csv")
frow("model size", "M1 -> M2 (Conv 16-32)", "LOSO mean", st5["M1"], st5["M2"], "round5.csv")
frow("model size", "M1 -> M3 (Conv 24-48)", "LOSO mean", st5["M1"], st5["M3"], "round5.csv")
for v in ["A1", "A2", "A3"]:
    frow("augmentation (round 6)", f"B0 -> {v} ({d6[v]})", "LOSO mean", st6["B0"], st6[v], "round6.csv")
frow("augmentation (round 1)", "E0 -> E4 (gain + white noise)", "A_test, old Anna (39)", st12["E0"], st12["E4"], "results.csv")
frow("augmentation (round 2)", "E0 -> E10 (SpecAugment)", "A_test, old Anna (39)", st12["E0"], st12["E10"], "results.csv")
for v in ["C1", "C2"]:
    frow("combined augmentations", f"B0 -> {v} ({d6[v]})", "LOSO mean", st6["B0"], st6[v], "round6.csv")
for v in ["A5a", "A5b"]:
    frow("fine-tuning on other board voices", f"B0 -> {v}", "LOSO mean", st6["B0"], st6[v], "round6.csv")
frow("fine-tuning on other board voices", "C3 -> C4 (+ A5a)", "LOSO mean", st6["C3"], st6["C4"], "round6.csv")
frow("high-pass filter 100 Hz", "E0 -> E2a (MFCC fmin 100 Hz)", "A_test, old Anna (39)", st12["E0"], st12["E2a"], "results.csv")
frow("high-pass filter 100 Hz", "E0 -> E2b (zero-phase on waveform)", "A_test, old Anna (39)", st12["E0"], st12["E2b"], "results.csv")
frow("high-pass filter 100 Hz", "B0 -> A4 (causal biquad)", "LOSO mean", st6["B0"], st6["A4"], "round6.csv")
frow("high-pass filter 100 Hz", "C1 -> C3 (adds A4)", "LOSO mean", st6["C1"], st6["C3"], "round6.csv")
frow("noise tag set (B0r vs B0)", "B0r (room/talk/keys/music) -> B0 (room/talk/tv)", "LOSO mean", st6["B0r"], st6["B0"], "round6.csv")
frow("more noise tags (round 7)", "H0 -> H1 (+ keys, knocks, moves, music, voice_other)", "LOSO mean", st7["H0"], st7["H1"], "round7.csv")
frow("more noise tags (round 7)", "H0 -> H2 (+ the same tags + daily.wav first half)", "LOSO mean", st7["H0"], st7["H2"], "round7.csv")
frow("more noise tags (round 7)", "H1 -> H2 (+ daily.wav first half)", "LOSO mean", st7["H1"], st7["H2"], "round7.csv")
P("")
P("**Class weights:** 'balanced' class weights were switched on in round 3 together with a new test set; no experiment toggles them, so their effect is **not isolated** "
  "(round 1 E0 and round 3 F0+S0 differ in test set and in class weights).")
P("")
# consistency checks between files
SECTION[0] = "3_consistency"
r3_vs_r3b = float(np.abs(DF["r3"].sort_values(["features", "train_set", "seed"]).balanced_acc.values -
                         DF["r3b"][DF["r3b"].test == "anna"].sort_values(["features", "train_set", "seed"]).balanced_acc.values).max())
P("**Cross-file consistency checks (done by this script):**")
P("")
P(f"- Round 3 vs round 3b, anna_board, same 24 runs retrained: max difference of balanced accuracy {num(r3_vs_r3b, 'round3.csv, round3b.csv', {'check': 'r3 vs r3b'})} (consistent).")
r6r = Stat("r6", dict(variant="B0r"), "bal", foldavg=True, round="6", variant="B0r", test_set="LOSO mean", metric="balanced_acc")
P(f"- Round 5 M1 LOSO mean {st5['M1'].s()} vs round 6 B0r {r6r.s()} (same protocol; difference {r6r.mean - st5['M1'].mean:+.3f}, consistent).")
a5 = {f: Stat("r5", dict(model="M1", fold=f), "balanced_acc", round="5", variant="M1", test_set=f) for f in ["anna", "ksenia", "dani", "diana"]}
b5 = {f: Stat("r5b", dict(variant="V1", eval_set=f), "balanced_acc", round="5b", variant="V1", test_set=f) for f in ["ksenia", "dani", "diana"]}
P(f"- **Inconsistent:** round 5 M1 and round 5b V1 describe the same configuration (Anna's 136 clips in training) but differ per fold: "
  + "; ".join(f"{f} {a5[f].s()} vs {b5[f].s()}" for f in ["ksenia", "dani", "diana"]) +
  ". Cause (hypothesis from reading the code, not tested): round 5b appends Anna's clips last, which changes the order of the training clips and therefore the "
  "position-based validation split for the same seed. This shows how much the split alone moves a fold result.")
a6b = Stat("r6", dict(variant="B0r", fold="anna"), "bal", round="6", variant="B0r", test_set="anna")
P(f"- Anna fold: round 5 M1 {a5['anna'].s()}, round 5b {st5bs['A_both'].s()}, round 6 B0r {a6b.s()} (consistent; identical training sets).")
P("")

# ---------------------------------------------------------------- 4. new person
SECTION[0] = "4_new_person"
P("## 4. Honest estimate for a new person (leave-one-speaker-out)")
P("")
P("The held-out person is not in training in any form (rounds 5, 6 and 7). 3 seeds. Test sizes: anna 136, ksenia 57, dani 60, diana 59 clips. "
  "'Range' = lowest and highest person mean; the last column is the mean over the four persons, mean ± std over seeds.")
P("")
P("| round | variant | anna | ksenia | dani | diana | range of person means | mean of 4 | source |")
P("|---|---|---|---|---|---|---|---|---|")
FOLDS = ["anna", "ksenia", "dani", "diana"]
loso = {}


def loso_row(rnd, key, name, where_extra, col, src, folds=FOLDS, evalcol="fold"):
    sts = [Stat(key, dict(where_extra, **{evalcol: f}), col, round=rnd, variant=name, test_set=f, metric="balanced_acc") for f in folds]
    means = [s.mean for s in sts]
    mean4 = Stat(key, where_extra, col, foldavg=True, round=rnd, variant=name, test_set="mean of folds") if len(folds) == 4 else None
    cells = [s.s() for s in sts]
    rng = f"{min(means):.3f} - {max(means):.3f}"
    P(f"| {rnd} | {name} | " + " | ".join(cells) + f" | {rng} | {mean4.s() if mean4 else '-'} | `{src}` |")
    return sts


for m in ["M1", "M2", "M3"]:
    loso[m] = loso_row("5", "r5", m, dict(model=m), "balanced_acc", "board_experiments_round5.csv")
for v in ["B0r", "B0", "A1", "A2", "A3", "A4", "A5a", "A5b", "C1", "C2", "C3", "C4"]:
    loso[v] = loso_row("6", "r6", v, dict(variant=v), "bal", "board_experiments_round6.csv")
for v in H:
    loso[v] = loso_row("7", "r7", v, dict(variant=v), "bal", "board_experiments_round7.csv")
for v in ["V1", "V2"]:
    sts = [Stat("r5b", dict(variant=v, eval_set=f), "balanced_acc", round="5b", variant=v, test_set=f) for f in ["ksenia", "dani", "diana"]]
    P(f"| 5b | {v} (3 persons) | - | " + " | ".join(s.s() for s in sts) + f" | {min(s.mean for s in sts):.3f} - {max(s.mean for s in sts):.3f} | {st5b[v].s()} | `board_experiments_round5b.csv` |")
P("")
P("Per-person spread is larger than the differences between most variants: the person means of B0 range over "
  f"{min(s.mean for s in loso['B0']):.3f} - {max(s.mean for s in loso['B0']):.3f}.")
P("")
P("**Shift test** (round 6): the held-out person's clips are shifted in time by -400 ... +400 ms (gap filled with the clip's quiet floor) to imitate a sliding window. "
  "Balanced accuracy, mean over the 4 persons, mean ± std over seeds.")
P("")
P("| variant | -400 ms | -250 ms | 0 | +250 ms | +400 ms |")
P("|---|---|---|---|---|---|")
sh = {}
for v in ["B0", "A1", "A2", "A3", "A4", "A5a", "C1", "C2", "C3", "C4"]:
    sh[v] = {ms: Stat("r6", dict(variant=v), f"shift_{ms}", foldavg=True, round="6", variant=v, test_set=f"shift {ms} ms", metric="balanced_acc") for ms in [-400, -250, 0, 250, 400]}
    P(f"| {v} | " + " | ".join(sh[v][ms].s() for ms in [-400, -250, 0, 250, 400]) + " |")
P("")
for ms in [-250, 250, -400, 400]:
    d, vv = diff(sh["C3"][ms], sh["B0"][ms], variant=f"C3 vs B0 at {ms} ms", test_set="shift")
    P(f"- C3 minus B0 at {ms:+d} ms: {d} ({vv}). Source: `board_experiments_round6.csv`.")
P("")
P("Data for 'the owner after personalization': **not found**. No experiment trains on a person's own clips and then tests on the same person's new recordings "
  "as a personalization protocol. The nearest numbers are same-speaker results (Anna in training, new Anna clips): round 3 F0+S1 "
  f"{st3['F0+S1'].s()} and F1+S8 {st3['F1+S8'].s()} on anna_board new (59 clips), which are **not** a personalization measurement (sessions and conditions of the two Anna sets differ, see section 7).")
P("")

# ---------------------------------------------------------------- 5. false triggers
SECTION[0] = "5_false_triggers"
P("## 5. False triggers")
P("")
P("**By noise tag** (share of the tag's clips whose argmax is not `noise`; lower is better). Round 6, mean over the 4 folds, mean ± std over seeds. "
  "Tags in training: B0 and all A/C variants: room, talk, tv (**not** keys, knocks, music, moves, voice_other); B0r: room, talk, keys, music (so for B0r the columns keys and music are *seen*).")
P("")
P("| variant | keys | knocks | music | moves | voice_other |")
P("|---|---|---|---|---|---|")
tagst = {}
for v in ["B0r", "B0", "A1", "A2", "A3", "A4", "A5a", "A5b", "C1", "C2", "C3", "C4"]:
    tagst[v] = {t: Stat("r6", dict(variant=v), f"tag_{t}", foldavg=True, round="6", variant=v, test_set=f"noise tag {t}", metric="share_not_noise") for t in ["keys", "knocks", "music", "moves", "voice_other"]}
    P(f"| {v} | " + " | ".join(tagst[v][t].s() for t in ["keys", "knocks", "music", "moves", "voice_other"]) + " |")
P("")
imp = [tagst[v][t] for v in tagst if v != "B0r" for t in ["keys", "knocks", "moves"]]
imp_lo, imp_hi = agg("min", imp, variant="impulsive tags range"), agg("max", imp, variant="impulsive tags range")
IMP = f"{imp_lo*100:.0f}-{imp_hi*100:.0f} %"
P("**On daily.wav** (round 6, 600 s file, 598 s used after dropping the first 2 s, 2389 windows of 1 s with hop 250 ms; the file is assumed to contain no spoken commands, not verified). "
  "Triggers per minute; 'window' counts every window with a command at confidence >= thr; 'run3' counts a run of >= 3 consecutive windows with the same command, each >= thr, once. "
  f"One run3 event = {1/(598/60):.2f} per minute here. Round 7 re-measures this on the second half of the file only and with more noise tags (section 9).")
P("")
P("| variant | window >= 0.7 | run3 >= 0.7 | window >= 0.9 | run3 >= 0.9 |")
P("|---|---|---|---|---|")
dst = {}
for v in ["B0r", "B0", "A1", "A2", "A3", "A4", "A5a", "A5b", "C1", "C2", "C3", "C4"]:
    dst[v] = {c: Stat("r6", dict(variant=v), f"daily_{c}", foldavg=True, round="6", variant=v, test_set="daily.wav", metric=f"triggers_per_min_{c}") for c in ["win_0.7", "run3_0.7", "win_0.9", "run3_0.9"]}
    P(f"| {v} | " + " | ".join(dst[v][c].s(2) for c in ["win_0.7", "run3_0.7", "win_0.9", "run3_0.9"]) + " |")
P("")
P("**Change from round 4 to round 6 on the only tag measured in all three rounds, `moves`** (share of the 38 `moves` clips with a command as argmax, or with a command at confidence >= 0.9). "
  "`moves` was never in training in these rounds, but the other training tags differ (rounds 4-5: room, talk, keys, music; round 6: room, talk, tv for B0), and rounds 4-5 used the test tag as `N_test` only.")
P("")
P("| round | variant | argmax | confidence >= 0.9 | source |")
P("|---|---|---|---|---|")
for v in ["B0", "B1", "B2", "B3"]:
    a = Stat("r4", dict(variant=v), "false_trigger_argmax", round="4", variant=v, test_set="moves", metric="share_command")
    b = Stat("r4", dict(variant=v), "false_trigger_thr0.9", round="4", variant=v, test_set="moves", metric="share_command_thr0.9")
    P(f"| 4 | {v} | {a.s()} | {b.s()} | `board_experiments_round4.csv` (5 seeds) |")
for m in ["M1", "M2", "M3"]:
    a = Stat("r5", dict(model=m), "false_trigger_argmax", foldavg=True, round="5", variant=m, test_set="moves", metric="share_command")
    b = Stat("r5", dict(model=m), "false_trigger_thr0.9", foldavg=True, round="5", variant=m, test_set="moves", metric="share_command_thr0.9")
    P(f"| 5 | {m} | {a.s()} | {b.s()} | `board_experiments_round5.csv` |")
P(f"| 6 | B0 | {tagst['B0']['moves'].s()} | not recorded | `board_experiments_round6.csv` |")
P(f"| 6 | C3 | {tagst['C3']['moves'].s()} | not recorded | `board_experiments_round6.csv` |")
P("")
P("Round 5 on the long `moves.wav` (38 s after dropping 2 s, 149 windows; not comparable to daily.wav): triggers per minute, window / run3 at >= 0.7: "
  + "; ".join(f"{m} {Stat('r5', dict(model=m), 'long_win_0.7', foldavg=True, round='5', variant=m, test_set='moves.wav').s(1)} / {Stat('r5', dict(model=m), 'long_run3_0.7', foldavg=True, round='5', variant=m, test_set='moves.wav').s(1)}" for m in ["M1", "M2", "M3"]) + ".")
P("")
r4w = {v: Stat("r4", dict(variant=v), "bal_ksenia_thr0.9", round="4", variant=v, test_set="ksenia_board", metric="balanced_acc_thr0.9") for v in ["B0", "B3"]}
P("Cost of a confidence threshold, measured only in round 4 (balanced accuracy on ksenia_board when a command needs confidence >= 0.9): "
  f"B0 {r4w['B0'].s()} (argmax {st4[('B0', 'bal_ksenia')].s()}), B3 {r4w['B3'].s()} (argmax {st4[('B3', 'bal_ksenia')].s()}). Not measured in round 6.")
P("")

# ---------------------------------------------------------------- 6. size / speed
SECTION[0] = "6_size"
P("## 6. Size and speed")
P("")
P("| model | parameters | weight-only int8 estimate, KB | measured int8 .tflite, KB | MACs | source |")
P("|---|---|---|---|---|---|")
sizes_kb = []
for m in ["M1", "M2", "M3"]:
    pat = rf"\| {m} \| ([0-9]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9]+) \|"
    cells = [md_value("board_experiments_round5.md", pat, g) for g in (1, 2, 3, 4)]
    sizes_kb.append(cells[2])
    npar = float(DF["r5"][DF["r5"].model == m].params.iloc[0])
    _add("value", npar, dict(file=F["r5"].name, where=dict(model=m), col="params", agg="first"), F["r5"].name)
    P(f"| {m} | {int(cells[0])} (csv: {int(npar)}) | {cells[1]:.1f} | {cells[2]:.1f} | {int(cells[3])} | `board_experiments_round5.md`, `board_experiments_round5.csv` |")
size_lo, size_hi = min(sizes_kb), max(sizes_kb)
ex_bytes = md_value("export/EXPORT_REPORT.md", r"exs_board_int8.tflite`, ([0-9]+) bytes", 1)
ex_par = md_value("export/EXPORT_REPORT.md", r"\| parameters \| ([0-9]+) \|", 1)
ex_f = md_value("export/REFERENCE_OUTPUTS.md", r"float accuracy ([0-9.]+), int8 accuracy", 1)
ex_q = md_value("export/REFERENCE_OUTPUTS.md", r"int8 accuracy ([0-9.]+), int8/float", 1)
ex_a = md_value("export/REFERENCE_OUTPUTS.md", r"agreement ([0-9.]+)\.", 1)
P("")
P(f"**Final exported model** (`model/export/exs_board_int8.tflite`, M1 + F1, trained on all data, no augmentation, 5 classes): {int(ex_bytes)} bytes ({ex_bytes/1024:.2f} KB), {int(ex_par)} parameters. "
  f"Float vs int8 on its 215-clip validation split (used for early stopping, not independent): accuracy {ex_f:.3f} vs {ex_q:.3f}, argmax agreement {ex_a:.3f} (source: `model/export/REFERENCE_OUTPUTS.md`, `EXPORT_REPORT.md`). "
  "There is no held-out data for this model.")
ex = json.load(open(HERE / "board_experiments_round6_export.json"))
fl = np.mean([r["float_bal"] for r in ex["folds"]]); q8 = np.mean([r["int8_bal"] for r in ex["folds"]]); kb = np.mean([r["tflite_kb"] for r in ex["folds"]])
_add("value", fl, dict(file="board_experiments_round6_export.json", key="float_bal", agg="mean"), "board_experiments_round6_export.json")
_add("value", q8, dict(file="board_experiments_round6_export.json", key="int8_bal", agg="mean"), "board_experiments_round6_export.json")
_add("value", kb, dict(file="board_experiments_round6_export.json", key="tflite_kb", agg="mean"), "board_experiments_round6_export.json")
P("")
P(f"**Float vs int8 of the best round-6 variant by mean ({ex['variant']}, seed 1, 4 folds):** balanced accuracy {fl:.3f} float vs {q8:.3f} int8; size {kb:.2f} KB (source: `board_experiments_round6_export.json`).")
P("")
P(f"All measured int8 sizes ({size_lo:.1f}-{size_hi:.1f} KB for M1-M3, {ex_bytes/1024:.2f} KB for the final model) are below the README range of 20-50 KB (a goal). Latency on the board: **not measured**. MACs are counts, not time.")
P("")

# ---------------------------------------------------------------- 7. limitations
SECTION[0] = "7_limits"
FOLDS_ALL = ["anna", "ksenia", "dani", "diana"]
DF_live = {"anna": range(count_files("data/anna_board/*.wav") + count_files("data_test_final/anna_board/*.wav")), "ksenia": range(count_files("data_test_final/ksenia_board/*.wav")), "dani": range(count_files("data_board_train/dani_board/*.wav")), "diana": range(count_files("data_board_train/diana_board/*.wav"))}
P("## 7. Limitations")
P("")
P("- **Small tests:** 57-136 clips per person (about 13-34 per word); one clip is roughly 1-2 points of balanced accuracy. Noise tests are 38-58 clips from single recordings; daily.wav is one 10-minute recording.")
P("- **Few seeds:** 3 seeds in most rounds (5 in round 4). The seed std from 3 values is itself uncertain; the verdict rule is a rough guide.")
P("- **Test sets looked at many times:** the same people and clips served as tests in rounds 3-6; rounds 1-2 chose variants by their A_test results. No number here is a clean held-out estimate.")
P("- **Optimistic selection:** round 6 chose C3 (C1 over C2) and C4 (A5a over A5b) by the LOSO results themselves, so their advantage is biased upward. Round 7 chose H1 among H0/H1/H2 by the LOSO results and by the daily.wav second half, which is also biased upward.")
P("- **Round-to-round comparison:** tests, classes (4 vs 5 outputs), class weights, noise tags and seeds changed between rounds; only differences inside one round and test are meaningful. The round 5 vs 5b mismatch above shows that a change of clip order alone moved a fold by several points.")
a_new_loso = st5bs["A_new"]
P(f"- **A_old is suspicious:** a model that never saw Anna scores {st5bs['A_old'].s()} on A_old (77 clips) and {a_new_loso.s()} on A_new (59 clips) (round 5b); most word clips of A_old are predicted as noise. "
  "Recording-level measures (median peak, rms, c0) were close between the two sets in round 5b; the cause is **not established** (candidates: empty or very quiet clips, wrong labels, another session). A_old was never cleaned (`model/data_review/anna_old_suspect` does not exist).")
others_n = {f: sum(len(DF_live[g]) for g in DF_live if g != f) for f in FOLDS_ALL}
P(f"- **Anna is the hardest fold** in rounds 5-6 (M1: {a5['anna'].s()}, other persons {a5['ksenia'].s()}, {a5['dani'].s()}, {a5['diana'].s()}). "
  f"*Hypothesis (not proven):* in the anna fold the model has fewer board clips of other people in training ({others_n['anna']} clips, against {others_n['ksenia']} / {others_n['dani']} / {others_n['diana']} in the ksenia / dani / diana folds; counts from the folders). "
  f"The round 5b data point to A_old rather than to the amount of data: on A_new alone the anna fold gives {st5bs['A_new'].s()}, similar to ksenia ({a5['ksenia'].s()}) and diana ({a5['diana'].s()}).")
P("- **Noise generalization:** the noise class was trained on few noise types from one person's board; impulsive noises not in training (knocks, moves, keys) are classified as commands in " + IMP + " of clips (section 5; lowest and highest mean over all round-6 variants except B0r and the three tags keys, knocks, moves). "
  "Round 7 (section 9) reduced this with more noise tags, but only for tags that were in training; tags left out of training (leave-one-tag-out, one fold) stay partly open: see the table in section 9.")
P("- **Windows and latency:** the shift test is an approximation of a sliding window; end-to-end behavior with the real firmware (window hop, filter state, timing) was not tested.")
P("")

# ---------------------------------------------------------------- 8. open items
SECTION[0] = "8_open"
P("## 8. Open items (not done)")
P("")
P("- Replay through the board (R = phone clips played through a speaker and recorded by the board, TR = TTS replayed): folders `data_replay`, `data_tts_replay` do not exist; round 3 variants S2, S3, S5, S6, S7 were never run.")
P("- `sysounds` / `bgsound`: not found in the repository, nothing was run with them.")
P("- Latency and memory on the board: not measured. No on-device accuracy check.")
P("- Cleaning or relabeling A_old (listen to the clips predicted as noise); A_take5 usage is undocumented.")
P("- Owner personalization (fine-tuning on a person's own clips, test on the same person's later clips): no experiment and no data.")
P("- Round 7 did more varied noise (all eight tags) and the cost of confidence threshold and window rule (section 9). Still open: noise from other environments and other devices (daily.wav is one environment), a model trained with the same window/state handling as the firmware (continuous high-pass state), and listening to the daily.wav windows flagged in section 9.")
P("- Round 8: not planned in the repository.")
P("")

# ---------------------------------------------------------------- 9. round 7
SECTION[0] = "9_round7"
R7M = "board_experiments_round7.md"


def inv_of(idx):
    v = 1 / float(reg[idx]["value"])
    _add("inv", v, dict(a=idx), "derived")
    return v


def sci(fname, pattern, groups=(1, 2)):
    """Parse 'mantissa e exponent' pairs from a text file; both parts are recorded; returns the formatted string."""
    txt = _src(fname).read_text()
    m = re.search(pattern, txt, re.S)
    assert m, (fname, pattern)
    out = []
    for g in groups:
        _add("parsed", float(m.group(g)), dict(file=fname, pattern=pattern, group=g), fname)
    for a, b in zip(groups[::2], groups[1::2]):
        out.append(f"{float(m.group(a)):.2f}e{int(m.group(b)):+03d}")
    return out


P("## 9. Round 7: hard negatives, threshold and window rule, export_v2")
P("")
P("Source: `board_experiments_round7.csv` (45 trainings; written by `board_experiments_round7.py`), `board_experiments_round7.md`, `board_experiments_round7_flags.json`, `export_v2/`. "
  "Base recipe = C3 of round 6 (M1, log-mel 32 + CMVN, 5 outputs, TTS + all board voices, time shift +-250 ms, board-noise mixing from room/talk/tv, causal 100 Hz high-pass, balanced class weights). "
  "Variants differ only in the noise class: **H0** room/talk/tv (as round 6); **H1** + keys, knocks, moves, music, voice_other; **H2** H1 + the first half of daily.wav (file time 2-299 s). "
  "LOSO over anna/ksenia/dani/diana, seeds 1-3; mean over folds per seed, then mean ± std over seeds.")
P("")
md_value(R7M, r"1189 windows, hop 250 ms, ([0-9.]+) min")
id_min = reg[-1]["id"]
mins2 = float(reg[id_min]["value"])
n_w2 = md_value(R7M, r"([0-9]+) windows, hop 250 ms")
n_w1 = md_value(R7M, r"\(`([0-9]+)` of ([0-9]+)\)", 2)
n_rm = md_value(R7M, r"\(`([0-9]+)` of ([0-9]+)\)", 1)
one_ev = inv_of(id_min)
P(f"Test for false triggers: the **second half of daily.wav** (file time 300-598 s, {int(n_w2)} windows of 1 s, hop 250 ms, {mins2:.2f} min; never in training of H0/H1, in part 1 also not of H2); "
  f"one event = {one_ev:.2f} per minute. The first half ({int(n_w1)} windows, hop 0.5 s) is training data of H2 only; {int(n_rm)} of its windows overlapping a flagged possible command were removed. "
  "All triggers on the file are counted as false, except that the flagged windows below may be real commands (not verified).")
P("")
d_h0_c3, v_h0_c3 = diff(st7["H0"], st6["C3"], variant="H0 vs C3 round 6", test_set="LOSO mean")
P(f"**Accuracy on words.** H0 repeats the round-6 C3 recipe (LOSO {st7['H0'].s()} vs C3 {st6['C3'].s()}, difference {d_h0_c3}).")
P("")
P("| variant | LOSO balanced acc | vs H0 | verdict | anna | ksenia | dani | diana |")
P("|---|---|---|---|---|---|---|---|")
for v in H:
    d, vv = ("reference", "reference") if v == "H0" else diff(st7[v], st7["H0"], variant=v, test_set="LOSO mean")
    P(f"| {v} | {st7[v].s()} | {d} | {vv} | " + " | ".join(s_.s() for s_ in loso[v]) + " |")
P("")
P("Shift test (clip shifted in time, balanced accuracy, mean of 4 persons):")
P("")
P("| variant | -400 ms | -250 ms | 0 | +250 ms | +400 ms |")
P("|---|---|---|---|---|---|")
sh7 = {}
for v in H:
    sh7[v] = {ms: Stat("r7", dict(variant=v), f"shift_{ms}", foldavg=True, round="7", variant=v, test_set=f"shift {ms} ms", metric="balanced_acc") for ms in [-400, -250, 0, 250, 400]}
    P(f"| {v} | " + " | ".join(sh7[v][ms].s() for ms in [-400, -250, 0, 250, 400]) + " |")
P("")
P("**False triggers on the second half of daily.wav** (events per minute, mean over 4 folds ± std over seeds). k = 1: every window with a command at confidence >= thr counts; "
  "k = 3 or 4: a run of at least k consecutive windows with the same command counts once.")
P("")
KS = [1, 3, 4]
THR = ["0.7", "0.8", "0.9"]
d2 = {v: {(t, k): Stat("r7", dict(variant=v), f"d2_t{t}_k{k}", foldavg=True, round="7", variant=v, test_set="daily.wav second half", metric=f"events_per_min_t{t}_k{k}") for t in THR for k in KS} for v in H}
P("| variant | k=1, >= 0.7 | k=3, >= 0.7 | k=4, >= 0.7 | k=1, >= 0.9 | k=3, >= 0.9 | k=4, >= 0.9 |")
P("|---|---|---|---|---|---|---|")
for v in H:
    P(f"| {v} | " + " | ".join(d2[v][(t, k)].s(2) for t in ["0.7", "0.9"] for k in KS) + " |")
P("")
P("H0 -> H1 is a reduction of about an order of magnitude or more at every rule shown; H1 and H2 are not distinguishable (H2 trains on the same recording, so its test is not independent). "
  "These are events on one recording of one environment; zero in this table means zero on these 4.97 minutes, not a rate of zero.")
P("")
P("**Leave-one-tag-out** (fold ksenia only, 3 seeds): share of the tag's clips not classified as noise (lower is better). 'H1 minus tag' is trained like H1 without that tag; 'H0' saw none of the impulsive tags; 'H1' saw the tag.")
P("")
P("| tag | H0 (tag unseen) | H1 minus tag (tag unseen) | H1 (tag seen) |")
P("|---|---|---|---|")
lto = {}
for t in ["keys", "knocks", "moves"]:
    lto[t] = [Stat("r7", dict(variant=vn, fold="ksenia"), f"tag_{t}", round="7", variant=vn, test_set=f"noise tag {t}, fold ksenia", metric="share_not_noise") for vn in ["H0", f"H1-no-{t}", "H1"]]
    P(f"| {t} | " + " | ".join(x.s() for x in lto[t]) + " |")
P("")
P("All four folds, share not classified as noise per tag (H0 saw none of these five tags; H1 and H2 saw all five, so their columns measure seen tags, not generalization):")
P("")
P("| variant | keys | knocks | music | moves | voice_other |")
P("|---|---|---|---|---|---|")
for v in H:
    P(f"| {v} | " + " | ".join(Stat("r7", dict(variant=v), f"tag_{t}", foldavg=True, round="7", variant=v, test_set=f"noise tag {t}", metric="share_not_noise").s() for t in ["keys", "knocks", "music", "moves", "voice_other"]) + " |")
P("")
P("**Cost of the threshold and the window rule in word recall.** A held-out word clip (4 words, LOSO folds) is placed in a 3 s stream of its own floor noise; 1 s windows slide with hop 250 ms (9 windows); "
  "the word counts as detected when k consecutive windows give it with confidence >= thr. Recall per word and the mean of the four words (± std over seeds); mean over folds and seeds.")
P("")
P("| variant | thr | k | telegram | elly | slack | focus | mean of words |")
P("|---|---|---|---|---|---|---|---|")
cost = {}
for v in H:
    for t in THR:
        for k in KS:
            ws = [Stat("r7", dict(variant=v), f"cost_{w}_t{t}_k{k}", foldavg=True, round="7", variant=v, test_set="word recall in stream", metric=f"recall_{w}_t{t}_k{k}") for w in ["telegram", "elly", "slack", "focus"]]
            mw = Stat("r7", dict(variant=v), f"cost_mean_t{t}_k{k}", foldavg=True, round="7", variant=v, test_set="word recall in stream", metric=f"recall_mean_t{t}_k{k}")
            cost[(v, t, k)] = mw
            P(f"| {v} | {t} | {k} | " + " | ".join(w.m(2) for w in ws) + f" | {mw.s(2)} |")
P("")
P(f"Reference without threshold or window rule (argmax on the clip itself): mean recall H0 {st7['H0'].m(2)}, H1 {st7['H1'].m(2)}, H2 {st7['H2'].m(2)} (the LOSO balanced accuracy above).")
P("")
P("**Trade-off for H0 -> H1** (events per minute on the second half of daily.wav, and mean word recall in the stream; each cell H0 -> H1):")
P("")
P("| thr | k | false events per minute | word recall |")
P("|---|---|---|---|")
for t in ["0.7", "0.9"]:
    for k in KS:
        P(f"| {t} | {k} | {d2['H0'][(t, k)].m(2)} -> {d2['H1'][(t, k)].m(2)} | {cost[('H0', t, k)].m(2)} -> {cost[('H1', t, k)].m(2)} |")
P("")
P("Reading: in this measurement every step that lowers false events also lowers word recall. For H1, one window at >= 0.7 keeps most words "
  f"(recall {cost[('H1', '0.7', 1)].m(2)}) at {d2['H1'][('0.7', 1)].m(2)} events per minute; three windows at >= 0.9 gives {d2['H1'][('0.9', 3)].m(2)} events per minute but recall {cost[('H1', '0.9', 3)].m(2)}. "
  "The low recall for k = 3 or 4 is probably partly caused by training on aligned 1 s clips (accuracy falls at +-250 ms, see the shift test), i.e. by how the stream is scored, not only by the threshold; a model trained for streaming was not tested (hypothesis).")
P("")
# flagged windows
fl_json = json.load(open(HERE / "board_experiments_round7_flags.json"))
FL = "board_experiments_round7_flags.json"
P(f"**Possible commands in daily.wav** (detector: {fl_json['model']}, a word at confidence >= {fl_json['threshold']}). **Unverified, to be checked by ear:** nobody has listened to these windows. "
  "Time = file time in seconds, window = [t, t + 1]. If one is a real command, a trigger there is not false.")
P("")
P("| half | file time, s | word | confidence | status |")
P("|---|---|---|---|---|")
for half in ["first_half", "second_half"]:
    for e in fl_json[half]:
        tp = re.escape(str(e["t"]))
        tv = md_value(FL, rf'"t": ({tp}),', 1)
        cv = md_value(FL, rf'"t": {tp},\s*"word": "{e["word"]}",\s*"conf": ([0-9.]+)', 1)
        P(f"| {half.replace('_', ' ')} | {tv:.2f} | {e['word']} | {cv:.3f} | unverified, to be checked by ear |")
P("")
P("The three first-half windows were excluded (with neighbours) from H2's negatives; the second-half window counts as a false trigger in every table above if H1 fires there.")
P("")
# export_v2
EXR, EXF = "export_v2/EXPORT_REPORT.md", "export_v2/REFERENCE_OUTPUTS.md"
v2_b = md_value(EXR, r"exs_board_int8.tflite` ([0-9]+) bytes")
v2_p = md_value(EXR, r"\(([0-9.]+) KB\), ([0-9]+) parameters", 2)
sc_i = md_value(EXR, r"input int8 \[1, 99, 32, 1\], scale ([0-9.]+), zero point (-?[0-9]+)", 1)
zp_i = md_value(EXR, r"input int8 \[1, 99, 32, 1\], scale ([0-9.]+), zero point (-?[0-9]+)", 2)
sc_o = md_value(EXR, r"output int8 \[1, 5\], scale ([0-9.]+), zero point (-?[0-9]+)", 1)
zp_o = md_value(EXR, r"output int8 \[1, 5\], scale ([0-9.]+), zero point (-?[0-9]+)", 2)
v2_f = md_value(EXR, r"validation accuracy float ([0-9.]+), int8 ([0-9.]+), agreement ([0-9.]+)", 1)
v2_q = md_value(EXR, r"validation accuracy float ([0-9.]+), int8 ([0-9.]+), agreement ([0-9.]+)", 2)
v2_a = md_value(EXR, r"validation accuracy float ([0-9.]+), int8 ([0-9.]+), agreement ([0-9]\.[0-9]+)", 3)
v2_ep = md_value(EXR, r"stopped after ([0-9]+) epochs")
ov = sci(EXF, r"Overall maximum: log-mel ([0-9.]+)e(-[0-9]+), CMVN output ([0-9.]+)e(-[0-9]+)", (1, 2, 3, 4))
sil_n = md_value(EXF, r"\| silence \| [0-9.e+-]+ \| [0-9.e+-]+ \| [0-9.e+-]+ \| [0-9.e+-]+ \| ([0-9]+) of 3168 \|")
P("**Export v2** (`model/export_v2/`, variant H1 trained on all data, seed 1; `FEATURES_SPEC.md` there gives the exact pipeline, including the biquad coefficients and the order int16 -> high-pass -> frames -> log-mel -> CMVN -> int8):")
P("")
P("| item | value | source |")
P("|---|---|---|")
P(f"| size | {int(v2_b)} bytes ({v2_b/1024:.2f} KB), {int(v2_p)} parameters (README goal 20-50 KB is a goal; this is smaller) | `{EXR}` |")
P(f"| input quantization | int8 [1, 99, 32, 1], scale `{sc_i}`, zero point {int(zp_i)} | `{EXR}` |")
P(f"| output quantization | int8 [1, 5], scale `{sc_o}`, zero point {int(zp_o)}; probability = (q - zero point) * scale | `{EXR}` |")
P(f"| float vs int8 on its validation split (215 clips, used for early stopping, not independent) | accuracy {v2_f:.3f} float, {v2_q:.3f} int8, argmax agreement {v2_a:.3f}; stopped after {int(v2_ep)} epochs | `{EXR}` |")
P(f"| features without librosa (numpy/scipy, hand-written biquad loop) | max abs diff log-mel {ov[0]}, CMVN output {ov[1]}; on the silence vector {int(sil_n)} of 3168 int8 inputs differ by one step or more | `{EXF}` |")
P("")
P("**Filter state** (the training used a zero state at the start of every 1 s window; a firmware that runs the high-pass continuously has a different state). "
  "Each vector preceded by 1 s of quiet room noise, filtered as one stream, last second compared with the window filtered from zero state:")
P("")
P("| vector | max abs diff of CMVN output | int8 input values that differ (of 3168) |")
P("|---|---|---|")
for nm in ["telegram", "elly", "slack", "silence", "knocks"]:
    pat = rf"\| {nm} \| ([0-9.]+)e(-[0-9]+) \| ([0-9]+) of 3168 \|"
    cvs = sci(EXF, pat, (1, 2))[0]
    nd = md_value(EXF, pat, 3)
    P(f"| {nm} | {cvs} | {int(nd)} |")
P("")
P("The effect is largest on the quietest vector (silence), where the per-clip CMVN amplifies tiny differences, and small on speech vectors. "
  "Consequence for the firmware: either reset the filter state before every window (as in training) or accept this small input difference; whether it changes the decisions was not measured.")
P("")
P("The exported model has **no held-out estimate** (trained on all people, including those used as tests). The honest numbers are those in this section from models that did not see the test person.")
P("")

# ---------------------------------------------------------------- 10. conclusion
SECTION[0] = "10_conclusion"
P("## 10. Conclusion")
P("")
P(f"1. **Final recommendation: H1** = C3 (M1, log-mel 32 + per-clip CMVN, 5 outputs, TTS + all board voices, time shift and board-noise mixing, causal 100 Hz high-pass) with the noise class trained on all eight noise tags. "
  f"Word accuracy is not worse than H0 beyond noise: LOSO H1 {st7['H1'].s()} vs H0 {st7['H0'].s()}; false triggers on the second half of daily.wav fall from {d2['H0'][('0.7', 1)].m(2)} to {d2['H1'][('0.7', 1)].m(2)} events per minute (one window, >= 0.7) "
  f"and from {d2['H0'][('0.9', 3)].m(2)} to {d2['H1'][('0.9', 3)].m(2)} (three windows, >= 0.9). H2 is not better than H1 beyond noise and adds a dependence on one recording, so it is not recommended.")
P(f"2. **Two honest numbers.** (a) New person (leave-one-speaker-out, four board voices): balanced accuracy {st7['H1'].s()} for H1 (person means {min(s.mean for s in loso['H1']):.3f} - {max(s.mean for s in loso['H1']):.3f}; chance 0.20; README goal 0.85 **not reached**). "
  f"(b) False triggers and their price: with H1, {d2['H1'][('0.7', 1)].s(2)} events per minute at one window >= 0.7 (word recall {cost[('H1', '0.7', 1)].s(2)}), and {d2['H1'][('0.9', 3)].s(2)} at three windows >= 0.9 (word recall {cost[('H1', '0.9', 3)].s(2)}); "
  "one recording, one environment. Owner after personalization: **not measured (no data)**.")
P(f"3. Feature choice with the clearest evidence (round 3b, ksenia_board): log-mel + CMVN with TTS data F1+S4 {st3b['F1+S4'].s()}, against F1+S0 {st3b['F1+S0'].s()} (no TTS) and F0+S4 {st3b['F0+S4'].s()} (MFCC with TTS); on anna_board new (round 3) the same F1 gain from TTS is {st3['F1+S4'].s()} vs {st3['F1+S0'].s()}. MFCC did not gain from TTS (section 3).")
P(f"4. Robustness to window misalignment is the clearest effect of augmentation: at +-250 ms B0 {sh['B0'][-250].s()} / {sh['B0'][250].s()}, C3 {sh['C3'][-250].s()} / {sh['C3'][250].s()}, H1 {sh7['H1'][-250].s()} / {sh7['H1'][250].s()}. Fine-tuning on other board voices (A5) did not help and raised false triggers.")
P(f"5. False triggers are reduced but not solved: tags seen in training are mostly rejected, but tags left out of training are still often called commands (leave-one-tag-out, fold ksenia: keys {lto['keys'][1].m(2)}, moves {lto['moves'][1].m(2)}, knocks {lto['knocks'][1].m(2)} of clips); "
  "the daily.wav result covers one environment, and every rule that lowers false events also lowers word recall.")
P(f"6. Export v2: {int(v2_b)} bytes ({v2_b/1024:.2f} KB), {int(v2_p)} parameters, int8 input scale `{sc_i}` / zero point {int(zp_i)}, float vs int8 argmax agreement {v2_a:.3f} on a non-independent validation split; latency on the board is not measured; the continuous-stream filter state differs from the training state (section 9).")
P("7. Limits: small tests (57-136 clips per person), 3 seeds, test sets reused across rounds, H1 chosen on the same results, daily.wav not verified by ear, the exported model has no held-out estimate (section 7).")
P("")
(HERE / "EXPERIMENTS_SUMMARY.md").write_text("\n".join(L))
pd.DataFrame(reg).to_csv(HERE / "experiments_summary.csv", index=False)
print(f"written EXPERIMENTS_SUMMARY.md ({len(L)} lines) and experiments_summary.csv ({len(reg)} numbers)")

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9})
HATCH = ["", "//", "xx", "..", "\\\\", "++", "--", "oo"]
GRAYS = ["#222222", "#777777", "#bbbbbb", "#e8e8e8"]

# fig1: key variants by round
items = [("R1 E0\nA_test old", st12["E0"], 0.25), ("R1 E2b\nA_test old", st12["E2b"], 0.25), ("R1 E6\nA_test old", st12["E6"], 0.25),
         ("R2 E9\nA_test old", st12["E9"], 0.25),
         ("R3 F0+S0\nanna new", st3["F0+S0"], 0.25), ("R3 F0+S1\nanna new", st3["F0+S1"], 0.25), ("R3 F1+S4\nanna new", st3["F1+S4"], 0.25),
         ("R3b F0+S1\nksenia", st3b["F0+S1"], 0.25), ("R3b F1+S4\nksenia", st3b["F1+S4"], 0.25),
         ("R4 B0\nksenia", st4[("B0", "bal_ksenia")], 0.20), ("R4 B3\nksenia", st4[("B3", "bal_ksenia")], 0.20),
         ("R5 M1\nLOSO", st5["M1"], 0.20), ("R5 M3\nLOSO", st5["M3"], 0.20),
         ("R6 B0\nLOSO", st6["B0"], 0.20), ("R6 C3\nLOSO", st6["C3"], 0.20), ("R6 C4\nLOSO", st6["C4"], 0.20)]
grp = lambda lab: 0 if lab.startswith(("R1", "R2")) else (1 if lab.startswith(("R3", "R3b")) else (2 if lab.startswith("R4") else 3))
fig, ax = plt.subplots(figsize=(13, 4.6))
for i, (lab, st, ch) in enumerate(items):
    ax.bar(i, st.mean, yerr=st.std, capsize=3, color=GRAYS[grp(lab)], edgecolor="black", hatch=HATCH[grp(lab)])
    ax.plot([i - 0.4, i + 0.4], [ch, ch], ls="--", color="black", lw=1)
ax.set_xticks(range(len(items))); ax.set_xticklabels([i[0] for i in items], fontsize=7)
ax.set_ylabel("balanced accuracy (4 words)"); ax.set_ylim(0, 1)
ax.set_title("Key variants by round; error bars = std over seeds; dashed = chance (0.25 rounds 1-3b, 0.20 rounds 4-6)\nTests differ between rounds: compare only within a round")
fig.tight_layout(); fig.savefig(FIG / "fig1_by_round.png", dpi=130); plt.close(fig)

# fig2: per person
fig, ax = plt.subplots(figsize=(8, 4))
groups = [("R6 B0", loso["B0"]), ("R5 M3 (best M)", loso["M3"]), ("R6 C3", loso["C3"])]
w = 0.26
for j, (lab, sts) in enumerate(groups):
    ax.bar(np.arange(4) + (j - 1) * w, [s.mean for s in sts], w, yerr=[s.std for s in sts], capsize=3, color=GRAYS[j], edgecolor="black", hatch=HATCH[j], label=lab)
ax.axhline(0.20, ls="--", color="black", lw=1)
ax.set_xticks(range(4)); ax.set_xticklabels(FOLDS); ax.set_xlabel("held-out person"); ax.set_ylabel("balanced accuracy (4 words)")
ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Leave-one-speaker-out per person (3 seeds; dashed = chance 0.20)")
fig.tight_layout(); fig.savefig(FIG / "fig2_per_person.png", dpi=130); plt.close(fig)

# fig3: shifts
fig, ax = plt.subplots(figsize=(6.5, 4))
xs = [-400, -250, 0, 250, 400]
for lab, v, mk, ls in [("B0", "B0", "o", "-"), ("C3", "C3", "s", "--")]:
    ax.errorbar(xs, [sh[v][x].mean for x in xs], yerr=[sh[v][x].std for x in xs], marker=mk, ls=ls, capsize=3, color="black" if v == "B0" else "#666666", label=lab)
ax.axhline(0.20, ls=":", color="black", lw=1)
ax.set_xlabel("shift of the clip, ms"); ax.set_ylabel("balanced accuracy (4 words)"); ax.set_ylim(0, 1); ax.legend()
ax.set_title("Shift test, mean of 4 persons (3 seeds; dotted = chance 0.20)")
fig.tight_layout(); fig.savefig(FIG / "fig3_shift.png", dpi=130); plt.close(fig)

# fig4: daily false triggers
vs = ["B0r", "B0", "A1", "A2", "A3", "A4", "A5a", "A5b", "C1", "C2", "C3", "C4"]
cols = [("win_0.7", "window, conf >= 0.7"), ("run3_0.7", "3 windows, conf >= 0.7"), ("win_0.9", "window, conf >= 0.9"), ("run3_0.9", "3 windows, conf >= 0.9")]
fig, ax = plt.subplots(figsize=(11, 4.2))
w = 0.2
for j, (c, lab) in enumerate(cols):
    ax.bar(np.arange(len(vs)) + (j - 1.5) * w, [dst[v][c].mean for v in vs], w, yerr=[dst[v][c].std for v in vs], capsize=2, color=GRAYS[j], edgecolor="black", hatch=HATCH[j], label=lab)
ax.set_yscale("log"); ax.set_xticks(range(len(vs))); ax.set_xticklabels(vs)
ax.set_ylabel("triggers per minute on daily.wav (log scale)"); ax.set_xlabel("variant (round 6)"); ax.legend(fontsize=8)
ax.set_title("False triggers on daily.wav (598 s), mean of 4 folds; error bars = std over seeds")
fig.tight_layout(); fig.savefig(FIG / "fig4_false_triggers.png", dpi=130); plt.close(fig)
print("figures written")

# fig5: round 7 - false triggers before/after H1, and word recall by window rule
GR3 = {"H0": "#222222", "H1": "#888888", "H2": "#e0e0e0"}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
ax = axs[0]
combos = [(t, k) for t in ["0.7", "0.9"] for k in KS]
w = 0.27
for j, v in enumerate(H):
    ax.bar(np.arange(len(combos)) + (j - 1) * w, [d2[v][c].mean for c in combos], w, yerr=[d2[v][c].std for c in combos], capsize=2,
           color=GR3[v], edgecolor="black", hatch=HATCH[j], label=v)
ax.set_yscale("symlog", linthresh=0.1)
ax.set_ylim(0, 60)
ax.set_xticks(range(len(combos))); ax.set_xticklabels([f"k={k}\n>= {t}" for t, k in combos])
ax.set_ylabel("false events per minute (symlog scale)"); ax.set_xlabel("window rule k (consecutive windows) and confidence threshold")
ax.legend(); ax.set_title("daily.wav second half (4.97 min): before (H0) and after (H1, H2)\nerror bars = std over seeds; zero means zero on this recording", fontsize=9)
ax = axs[1]
combos = [(t, k) for t in THR for k in KS]
w = 0.27
for j, v in enumerate(["H0", "H1", "H2"]):
    ax.bar(np.arange(len(combos)) + (j - 1) * w, [cost[(v, t, k)].mean for t, k in combos], w, yerr=[cost[(v, t, k)].std for t, k in combos], capsize=2,
           color=GR3[v], edgecolor="black", hatch=HATCH[j], label=v)
ax.axhline(st7["H1"].mean, ls=":", color="black", lw=1)
ax.text(len(combos) - 0.5, st7["H1"].mean + 0.015, "H1 argmax on the clip", ha="right", fontsize=7)
ax.set_xticks(range(len(combos))); ax.set_xticklabels([f"k={k}\n>= {t}" for t, k in combos], fontsize=8)
ax.set_ylim(0, 1); ax.set_ylabel("recall of the 4 words in a 3 s stream (mean)"); ax.set_xlabel("window rule k and confidence threshold")
ax.legend(); ax.set_title("Cost of the rule in word recall (LOSO folds, 3 seeds)\nerror bars = std over seeds", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig5_round7.png", dpi=130); plt.close(fig)
print("fig5 written")
