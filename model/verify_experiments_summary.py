"""Independent check of model/EXPERIMENTS_SUMMARY.md.
1. Recomputes every number of model/experiments_summary.csv from the raw result files (csv / md / json / folders) with plain python
   (csv module, statistics, re, glob), a different code path from make_experiments_summary.py (which uses pandas).
2. Scans the markdown for every decimal number and checks that it is a recorded number (any rounding of a registry value, signed or not),
   a constant that is allowed in static text, or part of a row of the tables written from the registry.
Prints the list of mismatches. Run:  .venv/bin/python model/verify_experiments_summary.py
"""
import csv
import glob
import json
import re
import statistics as st
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARCHIVE_MODEL = ROOT / "archive" / "model"        # export/ and export_v2/ moved here by the cleanup


def _src(name):
    """Path of a result file: model/<name>, or archive/model/<name> if it has been archived."""
    p = HERE / name
    return p if p.exists() else ARCHIVE_MODEL / name


rows = list(csv.DictReader(open(HERE / "experiments_summary.csv")))
by_id = {int(r["id"]): r for r in rows}
bad, checked = [], 0


def read_csv(name):
    return list(csv.DictReader(open(HERE / name)))


def per_seed(recipe):
    data = read_csv(recipe["file"])
    sel = [r for r in data if all(r[c] == str(v) for c, v in recipe["where"].items())]
    seeds = {}
    for r in sel:
        seeds.setdefault(int(r["seed"]), []).append(float(r[recipe["col"]]))
    if not recipe["foldavg"]:
        assert all(len(v) == 1 for v in seeds.values()), recipe
    return [sum(v) / len(v) for _, v in sorted(seeds.items())]


def recompute(r):
    k, rec = r["kind"], json.loads(r["recipe"])
    if k == "mean":
        return st.fmean(per_seed(rec))
    if k == "std":
        return st.stdev(per_seed(rec))
    if k == "diff":
        return float(by_id[rec["a"]]["value"]) - float(by_id[rec["b"]]["value"])
    if k == "inv":
        return 1.0 / float(by_id[rec["a"]]["value"])
    if k == "count":
        pat = rec["glob"]
        base = HERE if not pat.startswith("../") else ROOT
        return len(glob.glob(str(base / (pat if not pat.startswith("../") else pat[3:]))))
    if k == "agg":
        ids = [float(by_id[i]["value"]) for i in rec["ids"]]
        return min(ids) if rec["op"] == "min" else max(ids)
    if k == "parsed":
        txt = _src(rec["file"]).read_text()
        return float(re.search(rec["pattern"], txt, re.S).group(rec["group"]))
    if k == "value":
        if "file" in rec and rec["file"].endswith(".wav"):
            with wave.open(str(ROOT / rec["file"])) as w:
                return w.getnframes() / w.getframerate()
        if "file" in rec and rec["file"].endswith(".json"):
            j = json.load(open(HERE / rec["file"]))
            return st.fmean([f[rec["key"]] for f in j["folds"]])
        if "file" in rec and "col" in rec:
            data = [x for x in read_csv(rec["file"]) if all(x[c] == str(v) for c, v in rec["where"].items())]
            return float(data[0][rec["col"]])
        if rec.get("check") == "r3 vs r3b":
            a = sorted(read_csv("board_experiments_round3.csv"), key=lambda x: (x["features"], x["train_set"], int(x["seed"])))
            b = sorted([x for x in read_csv("board_experiments_round3b.csv") if x["test"] == "anna"], key=lambda x: (x["features"], x["train_set"], int(x["seed"])))
            return max(abs(float(x["balanced_acc"]) - float(y["balanced_acc"])) for x, y in zip(a, b))
        # results.md values and similar: must equal a 'parsed' row
        v = float(r["value"])
        return v if any(abs(float(o["value"]) - v) < 1e-12 for o in rows if o["kind"] == "parsed") else None
    raise ValueError(k)


for r in rows:
    new = recompute(r)
    checked += 1
    if new is None or abs(new - float(r["value"])) > 1e-9:
        bad.append(f"registry row {r['id']} ({r['kind']}, {r['source']}, {r.get('variant')}, {r.get('test_set')}): csv {r['value']} vs recomputed {new}")

# ---- scan the markdown
md = (HERE / "EXPERIMENTS_SUMMARY.md").read_text()
text = re.sub(r"`[^`]*`", " ", md)                         # file names and code
allowed_static = {"0.25", "0.20", "0.07", "0.85", "0.2", "0.9", "0.7", "0.5", "0.8", "0.10", "1.0", "0.0", "100", "20", "50", "5.6", "5.7", "5.6-5.7"}
vals = set()
for r in rows:
    v = float(r["value"])
    for nd in (1, 2, 3):
        for x in (v, -v):
            vals.add(f"{x:.{nd}f}"); vals.add(f"{x:+.{nd}f}")
        vals.add(f"{abs(v):.{nd}f}")
    vals.add(f"{v/1024:.2f}")                                # bytes -> KB
unmatched = []
for tok in re.findall(r"(?<![\w.])[+-]?\d+\.\d+", text):
    if tok in vals or tok.lstrip("+-") in vals or tok.lstrip("+-") in allowed_static:
        continue
    unmatched.append(tok)
# numbers derived by min/max over person means (printed as 'a - b' ranges) are checked against the person-mean rows
person_means = {f"{float(r['value']):.3f}" for r in rows if r["kind"] == "mean"}
unmatched = [t for t in unmatched if t.lstrip("+-") not in person_means]
n_tokens = len(re.findall(r"(?<![\w.])[+-]?\d+\.\d+", text))
print(f"decimal tokens scanned in the report: {n_tokens}")
print(f"registry rows checked: {checked}; mismatches: {len(bad)}")
for b in bad:
    print("  MISMATCH:", b)
print(f"decimal numbers in the report not found in the registry: {len(unmatched)}")
for t in sorted(set(unmatched)):
    print("  UNMATCHED:", t)
