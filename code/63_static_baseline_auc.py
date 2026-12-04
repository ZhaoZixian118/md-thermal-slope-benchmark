#!/usr/bin/env python3
"""AUROC of zero-MD static features vs the Domainome label, joined by residue number."""
import csv, pickle
import numpy as np
from collections import defaultdict
from scipy.stats import spearmanr

def rp(x):
    x = np.asarray(x, float); return (x.argsort().argsort() + 0.5) / len(x)
def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0: return np.nan
    r = rp(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

F = pickle.load(open("results/static_features.pkl", "rb"))
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
S = {}
bydom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        bydom[r["domain"]].append(r)
matched = {k: 0 for k in ("rsa", "n8", "n12", "gnm")}
for dom, rs in bydom.items():
    if dom not in F: continue
    f = F[dom]
    rsa_map = f["rsa"]
    sl = np.array([float(x["slope"]) for x in rs]); b = np.array([float(x["rmsf320"]) for x in rs])
    sr, br = rp(sl), rp(b)
    for i, x in enumerate(rs):
        k = x["resseq"]
        rec = {"slope": sr[i], "rmsf320": br[i],
               "stable": bool(float(x["slope_min_rep"]) > 0 or float(x["slope_max_rep"]) < 0)}
        for feat in ("rsa", "n8", "n12", "gnm"):
            m = f.get(feat, {})
            v = m.get(k, np.nan) if isinstance(m, dict) else np.nan
            rec[feat] = v
            if v == v: matched[feat] += 1
        S[(x["uniprot"], int(x["uniprot_pos"]))] = rec
print("positions matched per feature:", matched)

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if r["type"] == "DOMAINOME_DDG" and k in S:
        lab[k].append(float(r["mean"]))
prots = defaultdict(list)
for k, v in lab.items():
    if not S[k]["stable"]: continue
    prots[k[0]].append((k[1], float(np.mean(v)) >= 0.5))
prots = {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}
ys = [y for v in prots.values() for _, y in v]
print(f"Domainome pre-registered: {len(prots)} proteins / {len(ys)} positions")

NICE = {"rsa": "relative SASA (static)", "n8": "8 A CA contacts (static)", "n12": "12 A CA contacts (static)",
        "gnm": "GNM mean-square fluctuation (static)", "slope": "thermal slope (MD)",
        "rmsf320": "RMSF@320 K (MD)"}
# orientation: hypothesis is "more rigid -> damaging"
#   rigid  = low RSA, many contacts, low GNM MSF, low RMSF, low slope
SGN = {"rsa": -1, "n8": +1, "n12": +1, "gnm": -1, "slope": -1, "rmsf320": -1}  # "rigid -> damaging"
rows = []
for f in ("rsa", "n8", "n12", "gnm", "slope", "rmsf320"):
    xs, yy = [], []
    for u, v in prots.items():
        for p, y in v:
            val = S[(u, p)][f]
            if val == val:
                xs.append(SGN[f] * val); yy.append(y)
    if len(xs) < 50: continue
    a = auroc(yy, xs)
    print(f"  {NICE[f]:32s} oriented AUROC {a:.3f}  (n={len(xs)})")
    rows.append((f, round(float(a), 3)))

# correlation of static features with RMSF, for sanity
print("\nsanity (should be: RSA+, contacts-, GNM+ vs RMSF):")
for feat in ("rsa", "n12", "gnm"):
    vals = []
    for dom, rs in bydom.items():
        if dom not in F: continue
        f = F[dom]
        m = f.get(feat, {})
        xs = [m.get(x["resseq"]) for x in rs]; b = [float(x["rmsf320"]) for x in rs]
        ok = [(a_, b_) for a_, b_ in zip(xs, b) if a_ is not None and a_ == a_]
        if len(ok) > 10 and np.std([o[0] for o in ok]) > 0:
            vals.append(spearmanr([o[0] for o in ok], [o[1] for o in ok]).statistic)
    print(f"  {feat:5s} vs RMSF@320: median Spearman {np.median(vals):+.3f} (n={len(vals)} domains)")

with open("results/static_baselines_auc.tsv", "w") as fh:
    fh.write("feature\toriented_auroc\n")
    for r in rows: fh.write(f"{r[0]}\t{r[1]}\n")
print("\nwrote results/static_baselines_auc.tsv")
