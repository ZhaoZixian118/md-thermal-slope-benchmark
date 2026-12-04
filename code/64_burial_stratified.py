#!/usr/bin/env python3
"""Does MD flexibility add anything WITHIN burial strata?

Positions are binned by relative SASA within each protein (terciles). Within each
stratum the label is balanced by construction, so an AUROC above 0.5 there means the
feature discriminates beyond burial.
"""
import csv, pickle
import numpy as np
from collections import defaultdict

def rp(x):
    x = np.asarray(x, float); return (x.argsort().argsort() + 0.5) / len(x)
def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0: return np.nan
    r = rp(x) * len(x); return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

F = pickle.load(open("results/static_features.pkl", "rb"))
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
S = {}
bydom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        bydom[r["domain"]].append(r)
for dom, rs in bydom.items():
    if dom not in F: continue
    f = F[dom]
    sl = np.array([float(x["slope"]) for x in rs]); b = np.array([float(x["rmsf320"]) for x in rs])
    sr, br = rp(sl), rp(b)
    for i, x in enumerate(rs):
        S[(x["uniprot"], int(x["uniprot_pos"]))] = {
            "slope": sr[i], "rmsf320": br[i],
            "rsa": f["rsa"].get(x["resseq"], np.nan),
            "stable": bool(float(x["slope_min_rep"]) > 0 or float(x["slope_max_rep"]) < 0),
            "dom": dom}

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if r["type"] == "DOMAINOME_DDG" and k in S:
        lab[k].append(float(r["mean"]))

rows = [(k, float(np.mean(v)), S[k]) for k, v in lab.items()
        if S[k]["stable"] and S[k]["rsa"] == S[k]["rsa"]]
print(f"positions with RSA: {len(rows)}")

# terciles of RSA within each protein
byprot = defaultdict(list)
for k, v, s in rows:
    byprot[k[0]].append((k[1], v, s["rsa"], s["slope"], s["rmsf320"]))
strata = defaultdict(list)
for u, lst in byprot.items():
    if len(lst) < 12: continue
    rs = np.array([x[2] for x in lst]); q1, q2 = np.percentile(rs, [33.3, 66.7])
    for p, v, r, sl, rm in lst:
        b = 0 if r <= q1 else (1 if r <= q2 else 2)
        strata[b].append((u, v, sl, rm))
print("\nwithin-burial-stratum AUROC (0 = buried tercile, 2 = exposed tercile):")
for b in sorted(strata):
    d = strata[b]
    yy = [1 if v >= 0.5 else 0 for _, v, _, _ in d]
    if sum(yy) == 0 or sum(yy) == len(yy):
        print(f"  tercile {b}: single class"); continue
    a_r = auroc(yy, [-x[3] for x in d])
    a_s = auroc(yy, [-x[2] for x in d])
    print(f"  tercile {b}: n={len(d):5d} pos={sum(yy):4d} | RMSF@320 {a_r:.3f} | slope {a_s:.3f}")
    # permutation p for RMSF within stratum (protein-wise shuffle)
    rng = np.random.default_rng(7); null=[]
    byu = defaultdict(list)
    for u, v, sl, rm in d: byu[u].append((v, rm))
    for _ in range(1000):
        py, px = [], []
        for u, l in byu.items():
            lab_ = [1 if v >= 0.5 else 0 for v, _ in l]; rng.shuffle(lab_)
            py += lab_; px += [-rm for _, rm in l]
        null.append(auroc(py, px))
    null = np.array(null)
    pv = (np.sum(np.abs(null-0.5) >= abs(a_r-0.5)) + 1)/1001
    print(f"             within-stratum permutation p for RMSF = {pv:.3f}")
