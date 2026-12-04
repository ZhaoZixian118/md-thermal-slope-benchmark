#!/usr/bin/env python3
"""Paired per-protein comparison of slope / RMSF379 / residual correlations with mutation effects.

Fixes the non-additivity of medians computed on different protein subsets: every statistic
here is computed on the SAME set of proteins.
"""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr, wilcoxon

rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["uniprot_pos"] != "NA"]
byp = defaultdict(list)
for r in rows:
    byp[r["uniprot"]].append(r)
sc = {}
for u, rs in byp.items():
    s = np.array([float(x["slope"]) for x in rs])
    y3 = np.array([float(x["rmsf379"]) for x in rs])
    b32 = np.array([float(x["rmsf320"]) for x in rs])
    A = np.vstack([np.ones_like(y3), y3]).T
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    resid = s - A @ coef
    for i, x in enumerate(rs):
        sc[(u, int(x["uniprot_pos"]))] = {"slope": s[i], "rmsf379": y3[i], "rmsf320": b32[i],
                                          "resid379": resid[i]}

for types, tag in ((("DDG",), "ProTherm DDG"), (("DOMAINOME_DDG",), "Domainome DDG")):
    pos = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] in types and (r["uniprot"], int(r["position"])) in sc:
            pos[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
    lab = {k: float(np.mean(v)) for k, v in pos.items()}
    feats = ("slope", "rmsf379", "rmsf320", "resid379")
    recs = defaultdict(dict)
    for u in {u for u, _ in lab}:
        ks = [k for k in lab if k[0] == u]
        if len(ks) < 10:
            continue
        ys = [lab[k] for k in ks]
        if np.std(ys) == 0:
            continue
        ok = True
        for f in feats:
            xs = [sc[k][f] for k in ks]
            if np.std(xs) == 0:
                ok = False; break
            recs[u][f] = spearmanr(xs, ys).statistic
        if not ok:
            recs.pop(u, None)

    uu = sorted(recs)
    print(f"\n=== {tag}: {len(uu)} proteins with all four statistics computable ===")
    for f in feats:
        v = np.array([recs[u][f] for u in uu])
        print(f"  {f:9s} median {np.median(v):+.3f}  IQR {np.percentile(v,25):+.3f}..{np.percentile(v,75):+.3f}  "
              f"frac<0 {np.mean(v<0):.2f}")
    for a, b in (("slope", "rmsf379"), ("slope", "rmsf320"), ("slope", "resid379")):
        d = np.array([recs[u][a] - recs[u][b] for u in uu])
        p = wilcoxon(d).pvalue if len(d) > 5 else float("nan")
        print(f"  paired {a} - {b}: median diff {np.median(d):+.3f}  p={p:.3g}  n={len(d)}")
