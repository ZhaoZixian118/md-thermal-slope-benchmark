#!/usr/bin/env python3
"""EXPLORATORY: does the part of the thermal slope NOT explained by 320 K RMSF carry signal?

residual = slope - (a + b*rmsf320) fitted within each domain.
"""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["uniprot_pos"] != "NA"]
by_prot = defaultdict(list)
for r in rows:
    by_prot[r["uniprot"]].append(r)

score = {}
for u, rs in by_prot.items():
    s = np.array([float(x["slope"]) for x in rs])
    b = np.array([float(x["rmsf320"]) for x in rs])
    lo = np.array([float(x["slope_min_rep"]) for x in rs])
    hi = np.array([float(x["slope_max_rep"]) for x in rs])
    if len(s) > 5 and np.std(b) > 0:
        A = np.vstack([np.ones_like(b), b]).T
        coef, *_ = np.linalg.lstsq(A, s, rcond=None)
        resid = s - A @ coef
    else:
        resid = s - s.mean()
    def rk(v):
        return (v.argsort().argsort() + 0.5) / len(v)
    rr, br = rk(resid), rk(b)
    for i, x in enumerate(rs):
        score[(u, int(x["uniprot_pos"]))] = {"resid": resid[i], "resid_rank": rr[i],
                                             "rmsf320": b[i], "rmsf320_rank": br[i],
                                             "stable_sign": bool(lo[i] > 0 or hi[i] < 0)}

for types, tag in ((("DDG",), "ProTherm DDG"), (("DOMAINOME_DDG",), "Domainome DDG")):
    pos = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] in types and (r["uniprot"], int(r["position"])) in score:
            pos[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
    lab = {k: float(np.mean(v)) for k, v in pos.items()}
    print(f"\n=== {tag} ({len(lab)} positions, {len({u for u,_ in lab})} proteins) ===")
    for feat in ("resid", "resid_rank", "rmsf320"):
        rhos, stable = [], []
        for u in {u for u, _ in lab}:
            ks = [k for k in lab if k[0] == u]
            if len(ks) < 10:
                continue
            x = [score[k][feat] for k in ks]; y = [lab[k] for k in ks]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            rho = spearmanr(x, y).statistic
            rhos.append(rho)
            ks2 = [k for k in ks if score[k]["stable_sign"]]
            if len(ks2) >= 10:
                x2 = [score[k][feat] for k in ks2]; y2 = [lab[k] for k in ks2]
                if np.std(x2) > 0 and np.std(y2) > 0:
                    stable.append(spearmanr(x2, y2).statistic)
        rhos = np.array(rhos)
        print(f"  {feat:11s} median {np.median(rhos):+.3f} IQR {np.percentile(rhos,25):+.3f}..{np.percentile(rhos,75):+.3f}"
              f" n={len(rhos)} frac<0 {np.mean(rhos<0):.2f}"
              + (f" | stable-sign subset median {np.median(stable):+.3f} n={len(stable)}" if stable else ""))
