#!/usr/bin/env python3
"""EXPLORATORY diagnostics (post-hoc, not the pre-registered endpoint):
continuous label vs score, rank correlations per protein, and direction check."""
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
    sd = np.array([float(x["slope_sd_rep"]) for x in rs])
    t = np.array([float(x["slope"]) / (float(x["slope_sd_rep"]) / np.sqrt(5)) if float(x["slope_sd_rep"]) > 0 else 0 for x in rs])
    b = np.array([float(x["rmsf320"]) for x in rs])
    def rk(v):
        return (v.argsort().argsort() + 0.5) / len(v)
    for i, x in enumerate(rs):
        score[(u, int(x["uniprot_pos"]))] = {"t": t[i], "slope": s[i], "rmsf320": b[i],
                                             "t_rank": rk(t)[i], "slope_rank": rk(s)[i],
                                             "rmsf320_rank": rk(b)[i]}

for types, tag in ((("DDG",), "ProTherm DDG"), (("DOMAINOME_DDG",), "Domainome DDG")):
    pos = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] not in types:
            continue
        k = (r["uniprot"], int(r["position"]))
        if k in score:
            pos[k].append(float(r["mean"]))
    lab = {k: float(np.mean(v)) for k, v in pos.items()}
    print(f"\n=== {tag}: {len(lab)} labelled positions, {len({u for u,_ in lab})} proteins ===")
    for feat in ("t", "slope", "rmsf320"):
        rhos = []
        for u in {u for u, _ in lab}:
            ks = [k for k in lab if k[0] == u]
            if len(ks) < 10:
                continue
            x = [score[k][feat] for k in ks]; y = [lab[k] for k in ks]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            rhos.append(spearmanr(x, y).statistic)
        rhos = np.array(rhos)
        print(f"  {feat:9s} per-protein Spearman(score, value): median {np.median(rhos):+.3f} "
              f"IQR {np.percentile(rhos,25):+.3f}..{np.percentile(rhos,75):+.3f} n={len(rhos)} "
              f"frac<0 {np.mean(rhos<0):.2f}")
    # label distribution
    v = np.array(list(lab.values()))
    print(f"  label values: median {np.median(v):+.2f} IQR {np.percentile(v,25):+.2f}..{np.percentile(v,75):+.2f}"
          f"  frac>=+0.5 {np.mean(v>=0.5):.2f}  frac<=-0.5 {np.mean(v<=-0.5):.2f}")
