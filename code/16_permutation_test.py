#!/usr/bin/env python3
"""Pre-registered null model: permute labels within each protein, recompute pooled AUROC."""
import csv
from collections import defaultdict
import numpy as np
import sys

def rank_pct(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)

def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rank_pct(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["uniprot_pos"] != "NA"]
by_prot = defaultdict(list)
for r in rows:
    by_prot[r["uniprot"]].append(r)
score = {}
for u, rs in by_prot.items():
    s = np.array([float(x["slope"]) for x in rs]); sd = np.array([float(x["slope_sd_rep"]) for x in rs])
    b = np.array([float(x["rmsf320"]) for x in rs])
    t = np.where(sd > 0, s / (sd / np.sqrt(5)), 0.0)
    for name, v in (("t_rank", t), ("slope_rank", s), ("rmsf320_rank", b)):
        rk = rank_pct(v)
        for i, x in enumerate(rs):
            score.setdefault((u, int(x["uniprot_pos"])), {})[name] = rk[i]

cfgs = [(("DDG",), 0.5, "stabilising", "ProTherm stabilising"),
        (("DDG",), 0.5, "damaging", "ProTherm destabilising"),
        (("DOMAINOME_DDG",), 0.5, "damaging", "Domainome damaging")]
rng = np.random.default_rng(1)
for types, thr, direction, name in cfgs:
    pos = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] in types and (r["uniprot"], int(r["position"])) in score:
            pos[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
    prot = defaultdict(list)
    for k, v in pos.items():
        m = float(np.mean(v))
        y = (m <= -thr) if direction == "stabilising" else (m >= thr)
        prot[k[0]].append((k[1], y))
    prot = {u: v for u, v in prot.items() if 0 < sum(y for _, y in v) < len(v)}
    print(f"\n=== {name}: {len(prot)} informative proteins, "
          f"{sum(len(v) for v in prot.values())} positions, {sum(y for v in prot.values() for _, y in v)} positives ===")
    if len(prot) < 5:
        print("  too few proteins"); continue
    for feat in ("t_rank", "slope_rank", "rmsf320_rank"):
        ys_all = [y for v in prot.values() for _, y in v]
        xs_all = [score[(u, p)][feat] for u, v in prot.items() for p, _ in v]
        obs = auroc(ys_all, xs_all)
        null = []
        for _ in range(2000):
            perm_y = []
            perm_x = []
            for u, v in prot.items():
                labs = [y for _, y in v]
                rng.shuffle(labs)
                perm_y += labs
                perm_x += [score[(u, p)][feat] for p, _ in v]
            null.append(auroc(perm_y, perm_x))
        null = np.array(null)
        p = (np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / (len(null) + 1)
        print(f"  {feat:12s} AUROC {obs:.3f}  null median {np.median(null):.3f}  "
              f"95% null range [{np.percentile(null,2.5):.3f},{np.percentile(null,97.5):.3f}]  p={p:.3f}")
