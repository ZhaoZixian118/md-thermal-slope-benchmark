#!/usr/bin/env python3
"""Pooled AUROC of the heteroscedastic empirical-Bayes slope, on the same
positions and with the same orientation as the other encodings.

The manuscript reports 0.645 (pre-registered sample) and 0.619 (all residues) for
this encoding, but no stored table carried the value; results/alternative_encodings.tsv
holds only the domain-constant shrinkage (0.644 / 0.618), which is a monotone
affine map of the raw slope and therefore ranks identically by construction.
This script recomputes the heteroscedastic variant (per-residue w_i, code/_features.py)
and writes results/eb_het_auroc.tsv so that the number has a source file.

Orientation: MD features are scored with a minus sign (higher flexibility = less
damaging), matching the pre-registered direction used throughout.
"""
import csv
import sys

import numpy as np

sys.path.insert(0, "code")
import _features as F

S = F.build()
rng = np.random.default_rng(20261127)
B = 2000
rows = []
for sample in ("prereg", "all"):
    t = F.table(S, sample, "rank", ["slope", "eb_het", "rmsf320"])
    prots = sorted(t)
    for feat in ("slope", "eb_het", "rmsf320"):
        per = {u: ([int(y) for _, y, _ in t[u]], [-vals[feat] for _, _, vals in t[u]]) for u in prots}
        y = np.array([v for u in prots for v in per[u][0]])
        x = np.array([v for u in prots for v in per[u][1]])
        point = F.auroc(y, x)
        boots = []
        for _ in range(B):
            pick = rng.choice(prots, size=len(prots), replace=True)
            yy = np.concatenate([per[u][0] for u in pick])
            xx = np.concatenate([per[u][1] for u in pick])
            if 0 < yy.sum() < len(yy):
                boots.append(F.auroc(yy, xx))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append((sample, feat, point, lo, hi, len(prots), len(y), int(y.sum())))

with open("results/eb_het_auroc.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["sample", "feature", "pooled_auroc", "ci_lo", "ci_hi",
                "n_proteins", "n_positions", "n_positives"])
    for r in rows:
        w.writerow([r[0], r[1], f"{r[2]:.4f}", f"{r[3]:.4f}", f"{r[4]:.4f}", r[5], r[6], r[7]])
        print(f"{r[0]:6s} {r[1]:7s} {r[2]:.4f} ({r[3]:.4f}-{r[4]:.4f})  "
              f"{r[5]} proteins / {r[6]} positions / {r[7]} positives")
print("wrote results/eb_het_auroc.tsv")
