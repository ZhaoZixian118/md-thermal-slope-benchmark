#!/usr/bin/env python3
"""Stop-rule check: is the thermal slope just a re-scaling of the 320 K baseline RMSF?

Also: replicate symbol consistency of the per-residue slope, and ICC-like repeatability.
"""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

rows = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    rows[r["domain"]].append(r)

per_domain = []
allb, alls = [], []
for dom, rs in rows.items():
    b = np.array([float(x["rmsf320"]) for x in rs])
    s = np.array([float(x["slope"]) for x in rs])
    sd = np.array([float(x["slope_sd_rep"]) for x in rs])
    if len(rs) < 10:
        continue
    rho = spearmanr(b, s).statistic
    per_domain.append((dom, len(rs), rho, float(np.median(sd))))
    allb.append((b - b.mean()) / (b.std() + 1e-12))
    alls.append((s - s.mean()) / (s.std() + 1e-12))
allb = np.concatenate(allb); alls = np.concatenate(alls)
rhos = np.array([p[2] for p in per_domain])

print(f"domains: {len(per_domain)}  residues: {len(allb)}")
print(f"within-domain Spearman(baseline RMSF320, slope): median {np.median(rhos):.3f}, "
      f"IQR {np.percentile(rhos,25):.3f}-{np.percentile(rhos,75):.3f}, "
      f">0.9: {int((rhos>0.9).sum())}, >0.7: {int((rhos>0.7).sum())}")
print(f"pooled (domain z-scored): Spearman {spearmanr(allb, alls).statistic:.3f}, Pearson {np.corrcoef(allb, alls)[0,1]:.3f}")

# sign consistency across the 5 replicates
signs = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    lo, hi = float(r["slope_min_rep"]), float(r["slope_max_rep"])
    sign = "pos" if lo > 0 else ("neg" if hi < 0 else "mixed")
    signs[sign] = signs.get(sign, 0) + 1
print("sign consistency (pos/neg = all 5 replicates same sign):", signs,
      f"consistent = {(signs.get('pos',0)+signs.get('neg',0))/sum(signs.values()):.1%}")

sd_med = float(np.median([p[3] for p in per_domain]))
print(f"median within-residue SD of slope across replicates: {sd_med:.4f} A/K")
