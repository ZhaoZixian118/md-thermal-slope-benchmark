#!/usr/bin/env python3
"""Protein-level paired bootstrap for ESM-2 entropy against the OLS slope and SeqDance.

All scores are oriented so that lower within-domain rank means more damaging
(the pre-specified direction for the Domainome pool).  The 661 pre-specified
sites in results/figure_data/site_table_661.tsv are resampled by protein
(B = 2000); each row reports the paired difference in pooled AUROC, its
percentile 95% CI, and the fraction of resamples at or below zero.  The same
resamples are used for both comparisons so the two intervals are correlated.

Run with: python3 -I code/114_esm2_vs_slope_paired.py
"""
import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

rows = list(csv.DictReader(open("results/figure_data/site_table_661.tsv"), delimiter="\t"))
by_prot = defaultdict(list)
for r in rows:
    by_prot[r["uniprot"]].append(r)
print("proteins", len(by_prot), "sites", len(rows),
      "positives", sum(int(r["is_positive"]) for r in rows))

def auroc_for(by, feature):
    y, x = [], []
    for u, rs in by.items():
        for r in rs:
            y.append(int(r["is_positive"]))
            x.append(-float(r[feature]))
    return F.auroc(np.array(y), np.array(x))

def deltas(by):
    e = auroc_for(by, "esm2_rank")
    return e - auroc_for(by, "slope_rank"), e - auroc_for(by, "seqdance_rank")

d_slope, d_seq = deltas(by_prot)
print(f"ESM-2 {auroc_for(by_prot,'esm2_rank'):.4f} | slope {auroc_for(by_prot,'slope_rank'):.4f} "
      f"| SeqDance {auroc_for(by_prot,'seqdance_rank'):.4f}")

rng = np.random.default_rng(20261130)
prots = sorted(by_prot)
ds = np.empty(2000); dq = np.empty(2000)
for i in range(2000):
    idx = rng.integers(0, len(prots), len(prots))
    sub = defaultdict(list)
    for j in idx:
        sub[prots[j]].extend(by_prot[prots[j]])
    ds[i], dq[i] = deltas(sub)

os.makedirs("results/final_checks", exist_ok=True)
with open("results/final_checks/esm2_vs_slope_paired.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["comparison", "delta", "ci_lo", "ci_hi", "frac_le_0", "n_proteins", "n_sites", "n_positives", "B", "seed"])
    for name, d, obs in (("ESM-2 entropy minus OLS slope", ds, d_slope), ("ESM-2 entropy minus SeqDance", dq, d_seq)):
        lo, hi = np.percentile(d, [2.5, 97.5])
        w.writerow([name, f"{obs:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                    f"{np.mean(d <= 0):.3f}", len(by_prot), len(rows),
                    sum(int(r["is_positive"]) for r in rows), 2000, 20261130])
        print(name, f"{obs:+.4f} 95% CI {lo:+.4f} to {hi:+.4f}; frac<=0 {np.mean(d <= 0):.3f}")
print("wrote results/final_checks/esm2_vs_slope_paired.tsv")
