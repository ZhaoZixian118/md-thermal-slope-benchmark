#!/usr/bin/env python3
"""Reproduce the 661-site Domainome primary-endpoint AUROC and its 10,000-permutation p.

The manuscript (Section 2.2.1, Table S6) prints 0.510 and p = 0.81 for the
Domainome damaging pool on 18 proteins / 661 sites / 81 positives.  The AUROC is
in results/bootstrap_detail.json (prereg|rank t_rank = 0.51008); the permutation
p was not saved to a results file.  This script recomputes both with the same
conventions as code/_features.py (first-domain dedup, within-domain percentile
ranks, pre-registered stable-sign sample with both classes per protein, sign -1
for the damaging label) and writes results/final_checks/primary_endpoint_661.tsv.

Run with: python3 -I code/113_primary_endpoint_661_perm.py
"""
import csv
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

S = F.build()
lab = F.labels("DOMAINOME_DDG")
# pre-registered sample: stable sign, both classes per protein, complete rows
prots = F.table(S, "prereg", "rank", ["t_rank"], lab=lab)
ys = np.array([int(t[1]) for u in prots for t in prots[u]])
xs = np.array([-S[(u, t[0])][("rank", "t_rank")] for u in prots for t in prots[u]])
obs = F.auroc(ys, xs)
print(f"proteins {len(prots)} sites {len(ys)} positives {int(ys.sum())} AUROC {obs:.6f}")

rng = np.random.default_rng(20261130)
null = np.empty(10000)
base = ys.copy()
for i in range(10000):
    perm = np.empty_like(base)
    k = 0
    for u in prots:
        idx = np.arange(k, k + len(prots[u]))
        perm[idx] = rng.permutation(base[idx])
        k += len(prots[u])
    null[i] = F.auroc(perm, xs)
p = float((np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / 10001)
print(f"permutation p (two-sided, |AUROC-0.5|) = {p:.4f}")
os.makedirs("results/final_checks", exist_ok=True)
with open("results/final_checks/primary_endpoint_661.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "n_proteins", "n_sites", "n_positives", "auroc_t_rank", "perm_p_10000", "seed"])
    w.writerow(["Domainome damaging, 661-site pre-specified sample", len(prots), len(ys),
                int(ys.sum()), f"{obs:.6f}", f"{p:.4f}", 20261130])
print("wrote results/final_checks/primary_endpoint_661.tsv")
