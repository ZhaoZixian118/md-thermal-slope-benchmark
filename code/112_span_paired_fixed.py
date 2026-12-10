#!/usr/bin/env python3
"""Corrected paired span analysis (2026-11-28).

The first version of the paired bootstrap ranked each span feature only among the
selected sites instead of within the whole domain, which shifted the AUROCs and the
paired differences. This script uses the code/84 convention: every span feature is
ranked within the domain over all label-eligible residues, then evaluated on the
pre-registered Domainome sites with a paired protein-level bootstrap.

Writes results/span_paired.tsv (overwrites).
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

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
LAB = F.labels()
SPANS = {"3": (np.array([320., 348., 379.]), [320, 348, 379]),
         "4": (np.array([320., 348., 379., 413.]), [320, 348, 379, 413]),
         "5": (np.array([320., 348., 379., 413., 450.]), [320, 348, 379, 413, 450])}

rows_by_dom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        rows_by_dom[r["domain"]].append(r)

rank = {"3": {}, "4": {}, "5": {}}
stable = {}
for dom, rs in rows_by_dom.items():
    rs = sorted(rs, key=lambda x: int(x["res_index"]))
    idx = [int(x["res_index"]) for x in rs]
    z = np.load(f"data/processed/domains5/{dom}.npz")
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    lo = np.array([float(x["slope_min_rep"]) for x in rs]); hi = np.array([float(x["slope_max_rep"]) for x in rs])
    for name, (T, temps) in SPANS.items():
        m = np.stack([np.stack([z[f"{t}_{r}"] * 10.0 for r in reps], 0) for t in temps], 0)[:, :, idx]
        Tc = T - T.mean()
        sl = np.stack([(Tc[:, None] * (m[:, i, :] - m[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                       for i in range(len(reps))], 0).mean(0)
        rk = F.rp(sl)
        for i, x in enumerate(rs):
            rank[name][(x["uniprot"], int(x["uniprot_pos"]))] = float(rk[i])
    for i, x in enumerate(rs):
        stable[(x["uniprot"], int(x["uniprot_pos"]))] = bool(lo[i] > 0 or hi[i] < 0)

sites = defaultdict(list)   # protein -> [(pos, y)]
for k, v in LAB.items():
    if k in stable and stable[k]:
        sites[k[0]].append((k[1], int(v >= 0.5)))
sites = {u: v for u, v in sites.items() if 0 < sum(y for _, y in v) < len(v)}
print("proteins", len(sites), "sites", sum(len(v) for v in sites.values()),
      "pos", sum(y for v in sites.values() for _, y in v))


def auroc(name, by):
    xs, ys = [], []
    for u, v in by.items():
        for p, y in v:
            xs.append(-rank[name][(u, p)]); ys.append(y)
    return F.auroc(np.array(ys), np.array(xs))


a = {n: auroc(n, sites) for n in SPANS}
print({n: round(v, 4) for n, v in a.items()})

def auroc_blocks(name, blocks):
    xs, ys = [], []
    for u, v in blocks:
        for p, y in v:
            xs.append(-rank[name][(u, p)]); ys.append(y)
    return F.auroc(np.array(ys), np.array(xs))

rng = np.random.default_rng(20261128)
prots = list(sites)
d43, d54 = [], []
for _ in range(2000):
    idx = rng.integers(0, len(prots), len(prots))
    sub = [(prots[i], sites[prots[i]]) for i in idx]
    a3, a4, a5 = auroc_blocks("3", sub), auroc_blocks("4", sub), auroc_blocks("5", sub)
    d43.append(a4 - a3); d54.append(a5 - a4)
rows = [["comparison", "auroc_from", "auroc_to", "delta", "ci_lo", "ci_hi", "n_sites", "n_pos"],
        ["320-413 vs 320-379", f"{a['3']:.4f}", f"{a['4']:.4f}", f"{a['4']-a['3']:+.4f}",
         f"{np.percentile(d43,2.5):+.4f}", f"{np.percentile(d43,97.5):+.4f}",
         sum(len(v) for v in sites.values()), sum(y for v in sites.values() for _, y in v)],
        ["320-450 vs 320-413", f"{a['4']:.4f}", f"{a['5']:.4f}", f"{a['5']-a['4']:+.4f}",
         f"{np.percentile(d54,2.5):+.4f}", f"{np.percentile(d54,97.5):+.4f}",
         sum(len(v) for v in sites.values()), sum(y for v in sites.values() for _, y in v)]]
with open("results/final_checks/span_paired.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)
for r in rows[1:]:
    print(r)
