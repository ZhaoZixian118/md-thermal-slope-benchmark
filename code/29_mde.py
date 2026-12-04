#!/usr/bin/env python3
"""Minimum detectable AUROC difference (80% power, alpha=0.05 two-sided) for each label pool.

MDE = (z_{0.975} + z_{0.80}) * SE(AUROC), where SE is taken from the protein-label
permutation null of the same analysis.
"""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import norm

def rank_pct(x):
    x = np.asarray(x, float); return (x.argsort().argsort() + 0.5) / len(x)

def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0: return np.nan
    r = rank_pct(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["uniprot_pos"] != "NA"]
byp = defaultdict(list)
for r in rows: byp[r["uniprot"]].append(r)
sc = {}
for u, rs in byp.items():
    s = np.array([float(x["slope"]) for x in rs])
    lo = np.array([float(x["slope_min_rep"]) for x in rs]); hi = np.array([float(x["slope_max_rep"]) for x in rs])
    rk = rank_pct(s)
    for i, x in enumerate(rs):
        sc[(u, int(x["uniprot_pos"]))] = {"slope_rank": rk[i], "stable": bool(lo[i] > 0 or hi[i] < 0)}

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if k in sc: lab[(r["type"], k)].append(float(r["mean"]))

def pool(typ, thr, direction, only_stable):
    prots = defaultdict(list)
    for (t, k), v in lab.items():
        if t != typ: continue
        if only_stable and not sc[k]["stable"]: continue
        val = float(np.mean(v))
        y = (val <= -thr) if direction == "stab" else (val >= thr)
        prots[k[0]].append((k[1], y))
    return {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}

rng = np.random.default_rng(11)
z = norm.ppf(0.975) + norm.ppf(0.80)
out = []
for name, typ, thr, direction, only_stable in (
        ("ProTherm_stabilising", "DDG", 0.5, "stab", True),
        ("ProTherm_stabilising_all", "DDG", 0.5, "stab", False),
        ("Domainome_damaging", "DOMAINOME_DDG", 0.5, "damage", False)):
    prots = pool(typ, thr, direction, only_stable)
    ys = [y for v in prots.values() for _, y in v]
    xs = [sc[(u, p)]["slope_rank"] for u, v in prots.items() for p, _ in v]
    obs = auroc(ys, xs)
    null = []
    for _ in range(2000):
        py, px = [], []
        for u, v in prots.items():
            l = [y for _, y in v]; rng.shuffle(l); py += l
            px += [sc[(u, p)]["slope_rank"] for p, _ in v]
        null.append(auroc(py, px))
    null = np.array(null)
    se = null.std(ddof=1)
    mde = z * se
    out.append((name, len(prots), len(ys), int(sum(ys)), round(obs, 3), round(se, 4), round(mde, 3)))
    print(f"{name:26s} proteins {len(prots):3d}  positions {len(ys):5d}  positives {sum(ys):4d}  "
          f"observed AUROC {obs:.3f}  null SD {se:.4f}  MDE(80% power) {mde:.3f}")

with open("results/mde.tsv", "w") as fh:
    fh.write("pool\tn_proteins\tn_positions\tn_positives\tobserved_auroc\tnull_sd\tmde_auroc\n")
    for r in out:
        fh.write("\t".join(str(x) for x in r) + "\n")
print("\nwrote results/mde.tsv")
