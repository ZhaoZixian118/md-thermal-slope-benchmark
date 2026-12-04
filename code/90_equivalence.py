#!/usr/bin/env python3
"""Equivalence testing for the "adds nothing" claims.

A non-significant improvement is not evidence of no improvement. Three conclusions in
the paper are of that form (the slope adds nothing on top of the static block; RMSF
adds nothing; SeqDance adds nothing), so they should be stated as equivalence against a
pre-declared margin rather than as failed significance tests.

Approach: take the leave-one-protein-out predictions from the ladder, resample proteins
with replacement, and recompute the paired AUROC difference on each resample (2,000
draws). Report the bootstrap 95% CI of the difference and the two one-sided tests
against a margin of 0.02 AUROC -- the smallest difference the paper would call material
anywhere else. Equivalence is declared when the whole CI lies inside +/- margin.

Outputs: results/equivalence.tsv
"""
import csv, os, sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

source = "code/82_seqdance_analysis.py"
src = open(source).read()
# reuse the ladder machinery without executing the module's top-level analysis
ns = {"__file__": os.path.abspath(source), "__name__": "seqdance_analysis"}
exec(compile(src.split("LADDER =")[0], source, "exec"), ns)
prots = ns["prots"]
loo = ns["loo"]
F_rp = F.rp

AA_CLASS = ns["AA_CLASS"]
AA_LEVELS = ns["AA_LEVELS"]
S = ns["S"]

rng = np.random.default_rng(20261126)
MARGIN = 0.02
units = sorted(prots)

LADDER = [("static block (RSA+cons+AA)", ["rsa", "cons", "_aa"]),
          ("+ MD RMSF@320", ["rsa", "cons", "_aa", "rmsf320"]),
          ("+ thermal slope", ["rsa", "cons", "_aa", "rmsf320", "slope"]),
          ("+ SeqDance", ["rsa", "cons", "_aa", "rmsf320", "seqdance"])]


def oof(feats):
    """Out-of-fold predictions with the paper's within-protein ranking."""
    X, y = None, None
    # replicate loo() but return predictions
    cont = [f for f in feats if f != "_aa"]
    z = {}
    for f in cont:
        byv = {u: [vals[f] for _, _, vals in prots[u]] for u in units}
        z[f] = {u: (np.array(v, float) - np.mean(v)) / (np.std(v) + 1e-12) for u, v in byv.items()}
    newprots = {u: [(p_, lab, {f: z[f][u][k] for f in cont}) for k, (p_, lab, vals) in enumerate(prots[u])]
                for u in units}
    X, y = ns["design"](newprots, cont)
    if "_aa" in feats:
        dums = []
        for lv in AA_LEVELS:
            dums.append(np.array([1.0 if AA_CLASS.get(S[(u, p_)]["aa"]) == lv else 0.0
                                  for u in units for p_, lab, vals in prots[u]], float))
        X = np.hstack([np.array(dums).T, X])
    pred = np.zeros(len(y))
    for j in range(len(units)):
        mask = np.ones(len(y), bool)
        start = 0
        for uu in units:
            if uu == units[j]:
                mask[start:start + len(prots[uu])] = False
            start += len(prots[uu])
        b = ns["fit"](X[mask], y[mask])
        pred[~mask] = np.hstack([np.ones(((~mask).sum(), 1)), X[~mask]]) @ b
    start = 0
    for u in units:
        n = len(prots[u])
        pred[start:start + n] = F_rp(pred[start:start + n]); start += n
    return pred, y


preds = {}
for name, feats in LADDER:
    p, y = oof(feats)
    preds[name] = p
    print(f"{name:30s} LOO AUROC {F.auroc(y, p):.3f}")

gi = np.array([j for j, u in enumerate(units) for _ in prots[u]])
rows = []
print(f"\nequivalence margin {MARGIN}")
for i in range(len(LADDER) - 1):
    a_name = LADDER[i][0]; b_name = LADDER[i + 1][0]
    a = preds[a_name]; b = preds[b_name]
    d_obs = F.auroc(y, b) - F.auroc(y, a)
    ds = []
    for _ in range(2000):
        draw = rng.choice(len(units), len(units), replace=True)
        sel = np.concatenate([np.where(gi == j)[0] for j in draw])
        ds.append(F.auroc(y[sel], b[sel]) - F.auroc(y[sel], a[sel]))
    ds = np.array([d for d in ds if d == d])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    equiv = (lo > -MARGIN) and (hi < MARGIN)
    print(f"  {b_name:22s} minus {a_name:26s} delta {d_obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
          f"  {'EQUIVALENT' if equiv else 'not equivalent'}")
    rows.append((b_name, a_name, round(float(d_obs), 4), round(float(lo), 4), round(float(hi), 4),
                 MARGIN, "equivalent" if equiv else "inconclusive"))

with open("results/equivalence.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["added_block", "against", "delta_loo_auroc", "ci_lo", "ci_hi", "margin", "verdict"])
    w.writerows(rows)
print("\nwrote results/equivalence.tsv")
