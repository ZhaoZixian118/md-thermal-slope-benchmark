#!/usr/bin/env python3
"""Full-set sanity check for the sign filter (supports FIX_stratification.md 4.4b).

The Domainome-labelled characterization in results/sign_filter_characterization.tsv
uses only the 1,207 labelled sites.  This script repeats the stable-vs-unstable
comparison on all 18,285 deduplicated label-eligible positions of
results/positions_features.pkl, where no label selection is involved.

Output
    results/sign_filter_full_set.tsv

Run with: python3 -I code/99b_sign_filter_full.py
"""
import os
import csv
import pickle

import numpy as np
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)

S = pickle.load(open("results/positions_features.pkl", "rb"))
rows = list(S.values())
st = [r for r in rows if r["stable"]]
un = [r for r in rows if not r["stable"]]


def med_p(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[a == a]; b = b[b == b]
    return float(np.median(a)), float(np.median(b)), float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


out = []
for feat, key, label in [
    ("rmsf_rank", ("rank", "rmsf320"), "median RMSF@320 within-domain rank"),
    ("rsa_rank", ("rank", "rsa"), "median RSA within-domain rank"),
    ("abs_slope_rank", ("rank", "slope"), "median |slope| within-domain rank"),
    ("abs_slope_raw", ("raw", "slope"), "median |slope| (A/K)"),
]:
    a = [abs(r[key]) if feat.startswith("abs_slope") else r[key] for r in st]
    b = [abs(r[key]) if feat.startswith("abs_slope") else r[key] for r in un]
    mst, mun, p = med_p(a, b)
    out.append(dict(metric=feat, description=label, n_stable=len(a), n_unstable=len(b),
                    median_stable=mst, median_unstable=mun, p_mannwhitney=p))

x = np.array([r[("rank", "rmsf320")] for r in rows], float)
ok = x == x
cuts = np.percentile(x[ok], [25, 50, 75])
quart = []
for i, (lo, hi) in enumerate([(-np.inf, cuts[0]), (cuts[0], cuts[1]),
                             (cuts[1], cuts[2]), (cuts[2], np.inf)]):
    m = ok & (x > lo) & (x <= hi)
    rr = [r for r, keep in zip(rows, m) if keep]
    quart.append(dict(quartile=f"Q{i+1}", n=int(m.sum()),
                      stable_share=float(np.mean([r["stable"] for r in rr]))))

overall = dict(quartile="all", n=len(rows), stable_share=float(np.mean([r["stable"] for r in rows])))

with open("results/sign_filter_full_set.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["section", "item", "n", "stable_share", "median_stable", "median_unstable", "p_mannwhitney"])
    w.writerow(["summary", "deduplicated label-eligible positions", len(rows),
                f"{np.mean([r['stable'] for r in rows]):.8f}", "", "", ""])
    for r in out:
        w.writerow(["metric", r["metric"], r["n_stable"], "", f"{r['median_stable']:.8f}",
                    f"{r['median_unstable']:.8f}", f"{r['p_mannwhitney']:.6g}"])
    for q in quart:
        w.writerow(["rmsf_quartile", q["quartile"], q["n"], f"{q['stable_share']:.8f}", "", "", ""])
    w.writerow(["rmsf_quartile", overall["quartile"], overall["n"], f"{overall['stable_share']:.8f}", "", "", ""])

print(f"positions {len(rows)}; stable {len(st)}; unstable {len(un)}")
for r in out:
    print(f"{r['metric']:16s} stable {r['median_stable']:.6f} unstable {r['median_unstable']:.6f} p={r['p_mannwhitney']:.3g}")
for q in quart + [overall]:
    print(f"{q['quartile']:6s} n={q['n']:5d} stable_share={q['stable_share']:.4f}")
print("wrote results/sign_filter_full_set.tsv")
