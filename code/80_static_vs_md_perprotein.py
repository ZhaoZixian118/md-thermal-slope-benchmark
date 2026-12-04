#!/usr/bin/env python3
"""Per-protein comparison of static accessibility against single-temperature MD RMSF.

Why this file exists: the headline "one second of static accessibility beats 500 ns of
MD" rests on 18 proteins. The pooled AUROC difference is not the only way to say that,
and arguably not the most robust one, because it weights by positions. The per-protein
view answers a different question -- in how many proteins does accessibility win -- and
it does not depend on any single protein dominating the pooled estimate.

This is the file the manuscript's "16 of 18" and the Wilcoxon p are traceable to.

Output: results/static_vs_md_perprotein.tsv
"""
import csv, os, sys
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

S = F.build()
lab = F.labels()
prots = F.table(S, "prereg", "rank", ["rsa", "rmsf320"], lab=lab)

rows = []
for u in sorted(prots):
    v = prots[u]
    y = np.array([t[1] for t in v], int)
    a_rsa = F.auroc(y, [-t[2]["rsa"] for t in v])          # oriented: low accessibility = rigid = damaging
    a_rmsf = F.auroc(y, [-t[2]["rmsf320"] for t in v])     # oriented: low RMSF = rigid = damaging
    rows.append({"protein": u, "domain": S[(u, v[0][0])]["dom"],
                 "n_sites": len(v), "n_positives": int(y.sum()),
                 "auroc_static_accessibility": round(float(a_rsa), 4),
                 "auroc_md_rmsf320": round(float(a_rmsf), 4),
                 "delta": round(float(a_rsa - a_rmsf), 4),
                 "winner": "static" if a_rsa > a_rmsf else ("md" if a_rmsf > a_rsa else "tie")})

with open("results/static_vs_md_perprotein.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

a = np.array([r["auroc_static_accessibility"] for r in rows], float)
b = np.array([r["auroc_md_rmsf320"] for r in rows], float)
d = a - b
p = float(wilcoxon(a, b).pvalue)
n_static = int((d > 0).sum())
print(f"proteins: {len(rows)}")
print(f"static wins: {n_static}/{len(rows)}")
print(f"median delta (static - md): {np.median(d):+.4f}")
print(f"Wilcoxon p: {p:.4g}")
print("wrote results/static_vs_md_perprotein.tsv")
