#!/usr/bin/env python3
"""Collinearity diagnostics for the partial-correlation claim.

VIF for the rank-transformed slope / RMSF379 pair, and per-protein sign stability
of the partial correlation.
"""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr, rankdata

rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["uniprot_pos"] != "NA"]
byp = defaultdict(list)
for r in rows:
    byp[r["uniprot"]].append(r)
sc = {}
for u, rs in byp.items():
    for x in rs:
        sc[(u, int(x["uniprot_pos"]))] = (float(x["slope"]), float(x["rmsf379"]))

vifs = []
for u, rs in byp.items():
    if len(rs) < 10:
        continue
    s = np.array([float(x["slope"]) for x in rs]); y = np.array([float(x["rmsf379"]) for x in rs])
    if np.std(s) == 0 or np.std(y) == 0:
        continue
    r = spearmanr(s, y).statistic
    vifs.append((1 / (1 - r * r), r))
v = np.array([x[0] for x in vifs]); r = np.array([x[1] for x in vifs])
with open("results/collinearity.tsv","w") as _fh:
    _fh.write("metric\tvalue\n")
    _fh.write(f"rank_corr_slope_rmsf379_median\t{np.median(r):.3f}\n")
    _fh.write(f"vif_median\t{np.median(v):.2f}\n")
    _fh.write(f"vif_q25\t{np.percentile(v,25):.2f}\n")
    _fh.write(f"vif_q75\t{np.percentile(v,75):.2f}\n")
    _fh.write(f"frac_vif_gt5\t{np.mean(v>5):.2f}\n")
    _fh.write(f"frac_vif_gt10\t{np.mean(v>10):.2f}\n")
print(f"rank correlation slope~RMSF379: median {np.median(r):.3f}")
print(f"VIF (rank scale): median {np.median(v):.2f}, IQR {np.percentile(v,25):.2f}..{np.percentile(v,75):.2f}, "
      f"frac VIF>5: {np.mean(v>5):.2f}, >10: {np.mean(v>10):.2f}")

for types, tag in ((("DDG",), "ProTherm DDG"), (("DOMAINOME_DDG",), "Domainome DDG")):
    pos = defaultdict(list)
    for x in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if x["type"] in types and (x["uniprot"], int(x["position"])) in sc:
            pos[(x["uniprot"], int(x["position"]))].append(float(x["mean"]))
    lab = {k: float(np.mean(v)) for k, v in pos.items()}
    parts = []
    for u in {u for u, _ in lab}:
        ks = [k for k in lab if k[0] == u]
        if len(ks) < 10:
            continue
        s = np.array([sc[k][0] for k in ks]); y = np.array([sc[k][1] for k in ks]); d = np.array([lab[k] for k in ks])
        if min(np.std(s), np.std(y), np.std(d)) == 0:
            continue
        rs_, ry, rd = rankdata(s), rankdata(y), rankdata(d)
        def resid(a, b):
            A = np.vstack([np.ones_like(b), b]).T
            c, *_ = np.linalg.lstsq(A, a, rcond=None)
            return a - A @ c
        parts.append(float(np.corrcoef(resid(rs_, ry), resid(rd, ry))[0, 1]))
    parts = np.array(parts)
    print(f"{tag}: n={len(parts)}  partial median {np.median(parts):+.3f}  "
          f"positive {np.sum(parts>0)}/{len(parts)} ({np.mean(parts>0):.0%})  "
          f"IQR {np.percentile(parts,25):+.3f}..{np.percentile(parts,75):+.3f}")
