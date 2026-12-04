#!/usr/bin/env python3
"""Same-subset comparison: slope vs RMSF379 vs DDG, partial correlation, and R^2.

Addresses the non-additivity of medians taken on different protein subsets.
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
r2_by_dom = []
for u, rs in byp.items():
    s = np.array([float(x["slope"]) for x in rs])
    y = np.array([float(x["rmsf379"]) for x in rs])
    for i, x in enumerate(rs):
        sc[(u, int(x["uniprot_pos"]))] = {"slope": s[i], "rmsf379": y[i]}
    if len(s) > 5 and np.std(y) > 0:
        A = np.vstack([np.ones_like(y), y]).T
        coef, res, *_ = np.linalg.lstsq(A, s, rcond=None)
        ss_res = float(((s - A @ coef) ** 2).sum())
        ss_tot = float(((s - s.mean()) ** 2).sum())
        r2_by_dom.append(1 - ss_res / ss_tot)

r2 = np.array(r2_by_dom)
print(f"R^2(slope ~ RMSF@379) per domain: median {np.median(r2):.3f}, "
      f"IQR {np.percentile(r2,25):.3f}..{np.percentile(r2,75):.3f}, n={len(r2)}")

_OUT = open("results/partial_correlations.tsv", "w")
_OUT.write("pool\tn_proteins\trho_slope\trho_rmsf379\tpartial_rho\tpartial_q25\tpartial_q75\n")

for types, tag in ((("DDG",), "ProTherm DDG"), (("DOMAINOME_DDG",), "Domainome DDG")):
    pos = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] in types and (r["uniprot"], int(r["position"])) in sc:
            pos[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
    lab = {k: float(np.mean(v)) for k, v in pos.items()}
    print(f"\n=== {tag}: {len(lab)} positions ===")
    per = defaultdict(dict)
    for u in {u for u, _ in lab}:
        ks = [k for k in lab if k[0] == u]
        if len(ks) < 10:
            continue
        s = np.array([sc[k]["slope"] for k in ks])
        y = np.array([sc[k]["rmsf379"] for k in ks])
        d = np.array([lab[k] for k in ks])
        if min(np.std(s), np.std(y), np.std(d)) == 0:
            continue
        rs_, ry, rd = rankdata(s), rankdata(y), rankdata(d)
        per[u]["rho_slope"] = spearmanr(s, d).statistic
        per[u]["rho_rmsf379"] = spearmanr(y, d).statistic
        # partial Spearman: correlation of residuals of ranks after regressing out the third rank
        def resid(a, b):
            A = np.vstack([np.ones_like(b), b]).T
            c, *_ = np.linalg.lstsq(A, a, rcond=None)
            return a - A @ c
        e_s, e_d = resid(rs_, ry), resid(rd, ry)
        per[u]["partial"] = float(np.corrcoef(e_s, e_d)[0, 1])
    uu = sorted(per)
    for f in ("rho_slope", "rho_rmsf379", "partial"):
        v = np.array([per[u][f] for u in uu])
        print(f"  {f:12s} median {np.median(v):+.3f}  IQR {np.percentile(v,25):+.3f}..{np.percentile(v,75):+.3f}  "
              f"frac<0 {np.mean(v<0):.2f}  n={len(v)}")
    _OUT.write(f"{tag}\t{len(uu)}\t{np.median([per[u]['rho_slope'] for u in uu]):.3f}\t"
               f"{np.median([per[u]['rho_rmsf379'] for u in uu]):.3f}\t"
               f"{np.median([per[u]['partial'] for u in uu]):.3f}\t"
               f"{np.percentile([per[u]['partial'] for u in uu],25):.3f}\t"
               f"{np.percentile([per[u]['partial'] for u in uu],75):.3f}\n")
_OUT.close()
print('wrote results/partial_correlations.tsv')
