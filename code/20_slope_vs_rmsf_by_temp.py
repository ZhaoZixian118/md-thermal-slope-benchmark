#!/usr/bin/env python3
"""Is the thermal slope just 'RMSF at a higher temperature'?

Within each domain: Spearman between the per-residue slope (fit over a span) and the
per-residue mean RMSF at each individual temperature.
"""
import glob, os
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

SPANS = {"320-379": [320, 348, 379], "320-450": [320, 348, 379, 413, 450]}
TEMPS = [320, 348, 379, 413, 450]


def load(npz):
    z = np.load(npz)
    temps = sorted({int(k.split("_")[0]) for k in z.files})
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith(f"{temps[0]}_")})
    return np.array(temps), {t: np.stack([z[f"{t}_{r}"] * 10.0 for r in reps]).mean(0) for t in temps}


def slope(matmean, temps):
    y = np.stack([matmean[t] for t in temps])
    Tc = np.array(temps, float) - np.mean(temps)
    return (Tc[:, None] * (y - y.mean(0))).sum(0) / (Tc ** 2).sum()


import csv as _csv0
KEEP = {r["domain"] for r in _csv0.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
res = defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob("data/processed/domains5/*.npz")):
    if os.path.basename(f)[:-4] not in KEEP:
        continue
    temps, mean_by_T = load(f)
    if len(temps) < 5:
        continue
    for sname, ts in SPANS.items():
        s = slope(mean_by_T, ts)
        for t in TEMPS:
            if np.std(s) == 0 or np.std(mean_by_T[t]) == 0:
                continue
            res[sname][t].append(spearmanr(s, mean_by_T[t]).statistic)

import csv as _csv
with open("figures/fig2_slope_vs_rmsf_source.csv", "w", newline="") as _fh:
    _w = _csv.writer(_fh)
    _w.writerow(["slope_span", "temperature", "n_domains", "median_spearman", "q25", "q75"])
    for _s in SPANS:
        for _t in TEMPS:
            _v = np.array(res[_s][_t])
            if len(_v):
                _w.writerow([_s, _t, len(_v), f"{np.median(_v):.4f}",
                             f"{np.percentile(_v,25):.4f}", f"{np.percentile(_v,75):.4f}"])
print("wrote figures/fig2_slope_vs_rmsf_source.csv")

print(f"domains: {len(res['320-450'][320])}")
for sname in SPANS:
    print(f"\nslope fitted over {sname}: within-domain Spearman vs RMSF at each T")
    for t in TEMPS:
        v = np.array(res[sname][t])
        if len(v):
            print(f"   T={t}: median {np.median(v):.3f}  IQR {np.percentile(v,25):.3f}..{np.percentile(v,75):.3f}")
