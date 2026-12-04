#!/usr/bin/env python3
"""Recompute the temperature-growth covariates in the short-domain attribution.

The published regression used sqrt(mean RMSF@379 / mean RMSF@320) - 1 as "harmonic
growth".  Under harmonic scaling (RMSF^2 proportional to T) the mean RMSF grows as
sqrt(T), so sqrt(ratio) - 1 = (T2/T1)^(1/4) - 1 and the variable is neither the
relative growth nor an anharmonic excess.  Here we recompute three definitions on
the same 5,398 domains and repeat the standardised regression of Section 2.3:

  growth_old     sqrt(m379/m320) - 1                    (previous definition)
  growth_ratio   m379/m320 - 1                          (true relative growth)
  growth_excess  (m379/m320)/sqrt(379/320) - 1          (excess over harmonic)

Writes results/growth_definitions.tsv (per-domain values and the regression fits).
"""
import csv
import glob
import os

import numpy as np
from scipy.stats import spearmanr

icc = {r["domain"]: float(r["icc_slope_3"])
       for r in csv.DictReader(open("results/full_library_domains.tsv"), delimiter="\t")}

rows = []
for f in sorted(glob.glob("data/processed/allrmsf/*.npz")):
    dom = os.path.basename(f)[:-4]
    if dom not in icc:
        continue
    z = np.load(f)
    m320 = np.mean([z[k] * 10.0 for k in z.files if k.startswith("320_")], 0)
    m379 = np.mean([z[k] * 10.0 for k in z.files if k.startswith("379_")], 0)
    m450 = np.mean([z[k] * 10.0 for k in z.files if k.startswith("450_")], 0)
    ratio = m379.mean() / (m320.mean() + 1e-12)
    rows.append({
        "domain": dom, "n_res": len(m320), "icc": icc[dom],
        "dyn_range": float(m320.std()),
        "kappa": float(m320.std() / (m450.std() + 1e-12)),
        "growth_old": float(np.sqrt(ratio) - 1),
        "growth_ratio": float(ratio - 1),
        "growth_excess": float(ratio / np.sqrt(379.0 / 320.0) - 1),
    })

def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()

X_n = z(np.log([r["n_res"] for r in rows]))
X_d = z(np.log([r["dyn_range"] for r in rows]))
X_k = z([r["kappa"] for r in rows])
y = np.array([r["icc"] for r in rows], float)  # raw ICC, matching code/87

out = [["quantity", "value"]]
out.append(["n_domains", str(len(rows))])
for g in ("growth_old", "growth_ratio", "growth_excess"):
    X_g = z([r[g] for r in rows])
    A = np.column_stack([np.ones_like(X_n), X_n, X_d, X_g, X_k])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    rho = spearmanr([r[g] for r in rows], [r["icc"] for r in rows]).statistic
    out += [[f"{g}_coef_log_n", f"{coef[1]:.4f}"],
            [f"{g}_coef_log_dyn", f"{coef[2]:.4f}"],
            [f"{g}_coef_growth", f"{coef[3]:.4f}"],
            [f"{g}_coef_kappa", f"{coef[4]:.4f}"],
            [f"{g}_r2", f"{r2:.4f}"],
            [f"{g}_spearman_with_icc", f"{rho:+.3f}"]]
    print(f"{g:14s} coef(log n) {coef[1]:+.3f}  coef(log dyn) {coef[2]:+.3f}  "
          f"coef(growth) {coef[3]:+.3f}  R2 {r2:.4f}  rho {rho:+.3f}")

with open("results/growth_definitions.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerows(out)
print("wrote results/growth_definitions.tsv")
