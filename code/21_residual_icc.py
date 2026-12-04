#!/usr/bin/env python3
"""Is the part of the thermal slope left after removing RMSF(379 K) reproducible at all?

For each domain: fit slope ~ a + b*RMSF379 on the replicate means, take b, and form
per-replicate residuals (each replicate centred). Then ICC across the 5 replicates.
  ICC(residual) ~ 0  -> the leftover is noise            (interpretation B)
  ICC(residual) > 0  -> a reproducible component exists  (interpretation A)
"""
import glob, os
import numpy as np

TEMPS = np.array([320., 348., 379.])
icc_res, icc_slope, icc_rmsf = [], [], []

for f in sorted(glob.glob("data/processed/domains/*.npz")):
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in TEMPS], 0)
    Tc = TEMPS - TEMPS.mean()
    slopes = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                       for i in range(len(reps))], 0)          # rep x res
    r379 = mat[2]                                              # rep x res
    m_s, m_r = slopes.mean(0), r379.mean(0)
    if np.std(m_r) == 0:
        continue
    b = np.polyfit(m_r, m_s, 1)[0]
    resid = slopes - b * r379
    # centre each replicate only (removes replicate-level offset, keeps residue-level pattern)
    resid = resid - resid.mean(1, keepdims=True)

    def anova_icc(M):
        k, n = M.shape
        msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
        msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
        return (msb - msw) / msb if msb > 0 else np.nan

    icc_res.append(anova_icc(resid))
    icc_slope.append(anova_icc(slopes))
    icc_rmsf.append(anova_icc(r379))

for name, v in (("slope", icc_slope), ("RMSF@379", icc_rmsf), ("residual after RMSF@379", icc_res)):
    v = np.array(v); v = v[~np.isnan(v)]
    print(f"{name:26s} ICC(mean of 5) median {np.median(v):+.3f} "
          f"IQR {np.percentile(v,25):+.3f}..{np.percentile(v,75):+.3f} "
          f"frac<=0 {np.mean(v <= 0):.2f}  n={len(v)}")
