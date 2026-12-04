#!/usr/bin/env python3
"""Why are short domains unreliable? Attribute the length effect to measurable
properties of the trajectory rather than to length itself.

The whole-library analysis shows median slope ICC 0.121 for the shortest quartile and
0.663 for the longest. That is an empirical statement; a referee will ask what it means
mechanically. Three candidates can be computed from the rmsf arrays alone, without any
structure:

  * dynamic range   -- SD across residues of the mean RMSF at 320 K; a flat profile has
                       little for any feature to rank, so its ICC is dominated by noise;
  * harmonic growth -- sqrt(mean RMSF@379 / mean RMSF@320) - 1, how much the whole
                       domain softens with temperature;
  * kappa           -- sd(RMSF@320)/sd(RMSF@450), the difference-score dominance ratio
                       already used in the algebraic section.

If the length effect survives adjustment for these, domain length is doing something on
its own; if it does not, "short domains" is a proxy for "little signal to rank".

Outputs: results/short_domain_attribution.tsv, results/short_domain_correlations.tsv
"""
import csv, glob, os
import numpy as np
from scipy.stats import spearmanr

def icc(M):
    k, n = M.shape
    if n < 3 or k < 2:
        return np.nan
    msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / msb if msb > 0 else np.nan

rows = []
for f in sorted(glob.glob("data/processed/allrmsf/*.npz")):
    dom = os.path.basename(f)[:-4]
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    try:
        m320 = np.stack([z[f"320_{r}"] * 10.0 for r in reps], 0)
        m379 = np.stack([z[f"379_{r}"] * 10.0 for r in reps], 0)
        m450 = np.stack([z[f"450_{r}"] * 10.0 for r in reps], 0)
    except KeyError:
        continue
    n = m320.shape[1]
    if n < 10:
        continue
    T = np.array([320., 348., 379.]); Tc = T - T.mean()
    m348 = np.stack([z[f"348_{r}"] * 10.0 for r in reps], 0)
    mat = np.stack([m320, m348, m379], 0)
    sl = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                   for i in range(len(reps))], 0)
    b320 = m320.mean(0)
    rows.append({"domain": dom, "n_res": n,
                 "icc_slope": icc(sl),
                 "dyn_range": float(b320.std()),
                 "mean_rmsf": float(b320.mean()),
                 "harmonic_growth": float(np.sqrt(m379.mean() / (b320.mean() + 1e-9)) - 1),
                 "kappa": float(b320.std() / (m450.mean(0).std() + 1e-12)),
                 "rel_noise": float(sl.std(0).mean() / (abs(sl.mean(0)).mean() + 1e-12))})
rows = [r for r in rows if r["icc_slope"] == r["icc_slope"]]
print(f"domains: {len(rows)}")

vars_ = ["n_res", "dyn_range", "mean_rmsf", "harmonic_growth", "kappa", "rel_noise"]
print("\nSpearman with slope ICC:")
for v in vars_:
    x = np.array([r[v] for r in rows], float); y = np.array([r["icc_slope"] for r in rows], float)
    print(f"  {v:16s} rho {spearmanr(x, y).statistic:+.3f}")

# standardised OLS: ICC ~ log(n) + log(dynamic range) + harmonic growth + kappa
def z(v):
    v = np.asarray(v, float); return (v - v.mean()) / v.std()

X = np.column_stack([z(np.log([r["n_res"] for r in rows])),
                     z(np.log([r["dyn_range"] for r in rows])),
                     z([r["harmonic_growth"] for r in rows]),
                     z([r["kappa"] for r in rows])])
y = np.array([r["icc_slope"] for r in rows], float)
Xb = np.hstack([np.ones((len(y), 1)), X])
beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
resid = y - Xb @ beta
r2 = 1 - resid.var() / y.var()
se = np.sqrt(np.diag(np.linalg.inv(Xb.T @ Xb) * resid.var() / (len(y) - Xb.shape[1])))
names = ["intercept", "log n_res", "log dynamic range", "harmonic growth", "kappa"]
print(f"\nOLS on standardised predictors, R^2 = {r2:.3f}")
for nm, b, s_ in zip(names, beta, se):
    print(f"  {nm:20s} coef {b:+.4f}  se {s_:.4f}  t {b/s_:+.1f}")

# does the length effect survive adjustment? compare ICC by length quartile within
# strata of dynamic range
q_n = np.percentile([r["n_res"] for r in rows], [25, 75])
q_d = np.percentile([r["dyn_range"] for r in rows], [33, 67])
out = []
for lo_d, hi_d, lab_d in ((-1, q_d[0], "narrow range"), (q_d[0], q_d[1], "mid range"), (q_d[1], 1e9, "wide range")):
    for lo_n, hi_n, lab_n in ((-1, q_n[0], "short"), (q_n[1], 1e9, "long")):
        sel = [r for r in rows if lo_d < r["dyn_range"] <= hi_d and lo_n < r["n_res"] <= hi_n]
        if len(sel) < 20:
            continue
        v = np.array([r["icc_slope"] for r in sel])
        out.append((lab_d, lab_n, len(sel), round(float(np.median(v)), 3)))
        print(f"  {lab_d:13s} {lab_n:6s} n={len(sel):5d}  median ICC {np.median(v):.3f}")

with open("results/short_domain_attribution.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["statistic", "value"])
    w.writerow(["n_domains", len(rows)])
    w.writerow(["ols_r2", round(float(r2), 4)])
    for nm, b, s_ in zip(names, beta, se):
        w.writerow([f"coef_{nm}", round(float(b), 4)])
        w.writerow([f"se_{nm}", round(float(s_), 4)])
with open("results/short_domain_correlations.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["stratifier", "length_class", "n_domains", "median_icc"])
    w.writerows(out)
print("\nwrote results/short_domain_attribution.tsv, results/short_domain_correlations.tsv")
