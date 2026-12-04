#!/usr/bin/env python3
"""Whole-library behaviour: does the reliability collapse hold across all 5,398
mdCATH domains, and how does it vary with CATH class and domain length?

Report the distribution, not one median.
The mdCATH paper itself reports that mainly-alpha domains soften earlier on heating
than mainly-beta ones, so a class-stratified view is the physically motivated cut.

Per domain (rmsf only, 5 temperatures x 5 replicates, no structures needed):
   icc_slope_3   ICC of the per-residue OLS slope over 320/348/379 K
   icc_slope_5   same over all five temperatures
   icc_rmsf320   ICC of RMSF at 320 K
   kappa         sd(RMSF@320) / sd(RMSF@450) across residues (difference-score dominance)
   rg_slope      slope of the domain's mean RMSF against temperature, in A/K
   n_res         residues

Also written: the per-domain table, so any cut can be re-derived later.

Outputs: results/full_library_domains.tsv, results/full_library_summary.tsv
"""
import csv, glob, os, sys
import numpy as np
from collections import defaultdict

T3 = np.array([320., 348., 379.])
T5 = np.array([320., 348., 379., 413., 450.])
T3c = T3 - T3.mean(); T5c = T5 - T5.mean()

CATH = {}
for line in open("data/raw/cath-domain-list-v4_2_0.txt"):
    if line.startswith("#"):
        continue
    p = line.split()
    if len(p) < 5:
        continue
    CATH[p[0]] = int(p[1])
CLASS_NAME = {1: "mainly alpha", 2: "mainly beta", 3: "alpha/beta", 4: "few secondary structure"}


def _sp(a, b):
    from scipy.stats import spearmanr
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return spearmanr(a, b).statistic


def icc(M):
    """M: (k replicates, n residues).  Same estimator as the main analysis (unclipped)."""
    k, n = M.shape
    if n < 3 or k < 2:
        return np.nan
    msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / msb if msb > 0 else np.nan


def slope_paths(mat, Tc):
    k = mat.shape[1]
    return np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                     for i in range(k)], 0)


rows = []
files = sorted(glob.glob("data/processed/allrmsf/*.npz"))
print(f"{len(files)} domain files available")
for f in files:
    dom = os.path.basename(f)[:-4]
    z = np.load(f)
    try:
        reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
        m3 = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in T3], 0)
        m5 = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in T5], 0)
    except KeyError:
        continue
    sl5 = slope_paths(m5, T5c).mean(0)
    sl3 = slope_paths(m3, T3c).mean(0)
    n = m3.shape[-1]
    if n < 5:
        continue
    r320 = m3[0]
    r450 = m5[4]
    rows.append({
        "domain": dom, "cath_class": CATH.get(dom, 0), "n_res": n,
        "icc_slope_3": round(icc(slope_paths(m3, T3c)), 4),
        "icc_slope_5": round(icc(slope_paths(m5, T5c)), 4),
        "icc_rmsf320": round(icc(r320), 4),
        "kappa": round(float(r320.mean(0).std() / (r450.mean(0).std() + 1e-12)), 4),
        "mean_rmsf320": round(float(r320.mean()), 4),
        "rg_slope": round(float(np.polyfit(T5, m5.mean(axis=(1, 2)), 1)[0]), 5),
        # cost side of the span trade-off: what the five-point slope is actually measuring
        "corr_slope5_rmsf450": round(float(_sp(sl5, m5[4].mean(0))), 4),
        "corr_slope5_rmsf320": round(float(_sp(sl5, m3[0].mean(0))), 4),
        "corr_slope3_rmsf379": round(float(_sp(sl3, m3[2].mean(0))), 4),
        "corr_slope3_rmsf320": round(float(_sp(sl3, m3[0].mean(0))), 4),
    })

print(f"computed {len(rows)} domains")
with open("results/full_library_domains.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)


def summarize(key, groups):
    out = []
    for gname, sel in groups:
        sub = [r for r in rows if sel(r)]
        if len(sub) < 5:
            continue
        v3 = np.array([r["icc_slope_3"] for r in sub], float)
        v5 = np.array([r["icc_slope_5"] for r in sub], float)
        vr = np.array([r["icc_rmsf320"] for r in sub], float)
        out.append((key, gname, len(sub),
                    round(float(np.nanmedian(v3)), 3), round(float(np.nanpercentile(v3, 25)), 3),
                    round(float(np.nanpercentile(v3, 75)), 3),
                    round(float(np.nanmedian(v5)), 3),
                    round(float(np.nanmedian(vr)), 3),
                    round(float((v3 < 0).mean()), 3),
                    round(float((v3 >= 0.8).mean()), 3),
                    round(float(np.nanmedian([r["kappa"] for r in sub])), 3)))
    return out


summary = []
summary += summarize("all", [("all domains", lambda r: True)])
summary += summarize("cath_class",
                     [(f"{c} {CLASS_NAME[c]}", (lambda cc: (lambda r: r["cath_class"] == cc))(c)) for c in (1, 2, 3, 4)])
lens = np.array([r["n_res"] for r in rows])
q = np.percentile(lens, [25, 50, 75])
summary += summarize("length", [
    (f"<= {q[0]:.0f} res", lambda r: r["n_res"] <= q[0]),
    (f"{q[0]:.0f}-{q[1]:.0f} res", lambda r: q[0] < r["n_res"] <= q[1]),
    (f"{q[1]:.0f}-{q[2]:.0f} res", lambda r: q[1] < r["n_res"] <= q[2]),
    (f"> {q[2]:.0f} res", lambda r: r["n_res"] > q[2]),
])
summary += summarize("class_x_length", [
    (f"class {c}, {'long' if hi else 'short'}",
     (lambda cc, h: (lambda r: r["cath_class"] == cc and (r["n_res"] > q[1]) == h))(c, hi))
    for c in (1, 2, 3) for hi in (False, True)])

with open("results/full_library_summary.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["stratifier", "group", "n_domains", "median_icc_slope_3", "q25", "q75",
                "median_icc_slope_5", "median_icc_rmsf320", "frac_icc_slope_lt0", "frac_icc_slope_ge0.8",
                "median_kappa"])
    w.writerows(summary)
print("\n".join("\t".join(str(x) for x in s) for s in summary))
print("\nwrote results/full_library_domains.tsv, results/full_library_summary.tsv")
