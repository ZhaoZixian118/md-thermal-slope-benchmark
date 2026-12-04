#!/usr/bin/env python3
"""Task B: split slope (un)reliability into whole-track drift and local noise.

The published slope ICC (median 0.444 over the 157 retained domains) is a one-way
random-effects ICC(1,5).  It treats the five replicate trajectories as exchangeable
and puts the replicate main effect (a whole-track additive shift of every residue's
slope in that replicate) into the error term.  For a within-domain rank score, an
additive track shift does not change ranks, so ICC(1,5) understates the reliability
that matters for the AUROC.

We report, per domain:

  ICC(1,5)            one-way random effects, the published definition
  ICC(C,5)            two-way consistency, Shrout & Fleiss (1979) ICC(3,1) form:
                      (MSB - MSE) / MSB, i.e. ICC(C,1) Spearman-Brown to k=5
  ICC(C,1)            (MSB - MSE) / (MSB + (k-1) MSE)
  ICC(1,5)_centered   one-way ICC after subtracting each replicate's mean
                      (the numerical check that centring reproduces ICC(C,5))
  ICC(1,5)_track_z    one-way ICC after z-scoring each replicate track across
                      residues (removes additive AND multiplicative track effects)
  ICC(C,5)_track_z    two-way consistency ICC after the same per-track z-scoring
  ICC(1,5)_track_rank one-way ICC after ranking residues within each track
                      (invariant to any monotone track transformation)
  ICC(C,5)_track_rank two-way consistency ICC after the same per-track ranking
  track_sd_cv         SD(track SDs) / mean(track SD), the multiplicative spread
                      of the five replicate tracks
  f_col               SS_replicate / SS_within, the share of within-residue
                      variance that is a pure replicate main effect
  drift_ratio         SD(replicate means) / SD(residue means)
  deficit_recovered   (ICC(C,5) - ICC(1,5)) / (1 - ICC(1,5))

For reference the same quantities are computed for RMSF@320 K.

Outputs
    results/icc_two_way.tsv
    results/icc_two_way_summary.tsv
    results/FIX_icc_twoway.md

Run with: python3 -I code/96_icc_twoway.py
"""
import os
import sys
import csv
import importlib.util
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)

_spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

TEMPS = np.array([320.0, 348.0, 379.0])
TC = TEMPS - TEMPS.mean()

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
rows_all = defaultdict(list)
rows_elig = defaultdict(list)
uniprot = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    d = r["domain"]
    if d not in KEEP:
        continue
    rows_all[d].append(r)
    uniprot[d] = r["uniprot"]
    if r["uniprot_pos"] != "NA":
        rows_elig[d].append(r)
print(f"domains: {len(rows_elig)}; eligible residues: {sum(len(v) for v in rows_elig.values())}")


def icc_oneway(x):
    """One-way random-effects ICC(1,k); x is (n_targets, k_raters)."""
    n, k = x.shape
    grand = x.mean()
    row = x.mean(1)
    ssb = k * ((row - grand) ** 2).sum()
    ssw = ((x - row[:, None]) ** 2).sum()
    msb = ssb / (n - 1)
    msw = ssw / (n * (k - 1))
    return (msb - msw) / msb, msb, msw, ssb, ssw


def icc_twoway(x):
    """Two-way consistency ICC(C,k) and ICC(C,1); x is (n_targets, k_raters)."""
    n, k = x.shape
    grand = x.mean()
    row = x.mean(1)
    col = x.mean(0)
    ssb = k * ((row - grand) ** 2).sum()
    ss_col = n * ((col - grand) ** 2).sum()
    ss_within = ((x - row[:, None]) ** 2).sum()
    ss_err = max(ss_within - ss_col, 0.0)
    msb = ssb / (n - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    icc_c5 = (msb - mse) / msb
    icc_c1 = (msb - mse) / (msb + (k - 1) * mse)
    return dict(icc_c5=icc_c5, icc_c1=icc_c1, msb=msb, mse=mse,
                ssb=ssb, ss_col=ss_col, ss_within=ss_within, ss_err=ss_err,
                col=col, row=row, grand=grand)


out = []
n_ss_err_clipped = 0
for d in sorted(rows_all):
    rs = sorted(rows_all[d], key=lambda r: int(r["res_index"]))
    idx = [int(r["res_index"]) for r in rs]
    z = np.load(f"data/processed/domains/{d}.npz")
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0)
                    for t in TEMPS], 0)[:, :, idx]           # (3,5,n)
    # per-replicate OLS slopes, exactly code/_features.build
    slope_rep = np.stack([(TC[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (TC ** 2).sum()
                          for i in range(5)], 0)             # (5,n)
    x = slope_rep.T                                          # (n,5)

    one = icc_oneway(x)
    two = icc_twoway(x)
    col = two["col"]
    centered = x - col[None, :] + two["grand"]
    one_cent = icc_oneway(centered)[0]
    if two["ss_within"] < two["ss_col"] - 1e-9:
        n_ss_err_clipped += 1

    # per-track standardisation (z-score each replicate across residues)
    cmean = x.mean(0)
    csd = x.std(0, ddof=1)
    csd_safe = np.where(csd > 0, csd, 1.0)
    xz = (x - cmean) / csd_safe
    one_z = icc_oneway(xz)[0]
    two_z = icc_twoway(xz)

    # per-track rank (invariant to monotone track transformations)
    xrk = np.apply_along_axis(F.rp, 0, x)
    one_rk = icc_oneway(xrk)[0]
    two_rk = icc_twoway(xrk)

    xr = mat[0].T                                            # RMSF@320 (n,5)
    one_r = icc_oneway(xr)[0]
    two_r = icc_twoway(xr)["icc_c5"]

    fcol = two["ss_col"] / two["ss_within"] if two["ss_within"] > 0 else np.nan
    delta = two["icc_c5"] - one[0]
    deficit = (two["icc_c5"] - one[0]) / (1.0 - one[0]) if one[0] < 1 else np.nan
    sd_col = float(np.std(col, ddof=1))
    sd_row = float(np.std(two["row"], ddof=1))
    drift = sd_col / sd_row if sd_row > 0 else np.nan
    track_sd_cv = float(np.std(csd, ddof=1) / np.mean(csd)) if np.mean(csd) > 0 else np.nan

    out.append(dict(
        domain=d, uniprot=uniprot[d],
        n_residues_eligible=len(rows_elig[d]), n_residues_all=len(rs),
        length=len(rs),
        icc1_5=float(one[0]), icc_c5=float(two["icc_c5"]), icc_c1=float(two["icc_c1"]),
        icc1_5_centered=float(one_cent), delta_c5_minus_c1=float(delta),
        icc1_5_track_z=float(one_z), icc_c5_track_z=float(two_z["icc_c5"]),
        icc1_5_track_rank=float(one_rk), icc_c5_track_rank=float(two_rk["icc_c5"]),
        track_sd_cv=float(track_sd_cv),
        fcol=float(fcol), deficit_recovered=float(deficit), drift_ratio=float(drift),
        rmsf_icc1_5=float(one_r), rmsf_icc_c5=float(two_r),
        msb=float(two["msb"]), mse=float(two["mse"]),
        mean_slope=float(x.mean()), sd_replicate_means=sd_col, sd_residue_means=sd_row,
    ))

print(f"computed {len(out)} domains")
# sanity: published one-way median
med1 = float(np.median([r["icc1_5"] for r in out]))
print(f"median ICC(1,5) = {med1:.6f}  (published 0.444)")
assert abs(med1 - 0.4440) < 5e-4
print(f"median ICC(C,5) = {np.median([r['icc_c5'] for r in out]):.6f}")
print(f"median delta    = {np.median([r['delta_c5_minus_c1'] for r in out]):.6f}")
print(f"all delta > 0?  = {all(r['delta_c5_minus_c1'] > 0 for r in out)}")
print(f"max |centered ICC(1,5) - ICC(C,5)| = {max(abs(r['icc1_5_centered']-r['icc_c5']) for r in out):.6f}")
print(f"median ICC(1,5) after per-track z = {np.median([r['icc1_5_track_z'] for r in out]):.6f}")
print(f"median ICC(C,5) after per-track z = {np.median([r['icc_c5_track_z'] for r in out]):.6f}")
print(f"median ICC(1,5) after per-track rank = {np.median([r['icc1_5_track_rank'] for r in out]):.6f}")
print(f"median ICC(C,5) after per-track rank = {np.median([r['icc_c5_track_rank'] for r in out]):.6f}")
print(f"median |track-z one-way - raw ICC(C,5)| = {np.median([abs(r['icc1_5_track_z']-r['icc_c5']) for r in out]):.6f}")
print(f"ss error clipped (ss_within < ss_col): {n_ss_err_clipped}")
assert n_ss_err_clipped == 0
assert 0.63 < np.median([r['icc_c5_track_z'] for r in out]) < 0.70


def q(v):
    v = np.asarray(v, float)
    return dict(n=len(v), median=float(np.median(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


S = {
    "icc1_5": q([r["icc1_5"] for r in out]),
    "icc_c5": q([r["icc_c5"] for r in out]),
    "icc_c1": q([r["icc_c1"] for r in out]),
    "icc1_5_centered": q([r["icc1_5_centered"] for r in out]),
    "icc1_5_track_z": q([r["icc1_5_track_z"] for r in out]),
    "icc_c5_track_z": q([r["icc_c5_track_z"] for r in out]),
    "icc1_5_track_rank": q([r["icc1_5_track_rank"] for r in out]),
    "icc_c5_track_rank": q([r["icc_c5_track_rank"] for r in out]),
    "track_sd_cv": q([r["track_sd_cv"] for r in out]),
    "delta": q([r["delta_c5_minus_c1"] for r in out]),
    "fcol": q([r["fcol"] for r in out]),
    "deficit_recovered": q([r["deficit_recovered"] for r in out]),
    "residual_local_share": q([1.0 - r["deficit_recovered"] for r in out]),
    "drift_ratio": q([r["drift_ratio"] for r in out]),
    "rmsf_icc1_5": q([r["rmsf_icc1_5"] for r in out]),
    "rmsf_icc_c5": q([r["rmsf_icc_c5"] for r in out]),
}
S["n_delta_positive"] = int(sum(r["delta_c5_minus_c1"] > 0 for r in out))
S["n_icc1_negative"] = int(sum(r["icc1_5"] < 0 for r in out))
S["n_icc_c5_negative"] = int(sum(r["icc_c5"] < 0 for r in out))
S["n_track_z_negative"] = int(sum(r["icc_c5_track_z"] < 0 for r in out))
S["n_ss_err_clipped"] = int(n_ss_err_clipped)
S["max_abs_centered_minus_c5"] = float(max(abs(r["icc1_5_centered"] - r["icc_c5"]) for r in out))
S["median_abs_centered_minus_c5"] = float(np.median([abs(r["icc1_5_centered"] - r["icc_c5"]) for r in out]))
S["median_abs_track_z_oneway_minus_c5"] = float(np.median(
    [abs(r["icc1_5_track_z"] - r["icc_c5"]) for r in out]))

# length tertiles
lengths = np.array([r["length"] for r in out], float)
cuts = np.percentile(lengths, [100 / 3, 200 / 3])
tert = []
for lo, hi, label in [(-np.inf, cuts[0], "T1_short"), (cuts[0], cuts[1], "T2_mid"), (cuts[1], np.inf, "T3_long")]:
    rr = [r for r in out if lo < r["length"] <= hi]
    tert.append(dict(label=label, cut_lo=lo, cut_hi=hi, n=len(rr),
                     median_length=float(np.median([r["length"] for r in rr])),
                     icc1_5=float(np.median([r["icc1_5"] for r in rr])),
                     icc_c5=float(np.median([r["icc_c5"] for r in rr])),
                     icc_c1=float(np.median([r["icc_c1"] for r in rr])),
                     delta=float(np.median([r["delta_c5_minus_c1"] for r in rr])),
                     fcol=float(np.median([r["fcol"] for r in rr])),
                     deficit=float(np.median([r["deficit_recovered"] for r in rr]))))
    print(f"{label}: n={len(rr)} median_len={np.median([r['length'] for r in rr]):.0f} "
          f"ICC1={tert[-1]['icc1_5']:+.3f} ICC_C5={tert[-1]['icc_c5']:+.3f} "
          f"delta={tert[-1]['delta']:+.3f} fcol={tert[-1]['fcol']:.3f}")

# write per-domain TSV
cols = ["domain", "uniprot", "n_residues_eligible", "n_residues_all", "length",
        "icc1_5", "icc_c5", "icc_c1", "icc1_5_centered", "delta_c5_minus_c1",
        "icc1_5_track_z", "icc_c5_track_z", "icc1_5_track_rank", "icc_c5_track_rank",
        "track_sd_cv", "fcol", "deficit_recovered", "drift_ratio",
        "rmsf_icc1_5", "rmsf_icc_c5",
        "msb", "mse", "mean_slope", "sd_replicate_means", "sd_residue_means"]
with open("results/icc_two_way.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
    w.writeheader()
    for r in out:
        w.writerow({k: (f"{v:.8f}" if isinstance(v, float) else v) for k, v in r.items()})
print("wrote results/icc_two_way.tsv")

# summary TSV: one row per statistic; length tertiles appended
with open("results/icc_two_way_summary.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["statistic", "n", "median", "q1", "q3", "mean", "min", "max"])
    for k, v in S.items():
        if isinstance(v, dict):
            w.writerow([k, v["n"], f"{v['median']:.6f}", f"{v['q1']:.6f}", f"{v['q3']:.6f}",
                        f"{v['mean']:.6f}", f"{v['min']:.6f}", f"{v['max']:.6f}"])
        else:
            w.writerow([k, v, "", "", "", "", "", ""])
    for t in tert:
        w.writerow([f"length_{t['label']}_icc1_5", t["n"], f"{t['icc1_5']:.6f}", "", "", "", "", ""])
        w.writerow([f"length_{t['label']}_icc_c5", t["n"], f"{t['icc_c5']:.6f}", "", "", "", "", ""])
        w.writerow([f"length_{t['label']}_delta", t["n"], f"{t['delta']:.6f}", "", "", "", "", ""])
        w.writerow([f"length_{t['label']}_fcol", t["n"], f"{t['fcol']:.6f}", "", "", "", "", ""])
print("wrote results/icc_two_way_summary.tsv")

# machine-readable
import pickle
pickle.dump({"summary": S, "tertiles": tert, "cuts": cuts.tolist()},
            open("results/icc_two_way_summary.pkl", "wb"))
print("wrote results/icc_two_way_summary.pkl")
