#!/usr/bin/env python3
"""Out-of-sample check of the difference-score identity.

Moments (kappa, rho) are estimated from replicates 0-2; the correlations they predict are
compared against correlations computed from replicates 3-4, i.e. different trajectories.
"""
import glob, os
import numpy as np

rows = []
for f in sorted(glob.glob("data/processed/domains5/*.npz")):
    dom = os.path.basename(f)[:-4]
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    if len(reps) < 5:
        continue
    def mean_T(t, sel):
        return np.stack([z[f"{t}_{r}"] * 10.0 for r in sel]).mean(0)
    tr, te = reps[:3], reps[3:]
    y1_tr, yk_tr = mean_T("320", tr), mean_T("450", tr)
    y1_te, yk_te = mean_T("320", te), mean_T("450", te)
    if min(np.std(y1_tr), np.std(yk_tr), np.std(y1_te), np.std(yk_te)) == 0:
        continue
    kappa = np.std(y1_tr) / np.std(yk_tr)
    rho = np.corrcoef(y1_tr, yk_tr)[0, 1]
    denom = np.sqrt(1 - 2 * kappa * rho + kappa**2)
    pred_K = (1 - kappa * rho) / denom
    pred_1 = (rho - kappa) / denom
    d_te = yk_te - y1_te
    obs_K = np.corrcoef(d_te, yk_te)[0, 1]
    obs_1 = np.corrcoef(d_te, y1_te)[0, 1]
    rows.append((dom, kappa, rho, pred_K, obs_K, pred_1, obs_1))

a = np.array([r[1:] for r in rows], float)
print(f"domains: {len(rows)}   moments from reps 0-2, observations from reps 3-4")
for name, i, j in (("corr(Δ, 450 K)", 2, 3), ("corr(Δ, 320 K)", 4, 5)):
    err = a[:, i] - a[:, j]
    print(f"{name}: predicted median {np.median(a[:,i]):+.3f} | observed median {np.median(a[:,j]):+.3f} | "
          f"median |err| {np.median(np.abs(err)):.3f} | 90th pct |err| {np.percentile(np.abs(err),90):.3f} | "
          f"r = {np.corrcoef(a[:,i], a[:,j])[0,1]:.3f}")
print(f"sign agreement of corr(Δ,320): {np.mean(np.sign(a[:,4])==np.sign(a[:,5])):.1%}")
print(f"which end dominates (|corr|): agreement {np.mean((np.abs(a[:,2])>np.abs(a[:,4]))==(np.abs(a[:,3])>np.abs(a[:,5]))):.1%}")
with open("results/out_of_sample_formula.tsv", "w") as fh:
    fh.write("domain\tkappa_train\trho_train\tpred_corr_delta_450\tobs_corr_delta_450_test\tpred_corr_delta_320\tobs_corr_delta_320_test\n")
    for r in rows:
        fh.write("\t".join([r[0]] + [f"{float(x):.4f}" for x in r[1:]]) + "\n")
print("\nwrote results/out_of_sample_formula.tsv")
