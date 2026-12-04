#!/usr/bin/env python3
"""Test the closed-form relation between a two-temperature difference and its endpoints.

For Delta_i = Y_{i,K} - Y_{i,1}, with kappa = sd(Y_1)/sd(Y_K) and rho = corr(Y_1, Y_K):
    corr(Delta, Y_K) = (1 - kappa*rho) / sqrt(1 - 2*kappa*rho + kappa^2)
    corr(Delta, Y_1) = (rho - kappa)    / sqrt(1 - 2*kappa*rho + kappa^2)
This is the classical difference-score / endpoint-leverage result (Lord 1956; Oldham 1962).
"""
import glob, os
import numpy as np

rows = []
for f in sorted(glob.glob("data/processed/domains5/*.npz")):
    dom = os.path.basename(f)[:-4]
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    y1 = np.stack([z[f"320_{r}"] * 10.0 for r in reps]).mean(0)
    yk = np.stack([z[f"450_{r}"] * 10.0 for r in reps]).mean(0)
    if np.std(y1) == 0 or np.std(yk) == 0:
        continue
    kappa = np.std(y1) / np.std(yk)
    rho = np.corrcoef(y1, yk)[0, 1]
    denom = np.sqrt(1 - 2 * kappa * rho + kappa**2)
    pred_K = (1 - kappa * rho) / denom
    pred_1 = (rho - kappa) / denom
    d = yk - y1
    obs_K = np.corrcoef(d, yk)[0, 1]
    obs_1 = np.corrcoef(d, y1)[0, 1]
    rows.append((dom, kappa, rho, pred_K, obs_K, pred_1, obs_1))

a = np.array([r[1:] for r in rows], float)
print(f"domains: {len(rows)}   (320 K vs 450 K, replicate means)")
print(f"kappa = sd(320)/sd(450): median {np.median(a[:,0]):.3f}  IQR {np.percentile(a[:,0],25):.3f}..{np.percentile(a[:,0],75):.3f}")
print(f"rho(320,450)           : median {np.median(a[:,1]):.3f}")
print(f"corr(delta, 450 K): predicted median {np.median(a[:,2]):.3f}  observed median {np.median(a[:,3]):.3f}  "
      f"median abs error {np.median(np.abs(a[:,2]-a[:,3])):.3f}")
print(f"corr(delta, 320 K): predicted median {np.median(a[:,4]):.3f}  observed median {np.median(a[:,5]):.3f}  "
      f"median abs error {np.median(np.abs(a[:,4]-a[:,5])):.3f}")
print(f"fraction where |pred-obs| < 0.10 (K end): {np.mean(np.abs(a[:,2]-a[:,3])<0.10):.2f}")
print(f"fraction where |pred-obs| < 0.10 (1 end): {np.mean(np.abs(a[:,4]-a[:,5])<0.10):.2f}")
with open("results/difference_formula_check.tsv","w") as fh:
    fh.write("domain\tkappa\trho\tpred_corr_delta_450\tobs_corr_delta_450\tpred_corr_delta_320\tobs_corr_delta_320\n")
    for r in rows:
        fh.write("\t".join(f"{x:.4f}" if isinstance(x,float) else str(x) for x in r)+"\n")
print("\nwrote results/difference_formula_check.tsv")
