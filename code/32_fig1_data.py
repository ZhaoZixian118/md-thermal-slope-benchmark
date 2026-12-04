#!/usr/bin/env python3
"""Export the per-domain ICC values used in Fig. 1 (source data)."""
import glob, os
import numpy as np

TEMPS = np.array([320., 348., 379.])
rows = []
for f in sorted(glob.glob("data/processed/domains/*.npz")):
    dom = os.path.basename(f)[:-4]
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in TEMPS], 0)
    Tc = TEMPS - TEMPS.mean()
    slope = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                      for i in range(len(reps))], 0)
    rmsf = mat[0]

    def icc(M):
        k, n = M.shape
        msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
        msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
        return (msb - msw) / msb if msb > 0 else np.nan

    rows.append((dom, len(res[0]) if False else slope.shape[1], icc(slope), icc(rmsf)))

with open("figures/fig1_icc_source.csv", "w") as fh:
    fh.write("domain\tn_residues\ticc_slope\ticc_rmsf320\n")
    for r in rows:
        fh.write(f"{r[0]}\t{r[1]}\t{r[2]:.4f}\t{r[3]:.4f}\n")
print(f"wrote figures/fig1_icc_source.csv: {len(rows)} domains")
a = np.array([[r[2], r[3]] for r in rows], float)
print(f"ICC slope median {np.nanmedian(a[:,0]):.3f}; rmsf median {np.nanmedian(a[:,1]):.3f}")
