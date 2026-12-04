#!/usr/bin/env python3
"""Does the arbitrary replicate pairing across temperatures drive the reliability result?

mdCATH's five replicates are independent trajectories at each temperature, so pairing
replicate r at 320 K with replicate r at 348/379 K is a labelling convention, not a
physical link.  The replicate-mean slope is invariant to that convention by linearity;
the quantities that are not invariant are the per-replicate slopes b_r, hence SD(b_r),
the t statistic, the sign-consistency filter and the one-way ICC.

This script quantifies the dependence: for each of the 157 retained domains it computes
the one-way ICC of the per-replicate slopes and the fraction of sign-stable residues
under the shipped pairing and under N random permutations of the 348 K and 379 K
replicate order.

Writes results/pairing_permutation.tsv
"""
import csv
import glob
import os

import numpy as np

rng = np.random.default_rng(20261127)
B = 20
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                            delimiter="\t") if float(r["identity_fixed"]) >= 0.90}
T = np.array([320.0, 348.0, 379.0])
Tc = T - T.mean()


def icc(M):
    k, n = M.shape
    msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / msb if msb > 0 else np.nan


def slopes(m320, m348, m379):
    mat = np.stack([m320, m348, m379], 0)               # (3, rep, res)
    return (Tc[:, None, None] * (mat - mat.mean(0))).sum(0) / (Tc ** 2).sum()


def load(f):
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    return [np.stack([z[f"{t}_{r}"] * 10.0 for r in reps], 0) for t in (320, 348, 379)]


base_icc, base_stable, base_sd = [], [], []
perm_icc, perm_stable, perm_sd = [], [], []
for f in sorted(glob.glob("data/processed/domains5/*.npz")):
    dom = os.path.basename(f)[:-4]
    if dom not in KEEP:
        continue
    m320, m348, m379 = load(f)
    b = slopes(m320, m348, m379)
    base_icc.append(icc(b))
    base_stable.append(float(np.mean((b.min(0) > 0) | (b.max(0) < 0))))
    base_sd.append(float(np.median(b.std(0) / (np.abs(b.mean(0)) + 1e-9))))
    ic, st, sd = [], [], []
    for _ in range(B):
        p348 = rng.permutation(m348.shape[0])
        p379 = rng.permutation(m379.shape[0])
        bb = slopes(m320, m348[p348], m379[p379])
        ic.append(icc(bb))
        st.append(float(np.mean((bb.min(0) > 0) | (bb.max(0) < 0))))
        sd.append(float(np.median(bb.std(0) / (np.abs(bb.mean(0)) + 1e-9))))
    perm_icc.append(ic); perm_stable.append(st); perm_sd.append(sd)

base_icc = np.array(base_icc); perm_icc = np.array(perm_icc)
base_stable = np.array(base_stable); perm_stable = np.array(perm_stable)
perm_dom_med_icc = np.median(perm_icc, 0)  # per-permutation median over domains

print(f"domains: {len(base_icc)}   permutations: {B}")
print(f"median ICC, shipped pairing      {np.median(base_icc):.4f}")
print(f"median ICC, permuted (mean±sd)   {np.median(perm_dom_med_icc):.4f} ± {perm_dom_med_icc.std():.4f}")
print(f"change per permutation (max)     {np.abs(perm_dom_med_icc - np.median(base_icc)).max():.4f}")
print(f"sign-stable fraction, shipped    {base_stable.mean():.4f}")
print(f"sign-stable fraction, permuted   {perm_stable.mean():.4f} ± {perm_stable.mean(0).std():.4f}")
print(f"relative SD(b_r), shipped        {np.median(base_sd):.3f}")
print(f"relative SD(b_r), permuted       {np.median(perm_sd):.3f} ± {np.median(perm_sd,0).std():.3f}")

with open("results/pairing_permutation.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["quantity", "value"])
    w.writerow(["n_domains", len(base_icc)])
    w.writerow(["n_permutations", B])
    w.writerow(["median_icc_shipped", f"{np.median(base_icc):.4f}"])
    w.writerow(["median_icc_permuted_mean", f"{np.median(perm_dom_med_icc):.4f}"])
    w.writerow(["median_icc_permuted_sd", f"{perm_dom_med_icc.std():.4f}"])
    w.writerow(["median_icc_max_abs_change", f"{np.abs(perm_dom_med_icc - np.median(base_icc)).max():.4f}"])
    w.writerow(["sign_stable_shipped", f"{base_stable.mean():.4f}"])
    w.writerow(["sign_stable_permuted_mean", f"{perm_stable.mean():.4f}"])
    w.writerow(["sign_stable_permuted_sd", f"{perm_stable.mean(0).std():.4f}"])
    w.writerow(["rel_sd_shipped", f"{np.median(base_sd):.3f}"])
    w.writerow(["rel_sd_permuted_mean", f"{np.median(perm_sd):.3f}"])
print("wrote results/pairing_permutation.tsv")
