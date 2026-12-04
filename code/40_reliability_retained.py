#!/usr/bin/env python3
"""R1/R3 recomputed on the retained domains (alignment identity >= 0.90)."""
import csv, glob, os
import numpy as np

KEEP = set()
for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t"):
    if float(r["identity_fixed"]) >= 0.90:
        KEEP.add(r["domain"])
print(f"retained domains: {len(KEEP)} / 185")

TEMPS3 = np.array([320., 348., 379.])
def load(f):
    z = np.load(f)
    temps = sorted({int(k.split("_")[0]) for k in z.files})
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith(f"{temps[0]}_")})
    mat = np.stack([np.stack([z[f"{t}_{r}"] * 10.0 for r in reps], 0) for t in temps], 0)
    return np.array(temps, float), mat

def slopes_over(mat, temps, available):
    idx = [int(np.where(available == t)[0][0]) for t in temps]
    sub = mat[idx]
    Tc = np.array(temps, float) - np.mean(temps)
    return (Tc[:, None, None] * (sub - sub.mean(0))).sum(0) / (Tc ** 2).sum()

def icc_k(M, k=None):
    kk, n = M.shape
    msb = kk * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(0)) ** 2).sum() / (n * (kk - 1))
    s2b, s2w = (msb - msw) / kk, msw
    k = kk if k is None else k
    return s2b / (s2b + s2w / k), s2b / (s2b + s2w)

icc5_s, icc5_r, rho_s, rho_r = [], [], [], []
_per_domain = []
for f in sorted(glob.glob("data/processed/domains/*.npz")):
    dom = os.path.basename(f)[:-4]
    if dom not in KEEP: continue
    T, mat = load(f)
    sl = slopes_over(mat, [320, 348, 379], T)
    r320 = mat[0]
    a, rho = icc_k(sl); b, rhor = icc_k(r320)
    icc5_s.append(a); rho_s.append(rho)
    icc5_r.append(b); rho_r.append(rhor)
    _per_domain.append((dom, len(mat[0]), a, b))

a = np.array(icc5_s); b = np.array(icc5_r)
print(f"ICC (5 reps)   slope: median {np.median(a):.3f}  IQR {np.percentile(a,25):.3f}..{np.percentile(a,75):.3f}  "
      f"<0.5 {(a<0.5).sum()}/{len(a)}  >=0.8 {(a>=0.8).sum()}/{len(a)}  <0 {(a<0).sum()}")
print(f"ICC (5 reps)   RMSF : median {np.median(b):.3f}  IQR {np.percentile(b,25):.3f}..{np.percentile(b,75):.3f}  "
      f"<0.5 {(b<0.5).sum()}/{len(b)}  >=0.8 {(b>=0.8).sum()}/{len(b)}  <0 {(b<0).sum()}")
print(f"single-replicate rho: slope {np.median(rho_s):.3f} (IQR {np.percentile(rho_s,25):.3f}..{np.percentile(rho_s,75):.3f})  "
      f"RMSF {np.median(rho_r):.3f} (IQR {np.percentile(rho_r,25):.3f}..{np.percentile(rho_r,75):.3f})  "
      f"ratio {np.median(rho_r)/np.median(rho_s):.1f}x")

# R3 spans on the retained set
SPAN = {"320-348": [320, 348], "320-379": [320, 348, 379], "320-413": [320, 348, 379, 413], "320-450": [320, 348, 379, 413, 450]}
from collections import defaultdict
res = defaultdict(list)
for f in sorted(glob.glob("data/processed/domains5/*.npz")):
    dom = os.path.basename(f)[:-4]
    if dom not in KEEP: continue
    T, mat = load(f)
    for name, ts in SPAN.items():
        sl = slopes_over(mat, ts, T)
        v, _ = icc_k(sl)
        res[name].append(v)
_rho_med = float(np.median(rho_s))
with open("results/reliability_retained_replicates.tsv", "w") as fh:
    fh.write("k\ticc_median\tsource\n")
    for k_ in (1, 2, 3, 4, 5):
        fh.write(f"{k_}\t{(k_*_rho_med)/(1+(k_-1)*_rho_med):.4f}\twithin available\n")
    for k_ in (6, 8, 10, 15, 20, 25, 26, 30):
        fh.write(f"{k_}\t{(k_*_rho_med)/(1+(k_-1)*_rho_med):.4f}\tSpearman-Brown\n")
print(f"wrote results/reliability_retained_replicates.tsv (rho={_rho_med:.3f})")

with open("figures/fig1_icc_source.csv", "w") as fh:
    fh.write("domain\tn_residues\ticc_slope\ticc_rmsf320\n")
    for d, n, a_, b_ in sorted(_per_domain):
        fh.write(f"{d}\t{n}\t{a_:.4f}\t{b_:.4f}\n")
print(f"wrote figures/fig1_icc_source.csv ({len(_per_domain)} retained domains)")

with open("results/reliability_retained.tsv","w") as fh:
    fh.write("metric\tvalue\n")
    fh.write(f"domains_retained\t{len(KEEP)}\n")
    fh.write(f"icc5_slope_median\t{np.median(a):.3f}\n")
    fh.write(f"icc5_rmsf_median\t{np.median(b):.3f}\n")
    fh.write(f"icc5_slope_q25\t{np.percentile(a,25):.3f}\n")
    fh.write(f"icc5_slope_q75\t{np.percentile(a,75):.3f}\n")
    fh.write(f"icc5_rmsf_q25\t{np.percentile(b,25):.3f}\n")
    fh.write(f"icc5_rmsf_q75\t{np.percentile(b,75):.3f}\n")
    fh.write(f"n_icc_negative_slope\t{int((a<0).sum())}\n")
    fh.write(f"n_icc_negative_rmsf\t{int((b<0).sum())}\n")
    fh.write(f"n_icc_ge_0.8_slope\t{int((a>=0.8).sum())}\n")
    fh.write(f"n_icc_ge_0.8_rmsf\t{int((b>=0.8).sum())}\n")
    fh.write(f"single_rep_rho_slope\t{np.median(rho_s):.3f}\n")
    fh.write(f"single_rep_rho_rmsf\t{np.median(rho_r):.3f}\n")
    fh.write(f"single_rep_ratio\t{np.median(rho_r)/np.median(rho_s):.1f}\n")

print("\nspan axis (retained domains, 5 reps):")
with open("results/reliability_retained_spans.tsv","w") as fh:
    fh.write("span\tn_domains\ticc_median\tq25\tq75\tn_ge_0.8\n")
    for name in SPAN:
        v = np.array(res[name])
        fh.write(f"{name}\t{len(v)}\t{np.median(v):.3f}\t{np.percentile(v,25):.3f}\t{np.percentile(v,75):.3f}\t{int((v>=0.8).sum())}\n")
for name in SPAN:
    v = np.array(res[name])
    print(f"  {name:9s} n={len(v):3d}  ICC median {np.median(v):.3f}  IQR {np.percentile(v,25):.3f}..{np.percentile(v,75):.3f}  >=0.8 {(v>=0.8).sum()}")
