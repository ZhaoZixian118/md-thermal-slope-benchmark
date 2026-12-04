#!/usr/bin/env python3
"""Does the arbitrary cross-temperature replicate pairing change the t-statistic AUROC?

code/101 showed that the median ICC and the sign-consistent fraction barely move when
the replicate order is permuted across temperatures.  This script extends that check to
the quantity the paper actually scores: the pooled AUROC of the within-domain t-statistic
rank on the Domainome pre-registered sample.

Implementation: per domain, compute per-replicate slopes b_r under the shipped pairing
and under N random permutations of the 348 K and 379 K replicate order; form
t = mean(b)/(sd(b)/sqrt(5)); rank within domain; keep sign-consistent residues
(min b_r > 0 or max b_r < 0); join the Domainome damaging labels (ddG >= +0.5); pool
and orient (lower t = more damaging).  The replicate-mean slope is invariant by
construction and is recomputed as a control.

Writes results/pairing_auroc.tsv
"""
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, "code")
import _features as F

rng = np.random.default_rng(20261127)
B = 10
T = np.array([320.0, 348.0, 379.0])
Tc = T - T.mean()
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                            delimiter="\t") if float(r["identity_fixed"]) >= 0.90}

# residue index -> (uniprot, position) for the retained domains
pos_of = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        pos_of[(r["domain"], int(r["res_index"]))] = (r["uniprot"], int(r["uniprot_pos"]))

lab = F.labels("DOMAINOME_DDG")


def slopes(m320, m348, m379):
    mat = np.stack([m320, m348, m379], 0)
    return (Tc[:, None, None] * (mat - mat.mean(0))).sum(0) / (Tc ** 2).sum()


def load(f):
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    return [np.stack([z[f"{t}_{r}"] * 10.0 for r in reps], 0) for t in (320, 348, 379)]


def auroc_domain_t(dom, b):
    """Rank t within domain, return {(u,p): (rank, sign_consistent)}."""
    mean = b.mean(0)
    sd = b.std(0, ddof=1)
    t = np.where(sd > 0, mean / (sd / np.sqrt(b.shape[0])), 0.0)
    rk = F.rp(t)
    lo, hi = b.min(0), b.max(0)
    out = {}
    for i in range(b.shape[1]):
        key = pos_of.get((dom, i))
        if key is None:
            continue
        out[key] = (rk[i], bool(lo[i] > 0 or hi[i] < 0))
    return out


def pooled_auroc(records):
    """records: {(u,p): (rank, stable)} -> pooled oriented AUROC on labelled stable sites."""
    per = {}
    for (u, p), v in records.items():
        if (u, p) in lab and v[1]:
            per.setdefault(u, []).append((lab[(u, p)] >= 0.5, v[0]))
    per = {u: v for u, v in per.items() if 0 < sum(y for y, _ in v) < len(v)}
    y = np.array([int(y) for v in per.values() for y, _ in v])
    x = np.array([-rk for v in per.values() for _, rk in v])   # lower t = more damaging
    return F.auroc(y, x), len(per), len(y)


shipped, permuted = {}, []
doms = []
for f in sorted(glob.glob("data/processed/domains5/*.npz")):
    dom = os.path.basename(f)[:-4]
    if dom not in KEEP:
        continue
    doms.append(dom)
    m320, m348, m379 = load(f)
    shipped.update(auroc_domain_t(dom, slopes(m320, m348, m379)))

base, n_prot, n_pos = pooled_auroc(shipped)
print(f"shipped pairing: AUROC {base:.4f} on {n_prot} proteins / {n_pos} positions")

vals = []
for k in range(B):
    rec = {}
    for dom in doms:
        f = f"data/processed/domains5/{dom}.npz"
        m320, m348, m379 = load(f)
        p348 = rng.permutation(m348.shape[0])
        p379 = rng.permutation(m379.shape[0])
        rec.update(auroc_domain_t(dom, slopes(m320, m348[p348], m379[p379])))
    a, _, _ = pooled_auroc(rec)
    vals.append(a)
    print(f"  permutation {k + 1}: AUROC {a:.4f}")

vals = np.array(vals)
print(f"permuted: mean {vals.mean():.4f}  sd {vals.std():.4f}  min {vals.min():.4f}  max {vals.max():.4f}")

with open("results/pairing_auroc.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["quantity", "value"])
    w.writerow(["auroc_shipped", f"{base:.4f}"])
    w.writerow(["auroc_permuted_mean", f"{vals.mean():.4f}"])
    w.writerow(["auroc_permuted_sd", f"{vals.std():.4f}"])
    w.writerow(["auroc_permuted_min", f"{vals.min():.4f}"])
    w.writerow(["auroc_permuted_max", f"{vals.max():.4f}"])
    w.writerow(["n_permutations", B])
    w.writerow(["n_proteins", n_prot])
    w.writerow(["n_positions", n_pos])
print("wrote results/pairing_auroc.tsv")
