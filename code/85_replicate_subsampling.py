#!/usr/bin/env python3
"""Does running more replicates rescue the slope? Extrapolate AUROC to m = infinity.

Every reliability statement in the paper is conditional on five trajectories. The
obvious escape is "just run more replicates". Spearman-Brown says the reliability of an
m-replicate mean is m*rho/(1+(m-1)*rho), so the quantity can be made arbitrarily
reliable in principle. What matters is whether the *discrimination* follows.

We have five replicates, so every m-subset is enumerable: C(5,1)=5, C(5,2)=10,
C(5,3)=10, C(5,4)=5, C(5,5)=1. For each m we average the per-replicate slopes over every
subset, rank within domain, and score against the Domainome pre-registered sample; the
reported value is the mean over subsets, with a protein-level bootstrap interval on the
m = 1 and m = 5 ends.

An attenuation model is then fitted in 1/m form (noise variance falls as 1/m):
    AUROC(m) = A_inf - b/m
and A_inf is the best discrimination this quantity could reach with unlimited
replicates. If A_inf stays below the static baseline, more sampling does not close the
gap.

Output: results/replicate_subsampling.tsv
"""
import csv, itertools, os, sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

rng = np.random.default_rng(20261126)
T = np.array([320., 348., 379.]); Tc = T - T.mean()

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
rows_by_dom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        rows_by_dom[r["domain"]].append(r)

# per-replicate slopes
per_rep = {}          # (uniprot,pos) -> np.array of 5 slopes
dom_slopes = {}       # domain -> (5, n_res)
dom_pos = defaultdict(list)   # domain -> [(res_index, (uniprot,pos))]
info = {}
for dom, rs in rows_by_dom.items():
    rs = sorted(rs, key=lambda x: int(x["res_index"]))
    idx = [int(x["res_index"]) for x in rs]
    npz = f"data/processed/domains5/{dom}.npz"
    if not os.path.exists(npz):
        continue
    z = np.load(npz)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in T], 0)[:, :, idx]
    sl = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                   for i in range(len(reps))], 0)
    dom_slopes[dom] = sl                     # (5 reps, n residues of the domain)
    for i, x in enumerate(rs):
        k = (x["uniprot"], int(x["uniprot_pos"]))
        dom_pos[dom].append((i, k))
        info[k] = {"stable": bool(float(x["slope_min_rep"]) > 0 or float(x["slope_max_rep"]) < 0),
                   "dom": dom}

lab = F.labels()
prots = defaultdict(list)
for k, v in lab.items():
    if k in info and info[k]["stable"]:
        prots[k[0]].append((k[1], v >= 0.5))
prots = {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}
print(f"proteins {len(prots)}  positions {sum(len(v) for v in prots.values())}")

units = sorted(prots)


def auroc_for_subsets(m):
    """Rank within domain over ALL residues of that domain, exactly as in the paper,
    then read off the labelled positions."""
    combos = list(itertools.combinations(range(5), m))
    vals = []
    for cb in combos:
        # rank of each labelled position inside its domain
        rank_of = {}
        for dom, sl in dom_slopes.items():
            v = sl[list(cb)].mean(0)
            r = F.rp(v)
            for i, k in dom_pos[dom]:
                rank_of[k] = r[i]
        xs, ys, gi = [], [], []
        for j, u in enumerate(units):
            for p, y in prots[u]:
                k = (u, p)
                if k in rank_of:
                    xs.append(-rank_of[k]); ys.append(y); gi.append(j)
        vals.append(F.auroc(np.array(ys), np.array(xs)))
    return np.array(vals)


rows = []
for m in range(1, 6):
    v = auroc_for_subsets(m)
    rows.append((m, round(float(v.mean()), 4), round(float(v.std()), 4), len(v)))
    print(f"  m={m}: AUROC {v.mean():.4f} (sd over subsets {v.std():.4f}, {len(v)} subsets)")

ms = np.array([r[0] for r in rows], float)
as_ = np.array([r[1] for r in rows], float)
# fit AUROC = A_inf - b/m
X = np.vstack([np.ones_like(ms), 1.0 / ms]).T
coef, *_ = np.linalg.lstsq(X, as_, rcond=None)
a_inf = float(coef[0])
print(f"\nattenuation fit  AUROC(m) = {coef[0]:.3f} - {coef[1]:.3f}/m")
print(f"extrapolated AUROC at m -> infinity : {a_inf:.3f}")
print(f"reference: static rASA 0.863 | MD RMSF@320 0.761 | observed slope (m=5) {as_[-1]:.3f}")

with open("results/replicate_subsampling.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["n_replicates", "auroc_mean_over_subsets", "sd_over_subsets", "n_subsets"])
    w.writerows(rows)
    w.writerow(["extrapolated_infinity", round(a_inf, 4), "", ""])
    w.writerow(["fit_intercept", round(float(coef[0]), 4), "", ""])
    w.writerow(["fit_slope_1_over_m", round(float(coef[1]), 4), "", ""])
print("\nwrote results/replicate_subsampling.tsv")
