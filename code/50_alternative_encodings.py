#!/usr/bin/env python3
"""Alternative encodings of thermal sensitivity.

Encodings compared on the same positions and the same label:
  slope_abs   : OLS slope of RMSF (Angstrom) on T, mean over replicates   [current primary secondary]
  slope_log   : OLS slope of log(RMSF) on T (relative thermal sensitivity)
  slope_shrunk: empirical-Bayes shrunk slope_abs (James-Stein toward domain mean)
  t_rank      : mean slope / (SD/sqrt(k))                                 [pre-registered primary feature]
  rmsf320     : baseline

Also: residual AUROC of slope after removing RMSF@320 (within domain), with a
protein-wise permutation null, and an ICC-stratified comparison.
"""
import csv, glob, os
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon

TEMPS = np.array([320., 348., 379.])

def rp(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)

def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rp(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}

rows_by_dom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        rows_by_dom[r["domain"]].append(r)

score = {}
icc_by_dom = {}
Tc = TEMPS - TEMPS.mean()
for dom, f in [(os.path.basename(p)[:-4], p) for p in sorted(glob.glob("data/processed/domains/*.npz"))]:
    if dom not in KEEP:
        continue
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    mat_all = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in TEMPS], 0)  # T, rep, res
    # keep only the residues that carry a UniProt mapping, in the same order as the rows
    idx = [int(x["res_index"]) for x in rows_by_dom[dom]]
    mat = mat_all[:, :, idx]
    abs_slope = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                          for i in range(len(reps))], 0)                       # rep, res
    logmat = np.log(mat)
    log_slope = np.stack([(Tc[:, None] * (logmat[:, i, :] - logmat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                          for i in range(len(reps))], 0)
    r320 = mat[0]
    # ICC of the absolute slope (unclipped)
    k, n = abs_slope.shape
    msb = k * ((abs_slope.mean(0) - abs_slope.mean()) ** 2).sum() / (n - 1)
    msw = ((abs_slope - abs_slope.mean(0)) ** 2).sum() / (n * (k - 1))
    icc_by_dom[dom] = ((msb - msw) / msb) if msb > 0 else np.nan
    # empirical-Bayes shrinkage of slope_abs
    s2b = max((msb - msw) / k, 1e-12); s2w = msw
    m = abs_slope.mean(0)
    w = s2b / (s2b + s2w / k)
    shrunk = abs_slope.mean() + w * (m - abs_slope.mean())
    tstat = np.where(abs_slope.std(0, ddof=1) > 0, m / (abs_slope.std(0, ddof=1) / np.sqrt(k)), 0.0)
    # residual of slope_abs on RMSF@320 within domain
    b320 = r320.mean(0)
    A = np.vstack([np.ones_like(b320), b320]).T
    coef, *_ = np.linalg.lstsq(A, m, rcond=None)
    resid = m - A @ coef
    # stability flag
    lo = abs_slope.min(0); hi = abs_slope.max(0)
    stable = (lo > 0) | (hi < 0)
    recs = rows_by_dom[dom]
    for i, x in enumerate(recs):
        key = (x["uniprot"], int(x["uniprot_pos"]))
        score[key] = {"slope_abs": rp(m)[i], "slope_log": rp(log_slope.mean(0))[i],
                      "slope_shrunk": rp(shrunk)[i], "t_rank": rp(tstat)[i],
                      "rmsf320": rp(b320)[i], "resid": rp(resid)[i], "stable": bool(stable[i]),
                      "icc": icc_by_dom[dom]}

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if r["type"] == "DOMAINOME_DDG" and k in score:
        lab[k].append(float(r["mean"]))

FEATS = ["t_rank", "slope_abs", "slope_log", "slope_shrunk", "resid", "rmsf320"]
rng = np.random.default_rng(11)
out = []
for name, only_stable in (("pre_registered", True), ("all_residues", False)):
    prots = defaultdict(list)
    for k, v in lab.items():
        if only_stable and not score[k]["stable"]:
            continue
        prots[k[0]].append((k[1], float(np.mean(v)) >= 0.5))
    prots = {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}
    ys = [y for v in prots.values() for _, y in v]
    print(f"\n=== Domainome damaging, {name}: {len(prots)} proteins / {len(ys)} positions ===")
    for f in FEATS:
        xs = [-score[(u, p)][f] for u, v in prots.items() for p, _ in v]
        obs = auroc(ys, xs)
        # permutation null (protein-wise)
        null = []
        for _ in range(2000):
            py, px = [], []
            for u, v in prots.items():
                l = [y for _, y in v]; rng.shuffle(l); py += l
                px += [-score[(u, p)][f] for p, _ in v]
            null.append(auroc(py, px))
        null = np.array(null)
        p = (np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / 2001
        print(f"  {f:14s} pooled oriented AUROC {obs:.3f}  perm p {p:.3f}")
        out.append((name, f, round(float(obs), 3), round(float(p), 3), len(prots), len(ys)))
    for a in ("slope_abs", "slope_log", "slope_shrunk", "resid", "t_rank"):
        A, B = [], []
        for u, v in prots.items():
            ks = [p for p, _ in v]; yy = [y for _, y in v]
            A.append(auroc(yy, [-score[(u, p)][a] for p in ks]))
            B.append(auroc(yy, [-score[(u, p)]["rmsf320"] for p in ks]))
        d = np.array(A) - np.array(B)
        print(f"  paired {a:13s} vs rmsf320: median diff {np.median(d):+.3f}  p={wilcoxon(A,B).pvalue:.4f}")

with open("results/alternative_encodings.tsv", "w") as fh:
    fh.write("sample\tencoding\tpooled_auroc\tperm_p\tn_proteins\tn_positions\n")
    for r in out:
        fh.write("\t".join(str(x) for x in r) + "\n")
print("\nwrote results/alternative_encodings.tsv")
