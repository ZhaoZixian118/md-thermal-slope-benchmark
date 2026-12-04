#!/usr/bin/env python3
"""Does the thermal slope add predictive value ON TOP of RMSF@320?

Four checks, all protein-wise:
 1. residual AUROC (slope orthogonalised against RMSF@320 within domain) with permutation null
 2. nested-model comparison: AUROC of RMSF320 alone vs rank-average(RMSF320, residual)
 3. ICC-stratified paired comparison (high- vs low-ICC domains)
 4. attenuation-corrected expectation for the slope's AUROC
"""
import csv, numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon, norm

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
res = list(csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"))
by_dom = defaultdict(list)
for r in res:
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        by_dom[r["domain"]].append(r)

S = {}
for dom, rs in by_dom.items():
    s = np.array([float(x["slope"]) for x in rs]); b = np.array([float(x["rmsf320"]) for x in rs])
    lo = np.array([float(x["slope_min_rep"]) for x in rs]); hi = np.array([float(x["slope_max_rep"]) for x in rs])
    A = np.vstack([np.ones_like(b), b]).T
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    resid = s - A @ coef
    sr, br, rr = rp(s), rp(b), rp(resid)
    # ICC of slope within this domain
    sd = np.array([float(x["slope_sd_rep"]) for x in rs])
    for i, x in enumerate(rs):
        S[(x["uniprot"], int(x["uniprot_pos"]))] = {"slope": sr[i], "rmsf320": br[i], "resid": rr[i],
                                                    "stable": bool(lo[i] > 0 or hi[i] < 0), "dom": dom,
                                                    "sd_rel": sd[i] / (abs(s[i]) + 1e-9)}

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if r["type"] == "DOMAINOME_DDG" and k in S:
        lab[k].append(float(r["mean"]))

rng = np.random.default_rng(3)
for name, only_stable in (("pre_registered", True), ("all_residues", False)):
    prots = defaultdict(list)
    for k, v in lab.items():
        if only_stable and not S[k]["stable"]:
            continue
        prots[k[0]].append((k[1], float(np.mean(v)) >= 0.5))
    prots = {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}
    if len(prots) < 5:
        continue
    ys = [y for v in prots.values() for _, y in v]
    print(f"\n=== {name}: {len(prots)} proteins / {len(ys)} positions ===")

    # 1. residual AUROC + permutation
    xs = [-S[(u, p)]["resid"] for u, v in prots.items() for p, _ in v]
    obs = auroc(ys, xs)
    null = []
    for _ in range(3000):
        py, px = [], []
        for u, v in prots.items():
            l = [y for _, y in v]; rng.shuffle(l); py += l
            px += [-S[(u, p)]["resid"] for p, _ in v]
        null.append(auroc(py, px))
    null = np.array(null)
    pval = (np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / 3001
    print(f"  residual slope⊥RMSF320: AUROC {obs:.3f}, permutation p = {pval:.4f}")

    # 2. nested: RMSF320 alone vs rank-average(RMSF320, residual)
    A1, A2 = [], []
    for u, v in prots.items():
        ks = [p for p, _ in v]; yy = [y for _, y in v]
        a = [-S[(u, p)]["rmsf320"] for p in ks]
        b = [-S[(u, p)]["rmsf320"] for p in ks]
        r = [-S[(u, p)]["resid"] for p in ks]
        comb = 0.5 * (rp(a) + rp(r))
        A1.append(auroc(yy, a)); A2.append(auroc(yy, comb))
    d = np.array(A2) - np.array(A1)
    print(f"  AUROC(RMSF320) {np.median(A1):.3f} -> AUROC(RMSF320 + residual) {np.median(A2):.3f}; "
          f"paired diff {np.median(d):+.3f}, Wilcoxon p = {wilcoxon(A2, A1).pvalue:.4f}")

    # 3. ICC-stratified (split domains by relative replicate SD)
    rs_rel = np.array([S[k]["sd_rel"] for k in S])
    med = np.median(rs_rel)
    for tag, sel in (("low-noise slope", lambda k: S[k]["sd_rel"] <= med),
                     ("high-noise slope", lambda k: S[k]["sd_rel"] > med)):
        sub = {u: [(p, y) for p, y in v if sel((u, p))] for u, v in prots.items()}
        sub = {u: v for u, v in sub.items() if len(v) > 1 and 0 < sum(y for _, y in v) < len(v)}
        if len(sub) < 5:
            continue
        A, B = [], []
        for u, v in sub.items():
            ks = [p for p, _ in v]; yy = [y for _, y in v]
            A.append(auroc(yy, [-S[(u, p)]["slope"] for p in ks]))
            B.append(auroc(yy, [-S[(u, p)]["rmsf320"] for p in ks]))
        print(f"  {tag:16s}: n={len(sub):2d} proteins, slope AUROC {np.median(A):.3f} vs RMSF {np.median(B):.3f}, "
              f"paired p = {wilcoxon(A, B).pvalue:.4f}")

# 4. attenuation expectation:  AUROC = Phi(d / sqrt(2))  =>  d = sqrt(2) * Phi^-1(AUROC)
au_r = 0.761                      # pooled RMSF@320 AUROC (pre-registered sample)
d_obs = np.sqrt(2) * norm.ppf(au_r)
print(f"\nattenuation: RMSF@320 pooled AUROC {au_r:.3f} -> d = {d_obs:.4f}")
for icc in (1.000, 0.948, 0.444):
    d = d_obs * np.sqrt(icc)
    print(f"  same true d, reliability {icc:.3f} -> expected AUROC = {norm.cdf(d / np.sqrt(2)):.4f}")
d_true = d_obs / np.sqrt(0.948)          # correct the baseline for its own unreliability
d_exp = d_true * np.sqrt(0.444)
print(f"  baseline corrected for its own ICC 0.948: d_true = {d_true:.4f}")
print(f"  slope expected AUROC under equal true effect = {norm.cdf(d_exp / np.sqrt(2)):.4f}")
print("  observed absolute-slope AUROC = 0.644 (pre-registered) / 0.618 (all residue); residual = 0.042 below the attenuation expectation")
