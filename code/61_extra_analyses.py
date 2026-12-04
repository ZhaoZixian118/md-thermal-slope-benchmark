#!/usr/bin/env python3
"""Additional analyses:

 (i)   within-temperature z-scored difference encoding (forces kappa = 1)
 (ii)  ICC-stratified comparison (does the slope catch up to RMSF in high-ICC domains?)
 (iii) dose-response: effect as a function of the |label| threshold (continuous labels)
"""
import csv, glob, os
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon, spearmanr

TEMPS = np.array([320., 348., 379.])
Tc = TEMPS - TEMPS.mean()

def rp(x):
    x = np.asarray(x, float); return (x.argsort().argsort() + 0.5) / len(x)
def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0: return np.nan
    r = rp(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
rows_by_dom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        rows_by_dom[r["domain"]].append(r)

S = {}
icc_dom = {}
for dom, f in [(os.path.basename(p)[:-4], p) for p in sorted(glob.glob("data/processed/domains/*.npz"))]:
    if dom not in KEEP: continue
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    idx = [int(x["res_index"]) for x in rows_by_dom[dom]]
    mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in TEMPS], 0)[:, :, idx]
    # (i) z-scored difference encoding, per replicate
    zsc = np.empty_like(mat)
    for ti in range(mat.shape[0]):
        for ri in range(mat.shape[1]):
            v = mat[ti, ri]
            zsc[ti, ri] = (v - v.mean()) / (v.std() + 1e-12)
    zdiff = zsc[2] - zsc[0]                     # z(379) - z(320), per replicate
    # absolute slope (rep, res)
    abs_slope = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                          for i in range(len(reps))], 0)
    # ICC of both
    def icc(M):
        k, n = M.shape
        msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
        msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
        return (msb - msw) / msb if msb > 0 else np.nan
    icc_dom[dom] = icc(abs_slope)
    lo, hi = abs_slope.min(0), abs_slope.max(0)
    stable = (lo > 0) | (hi < 0)
    b320 = mat[0].mean(0)
    sr, br, zr = rp(abs_slope.mean(0)), rp(b320), rp(zdiff.mean(0))
    for i, x in enumerate(rows_by_dom[dom]):
        S[(x["uniprot"], int(x["uniprot_pos"]))] = {"slope": sr[i], "rmsf320": br[i], "zdiff": zr[i],
                                                    "stable": bool(stable[i]), "icc": icc_dom[dom], "dom": dom}

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if r["type"] == "DOMAINOME_DDG" and k in S:
        lab[k].append(float(r["mean"]))

# ---------- (i) z-scored encoding, same positions as the main analysis
prots = defaultdict(list)
for k, v in lab.items():
    if not S[k]["stable"]: continue
    prots[k[0]].append((k[1], float(np.mean(v)) >= 0.5))
prots = {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}
ys = [y for v in prots.values() for _, y in v]
print(f"=== (i) encodings, Domainome pre-registered: {len(prots)} proteins / {len(ys)} positions ===")
out = []
for f, nm in (("slope", "absolute slope"), ("rmsf320", "RMSF@320"), ("zdiff", "z(379)-z(320)")):
    xs = [-S[(u, p)][f] for u, v in prots.items() for p, _ in v]
    a = auroc(ys, xs)
    print(f"  {nm:16s} AUROC {a:.3f}")
    out.append(("z_encoding", nm, round(float(a), 3)))
icc_z = []
for dom, f in [(os.path.basename(p2)[:-4], p2) for p2 in sorted(glob.glob("data/processed/domains/*.npz"))]:
    if dom not in KEEP: continue
    z2 = np.load(f); reps2 = sorted({k.split("_")[1] for k in z2.files if k.startswith("320_")})
    idx2 = [int(x["res_index"]) for x in rows_by_dom[dom]]
    m2 = np.stack([np.stack([z2[f"{int(t)}_{r}"] * 10.0 for r in reps2], 0) for t in TEMPS], 0)[:, :, idx2]
    for ti in range(m2.shape[0]):
        for ri in range(m2.shape[1]):
            v = m2[ti, ri]; m2[ti, ri] = (v - v.mean()) / (v.std() + 1e-12)
    zd = m2[2] - m2[0]
    kk, nn = zd.shape
    msb = kk * ((zd.mean(0) - zd.mean()) ** 2).sum() / (nn - 1)
    msw = ((zd - zd.mean(0)) ** 2).sum() / (nn * (kk - 1))
    if msb > 0: icc_z.append((msb - msw) / msb)
print(f"  ICC of the z-difference encoding: median {np.nanmedian(icc_z):.3f}  "
      f"(absolute slope: {np.nanmedian([icc_dom[d] for d in icc_dom]):.3f})")

# ---------- (ii) ICC-stratified
dom_icc = list(icc_dom.values()); dom_icc = [x for x in dom_icc if x == x]
q1, q2 = np.percentile(dom_icc, [33.3, 66.7])
print(f"\n=== (ii) ICC-stratified by domain (slope vs RMSF@320); domain ICC tertiles {q1:.3f} / {q2:.3f} ===")
for tag, sel in (("low ICC", lambda c: c <= q1), ("mid ICC", lambda c: q1 < c <= q2),
                 ("high ICC", lambda c: c > q2)):
    keep_dom = {d for d, c in icc_dom.items() if c == c and sel(c)}
    sub = {u: [(p, y) for p, y in v
               if S[(u, p)]["dom"] in keep_dom] for u, v in prots.items()}
    sub = {u: v for u, v in sub.items() if len(v) > 1 and 0 < sum(y for _, y in v) < len(v)}
    if len(sub) < 5:
        print(f"  {tag}: too few proteins"); continue
    A, B = [], []
    for u, v in sub.items():
        ks = [p for p, _ in v]; yy = [y for _, y in v]
        A.append(auroc(yy, [-S[(u, p)]["slope"] for p in ks]))
        B.append(auroc(yy, [-S[(u, p)]["rmsf320"] for p in ks]))
    print(f"  {tag:9s}: n={len(sub):2d} proteins  slope {np.median(A):.3f}  RMSF {np.median(B):.3f}  "
          f"paired p={wilcoxon(A, B).pvalue:.4f}")
    out.append(("icc_stratum", tag, round(float(np.median(A)), 3)))

# ---------- (iii) dose-response on ProTherm DDG (continuous, negative = stabilising)
print("\n=== (iii) dose-response on ProTherm DDG (conservative sign convention) ===")
pt = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if r["type"] == "DDG" and k in S and S[k]["stable"]:
        pt[k].append(float(r["mean"]))
dv = {k: float(np.mean(v)) for k, v in pt.items()}
for lo_t in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
    sel = {k: v for k, v in dv.items() if abs(v) >= lo_t}
    pr = defaultdict(list)
    for k, v in sel.items(): pr[k[0]].append((k[1], v <= -0.5))
    pr = {u: v for u, v in pr.items() if 0 < sum(y for _, y in v) < len(v)}
    if len(pr) < 5: continue
    yy = [y for v in pr.values() for _, y in v]
    a_s = auroc(yy, [-S[(u, p)]["slope"] for u, v in pr.items() for p, _ in v])
    a_r = auroc(yy, [-S[(u, p)]["rmsf320"] for u, v in pr.items() for p, _ in v])
    rhos = []
    for u, v in pr.items():
        ks = [p for p, _ in v]
        x = [-S[(u, p)]["slope"] for p in ks]; y2 = [dv[(u, p)] for p in ks]
        if np.std(x) > 0 and np.std(y2) > 0:
            rhos.append(spearmanr(x, y2).statistic)
    print(f"  |ddG| >= {lo_t:.2f}: {len(pr):2d} proteins / {len(yy):4d} positions | "
          f"slope AUROC {a_s:.3f}  RMSF {a_r:.3f}  median Spearman {np.median(rhos):+.3f}")
    out.append(("dose_response_ProTherm", f"|ddG|>={lo_t}", round(float(a_s), 3)))

with open("results/extra_analyses.tsv", "w") as fh:
    fh.write("analysis\tvariant\tvalue\n")
    for r in out: fh.write("\t".join(str(x) for x in r) + "\n")
print("\nwrote results/extra_analyses.tsv")
