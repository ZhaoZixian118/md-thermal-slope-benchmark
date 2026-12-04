#!/usr/bin/env python3
"""Benchmark the SeqDance per-residue prediction against the MD features and the
static baseline, on exactly the positions used for the rest of the paper.

Input : results/seqdance_raw.tsv  (domain, res_index, seqdance_rmsf)
Output: results/seqdance_benchmark.tsv

Comparisons
  * oriented AUROC against the Domainome damage label, same positions and orientation
    as every other feature in the paper ("more rigid -> more damaging", so the
    prediction enters with a minus sign);
  * within-domain Spearman against MD RMSF at 320 K, to see whether the model is
    reproducing the MD quantity or something else;
  * the leave-one-protein-out ladder from code/73, with the SeqDance score added as a
    further step after accessibility, conservation and wild-type residue class.
"""
import csv, os, sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

# ---- attach the prediction to (uniprot, pos)
pred = {}
for r in csv.DictReader(open("results/seqdance_raw.tsv"), delimiter="\t"):
    pred[(r["domain"], int(r["res_index"]))] = float(r["seqdance_rmsf"])
print("domains with prediction:", len({k[0] for k in pred}), "residues:", len(pred))

resmap = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["uniprot_pos"] == "NA":
        continue
    key = (r["domain"], int(r["res_index"]))
    if key in pred:
        resmap[(r["uniprot"], int(r["uniprot_pos"]))] = pred[key]
print("positions mapped to UniProt:", len(resmap))

S = F.build()
for k, rec in S.items():
    v = resmap.get(k)
    rec[("raw", "seqdance")] = v if v is not None else np.nan
    rec[("rank", "seqdance")] = np.nan
# within-domain rank, same convention as every other feature
bydom = defaultdict(list)
for k, rec in S.items():
    if rec[("raw", "seqdance")] == rec[("raw", "seqdance")]:
        bydom[rec["dom"]].append(k)
for dom, keys in bydom.items():
    vals = np.array([S[k][("raw", "seqdance")] for k in keys])
    r = F.rp(vals)
    for k, rv in zip(keys, r):
        S[k][("rank", "seqdance")] = float(rv)

# ---- attach ConSurf conservation, same source as code/73
CONS = {}
cpath = "data/processed/consurf"
if os.path.isdir(cpath):
    for fn in os.listdir(cpath):
        dom = fn[:-4]
        for r in csv.DictReader(open(os.path.join(cpath, fn)), delimiter="\t"):
            CONS[(dom, r["resseq"])] = -float(r["score"])      # higher = more conserved
for k, rec in S.items():
    v = CONS.get((rec["dom"], rec["resseq"]))
    rec[("rank", "cons")] = v if v is not None else np.nan
    rec[("raw", "cons")] = v if v is not None else np.nan

# ---- AUROC on the Domainome pre-registered sample
lab = F.labels()
prots = F.table(S, "prereg", "rank", ["seqdance", "rmsf320", "rsa", "cons", "slope"], lab=lab)
xs, ys = [], []
for u in sorted(prots):
    for p, y, vals in prots[u]:
        xs.append(-vals["seqdance"]); ys.append(y)
print(f"evaluation positions: {len(xs)} (positives {int(sum(ys))})")
a_sd = F.auroc(ys, xs)
a_rmsf = F.auroc([t[1] for u in sorted(prots) for t in prots[u]],
                 [-t[2]["rmsf320"] for u in sorted(prots) for t in prots[u]])
a_rsa = F.auroc([t[1] for u in sorted(prots) for t in prots[u]],
                [-t[2]["rsa"] for u in sorted(prots) for t in prots[u]])
print(f"SeqDance oriented AUROC {a_sd:.3f} | MD RMSF@320 {a_rmsf:.3f} | static rASA {a_rsa:.3f}")

# ---- agreement with MD
rhos = []
for dom, keys in bydom.items():
    md = [S[k][("raw", "rmsf320")] for k in keys]
    sd = [S[k][("raw", "seqdance")] for k in keys]
    if len(set(md)) > 3 and len(set(sd)) > 3:
        from scipy.stats import spearmanr
        rhos.append(spearmanr(md, sd).statistic)
print(f"within-domain Spearman(SeqDance, MD RMSF@320): median {np.median(rhos):+.3f} (n={len(rhos)} domains)")

# ---- LOOCV ladder, adding SeqDance after the static+conservation+AA block
rows = [("SeqDance alone (oriented)", round(float(a_sd), 4), ""),
        ("MD RMSF@320 (reference)", round(float(a_rmsf), 4), ""),
        ("static rASA (reference)", round(float(a_rsa), 4), "")]
# ---- protein-level bootstrap CI for each AUROC
rng = np.random.default_rng(20261126)
units = sorted(prots)


def boot_auroc(feat, B=2000):
    xs, ys, grp = [], [], []
    for j, u in enumerate(units):
        for p, y, vals in prots[u]:
            xs.append(-vals[feat]); ys.append(y); grp.append(j)
    xs = np.array(xs); ys = np.array(ys); grp = np.array(grp)
    a = F.auroc(ys, xs)
    vals = []
    for _ in range(B):
        d = rng.choice(len(units), len(units), replace=True)
        sel = np.concatenate([np.where(grp == j)[0] for j in d])
        vals.append(F.auroc(ys[sel], xs[sel]))
    vals = np.array([v for v in vals if v == v])
    return a, np.percentile(vals, [2.5, 97.5])


print("\nprotein-level bootstrap:")
for f in ("seqdance", "rmsf320", "rsa"):
    a, (lo, hi) = boot_auroc(f)
    rows.append((f"AUROC {f} (bootstrap)", round(float(a), 4), f"95% CI {lo:.3f}-{hi:.3f}"))
    print(f"  {f:9s} {a:.3f} [{lo:.3f}, {hi:.3f}]")

# ---- leave-one-protein-out: does SeqDance add anything after the static block?
AA_CLASS = {}
for a in "AVILMFWC": AA_CLASS[a] = "hydrophobic"
for a in "G": AA_CLASS[a] = "gly"
for a in "P": AA_CLASS[a] = "pro"
for a in "STNQ": AA_CLASS[a] = "polar"
for a in "DEKRH": AA_CLASS[a] = "charged"
for a in "Y": AA_CLASS[a] = "aromatic"
AA_LEVELS = ["hydrophobic", "aromatic", "polar", "charged", "gly"]


def design(prots, feats):
    """Same construction as code/73: features already z-scored within protein, protein
    fixed effects as dummies with the first protein as reference."""
    units = sorted(prots)
    rows, y, pidx = [], [], []
    for jj, u in enumerate(units):
        for p_, lab, vals in prots[u]:
            rows.append([vals[f] for f in feats]); y.append(int(lab)); pidx.append(jj)
    X = np.array(rows, float); y = np.array(y, int); pidx = np.array(pidx)
    blocks = [(pidx == jj).astype(float) for jj in range(1, len(units))]
    if blocks:
        X = np.hstack([X, np.array(blocks).T])
    return X, y


def fit(X, y, lam=1e-3, iters=60):
    n, p_ = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    b = np.zeros(p_ + 1)
    pen = np.full(p_ + 1, lam); pen[0] = 0
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(Xb @ b)))
        W = mu * (1 - mu) + 1e-9
        g = Xb.T @ (y - mu) - pen * b
        H = (Xb * W[:, None]).T @ Xb + np.diag(pen)
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def loo(feats):
    """Leave-one-protein-out, identical in construction to code/73."""
    units = sorted(prots)
    # z-score continuous features within protein; AA class enters as dummies
    cont = [f for f in feats if f != "_aa"]
    z = {}
    for f in cont:
        byv = {u: [vals[f] for _, _, vals in prots[u]] for u in units}
        z[f] = {u: (np.array(v, float) - np.mean(v)) / (np.std(v) + 1e-12) for u, v in byv.items()}
    newprots = {}
    for u in units:
        rows = []
        for k, (p_, lab, vals) in enumerate(prots[u]):
            d = {f: z[f][u][k] for f in cont}
            rows.append((p_, lab, d))
        newprots[u] = rows
    X, y = design(newprots, cont)
    if "_aa" in feats:
        dums = []
        for lv in AA_LEVELS:
            dums.append(np.array([1.0 if AA_CLASS.get(S[(u, p_)]["aa"]) == lv else 0.0
                                  for u in units for p_, lab, vals in prots[u]], float))
        X = np.hstack([np.array(dums).T, X])
    pred = np.zeros(len(y))
    for jj in range(len(units)):
        mask = np.ones(len(y), bool)
        start = 0
        for uu in units:
            if uu == units[jj]:
                mask[start:start + len(prots[uu])] = False
            start += len(prots[uu])
        b = fit(X[mask], y[mask])
        pred[~mask] = np.hstack([np.ones(((~mask).sum(), 1)), X[~mask]]) @ b
    start = 0
    for u in units:
        n = len(prots[u])
        pred[start:start + n] = F.rp(pred[start:start + n]); start += n
    return F.auroc(y, pred)


LADDER = [("RSA", ["rsa"]),
          ("+ conservation", ["rsa", "cons"]),
          ("+ wild-type AA class", ["rsa", "cons", "_aa"]),
          ("+ MD RMSF@320", ["rsa", "cons", "_aa", "rmsf320"]),
          ("+ SeqDance", ["rsa", "cons", "_aa", "rmsf320", "seqdance"])]
print("\nleave-one-protein-out ladder:")
prev = None
for name, feats in LADDER:
    a = loo(feats)
    d = "" if prev is None else f"  (delta {a-prev:+.3f})"
    print(f"  {name:24s} LOO AUROC {a:.3f}{d}")
    rows.append((f"LOO {name}", round(float(a), 4), "" if prev is None else f"delta {a-prev:+.3f}"))
    prev = a

with open("results/seqdance_benchmark.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["analysis", "value", "note"])
    w.writerows(rows)
print("wrote results/seqdance_benchmark.tsv")