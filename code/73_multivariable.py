#!/usr/bin/env python3
"""Multivariable decomposition: what survives after burial, conservation and
amino-acid identity are controlled.

Everything so far is a one-feature-at-a-time comparison.  A reviewer will ask the
obvious follow-up: are the MD features just proxies for buried hydrophobic residues
that are also conserved?

Model ladder (logistic regression, protein fixed effects, features z-scored within
protein before pooling):
   M0  protein dummies only
   M1  + relative SASA
   M2  + ConSurf conservation
   M3  + wild-type amino-acid class (5 groups)
   M4  + RMSF@320 K
   M5  + thermal slope
Reported for each step:
   * likelihood-ratio chi-square and p (nested models, 1-2 extra parameters)
   * delta AIC
   * leave-one-protein-out cross-validated AUROC and its change

Ridge term 1e-3 on the non-intercept coefficients keeps Newton stable with 18
protein dummies; it is applied identically to every model so the LRT is unaffected
to leading order.  LOO folds are proteins, matching the cluster bootstrap.

Outputs: results/multivariable.tsv, results/multivariable_coefs.tsv
"""
import csv, os, pickle, sys
import numpy as np
from collections import defaultdict
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

AA_CLASS = {}
for a in "AVILMFWC": AA_CLASS[a] = "hydrophobic"
for a in "G": AA_CLASS[a] = "gly"
for a in "P": AA_CLASS[a] = "pro"
for a in "STNQ": AA_CLASS[a] = "polar"
for a in "DEKRH": AA_CLASS[a] = "charged"
for a in "Y": AA_CLASS[a] = "aromatic"
AA_LEVELS = ["hydrophobic", "aromatic", "polar", "charged", "gly", "pro"]  # 5 dummies

S = pickle.load(open("results/positions_features.pkl", "rb"))

# ---- attach ConSurf conservation (grade 1..9, higher = more conserved -> use -score)
CONS = {}
for p in os.listdir("data/processed/consurf") if os.path.isdir("data/processed/consurf") else []:
    dom = p[:-4]
    for r in csv.DictReader(open(f"data/processed/consurf/{p}"), delimiter="\t"):
        CONS[(dom, r["resseq"])] = float(r["score"])


def cons_of(rec):
    v = CONS.get((rec["dom"], rec["resseq"]))
    return -v if v is not None else np.nan   # -score: higher = more conserved


def zwithin(vals_by_prot):
    out = {}
    for u, vs in vals_by_prot.items():
        a = np.array(vs, float)
        out[u] = (a - a.mean()) / (a.std() + 1e-12) if len(a) > 2 else a * 0
    return out


def design(prots, feats):
    """-> X (n x p), y, protein index, column names.  feats already z-scored within protein."""
    units = sorted(prots)
    rows, y, pidx = [], [], []
    for j, u in enumerate(units):
        for p, lab, vals in prots[u]:
            rows.append([vals[f] for f in feats]); y.append(int(lab)); pidx.append(j)
    X = np.array(rows, float); y = np.array(y, int); pidx = np.array(pidx)
    cols = list(feats)
    blocks = []
    for j in range(1, len(units)):          # reference protein dropped
        blocks.append((pidx == j).astype(float))
        cols.append(f"prot_{units[j]}")
    if blocks:
        X = np.hstack([X, np.array(blocks).T])
    return X, y, cols


def fit(X, y, lam=1e-3, iters=60):
    n, p = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    b = np.zeros(p + 1)
    pen = np.full(p + 1, lam); pen[0] = 0
    for _ in range(iters):
        eta = Xb @ b
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        g = Xb.T @ (y - mu) - pen * b
        H = (Xb * W[:, None]).T @ Xb + np.diag(pen)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = Xb @ b
    ll = float(np.sum(y * eta - np.log1p(np.exp(eta))))
    return b, ll


def auroc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = (np.argsort(np.argsort(s)) + 0.5) / len(s) * len(s)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def loo_auroc(prots, feats):
    units = sorted(prots)
    X, y, cols = design(prots, feats)
    pred = np.zeros(len(y))
    for j, u in enumerate(units):
        te = np.array([p[0] for p in prots[u]])
        mask = np.ones(len(y), bool)
        start = 0
        for uu in units:
            if uu == u:
                mask[start:start + len(prots[uu])] = False
            start += len(prots[uu])
        b, _ = fit(X[mask], y[mask])
        pred[~mask] = np.hstack([np.ones(((~mask).sum(), 1)), X[~mask]]) @ b
    # rank predictions within protein (the paper's convention)
    start = 0
    for u in units:
        n = len(prots[u])
        pred[start:start + n] = F.rp(pred[start:start + n])
        start += n
    return auroc(y, pred), pred


LADDER = [("M0 protein only", []),
          ("M1 + RSA", ["rsa"]),
          ("M2 + conservation", ["rsa", "cons"]),
          ("M3 + wild-type AA class", ["rsa", "cons", "_aa"]),
          ("M4 + RMSF@320", ["rsa", "cons", "_aa", "rmsf320"]),
          ("M5 + slope", ["rsa", "cons", "_aa", "rmsf320", "slope"])]


def run(name, prots):
    print(f"\n=== {name} ===")
    units = sorted(prots)
    # z-score the continuous features within protein
    z = {}
    for f in ("rsa", "cons", "rmsf320", "slope"):
        z[f] = zwithin({u: [p[2][f] for p in prots[u]] for u in units})
    rows_out = []
    prev_ll, prev_k, prev_auc, prev_name = None, None, None, None
    for model_name, feats in LADDER:
        cols, Xblocks = [], []
        for f in feats:
            if f == "_aa":
                for lv in AA_LEVELS[:-1]:
                    col = []
                    for u in units:
                        col += [1.0 if AA_CLASS.get(p[2]["aa"]) == lv else 0.0 for p in prots[u]]
                    Xblocks.append(np.array(col, float)); cols.append(f"aa_{lv}")
            else:
                col = []
                for u in units:
                    col += list(z[f][u])
                Xblocks.append(np.array(col, float)); cols.append(f)
        # rebuild prots with the design columns
        newp = {}
        i = 0
        for u in units:
            newp[u] = []
            for p in prots[u]:
                newp[u].append((p[0], p[1], {c: Xblocks[j][i] for j, c in enumerate(cols)}))
                i += 1
        X, y, allcols = design(newp, cols)
        b, ll = fit(X, y)
        k = X.shape[1] + 1
        auc, _ = loo_auroc(newp, cols)
        lr, p_lr = (np.nan, np.nan)
        if prev_ll is not None:
            lr = 2 * (ll - prev_ll); df = k - prev_k
            p_lr = float(chi2.sf(max(lr, 0), df))
        rows_out.append({"model": model_name, "n_params": k, "loglik": round(ll, 2),
                         "AIC": round(-2 * ll + 2 * k, 2), "LR_chi2": None if np.isnan(lr) else round(float(lr), 2),
                         "LR_df": None if prev_ll is None else k - prev_k,
                         "LR_p": None if np.isnan(p_lr) else round(p_lr, 4),
                         "loo_auroc": round(float(auc), 4),
                         "delta_loo_auroc": None if prev_auc is None else round(float(auc - prev_auc), 4)})
        print(f"  {model_name:26s} k={k:3d} LL={ll:9.1f} AIC={-2*ll+2*k:9.1f} "
              f"LR={'' if np.isnan(lr) else f'{lr:7.2f}'} p={'' if np.isnan(p_lr) else f'{p_lr:8.4f}'} "
              f"LOO AUROC={auc:.3f} d={'' if prev_auc is None else f'{auc-prev_auc:+.3f}'}")
        if model_name == LADDER[-1][0]:
            with open(f"results/multivariable_coefs_{name.replace(' ', '_').replace('|', '_').replace('>=', 'ge')}.tsv", "w") as fh:
                fh.write("term\tcoef\n")
                for j, c in enumerate(allcols):
                    if not c.startswith("prot_"):
                        fh.write(f"{c}\t{b[j+1]:.4f}\n")
        prev_ll, prev_k, prev_auc = ll, k, auc
    return [r for r in rows_out if r]


# ------------------------------------------------------------------ pools
def domainome(sample):
    prots = F.table(S, sample, "rank", ["slope", "rmsf320", "rsa"], lab=F.labels())
    out = defaultdict(list)
    for u, v in prots.items():
        for p, y, vals in v:
            rec = S[(u, p)]
            c = cons_of(rec)
            if c != c:
                continue
            out[u].append((p, y, {"rsa": vals["rsa"], "rmsf320": vals["rmsf320"],
                                  "slope": vals["slope"], "cons": c, "aa": rec["aa"]}))
    return {u: v for u, v in out.items() if 0 < sum(t[1] for t in v) < len(v)}


def protherm(sample, thr=1.0):
    raw = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] == "DDG":
            k = (r["uniprot"], int(r["position"]))
            if k in S:
                raw[k].append(float(r["mean"]))
    out = defaultdict(list)
    for k, v in raw.items():
        rec = S[k]
        if sample == "prereg" and not rec["stable"]:
            continue
        c = cons_of(rec)
        if c != c:
            continue
        vals = {f: rec[("rank", f)] for f in ("rsa", "rmsf320", "slope")}
        if any(x != x for x in vals.values()):
            continue
        out[k[0]].append((k[1], abs(float(np.mean(v))) >= thr, dict(vals, cons=c, aa=rec["aa"])))
    return {u: v for u, v in out.items() if 0 < sum(t[1] for t in v) < len(v)}


allrows = []
for nm, pr in (("Domainome|prereg", domainome("prereg")),
               ("Domainome|all", domainome("all")),
               ("ProTherm|ddG|>=1.0|prereg", protherm("prereg")),
               ("ProTherm|ddG|>=1.0|all", protherm("all"))):
    if not pr:
        print(f"\n=== {nm}: no positions with conservation ===")
        continue
    rs = run(nm, pr)
    for r in rs:
        r["pool"] = nm
        allrows.append(r)

with open("results/multivariable.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, delimiter="\t",
                       fieldnames=["pool", "model", "n_params", "loglik", "AIC", "LR_chi2", "LR_df", "LR_p",
                                   "loo_auroc", "delta_loo_auroc"])
    w.writeheader()
    for r in allrows:
        w.writerow(r)
print("\nwrote results/multivariable.tsv")
