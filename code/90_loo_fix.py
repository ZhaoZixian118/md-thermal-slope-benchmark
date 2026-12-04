#!/usr/bin/env python3
"""Fix the leave-one-protein-out (LOO) intercept leak in the multivariable ladder.

Why this file exists
--------------------
`code/73_multivariable.py` and `code/82_seqdance_analysis.py` fit logistic models
with protein fixed effects (protein dummies) and then do leave-one-protein-out CV.
For the held-out protein all dummy columns are zero, so its prediction is the
reference-protein intercept from the training fold.  The prediction is therefore
constant *within* the held-out protein, yet the published pipeline ranks the
constant predictions by their data-row order inside each protein (`F.rp`) and then
computes one pooled AUROC.  The resulting "M0 protein effects only" LOO AUROC of
0.523 (Domainome prereg) is not a model discrimination at all: it is the AUROC of
residue row order.  Every within-protein AUROC of M0 is exactly 0.500 by
construction.

Two repairs are reported side by side
-------------------------------------
(a) Linear predictor + within-protein AUROC.
    Same protein-fixed-effect logistic fit as before (ridge 1e-3 on all
    non-intercept coefficients, features z-scored within protein).  The held-out
    protein is scored with x^T beta_(-p) only -- no intercept and no protein
    dummies.  AUROC is computed inside each held-out protein and then aggregated
    by (i) the number of sites (primary) and (ii) the unweighted median over
    proteins.  95% CIs are protein-level bootstrap (resampling proteins).

(b) Conditional logistic regression stratified by protein (exact conditional
    likelihood, no Breslow approximation).
    Each protein contributes the exact conditional likelihood of its observed
    case set given its number of cases; protein intercepts are eliminated.  This
    is the paired case-control likelihood (all case-control pairs inside a
    stratum, weighted), estimated with a dynamic-programming evaluation of the
    elementary symmetric polynomials.  The held-out protein is again scored with
    x^T beta_(-p), and AUROC is computed within that protein.

Both repairs use the same pools, feature blocks, within-protein z-scoring and AA
class dummies as code/73 and code/82, so the ladder is directly comparable.
The paper-order SeqDance rung (SeqDance added after RMSF, without the slope) is
also reproduced as M4b; the required new ladder adds SeqDance after the slope
(M6).

Also reported
-------------
* Exact reproduction of the old pooled pipeline for every pool/model.
* LRT with lam=0 (classical, unpenalized) vs the published ridge lam=1e-3 fit,
  with separation diagnostics; exact conditional LRT as a stratified alternative.
* A corrected AUROC implementation (average ranks / midranks).  The existing
  `F.auroc` uses 0.5..n-0.5 ranks in a Mann-Whitney formula that assumes 1..n
  ranks, which biases every AUROC downward by about 0.5/n_negative and breaks
  ties by row order.  This is documented as a separate finding.

Outputs (all new files, nothing in manuscript/ is touched)
    results/loo_fixed.tsv                 required: pool/model/method/n/auroc/CI/delta
    results/loo_m0_check.tsv              required: M0 per-protein vs pooled proof
    results/loo_fixed_perprotein.tsv      per-protein AUROCs (old, a, b)
    results/loo_fixed_increments.tsv      ladder increments + paired bootstrap CIs
    results/loo_fixed_lrt.tsv             lam=0 vs ridge LRT + conditional LRT
    results/loo_fixed_comparison.tsv      old published vs old-corrected vs new
    results/loo_fixed_summary.json        machine-readable summary

Run with:  python3 -I code/90_loo_fix.py
"""
import os
# Small-matrix BLAS calls in the DP loop are faster single-threaded.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import csv
import json
import pickle
import sys
import time
from collections import defaultdict

sys.dont_write_bytecode = True      # keep code/ free of new __pycache__ files

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, log_expit
from scipy.stats import chi2, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)                      # _features.labels() uses relative data paths

sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

RES = "results"
SEED = 20261126
B_BOOT = 2000

# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
print("[1/6] loading feature table and auxiliary annotations", flush=True)
S = pickle.load(open(os.path.join(RES, "positions_features.pkl"), "rb"))

# ConSurf: store the raw score, orient as -score exactly like code/73.
CONS = {}
for fn in os.listdir("data/processed/consurf"):
    dom = fn[:-4]
    for r in csv.DictReader(open(os.path.join("data/processed/consurf", fn)), delimiter="\t"):
        CONS[(dom, r["resseq"])] = float(r["score"])


def cons_of(rec):
    v = CONS.get((rec["dom"], rec["resseq"]))
    return -v if v is not None else np.nan


# SeqDance: identical loading / (domain,res_index)->(uniprot,pos) mapping and
# within-domain percentile rank as code/82_seqdance_analysis.py.
print("[2/6] attaching SeqDance predictions", flush=True)
_seqpred = {}
for r in csv.DictReader(open(os.path.join(RES, "seqdance_raw.tsv")), delimiter="\t"):
    _seqpred[(r["domain"], int(r["res_index"]))] = float(r["seqdance_rmsf"])
_seqmap = {}
for r in csv.DictReader(open(os.path.join(RES, "residue_slopes.tsv")), delimiter="\t"):
    if r["uniprot_pos"] == "NA":
        continue
    key = (r["domain"], int(r["res_index"]))
    if key in _seqpred:
        _seqmap[(r["uniprot"], int(r["uniprot_pos"]))] = _seqpred[key]
for k, rec in S.items():
    rec[("raw", "seqdance")] = _seqmap.get(k, np.nan)
    rec[("rank", "seqdance")] = np.nan
_bydom = defaultdict(list)
for k, rec in S.items():
    if rec[("raw", "seqdance")] == rec[("raw", "seqdance")]:
        _bydom[rec["dom"]].append(k)
for dom, keys in _bydom.items():
    vals = np.array([S[k][("raw", "seqdance")] for k in keys], float)
    ranks = F.rp(vals)
    for k, rv in zip(keys, ranks):
        S[k][("rank", "seqdance")] = float(rv)
print(f"    SeqDance mapped to {len(_seqmap)} UniProt positions", flush=True)

LAB = F.labels()


def domainome(sample):
    """Exact code/73 domainome() pool, with SeqDance added (all sites retained)."""
    prots = F.table(S, sample, "rank", ["slope", "rmsf320", "rsa", "seqdance"], lab=LAB)
    out = defaultdict(list)
    for u, v in prots.items():
        for p, y, vals in v:
            rec = S[(u, p)]
            c = cons_of(rec)
            if c != c:
                continue
            out[u].append((p, y, {"rsa": vals["rsa"], "rmsf320": vals["rmsf320"],
                                  "slope": vals["slope"], "seqdance": vals["seqdance"],
                                  "cons": c, "aa": rec["aa"]}))
    return {u: v for u, v in out.items() if 0 < sum(t[1] for t in v) < len(v)}


def protherm(sample, thr=1.0):
    """Exact code/73 protherm() pool, with SeqDance added."""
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
        vals = {f: rec[("rank", f)] for f in ("rsa", "rmsf320", "slope", "seqdance")}
        if any(x != x for x in vals.values()):
            continue
        out[k[0]].append((k[1], abs(float(np.mean(v))) >= thr,
                          dict(vals, cons=c, aa=rec["aa"])))
    return {u: v for u, v in out.items() if 0 < sum(t[1] for t in v) < len(v)}


POOLS = [
    ("Domainome|prereg", domainome("prereg"), (18, 661)),
    ("Domainome|all", domainome("all"), (20, 1207)),
    ("ProTherm|ddG|>=1.0|prereg", protherm("prereg"), (21, 372)),
    ("ProTherm|ddG|>=1.0|all", protherm("all"), (24, 490)),
]
for nm, pr, expect in POOLS:
    n_sites = sum(len(v) for v in pr.values())
    assert (len(pr), n_sites) == expect, (nm, len(pr), n_sites, expect)
    print(f"    {nm:30s} {len(pr):2d} proteins  {n_sites:4d} sites  "
          f"{sum(int(t[1]) for v in pr.values() for t in v):3d} positives", flush=True)

# --------------------------------------------------------------------------
# design / fitting
# --------------------------------------------------------------------------
AA_CLASS = {}
for a in "AVILMFWC":
    AA_CLASS[a] = "hydrophobic"
AA_CLASS["G"] = "gly"
AA_CLASS["P"] = "pro"
for a in "STNQ":
    AA_CLASS[a] = "polar"
for a in "DEKRH":
    AA_CLASS[a] = "charged"
AA_CLASS["Y"] = "aromatic"
# pro is the reference level, exactly as code/73 and code/82.
AA_LEVELS = ["hydrophobic", "aromatic", "polar", "charged", "gly", "pro"]
CONT = ("rsa", "cons", "rmsf320", "slope", "seqdance")


def zwithin(vals_by_prot):
    out = {}
    for u, vs in vals_by_prot.items():
        a = np.array(vs, float)
        out[u] = (a - a.mean()) / (a.std() + 1e-12) if len(a) > 2 else a * 0
    return out


def design_blocks(prots, feats):
    """Feature matrix (no protein dummies), y, protein index, units, column names."""
    units = sorted(prots)
    z = {f: zwithin({u: [p[2][f] for p in prots[u]] for u in units})
         for f in CONT if f in feats}
    blocks, cols = [], []
    for f in feats:
        if f == "_aa":
            for lv in AA_LEVELS[:-1]:
                col = []
                for u in units:
                    col += [1.0 if AA_CLASS.get(p[2]["aa"]) == lv else 0.0
                            for p in prots[u]]
                blocks.append(np.array(col, float))
                cols.append(f"aa_{lv}")
        else:
            col = []
            for u in units:
                col += list(z[f][u])
            blocks.append(np.array(col, float))
            cols.append(f)
    n = sum(len(prots[u]) for u in units)
    Xfeat = np.array(blocks).T if blocks else np.zeros((n, 0))
    y, pidx = [], []
    for j, u in enumerate(units):
        for p, lab, vals in prots[u]:
            y.append(int(lab))
            pidx.append(j)
    return Xfeat, np.array(y, int), np.array(pidx), units, cols


def fit_fe(X, y, lam=1e-3, iters=300):
    """Protein-FE logistic by Newton with step halving.

    Returns b, unpenalized loglik, penalized loglik, fitted mu, iterations,
    converged flag, Hessian condition number.  `b` is [intercept, X coefs].
    """
    n, p = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    b = np.zeros(p + 1)
    pen = np.full(p + 1, lam)
    pen[0] = 0.0

    def objective(bb):
        e = Xb @ bb
        return -float(np.sum(y * e + log_expit(-e))) + 0.5 * float(np.sum(pen * bb * bb))

    converged = False
    it = 0
    for it in range(iters):
        eta = Xb @ b
        mu = expit(eta)
        W = mu * (1 - mu) + 1e-12
        g = Xb.T @ (y - mu) - pen * b
        H = (Xb * W[:, None]).T @ Xb + np.diag(pen)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        f0 = objective(b)
        alpha = 1.0
        for _ in range(50):
            if objective(b + alpha * step) <= f0 + 1e-6 * alpha * float(g @ step):
                break
            alpha *= 0.5
        b = b + alpha * step
        if np.max(np.abs(alpha * step)) < 1e-9:
            converged = True
            break
    eta = Xb @ b
    mu = expit(eta)
    ll = float(np.sum(y * eta + log_expit(-eta)))
    ll_pen = ll - 0.5 * float(np.sum(pen * b * b))
    W = mu * (1 - mu) + 1e-12
    H = (Xb * W[:, None]).T @ Xb + np.diag(pen)
    try:
        cond = float(np.linalg.cond(H))
    except np.linalg.LinAlgError:
        cond = np.inf
    return b, ll, ll_pen, mu, it, converged, cond


def cond_nll_grad(beta, Xs, ys):
    """Negative exact conditional log-likelihood and its gradient.

    For a stratum with n items and k cases:
        log L = sum_cases theta - log e_k(exp(theta))
    The elementary symmetric polynomial e_k and the marginal inclusion
    probabilities are computed with forward/backward dynamic programming, which
    is exact (not Breslow).
    """
    p = len(beta)
    ll = 0.0
    g = np.zeros(p)
    for X, y in zip(Xs, ys):
        n = len(y)
        k = int(y.sum())
        if k == 0 or k == n:
            continue
        th = X @ beta
        m = float(th.max())
        w = np.exp(th - m)
        A = np.zeros((n + 1, k + 1))
        A[0, 0] = 1.0
        for i in range(n):
            A[i + 1] = A[i].copy()
            A[i + 1, 1:] += w[i] * A[i, :-1]
        D = A[n, k]
        ll += float(th[y == 1].sum()) - (k * m + np.log(D))
        B = np.zeros((n + 1, k + 1))
        B[n, 0] = 1.0
        for i in range(n - 1, -1, -1):
            B[i] = B[i + 1].copy()
            B[i, 1:] += w[i] * B[i + 1, :-1]
        pv = np.zeros(n)
        rev = k - 1 - np.arange(k)
        for i in range(n):
            e = float(np.dot(A[i, :k], B[i + 1, rev]))
            pv[i] = w[i] * e / D
        g += X[y == 1].sum(0) - pv @ X
    return -ll, -g


def cond_null_nll(y, pidx):
    """Negative conditional log-likelihood at beta=0: sum log C(n_s, k_s)."""
    s = 0.0
    for j in sorted(set(pidx)):
        yy = y[pidx == j]
        n, k = len(yy), int(yy.sum())
        s += gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return float(s)


def cond_fit(X, y, pidx):
    """Exact conditional logistic fit (L-BFGS-B, analytic gradient)."""
    p = X.shape[1]
    if p == 0:
        return np.zeros(0), cond_null_nll(y, pidx), 0.0, True, 0
    Xs = [X[pidx == j] for j in sorted(set(pidx))]
    ys = [y[pidx == j] for j in sorted(set(pidx))]
    res = minimize(lambda b: cond_nll_grad(b, Xs, ys), np.zeros(p), jac=True,
                   method="L-BFGS-B",
                   options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 5000, "maxfun": 20000})
    return res.x, float(res.fun), float(np.max(np.abs(res.jac))), bool(res.success), int(res.nit)


def auroc_correct(y, s):
    """AUROC with average ranks (midranks) for ties; no rank-offset error."""
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
# (name, feature block, reference model for LR tests)
MODELS = [
    ("M0 protein only", [], None),
    ("M1 + RSA", ["rsa"], "M0 protein only"),
    ("M2 + conservation", ["rsa", "cons"], "M1 + RSA"),
    ("M3 + AA class", ["rsa", "cons", "_aa"], "M2 + conservation"),
    ("M4 + RMSF@320", ["rsa", "cons", "_aa", "rmsf320"], "M3 + AA class"),
    ("M5 + slope", ["rsa", "cons", "_aa", "rmsf320", "slope"], "M4 + RMSF@320"),
    ("M6 + slope + SeqDance",
     ["rsa", "cons", "_aa", "rmsf320", "slope", "seqdance"], "M5 + slope"),
    # Paper-order SeqDance rung (code/82): SeqDance after RMSF, no slope.
    ("M4b + SeqDance (paper order, no slope)",
     ["rsa", "cons", "_aa", "rmsf320", "seqdance"], "M4 + RMSF@320"),
]
MODEL_NAMES = [m[0] for m in MODELS]
MAIN_CHAIN = ["M0 protein only", "M1 + RSA", "M2 + conservation", "M3 + AA class",
              "M4 + RMSF@320", "M5 + slope", "M6 + slope + SeqDance"]
EXTRA_CHAIN = [("M4 + RMSF@320", "M4b + SeqDance (paper order, no slope)")]


def loo_all(prots, feats):
    """Old pooled pipeline + repair (a) + repair (b), all on the same folds."""
    Xfeat, y, pidx, units, cols = design_blocks(prots, feats)
    n = len(y)
    pfeat = Xfeat.shape[1]
    dums = np.array([(pidx == j).astype(float) for j in range(1, len(units))]).T
    X = np.hstack([Xfeat, dums]) if dums.size else Xfeat

    pred_old = np.zeros(n)
    score_a = np.zeros(n)
    score_b = np.zeros(n)
    fold_diag = []
    for j, u in enumerate(units):
        tr = pidx != j
        te = pidx == j
        t0 = time.time()
        b, ll, llp, mu, it, conv, cond = fit_fe(X[tr], y[tr], lam=1e-3)
        pred_old[te] = np.hstack([np.ones((int(te.sum()), 1)), X[te]]) @ b
        if pfeat > 0:
            score_a[te] = Xfeat[te] @ b[1:1 + pfeat]
            beta_b, nll_b, gmax_b, ok_b, nit_b = cond_fit(Xfeat[tr], y[tr], pidx[tr])
            score_b[te] = Xfeat[te] @ beta_b
        else:
            beta_b, nll_b, gmax_b, ok_b, nit_b = np.zeros(0), 0.0, 0.0, True, 0
            score_a[te] = 0.0
            score_b[te] = 0.0
        fold_diag.append({"protein": u, "fe_folds": int(it), "fe_converged": bool(conv),
                          "fe_cond": cond, "cond_success": bool(ok_b),
                          "cond_nit": int(nit_b), "cond_max_grad": gmax_b,
                          "cond_max_abs_beta": float(np.max(np.abs(beta_b))) if pfeat else 0.0,
                          "seconds": time.time() - t0})

    # --- old published pipeline: within-protein ordinal rank of the prediction,
    #     then one pooled F.auroc (which also has the 0.5-rank offset).
    pred_old_ranked = pred_old.copy()
    start = 0
    for u in units:
        nn = len(prots[u])
        pred_old_ranked[start:start + nn] = F.rp(pred_old_ranked[start:start + nn])
        start += nn
    old_pooled = float(F.auroc(y, pred_old_ranked))
    old_pooled_correct = float(auroc_correct(y, pred_old_ranked))

    per = {"old": [], "old_correct": [], "a": [], "b": [], "roworder": []}
    start = 0
    for u in units:
        nn = len(prots[u])
        yy = y[start:start + nn]
        per["old"].append((nn, float(F.auroc(yy, pred_old_ranked[start:start + nn]))))
        per["old_correct"].append((nn, float(auroc_correct(yy, pred_old_ranked[start:start + nn]))))
        per["a"].append((nn, float(auroc_correct(yy, score_a[start:start + nn]))))
        per["b"].append((nn, float(auroc_correct(yy, score_b[start:start + nn]))))
        per["roworder"].append((nn, float(auroc_correct(yy, np.arange(nn)))))
        start += nn
    return {"per": per, "old_pooled": old_pooled,
            "old_pooled_correct": old_pooled_correct,
            "y": y, "pidx": pidx, "units": units, "cols": cols,
            "pred_old_ranked": pred_old_ranked, "score_a": score_a, "score_b": score_b,
            "fold_diag": fold_diag, "n_sites": n, "n_pos": int(y.sum())}


def agg(per):
    w = np.array([n for n, _ in per], float)
    a = np.array([v for _, v in per], float)
    return float(np.sum(w * a) / np.sum(w)), float(np.median(a))


def boot_block(per_by_key, seed):
    """Protein-level bootstrap, same resampled proteins for all keys."""
    keys = list(per_by_key)
    n = np.array([x[0] for x in per_by_key[keys[0]]], float)
    N = len(n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(B_BOOT, N))
    nmat = n[idx]
    out = {}
    for key, per in per_by_key.items():
        a = np.array([x[1] for x in per], float)
        a = np.where(np.isnan(a), 0.5, a)   # pools guarantee both classes; safety
        W = float(np.sum(n * a) / np.sum(n))
        M = float(np.median(a))
        amat = a[idx]
        Wb = (nmat * amat).sum(1) / nmat.sum(1)
        Mb = np.median(amat, axis=1)
        out[key] = {
            "weighted": W, "median": M,
            "weighted_boot": Wb, "median_boot": Mb,
            "ci_w": (float(np.percentile(Wb, 2.5)), float(np.percentile(Wb, 97.5))),
            "ci_m": (float(np.percentile(Mb, 2.5)), float(np.percentile(Mb, 97.5))),
        }
    return out


# --------------------------------------------------------------------------
# run LOO for all pools
# --------------------------------------------------------------------------
print("[3/6] leave-one-protein-out, old pipeline and both repairs", flush=True)
LOO = {}
t_start = time.time()
for pool_name, prots, _ in POOLS:
    print(f"\n  === {pool_name} ===", flush=True)
    LOO[pool_name] = {}
    for model_name, feats, _prev in MODELS:
        t0 = time.time()
        r = loo_all(prots, feats)
        LOO[pool_name][model_name] = r
        wa, ma = agg(r["per"]["a"])
        wb, mb = agg(r["per"]["b"])
        print(f"    {model_name:42s} old {r['old_pooled']:.4f} "
              f"| a {wa:.4f} (med {ma:.4f}) | b {wb:.4f} (med {mb:.4f}) "
              f"[{time.time()-t0:.1f}s]", flush=True)
print(f"\n  LOO total {time.time()-t_start:.1f}s", flush=True)

# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------
print("[4/6] protein-level bootstrap", flush=True)
BOOT = {}
for pi, (pool_name, prots, _) in enumerate(POOLS):
    per_by_key = {}
    for model_name, _, _ in MODELS:
        for method in ("a", "b"):
            per_by_key[(model_name, method)] = LOO[pool_name][model_name]["per"][method]
    BOOT[pool_name] = boot_block(per_by_key, SEED + pi)

# --------------------------------------------------------------------------
# old published numbers for the delta_vs_previous column
# --------------------------------------------------------------------------
OLD_PUB = {}
_old_name_map = {
    "M0 protein only": "M0 protein only",
    "M1 + RSA": "M1 + RSA",
    "M2 + conservation": "M2 + conservation",
    "M3 + AA class": "M3 + wild-type AA class",
    "M4 + RMSF@320": "M4 + RMSF@320",
    "M5 + slope": "M5 + slope",
}
for r in csv.DictReader(open(os.path.join(RES, "multivariable.tsv")), delimiter="\t"):
    OLD_PUB[(r["pool"], r["model"])] = float(r["loo_auroc"])
_old_seqdance = {}
for r in csv.DictReader(open(os.path.join(RES, "seqdance_benchmark.tsv")), delimiter="\t"):
    if r["analysis"] == "LOO + SeqDance":
        _old_seqdance["Domainome|prereg"] = float(r["value"])


def old_reference(pool_name, model_name):
    if model_name in _old_name_map:
        return OLD_PUB.get((pool_name, _old_name_map[model_name]))
    if model_name.startswith("M4b"):
        return _old_seqdance.get(pool_name)
    return None


# --------------------------------------------------------------------------
# write loo_fixed.tsv (required)
# --------------------------------------------------------------------------
print("[5/6] writing result tables", flush=True)


def fmt(x, nd=6):
    return "NA" if x is None else f"{x:.{nd}f}"


with open(os.path.join(RES, "loo_fixed.tsv"), "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "model", "method", "n_proteins", "loo_auroc",
                "ci_lo", "ci_hi", "delta_vs_previous"])
    for pool_name, prots, _ in POOLS:
        for model_name in MODEL_NAMES:
            ref = old_reference(pool_name, model_name)
            for method in ("a", "b"):
                b = BOOT[pool_name][(model_name, method)]
                delta = None if ref is None else b["weighted"] - ref
                w.writerow([pool_name, model_name, method, len(prots),
                            fmt(b["weighted"]), fmt(b["ci_w"][0]), fmt(b["ci_w"][1]),
                            fmt(delta)])

# --------------------------------------------------------------------------
# write loo_m0_check.tsv (required)
# --------------------------------------------------------------------------
with open(os.path.join(RES, "loo_m0_check.tsv"), "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["level", "pool", "protein", "n_sites", "n_positives",
                "auroc_m0_correct", "auroc_m0_fauroc", "row_order_auroc_correct", "note"])
    for pool_name, prots, _ in POOLS:
        r = LOO[pool_name]["M0 protein only"]
        start = 0
        for k, u in enumerate(r["units"]):
            nn = len(prots[u])
            yy = r["y"][start:start + nn]
            w.writerow(["protein", pool_name, u, nn, int(yy.sum()),
                        fmt(r["per"]["a"][k][1], 4),
                        fmt(r["per"]["old"][k][1], 4),
                        fmt(r["per"]["roworder"][k][1], 4),
                        "constant predictor: correct AUROC is exactly 0.5; "
                        "F.auroc value is row-order tie-breaking"])
            start += nn
        w.writerow(["pooled", pool_name, "ALL", r["n_sites"], r["n_pos"],
                    "0.500000", fmt(r["old_pooled"], 6), fmt(r["old_pooled_correct"], 6),
                    "published pooled LOO AUROC (F.auroc) equals the AUROC of "
                    "within-protein row order; correct global AUROC on the same "
                    "within-protein row-order ranks shown next"])

# --------------------------------------------------------------------------
# write per-protein table
# --------------------------------------------------------------------------
with open(os.path.join(RES, "loo_fixed_perprotein.tsv"), "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "model", "method", "protein", "n_sites", "n_positives", "auroc"])
    for pool_name, prots, _ in POOLS:
        for model_name in MODEL_NAMES:
            r = LOO[pool_name][model_name]
            for method in ("old", "old_correct", "a", "b"):
                for k, u in enumerate(r["units"]):
                    nn = r["per"][method][k][0]
                    pos = int(r["y"][r["pidx"] == k].sum())
                    w.writerow([pool_name, model_name, method, u, nn, pos,
                                fmt(r["per"][method][k][1], 6)])

# --------------------------------------------------------------------------
# write increments with paired bootstrap CIs
# --------------------------------------------------------------------------
with open(os.path.join(RES, "loo_fixed_increments.tsv"), "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "method", "model_from", "model_to", "delta_weighted",
                "ci_lo", "ci_hi", "delta_median", "med_ci_lo", "med_ci_hi",
                "boot_frac_delta_le_0"])
    chains = list(zip(MAIN_CHAIN[:-1], MAIN_CHAIN[1:])) + EXTRA_CHAIN
    for pool_name, prots, _ in POOLS:
        for method in ("a", "b"):
            for m_from, m_to in chains:
                if m_from not in LOO[pool_name] or m_to not in LOO[pool_name]:
                    continue
                b1 = BOOT[pool_name][(m_from, method)]
                b2 = BOOT[pool_name][(m_to, method)]
                dW = b2["weighted"] - b1["weighted"]
                dM = b2["median"] - b1["median"]
                dWb = b2["weighted_boot"] - b1["weighted_boot"]
                dMb = b2["median_boot"] - b1["median_boot"]
                w.writerow([pool_name, method, m_from, m_to,
                            fmt(dW), fmt(np.percentile(dWb, 2.5)), fmt(np.percentile(dWb, 97.5)),
                            fmt(dM), fmt(np.percentile(dMb, 2.5)), fmt(np.percentile(dMb, 97.5)),
                            fmt(float(np.mean(dWb <= 0)), 4)])

# --------------------------------------------------------------------------
# write comparison table (old published / old corrected / new)
# --------------------------------------------------------------------------
with open(os.path.join(RES, "loo_fixed_comparison.tsv"), "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "model", "old_published_fauroc", "old_corrected_auroc",
                "old_n_negatives", "rank_offset_correction", "new_a_weighted",
                "new_a_median", "new_b_weighted", "new_b_median",
                "delta_a_vs_old_published", "delta_b_vs_old_published", "note"])
    for pool_name, prots, _ in POOLS:
        for model_name in MODEL_NAMES:
            r = LOO[pool_name][model_name]
            nneg = r["n_sites"] - r["n_pos"]
            ref = old_reference(pool_name, model_name)
            ba = BOOT[pool_name][(model_name, "a")]
            bb = BOOT[pool_name][(model_name, "b")]
            note = ""
            if model_name.startswith("M6"):
                note = "no published counterpart (slope and SeqDance never combined)"
            if model_name.startswith("M4b") and ref is None:
                note = "published SeqDance ladder exists only for Domainome|prereg"
            w.writerow([pool_name, model_name,
                        fmt(r["old_pooled"], 6), fmt(r["old_pooled_correct"], 6),
                        nneg, fmt(0.5 / nneg, 6),
                        fmt(ba["weighted"]), fmt(ba["median"]),
                        fmt(bb["weighted"]), fmt(bb["median"]),
                        fmt(None if ref is None else ba["weighted"] - ref),
                        fmt(None if ref is None else bb["weighted"] - ref),
                        note])

# --------------------------------------------------------------------------
# full-data likelihood-ratio tests: lam=0 vs ridge vs exact conditional
# --------------------------------------------------------------------------
print("[6/6] full-data LRT diagnostics (lam=0 vs ridge vs conditional)", flush=True)
LRT_ROWS = []
for pool_name, prots, _ in POOLS:
    cache = {}
    for model_name, feats, _prev in MODELS:
        Xfeat, y, pidx, units, cols = design_blocks(prots, feats)
        pfeat = Xfeat.shape[1]
        dums = np.array([(pidx == j).astype(float) for j in range(1, len(units))]).T
        X = np.hstack([Xfeat, dums]) if dums.size else Xfeat
        b0, ll0, pll0, mu0, it0, conv0, cond0 = fit_fe(X, y, lam=0.0)
        b1, ll1, pll1, mu1, it1, conv1, cond1 = fit_fe(X, y, lam=1e-3)
        beta_c, nll_c, gmax_c, ok_c, nit_c = cond_fit(Xfeat, y, pidx)
        k = X.shape[1] + 1
        n_extreme = int(((mu0 < 1e-8) | (mu0 > 1 - 1e-8)).sum())
        sep = bool((not conv0) or (np.max(np.abs(b0)) > 10) or n_extreme > 0
                   or cond0 > 1e10)
        cache[model_name] = dict(k=k, ll0=ll0, ll1=ll1, pll1=pll1,
                                 maxb0=float(np.max(np.abs(b0))), n_extreme=n_extreme,
                                 cond0=cond0, conv0=conv0, sep=sep,
                                 nll_c=nll_c, maxb_c=float(np.max(np.abs(beta_c))) if pfeat else 0.0,
                                 gmax_c=gmax_c, ok_c=ok_c, nit_c=nit_c)
        print(f"    {pool_name:30s} {model_name:42s} k={k:2d} "
              f"LL0={ll0:9.2f} LLridge={ll1:9.2f} sep={sep}", flush=True)
    # conditional null (M0) is the NLL of the no-feature conditional model
    cond_null = cache["M0 protein only"]["nll_c"]
    for model_name, feats, prev_name in MODELS:
        c = cache[model_name]
        if prev_name is not None and prev_name in cache:
            pc = cache[prev_name]
            df = c["k"] - pc["k"]
            lr0 = 2 * (c["ll0"] - pc["ll0"])
            lrr = 2 * (c["ll1"] - pc["ll1"])
            lrp = 2 * (c["pll1"] - pc["pll1"])
            lrc = 2 * (pc["nll_c"] - c["nll_c"])
            p0 = float(chi2.sf(max(lr0, 0), df))
            pr = float(chi2.sf(max(lrr, 0), df))
            pp = float(chi2.sf(max(lrp, 0), df))
            pcv = float(chi2.sf(max(lrc, 0), df))
        else:
            df = lr0 = lrr = lrp = lrc = p0 = pr = pp = pcv = None
        LRT_ROWS.append(dict(
            pool=pool_name, model=model_name, prev_model=prev_name or "",
            k_params=c["k"], df_vs_prev=df,
            loglik_lam0=c["ll0"], loglik_ridge_unpen=c["ll1"],
            loglik_ridge_pen=c["pll1"],
            LR_lam0=lr0, LR_ridge=lrr, LR_ridge_penalized=lrp,
            LR_ridge_minus_lam0=None if (lr0 is None) else lrr - lr0,
            p_lam0=p0, p_ridge=pr, p_ridge_penalized=pp,
            max_abs_beta_lam0=c["maxb0"], n_extreme_fitted=c["n_extreme"],
            hessian_condition=c["cond0"], converged_lam0=c["conv0"],
            separation_flag=c["sep"],
            cond_loglik=-c["nll_c"], cond_LR=lrc, cond_p=pcv,
            cond_max_abs_beta=c["maxb_c"], cond_max_grad=c["gmax_c"],
            cond_converged=c["ok_c"], cond_iterations=c["nit_c"],
            cond_null_loglik=-cond_null,
        ))

with open(os.path.join(RES, "loo_fixed_lrt.tsv"), "w", newline="") as fh:
    cols = list(LRT_ROWS[0].keys())
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=cols)
    w.writeheader()
    for r in LRT_ROWS:
        w.writerow({k: (fmt(v) if isinstance(v, (float, np.floating)) else
                        ("NA" if v is None else v)) for k, v in r.items()})

# --------------------------------------------------------------------------
# machine-readable summary
# --------------------------------------------------------------------------
summary = {"seed": SEED, "bootstrap_B": B_BOOT, "pools": {}}
for pool_name, prots, _ in POOLS:
    psum = {"n_proteins": len(prots),
            "n_sites": sum(len(v) for v in prots.values()),
            "n_positives": sum(int(t[1]) for v in prots.values() for t in v),
            "models": {}}
    for model_name in MODEL_NAMES:
        r = LOO[pool_name][model_name]
        entry = {"old_pooled_fauroc": r["old_pooled"],
                 "old_pooled_correct": r["old_pooled_correct"]}
        for method in ("a", "b"):
            b = BOOT[pool_name][(model_name, method)]
            entry[method] = {"weighted": b["weighted"], "weighted_ci": b["ci_w"],
                             "median": b["median"], "median_ci": b["ci_m"]}
        entry["old_reference"] = old_reference(pool_name, model_name)
        psum["models"][model_name] = entry
    summary["pools"][pool_name] = psum
summary["m0"] = {}
for pool_name, prots, _ in POOLS:
    r = LOO[pool_name]["M0 protein only"]
    summary["m0"][pool_name] = {
        "published_pooled_fauroc": r["old_pooled"],
        "pooled_auroc_of_row_order_correct": r["old_pooled_correct"],
        "per_protein_auroc_correct_min": float(np.min([v for _, v in r["per"]["a"]])),
        "per_protein_auroc_correct_max": float(np.max([v for _, v in r["per"]["a"]])),
        "n_proteins": len(r["units"]),
    }
with open(os.path.join(RES, "loo_fixed_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=1)

# fold diagnostics (audit trail)
with open(os.path.join(RES, "loo_fixed_fold_diagnostics.tsv"), "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "model", "protein", "fe_iterations", "fe_converged",
                "fe_hessian_condition", "cond_success", "cond_iterations",
                "cond_max_grad", "cond_max_abs_beta", "seconds"])
    for pool_name, prots, _ in POOLS:
        for model_name in MODEL_NAMES:
            for d in LOO[pool_name][model_name]["fold_diag"]:
                w.writerow([pool_name, model_name, d["protein"], d["fe_folds"],
                            d["fe_converged"], fmt(d["fe_cond"], 3),
                            d["cond_success"], d["cond_nit"],
                            fmt(d["cond_max_grad"], 3), fmt(d["cond_max_abs_beta"], 4),
                            fmt(d["seconds"], 2)])

print("\nwrote:")
for fn in ("loo_fixed.tsv", "loo_m0_check.tsv", "loo_fixed_perprotein.tsv",
           "loo_fixed_increments.tsv", "loo_fixed_comparison.tsv",
           "loo_fixed_lrt.tsv", "loo_fixed_summary.json",
           "loo_fixed_fold_diagnostics.tsv"):
    print("  results/" + fn)
print(f"done in {time.time()-t_start:.1f}s")
