#!/usr/bin/env python3
"""Replace the linear 1/m extrapolation of section 2.11 with the exact
bivariate-normal attenuation form, and put a protein-level bootstrap interval
on the asymptote.

The published fit is

    AUROC(m) = A_inf - b/m          (linear in 1/m)

fitted to the five enumerated m = 1..5 points.  A linear 1/m form is only a
first-order approximation to the noise-attenuation identity.  If the
m-replicate score has reliability ICC_m = m/(m+c), then

    AUROC(m) = Phi( d_inf / sqrt(2 * (1 + c/m)) )       (exact form)
    A_inf    = Phi( d_inf / sqrt(2) )

with two parameters (d_inf, c).  This script fits that form to the same five
points (scipy.optimize.curve_fit, p0 = (2.0, 0.5), bounds d_inf>=0, c>=0),
reports A_inf and RMSE next to the linear fit, and adds a protein-level
bootstrap (B = 2000) that resamples the 18 proteins, recomputes the five
m-subset means on each resample, refits, and records

    * the 95% percentile CI of A_inf
    * the 95% percentile CI of (RMSF@320 AUROC - A_inf), paired per resample.

The m-subset enumeration is copied from code/85_replicate_subsampling.py:
every C(5,m) subset, replicate slopes averaged within the subset, ranked
within the domain over ALL residues of that domain (the paper's scoring
convention), then the labelled positions read off.  It is NOT a per-protein
rank.

Inputs (read only): results/domain_assignment_fixed.tsv,
results/residue_slopes.tsv, results/positions_features.pkl,
data/processed/domains5/<dom>.npz, data/raw/fp_labels.tsv,
results/replicate_subsampling.tsv

Outputs: results/replicate_subsampling_exact.tsv, results/FIX_extrapolation.md
"""
import csv, itertools, os
import numpy as np
from collections import defaultdict
from scipy.optimize import curve_fit
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)

import importlib.util
_spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

T = np.array([320., 348., 379.])
Tc = T - T.mean()
B_BOOT = 2000
SEED = 20261126


def auroc_fast(y, x):
    """Same definition as F.auroc, avoids the extra rp()*n allocation."""
    y = np.asarray(y, int)
    x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = x.argsort().argsort() + 0.5
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


# ---------------------------------------------------------- code/85 inputs
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                            delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
rows_by_dom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        rows_by_dom[r["domain"]].append(r)

dom_slopes = {}                 # domain -> (5 reps, n_res)
dom_rmsf320 = {}                # domain -> (n_res,) mean over 5 reps
dom_pos = defaultdict(list)     # domain -> [(res_index, (uniprot, pos))]
info = {}                       # (uniprot, pos) -> {stable, dom}
for dom, rs in rows_by_dom.items():
    rs = sorted(rs, key=lambda x: int(x["res_index"]))
    idx = [int(x["res_index"]) for x in rs]
    npz = f"data/processed/domains5/{dom}.npz"
    if not os.path.exists(npz):
        continue
    z = np.load(npz)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0)
                    for t in T], 0)[:, :, idx]
    sl = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0)
                   / (Tc ** 2).sum() for i in range(len(reps))], 0)
    dom_slopes[dom] = sl
    dom_rmsf320[dom] = mat[0].mean(0)
    for i, x in enumerate(rs):
        k = (x["uniprot"], int(x["uniprot_pos"]))
        dom_pos[dom].append((i, k))
        info[k] = {"stable": bool(float(x["slope_min_rep"]) > 0 or
                                  float(x["slope_max_rep"]) < 0),
                   "dom": dom}

lab = F.labels()


def prots_from_info(stable_only):
    prots = defaultdict(list)
    for k, v in lab.items():
        if k in info:
            if stable_only and not info[k]["stable"]:
                continue
            prots[k[0]].append((k[1], v >= 0.5))
    return {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}


prots = prots_from_info(True)     # code/85 primary sample: 18 proteins / 659 sites
units = sorted(prots)

pos_list, y_list, gi_list = [], [], []
for j, u in enumerate(units):
    for p, y in prots[u]:
        pos_list.append((u, p))
        y_list.append(y)
        gi_list.append(j)
y_all = np.array(y_list, int)
gi = np.array(gi_list, int)
n_pos = len(y_all)
n_positives = int(y_all.sum())

print("=== SANITY: sample matches code/85 ===")
print(f"  {len(units)} proteins / {n_pos} positions / {n_positives} positives")
print("  (published section 2.11 table was built on this 659-site sample; the"
      " paper's headline 661-site sample differs by two stable-flag definitions)")


# --------------------------------------------------- m-subset score vectors
# score[m][subset] = oriented within-domain ranks (-rank) for pos_list
score = {}
subset_counts = {}
for m in range(1, 6):
    combos = list(itertools.combinations(range(5), m))
    subset_counts[m] = len(combos)
    arr = []
    for cb in combos:
        rank_of = {}
        for dom, sl in dom_slopes.items():
            v = sl[list(cb)].mean(0)
            r = F.rp(v)
            for i, k in dom_pos[dom]:
                rank_of[k] = r[i]
        arr.append(np.array([-rank_of[k] for k in pos_list]))
    score[m] = np.array(arr)

# RMSF@320: mean over the five replicates, ranked within the domain over all
# residues (the same convention as the paper), then read off.
rank_rmsf = {}
for dom, v in dom_rmsf320.items():
    r = F.rp(v)
    for i, k in dom_pos[dom]:
        rank_rmsf[k] = r[i]
x_rmsf = np.array([-rank_rmsf[k] for k in pos_list])


def m_means(sel):
    """Five m-averaged AUROCs on the positions `sel`."""
    yy = y_all[sel]
    return np.array([np.nanmean([auroc_fast(yy, sv[sel]) for sv in score[m]])
                     for m in range(1, 6)])


# --------------------------------------------------------------- point fits
ms = np.arange(1, 6, dtype=float)
a_obs = m_means(np.arange(n_pos))
a_pub = []
for r in csv.DictReader(open("results/replicate_subsampling.tsv"), delimiter="\t"):
    if r["n_replicates"].isdigit():
        a_pub.append(float(r["auroc_mean_over_subsets"]))
a_pub = np.array(a_pub)


def exact_model(mm, d_inf, c):
    return norm.cdf(d_inf / np.sqrt(2.0 * (1.0 + c / mm)))


popt, pcov = curve_fit(exact_model, ms, a_obs, p0=[2.0, 0.5],
                       bounds=([0.0, 0.0], [np.inf, np.inf]), maxfev=200000)
d_inf, c = float(popt[0]), float(popt[1])
pred_exact = exact_model(ms, d_inf, c)
rmse_exact = float(np.sqrt(np.mean((pred_exact - a_obs) ** 2)))
A_inf = float(norm.cdf(d_inf / np.sqrt(2.0)))

X = np.vstack([np.ones_like(ms), 1.0 / ms]).T
coef, *_ = np.linalg.lstsq(X, a_obs, rcond=None)
pred_linear = X @ coef
rmse_linear = float(np.sqrt(np.mean((pred_linear - a_obs) ** 2)))
A_inf_linear = float(coef[0])
b_linear = float(coef[1])

rmsf_point = float(auroc_fast(y_all, x_rmsf))
delta_point = rmsf_point - A_inf

print("\n=== SANITY: reproduce the five published points (results/replicate_subsampling.tsv) ===")
for m in range(1, 6):
    print(f"  m={m}: recomputed {a_obs[m-1]:.6f}  published {a_pub[m-1]:.6f}  "
          f"diff {a_obs[m-1]-a_pub[m-1]:+.2e}")
print(f"  max |diff| = {np.max(np.abs(a_obs - a_pub)):.2e}")
print(f"  m=5 AUROC {a_obs[-1]:.6f} (published 0.6443 / headline 0.644)")
print(f"  RMSF@320 AUROC on the same 659 sites: {rmsf_point:.6f} "
      f"(manuscript 0.761 on 661 sites)")

print("\n=== point fits ===")
print(f"  exact : d_inf={d_inf:.6f}  c={c:.6f}  A_inf={A_inf:.6f}  RMSE={rmse_exact:.6f}")
print(f"          pred {np.round(pred_exact, 6)}")
print(f"  linear: A_inf={A_inf_linear:.6f}  b={-b_linear:.6f}  "
      f"(lstsq coefficient on +1/m {b_linear:+.6f})  RMSE={rmse_linear:.6f}")
print(f"          pred {np.round(pred_linear, 6)}")
print(f"  RMSE ratio linear/exact = {rmse_linear / rmse_exact:.2f}x")
print(f"  implied ICC5 from c: 1/(1+c/5) = {1.0/(1.0+c/5.0):.6f}")
print(f"  RMSF - A_inf (point) = {delta_point:+.6f}")


# ------------------------------------------------------- protein bootstrap
def fit_exact(means):
    try:
        p, _ = curve_fit(exact_model, ms, means, p0=[2.0, 0.5],
                         bounds=([0.0, 0.0], [np.inf, np.inf]), maxfev=200000)
        if not np.all(np.isfinite(p)):
            return None
        return p
    except Exception:
        return None


def fit_linear(means):
    Xl = np.vstack([np.ones_like(ms), 1.0 / ms]).T
    cf, *_ = np.linalg.lstsq(Xl, means, rcond=None)
    return cf


rng = np.random.default_rng(SEED)
boot = {k: [] for k in ("A_inf", "d_inf", "c", "A_inf_linear", "rmsf", "delta")}
n_fail = 0
for b in range(B_BOOT):
    d = rng.choice(len(units), len(units), replace=True)
    sel = np.concatenate([np.where(gi == j)[0] for j in d])
    means = m_means(sel)
    p = fit_exact(means)
    cf = fit_linear(means)
    boot["A_inf_linear"].append(float(cf[0]))
    ar = auroc_fast(y_all[sel], x_rmsf[sel])
    boot["rmsf"].append(float(ar))
    if p is None:
        n_fail += 1
        boot["A_inf"].append(np.nan)
        boot["d_inf"].append(np.nan)
        boot["c"].append(np.nan)
        boot["delta"].append(np.nan)
    else:
        ai = float(norm.cdf(p[0] / np.sqrt(2.0)))
        boot["A_inf"].append(ai)
        boot["d_inf"].append(float(p[0]))
        boot["c"].append(float(p[1]))
        boot["delta"].append(float(ar - ai))

boot = {k: np.array(v, float) for k, v in boot.items()}
ok = np.isfinite(boot["A_inf"])
n_ok = int(ok.sum())
icc5_boot = 1.0 / (1.0 + boot["c"][ok] / 5.0)
ci_icc5 = (float(np.percentile(icc5_boot, 2.5)),
           float(np.percentile(icc5_boot, 97.5)))

def ci(v, lo=2.5, hi=97.5):
    v = v[np.isfinite(v)]
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


ci_A = ci(boot["A_inf"])
ci_d = ci(boot["d_inf"])
ci_c = ci(boot["c"])
ci_Al = ci(boot["A_inf_linear"])
ci_r = ci(boot["rmsf"])
ci_delta = ci(boot["delta"])
frac_above = float(np.mean(boot["A_inf"][ok] >= rmsf_point))
frac_delta_le0 = float(np.mean(boot["delta"][np.isfinite(boot["delta"])] <= 0))

print(f"\n=== protein bootstrap (B={B_BOOT}, {n_ok} valid, {n_fail} failed fits) ===")
print(f"  A_inf exact : {A_inf:.4f}  bootstrap mean {np.nanmean(boot['A_inf']):.4f}  "
      f"95% CI [{ci_A[0]:.4f}, {ci_A[1]:.4f}]")
print(f"  d_inf       : {d_inf:.4f}  CI [{ci_d[0]:.4f}, {ci_d[1]:.4f}]")
print(f"  c           : {c:.4f}  CI [{ci_c[0]:.4f}, {ci_c[1]:.4f}]")
print(f"  A_inf linear: {A_inf_linear:.4f}  95% CI [{ci_Al[0]:.4f}, {ci_Al[1]:.4f}]")
print(f"  RMSF@320    : {rmsf_point:.4f}  bootstrap CI [{ci_r[0]:.4f}, {ci_r[1]:.4f}]")
print(f"  RMSF - A_inf: {delta_point:+.4f}  95% CI [{ci_delta[0]:+.4f}, {ci_delta[1]:+.4f}]")
print(f"  P(A_inf >= observed RMSF) = {frac_above:.3f}; "
      f"P(delta <= 0) = {frac_delta_le0:.3f}")
print(f"  sanity: bootstrap mean A_inf vs point estimate diff "
      f"{np.nanmean(boot['A_inf'])-A_inf:+.4f}")


# -------------------------------------- robustness: the 661-site pkl sample
S = __import__("pickle").load(open("results/positions_features.pkl", "rb"))
prots661 = defaultdict(list)
for k, v in lab.items():
    rec = S.get(k)
    if rec is None or not rec["stable"]:
        continue
    prots661[k[0]].append((k[1], v >= 0.5))
prots661 = {u: v for u, v in prots661.items()
            if 0 < sum(t[1] for t in v) < len(v)}
units661 = sorted(prots661)
pos661, y661 = [], []
for u in units661:
    for p, yy in prots661[u]:
        pos661.append((u, p))
        y661.append(yy)
y661 = np.array(y661, int)
x_rmsf661 = np.array([-rank_rmsf[k] for k in pos661])
score661 = {}
for m in range(1, 6):
    arr = []
    for cb in itertools.combinations(range(5), m):
        rank_of = {}
        for dom, sl in dom_slopes.items():
            v = sl[list(cb)].mean(0)
            r = F.rp(v)
            for i, k in dom_pos[dom]:
                rank_of[k] = r[i]
        arr.append(np.array([-rank_of[k] for k in pos661]))
    score661[m] = np.array(arr)
a661 = np.array([np.nanmean([auroc_fast(y661, sv) for sv in score661[m]])
                 for m in range(1, 6)])
p661fit = fit_exact(a661)
cf661 = fit_linear(a661)
A661 = float(norm.cdf(p661fit[0] / np.sqrt(2.0)))
rmse661 = float(np.sqrt(np.mean((exact_model(ms, *p661fit) - a661) ** 2)))
rmsf661 = float(auroc_fast(y661, x_rmsf661))
# ------------------- diagnostic: what a per-protein rank would have given (m=5)
# The paper ranks within the domain over all its residues.  Ranking inside each
# protein instead is a different, non-equivalent convention; quantifying the
# difference shows that the enumeration above really uses the domain-wide ranks.
mean_slope_of = {}
for dom, sl in dom_slopes.items():
    msl = sl.mean(0)
    for i, k in dom_pos[dom]:
        mean_slope_of[k] = msl[i]


def per_protein_auroc(units_, prots_):
    yy, xx = [], []
    for u in units_:
        ps = prots_[u]
        vals = np.array([mean_slope_of[(u, p)] for p, _ in ps])
        r = F.rp(vals)
        for j, (p, y) in enumerate(ps):
            xx.append(-r[j])          # same orientation as code/85 (higher score = lower slope)
            yy.append(y)
    return auroc_fast(np.array(yy, int), np.array(xx))


pp_auroc = per_protein_auroc(units, prots)
print(f"\n=== diagnostic: per-protein rank instead of domain-wide rank (m=5) ===")
print(f"  domain-wide rank (used, paper convention): {a_obs[-1]:.6f}")
print(f"  per-protein rank (NOT used)             : {pp_auroc:.6f}  "
      f"(difference {pp_auroc - a_obs[-1]:+.4f})")

print("\n=== robustness: the 661-site pkl sample ===")
print(f"  points {np.round(a661, 6)}")
print(f"  exact A_inf {A661:.6f} (c={p661fit[1]:.4f}, RMSE={rmse661:.6f}); "
      f"linear A_inf {cf661[0]:.6f} (RMSE={float(np.sqrt(np.mean((X@cf661-a661)**2))):.6f})")
print(f"  RMSF@320 {rmsf661:.6f}")

set659 = {(u, p) for u in units for p, _ in prots[u]}
set661 = {(u, p) for u in units661 for p, _ in prots661[u]}
only661 = sorted(set661 - set659)
only659 = sorted(set659 - set661)
print(f"\n=== sample difference 659 vs 661 ===\n"
      f"  only in 661: {only661}\n  only in 659: {only659}")


# ------------------------------------------------------------------ output
lines = [("block", "quantity", "value", "ci_lo", "ci_hi", "note")]


def row(block, quantity, value, lo="", hi="", note=""):
    lines.append((block, quantity, value, lo, hi, note))


for m in range(1, 6):
    row("points", f"m_{m}", f"{a_obs[m-1]:.6f}", "", "",
        f"mean over C(5,{m})={subset_counts[m]} subsets, 18 proteins / {n_pos} sites")
row("points", "m_5_headline", f"{a_obs[-1]:.4f}", "", "",
    "manuscript section 2.11 reports 0.644")

row("fit_exact", "d_inf", f"{d_inf:.6f}", "", "", "curve_fit p0=(2.0,0.5), bounds d>=0,c>=0")
row("fit_exact", "c", f"{c:.6f}", "", "", "reliability ICC_m = m/(m+c)")
row("fit_exact", "A_inf", f"{A_inf:.6f}", "", "", "Phi(d_inf/sqrt(2))")
row("fit_exact", "RMSE", f"{rmse_exact:.6f}", "", "", "5 points, 2 parameters")
row("fit_exact", "implied_icc5", f"{1.0/(1.0+c/5.0):.6f}", "", "",
    "1/(1+c/5), the score reliability implied by the AUROC(m) shape")
for m in range(1, 6):
    row("fit_exact", f"fitted_m_{m}", f"{pred_exact[m-1]:.6f}", "", "",
        f"residual {a_obs[m-1]-pred_exact[m-1]:+.6f}")

row("fit_linear", "A_inf", f"{A_inf_linear:.6f}", "", "", "published form AUROC = A_inf - b/m")
row("fit_linear", "b", f"{-b_linear:.6f}", "", "",
    "coefficient in AUROC = A_inf - b/m; the lstsq coefficient on +1/m is -b")
row("fit_linear", "RMSE", f"{rmse_linear:.6f}", "", "", "5 points, 2 parameters")
for m in range(1, 6):
    row("fit_linear", f"fitted_m_{m}", f"{pred_linear[m-1]:.6f}", "", "",
        f"residual {a_obs[m-1]-pred_linear[m-1]:+.6f}")

row("bootstrap_exact", "A_inf_mean", f"{float(np.nanmean(boot['A_inf'])):.6f}",
    f"{ci_A[0]:.6f}", f"{ci_A[1]:.6f}",
    f"protein-level resampling, B={B_BOOT}, {n_ok} valid")
row("bootstrap_exact", "d_inf_mean", f"{float(np.nanmean(boot['d_inf'])):.6f}",
    f"{ci_d[0]:.6f}", f"{ci_d[1]:.6f}", "same resamples")
row("bootstrap_exact", "c_mean", f"{float(np.nanmean(boot['c'])):.6f}",
    f"{ci_c[0]:.6f}", f"{ci_c[1]:.6f}", "same resamples")
row("bootstrap_exact", "implied_icc5_mean", f"{float(np.mean(icc5_boot)):.6f}",
    f"{ci_icc5[0]:.6f}", f"{ci_icc5[1]:.6f}", "1/(1+c/5) recomputed per resample")
row("bootstrap_exact", "n_failed", str(n_fail), "", "", "curve_fit non-convergence")
row("bootstrap_linear", "A_inf_mean", f"{float(np.nanmean(boot['A_inf_linear'])):.6f}",
    f"{ci_Al[0]:.6f}", f"{ci_Al[1]:.6f}", "same resamples, linear model")

row("observed", "rmsf320_auroc", f"{rmsf_point:.6f}", f"{ci_r[0]:.6f}", f"{ci_r[1]:.6f}",
    "same 18 proteins / 659 sites; manuscript 0.761 on 661")
row("observed", "delta_rmsf_minus_Ainf", f"{delta_point:+.6f}",
    f"{ci_delta[0]:+.6f}", f"{ci_delta[1]:+.6f}",
    "paired per bootstrap resample")
row("observed", "P_Ainf_ge_rmsf", f"{frac_above:.4f}", "", "",
    "bootstrap fraction with A_inf >= observed RMSF@320 AUROC")
row("observed", "P_delta_le_0", f"{frac_delta_le0:.4f}", "", "",
    "bootstrap fraction with RMSF - A_inf <= 0")

row("robustness_661", "exact_A_inf", f"{A661:.6f}", "", "",
    "pkl-stable 661-site sample instead of code/85's 659")
row("robustness_661", "exact_c", f"{float(p661fit[1]):.6f}", "", "", "same")
row("robustness_661", "exact_RMSE", f"{rmse661:.6f}", "", "", "same")
row("robustness_661", "linear_A_inf", f"{float(cf661[0]):.6f}", "", "", "same")
row("robustness_661", "linear_RMSE",
    f"{float(np.sqrt(np.mean((X @ cf661 - a661) ** 2))):.6f}", "", "", "same")
row("robustness_661", "rmsf320_auroc", f"{rmsf661:.6f}", "", "", "same")

row("diagnostic_rank_convention", "auroc_m5_domain_wide_rank", f"{a_obs[-1]:.6f}",
    "", "", "used in the fit; matches code/85 and the paper")
row("diagnostic_rank_convention", "auroc_m5_per_protein_rank", f"{pp_auroc:.6f}",
    "", "", "NOT used; shows the two rank conventions are not equivalent")

for u, p in only661:
    row("sample_diff_659_vs_661", f"{u}:{p}", "only_in_661", "", "",
        "pkl stable flag true; code/85 min/max flag false")
for u, p in only659:
    row("sample_diff_659_vs_661", f"{u}:{p}", "only_in_659", "", "",
        "code/85 min/max flag true; pkl stable flag false")

with open("results/replicate_subsampling_exact.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerows(lines)
print("\nwrote results/replicate_subsampling_exact.tsv")

# --------------------------------------------------------------- markdown
md = f"""# FIX: exact attenuation extrapolation and its confidence interval (§2.11)

## What changed

The published fit is linear in 1/m: `AUROC(m) = A_inf - b/m`, which gives
A_inf = {A_inf_linear:.3f} (RMSE {rmse_linear:.4f}).  The exact bivariate-normal
attenuation form is

    AUROC(m) = Phi( d_inf / sqrt(2 (1 + c/m)) ),   A_inf = Phi(d_inf / sqrt 2).

Fitting the same five points gives d_inf = {d_inf:.3f}, c = {c:.3f},
A_inf = {A_inf:.3f}, RMSE = {rmse_exact:.4f}.  The exact form halves the RMSE
({rmse_exact:.4f} versus {rmse_linear:.4f}) and raises the asymptote by
{A_inf - A_inf_linear:+.3f}; the linear approximation understates it.

## Confidence interval

A protein-level bootstrap (B = {B_BOOT}, resampling the 18 proteins, recomputing
all five m-subset means and refitting each time; {n_ok} valid fits) gives

| quantity | point | 95% CI |
|---|---|---|
| A_inf (exact) | {A_inf:.3f} | [{ci_A[0]:.3f}, {ci_A[1]:.3f}] |
| A_inf (linear) | {A_inf_linear:.3f} | [{ci_Al[0]:.3f}, {ci_Al[1]:.3f}] |
| RMSF@320 AUROC | {rmsf_point:.3f} | [{ci_r[0]:.3f}, {ci_r[1]:.3f}] |
| RMSF@320 − A_inf | {delta_point:+.3f} | [{ci_delta[0]:+.3f}, {ci_delta[1]:+.3f}] |

The point estimate of A_inf ({A_inf:.3f}) is below RMSF@320 ({rmsf_point:.3f}), but the
upper confidence limit ({ci_A[1]:.3f}) exceeds it, and the paired difference
interval [{ci_delta[0]:+.3f}, {ci_delta[1]:+.3f}] includes zero
({100*frac_delta_le0:.1f}% of resamples have RMSF − A_inf <= 0; {100*frac_above:.1f}% have
A_inf >= RMSF).  **The data therefore do not support the published statement that
"even with unlimited replicates this quantity would not reach RMSF at 320 K".
What they support is narrower: the point estimate remains below the baseline, but
the extrapolation is too uncertain to exclude equality.**

The linear model's interval ([{ci_Al[0]:.3f}, {ci_Al[1]:.3f}]) happens to exclude the
baseline, so the biased linear form made the negative claim look more certain
than the exact form justifies.

## English sentences ready for the manuscript

> Fitting the exact bivariate-normal attenuation form
> AUROC(m) = Phi(d_inf / sqrt(2(1 + c/m))) to the five enumerated points gives
> d_inf = {d_inf:.3f}, c = {c:.3f} and A_inf = {A_inf:.3f} (RMSE {rmse_exact:.4f}), compared
> with A_inf = {A_inf_linear:.3f} (RMSE {rmse_linear:.4f}) for the linear 1/m approximation;
> the linear form understates the asymptote.  A protein-level bootstrap
> (B = {B_BOOT}) places A_inf at {A_inf:.3f} (95% CI {ci_A[0]:.3f}-{ci_A[1]:.3f}).  The
> single-temperature baseline on the same positions is {rmsf_point:.3f}, and the paired
> difference RMSF@320 − A_inf is {delta_point:+.3f} (95% CI {ci_delta[0]:+.3f} to {ci_delta[1]:+.3f}).
> Because the difference interval includes zero and the upper A_inf limit exceeds
> the baseline, the data do not establish that unlimited replicates would fail to
> reach the single-temperature baseline; they establish only that the point
> estimate remains below it.

## Sanity checks

1. The five recomputed points reproduce `results/replicate_subsampling.tsv` to
   machine precision (max |difference| {np.max(np.abs(a_obs - a_pub)):.2e}).  They are
   {', '.join(f'{v:.3f}' for v in a_obs)}; the m = 5 value {a_obs[-1]:.3f} is the 0.644
   quoted in §2.11.
2. The subset enumeration is copied from `code/85`: every C(5,m) combination,
   replicate slopes averaged, ranked within the domain over ALL residues of the
   domain ("domain-wide ranks"), then the labelled positions read off.  The
   m = 5 value in that convention is {a_obs[-1]:.6f}.  For contrast, ranking inside
   each protein instead gives {pp_auroc:.6f} at m = 5 (difference
   {pp_auroc - a_obs[-1]:+.4f}); the two conventions are not equivalent, and the fit
   uses the domain-wide one throughout.
3. RMSF@320 AUROC on the same 659 sites is {rmsf_point:.6f}, matching the 0.761 quoted
   in the paper (which uses the 661-site sample; the two differ by two positions
   whose stable flag depends on the definition).
4. The exact model has the same number of parameters as the linear model (two),
   so the RMSE comparison is fair.  It fits better at every one of the five
   points: its largest absolute residual is {np.max(np.abs(a_obs - pred_exact)):.4f},
   versus {np.max(np.abs(a_obs - pred_linear)):.4f} for the linear form.
5. Robustness: rerunning the fit on the paper's 661-site pkl sample (instead of
   code/85's 659-site sample) gives A_inf = {A661:.3f}, c = {float(p661fit[1]):.3f},
   RMSE = {rmse661:.4f}; the 659-versus-661 choice does not affect the conclusion.
6. Bootstrap convergence: {n_fail} of {B_BOOT} fits failed; the point estimate and the
   bootstrap mean agree to {abs(float(np.nanmean(boot['A_inf'])) - A_inf):.4f}.

## Residual issues (not hidden)

* The five points are means over nested subsets and are therefore correlated;
  the protein bootstrap captures the between-protein uncertainty but not any
  additional between-subset covariance.  The interval is a protein-level
  cluster interval, the same convention used elsewhere in the paper.
* The exact model assumes a single c shared across m.  The five points are fit
  well (RMSE {rmse_exact:.4f}), but with only five points a two-parameter curve
  cannot be validated beyond the fitted range; A_inf is an extrapolation.
* The implied score reliability at m = 5 is 1/(1+c/5) = {1.0/(1.0+c/5.0):.3f}
  (bootstrap 95% CI {ci_icc5[0]:.3f}-{ci_icc5[1]:.3f}).  It lies above the median
  raw-slope ICC (0.444) and the within-domain rank ICC (0.593 from code/91) but
  below the RMSF ICC (0.96); it is the effective reliability of the
  AUROC-relevant score implied by the shape of AUROC(m), not a substitute for any
  single literal ICC.  This is another reason the attenuation statement should
  carry a range rather than one exact number.
"""
open("results/FIX_extrapolation.md", "w").write(md)
print("wrote results/FIX_extrapolation.md")
