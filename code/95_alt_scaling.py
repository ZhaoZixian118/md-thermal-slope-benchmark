#!/usr/bin/env python3
"""Task A: alternative temperature scalings, two-point check, inverse-variance WLS.

The paper's per-residue slope is the OLS slope of RMSF on the three temperatures
320/348/379 K.  A reviewer notes that the centred OLS weights are proportional to
(-29, -1, +30), so the 348 K point carries only 0.0574% of the sampling variance
and the slope is almost the 379-320 K two-point difference.  Physically, MSF is
harmonic (MSF proportional to T) or activated (ln MSF proportional to 1/T), so
linear OLS may be misspecified.

This script computes, for every retained domain and every replicate:

  (i)   RMSF ~ T                    OLS, the paper's definition
  (ii)  RMSF^2 ~ T                  harmonic MSF
  (iii) ln(RMSF) ~ T                relative sensitivity (the paper's `rel`)
  (iv)  ln(RMSF^2) ~ 1/T            Arrhenius / activated
  plus  two-point (RMSF379-RMSF320)/59 and inverse-variance weighted LS.

Each feature is averaged over the five replicates, ranked within domain over the
same label-eligible residues as `_features.build` (uniprot_pos != "NA"), and
scored on the pre-registered Domainome pool (18 proteins / 661 sites / 81
positives).  Direction is fixed by the correlation with the RMSF@320 rank, as
required: sgn = +1 if the feature rank correlates positively with the RMSF rank,
and the damage score is -sgn * rank.  No |AUROC-0.5| is used.

Outputs
    results/alt_scaling.tsv
    results/FIX_scaling.md

Run with: python3 -I code/95_alt_scaling.py
"""
import os
import sys
import csv
import pickle
import importlib.util
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)

_spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

TEMPS = np.array([320.0, 348.0, 379.0])
TC = TEMPS - TEMPS.mean()
SEED = 20261126
B = 2000
FLOOR = 1e-6          # Angstrom^2, floor on the per-temperature replicate variance
SCALINGS = ["ols3", "two_point", "rmsf2", "logt", "arr", "wls", "rmsf320"]
NICE = {
    "ols3": "RMSF ~ T, 3-point OLS",
    "two_point": "two-point (RMSF379-RMSF320)/59",
    "rmsf2": "RMSF^2 ~ T, 3-point OLS",
    "logt": "ln(RMSF) ~ T, 3-point OLS",
    "arr": "ln(RMSF^2) ~ 1/T, 3-point OLS",
    "wls": "RMSF ~ T, inverse-variance WLS",
    "rmsf320": "RMSF@320 K (reference)",
}

# ---------------------------------------------------------------------------
# OLS weight algebra (sanity check + reported numbers)
# ---------------------------------------------------------------------------
assert np.allclose(TC, [-29.0, -1.0, 30.0])
ss = (TC ** 2).sum()
share_signed = 100 * TC / np.abs(TC).sum()
share_var = 100 * TC ** 2 / ss
w_ols = TC / ss
# Arrhenius weights in x = 1/T, evaluated at the same three temperatures
X = 1.0 / TEMPS
XC = X - X.mean()
share_var_arr = 100 * XC ** 2 / (XC ** 2).sum()
print("OLS signed weight shares (%):", np.round(share_signed, 3))
print("OLS sampling-variance shares (%):", np.round(share_var, 6))
print("OLS coefficients (per K):", np.round(w_ols, 9))
print("Arrhenius sampling-variance shares (%):", np.round(share_var_arr, 6))
assert abs(share_var[1] - 0.057405) < 1e-5

# ---------------------------------------------------------------------------
# domain rows
# ---------------------------------------------------------------------------
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
rows_all = defaultdict(list)
rows_elig = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    d = r["domain"]
    if d not in KEEP:
        continue
    rows_all[d].append(r)
    if r["uniprot_pos"] != "NA":
        rows_elig[d].append(r)
print(f"retained domains: {len(rows_elig)}; label-eligible residues: {sum(len(v) for v in rows_elig.values())}")

# records present in the published feature table (deduplicated by UniProt position)
S = pickle.load(open("results/positions_features.pkl", "rb"))
print(f"positions_features.pkl records: {len(S)}")

# ---------------------------------------------------------------------------
# per-domain, per-replicate features
# ---------------------------------------------------------------------------
def ols_slope(y, x):
    """y: (k, n) or (k, r, n); x: (k,).  Slope along axis 0, per column."""
    xc = x - x.mean()
    shape = (len(x),) + (1,) * (y.ndim - 1)
    return (xc.reshape(shape) * (y - y.mean(0))).sum(0) / (xc ** 2).sum()


def icc1_5(x):
    """One-way random-effects ICC(1,5); x is (n_residues, k_replicates)."""
    n, k = x.shape
    grand = x.mean()
    row = x.mean(1)
    ssb = k * ((row - grand) ** 2).sum()
    ssw = ((x - row[:, None]) ** 2).sum()
    msb = ssb / (n - 1)
    msw = ssw / (n * (k - 1))
    return (msb - msw) / msb


DOM = {}
POS_RANK = {}       # (uniprot, pos) -> {scaling: within-domain rank}
POS_RAW = {}        # (uniprot, pos) -> {scaling: mean value}
ICC = defaultdict(dict)
DOM_LEN = {}

for d, rs in sorted(rows_elig.items()):
    rs = sorted(rs, key=lambda r: int(r["res_index"]))
    idx = [int(r["res_index"]) for r in rs]
    z = np.load(f"data/processed/domains/{d}.npz")
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    assert len(reps) == 5, (d, reps)
    mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0)
                    for t in TEMPS], 0)[:, :, idx]          # (3,5,n) Angstrom
    assert mat.shape[0] == 3 and mat.shape[1] == 5

    rep = {}
    rep["ols3"] = ols_slope(mat, TEMPS)
    rep["two_point"] = (mat[2] - mat[0]) / (TEMPS[2] - TEMPS[0])
    rep["rmsf2"] = ols_slope(mat ** 2, TEMPS)
    logmat = np.log(mat)
    rep["logt"] = ols_slope(logmat, TEMPS)
    xc = X - X.mean()
    rep["arr"] = (xc.reshape(3, 1, 1) * (2.0 * logmat - (2.0 * logmat).mean(0))).sum(0) / (xc ** 2).sum()
    # inverse-variance WLS: weights from the five-replicate variance at each T
    v = mat.var(1, ddof=1)                                  # (3,n)
    w = 1.0 / np.maximum(v, FLOOR)
    xbar = (w * TEMPS[:, None]).sum(0) / w.sum(0)           # (n,)
    xcw = TEMPS[:, None] - xbar[None, :]                    # (3,n)
    ybar = (w[:, None, :] * mat).sum(0) / w.sum(0)[None, :]  # (5,n)
    num = np.einsum("tn,trn->rn", w * xcw, mat - ybar[None, :, :])
    den = (w * xcw ** 2).sum(0)
    rep["wls"] = num / den
    rep["rmsf320"] = mat[0]

    for name, arr in rep.items():
        assert arr.shape == (5, len(rs)), (d, name, arr.shape)
        mean = arr.mean(0)
        rank = F.rp(mean)
        for i, r in enumerate(rs):
            key = (r["uniprot"], int(r["uniprot_pos"]))
            if key in S and S[key]["dom"] == d:
                POS_RANK.setdefault(key, {})[name] = float(rank[i])
                POS_RAW.setdefault(key, {})[name] = float(mean[i])
        ICC[d][name] = float(icc1_5(arr.T))
    DOM[d] = {"n_elig": len(rs), "n_all": len(rows_all[d]), "icc": ICC[d]}

# ---------------------------------------------------------------------------
# sanity checks against the published feature table
# ---------------------------------------------------------------------------
def max_abs_diff(name, field):
    ds = []
    for k, rec in S.items():
        if k in POS_RANK and name in POS_RANK[k]:
            ds.append(abs(POS_RANK[k][name] - rec[("rank", field)]))
    return max(ds) if ds else float("nan")


def max_abs_raw_diff(name, field):
    ds = []
    for k, rec in S.items():
        if k in POS_RAW and name in POS_RAW[k]:
            ds.append(abs(POS_RAW[k][name] - rec[("raw", field)]))
    return max(ds) if ds else float("nan")


print("sanity: max |rank(OLS recomputed) - rank(slope) in pkl| =", max_abs_diff("ols3", "slope"))
print("sanity: max |raw(OLS recomputed)  - raw(slope) in pkl| =", max_abs_raw_diff("ols3", "slope"))
print("sanity: max |rank(RMSF320 recomputed) - rank(rmsf320) in pkl| =", max_abs_diff("rmsf320", "rmsf320"))
assert max_abs_diff("ols3", "slope") < 1e-12
assert max_abs_diff("rmsf320", "rmsf320") < 1e-12

# two-point vs OLS raw correlation, over all retained residues
keys = sorted(POS_RAW)
_ols_raw = np.array([POS_RAW[k]["ols3"] for k in keys])
_tp_raw = np.array([POS_RAW[k]["two_point"] for k in keys])
TWO_PEARSON = float(np.corrcoef(_ols_raw, _tp_raw)[0, 1])
TWO_MAX = float(np.max(np.abs(_ols_raw - _tp_raw)))
TWO_MED = float(np.median(np.abs(_ols_raw - _tp_raw)))
TWO_MED_OLS = float(np.median(np.abs(_ols_raw)))
print(f"sanity: OLS vs two-point raw Pearson r = {TWO_PEARSON:.8f}")
print(f"sanity: OLS vs two-point raw max |diff| = {TWO_MAX:.6f} A/K; "
      f"median |diff| = {TWO_MED:.6f} A/K; median |OLS| = {TWO_MED_OLS:.6f} A/K")

# ---------------------------------------------------------------------------
# direction: correlation of each within-domain rank with the RMSF@320 rank
# ---------------------------------------------------------------------------
key_list = [k for k in S if "rmsf320" in POS_RANK.get(k, {})]
rho = {}
rho_dom_frac_pos = {}
for name in SCALINGS:
    kk = [k for k in key_list if name in POS_RANK[k]]
    x = np.array([POS_RANK[k][name] for k in kk], float)
    y = np.array([POS_RANK[k]["rmsf320"] for k in kk], float)
    rho[name] = float(np.corrcoef(x, y)[0, 1]) if name != "rmsf320" else 1.0
    # per-domain rank correlation, for a distribution-free check
    by_dom = defaultdict(list)
    for k in kk:
        by_dom[S[k]["dom"]].append(k)
    vals = []
    for d, ks in by_dom.items():
        if len(ks) < 10:
            continue
        xd = np.array([POS_RANK[k][name] for k in ks])
        yd = np.array([POS_RANK[k]["rmsf320"] for k in ks])
        if xd.std() > 0 and yd.std() > 0:
            vals.append(np.corrcoef(xd, yd)[0, 1])
    rho_dom_frac_pos[name] = float(np.mean(np.array(vals) > 0)) if vals else float("nan")
SGN = {name: (1 if rho[name] > 0 else -1) for name in SCALINGS}
SGN["rmsf320"] = 1
print("\ncorrelation with RMSF@320 rank:")
for name in SCALINGS:
    print(f"  {name:10s} rho={rho[name]:+.4f}  sgn={SGN[name]:+d}  "
          f"fraction of domains positive={rho_dom_frac_pos[name]:.3f}")

# ---------------------------------------------------------------------------
# pre-registered Domainome pool, exactly F.table's 18/661/81
# ---------------------------------------------------------------------------
LAB = F.labels()
pool = F.table(S, "prereg", "rank", ["slope", "rmsf320", "rsa"], lab=LAB)
n_sites = sum(len(v) for v in pool.values())
n_pos = sum(int(t[1]) for v in pool.values() for t in v)
print(f"\nDomainome|prereg pool: {len(pool)} proteins / {n_sites} sites / {n_pos} positives")
assert (len(pool), n_sites, n_pos) == (18, 661, 81)

prots = sorted(pool)
# per-protein y and per-scaling oriented score
P = {}
for u in prots:
    ys, sc = [], {name: [] for name in SCALINGS}
    for p, y, vals in pool[u]:
        k = (u, p)
        ys.append(int(y))
        for name in SCALINGS:
            sc[name].append(-SGN[name] * POS_RANK[k][name])
    P[u] = (np.array(ys, int), {name: np.array(sc[name], float) for name in SCALINGS})


def auc_on(indices):
    ys = np.concatenate([P[prots[i]][0] for i in indices])
    out = {}
    for name in SCALINGS:
        xs = np.concatenate([P[prots[i]][1][name] for i in indices])
        out[name] = F.auroc(ys, xs)
    return out


full = auc_on(list(range(len(prots))))
print("\npooled AUROC:")
for name in SCALINGS:
    print(f"  {name:10s} {full[name]:.5f}")

rng = np.random.default_rng(SEED)
draws = rng.integers(0, len(prots), size=(B, len(prots)))
boot = {name: [] for name in SCALINGS}
delta = {name: [] for name in SCALINGS if name != "rmsf320"}
n_skip = 0
for draw in draws:
    aa = auc_on(draw)
    if any(aa[name] != aa[name] for name in SCALINGS):
        n_skip += 1
        continue
    for name in SCALINGS:
        boot[name].append(aa[name])
    for name in delta:
        delta[name].append(aa[name] - aa["rmsf320"])
print(f"bootstrap: B={B}, used={len(boot['ols3'])}, skipped={n_skip}")


def ci(v):
    v = np.asarray(v, float)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ---------------------------------------------------------------------------
# ICC summaries (157 domains)
# ---------------------------------------------------------------------------
icc_rows = {}
for name in SCALINGS:
    v = np.array([DOM[d]["icc"][name] for d in sorted(DOM)], float)
    q1, q3 = np.percentile(v, [25, 75])
    icc_rows[name] = dict(median=float(np.median(v)), q1=float(q1), q3=float(q3),
                          mean=float(v.mean()), n_neg=int((v < 0).sum()), n=len(v))
    print(f"ICC {name:10s} median={np.median(v):+.4f}  IQR [{q1:+.4f},{q3:+.4f}]  neg {int((v<0).sum())}/{len(v)}")

# ---------------------------------------------------------------------------
# write TSV
# ---------------------------------------------------------------------------
NOTES = {
    "ols3": ("paper definition. Centred OLS weights (-29,-1,+30); sampling-variance shares "
             "48.278/0.0574/51.665%. Two-point correlation r=0.99992. Direction fixed by rho>0."),
    "two_point": ("(RMSF379-RMSF320)/59; reference check, not a physical model. "
                  "The real 348 K is 1 K below the midpoint 349.5, which is why the middle OLS weight is -1."),
    "rmsf2": ("harmonic MSF: RMSF^2 proportional to T. Same three temperatures; ICC(1,5) over replicates."),
    "logt": ("relative sensitivity dln(RMSF)/dT (the paper's `rel`). Its within-domain rank correlates "
             "NEGATIVELY with RMSF, so the RMSF-consistent orientation is the opposite of the paper's "
             "SGN=-1 score; the paper's orientation gives AUROC 0.527."),
    "arr": ("activated/Arrhenius: ln(RMSF^2) versus 1/T. x-space sampling-variance shares "
            "51.110/0.0252/48.864%; direction fixed by rho>0."),
    "wls": ("per-residue weights 1/max(var_rep(T),1e-6 A^2) from the five replicates at each T; "
            "per-replicate WLS slopes, averaged. Because WLS is linear in y, the mean equals the "
            "WLS fit to the five-replicate mean profile. No weights are fitted to the label."),
    "rmsf320": ("single-temperature baseline; ICC(1,5)=0.948. Its AUROC is the benchmark the slope must beat."),
}

out = []
for name in SCALINGS:
    lo, hi = ci(boot[name])
    if name == "rmsf320":
        d, dlo, dhi, pfrac = "", "", "", ""
    else:
        d = full[name] - full["rmsf320"]
        dlo, dhi = ci(delta[name])
        pfrac = float(np.mean(np.array(delta[name]) <= 0))
    out.append(dict(scaling=NICE[name], key=name, direction=SGN[name],
                    rho_with_rmsf=rho[name], dom_frac_positive=rho_dom_frac_pos[name],
                    auroc=full[name], ci_lo=lo, ci_hi=hi,
                    delta_vs_rmsf=d, delta_ci_lo=dlo, delta_ci_hi=dhi,
                    p_delta_le_0=pfrac,
                    icc_median=icc_rows[name]["median"], icc_iqr_lo=icc_rows[name]["q1"],
                    icc_iqr_hi=icc_rows[name]["q3"], icc_mean=icc_rows[name]["mean"],
                    n_domains_icc_negative=icc_rows[name]["n_neg"], n_domains=icc_rows[name]["n"],
                    n_proteins=len(prots), n_sites=n_sites, n_positives=n_pos,
                    note=NOTES[name]))

cols = ["scaling", "key", "direction", "rho_with_rmsf", "dom_frac_positive",
        "auroc", "ci_lo", "ci_hi", "delta_vs_rmsf", "delta_ci_lo", "delta_ci_hi",
        "p_delta_le_0", "icc_median", "icc_iqr_lo", "icc_iqr_hi", "icc_mean",
        "n_domains_icc_negative", "n_domains", "n_proteins", "n_sites", "n_positives", "note"]
with open("results/alt_scaling.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
    w.writeheader()
    for r in out:
        w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
print("\nwrote results/alt_scaling.tsv")

# ---------------------------------------------------------------------------
# also write a small weight/shape table for the report
# ---------------------------------------------------------------------------
with open("results/alt_scaling_weights.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["temperature_K", "centered_T_K", "signed_weight_share_pct",
                "sampling_variance_share_pct", "ols_coefficient_per_K",
                "centered_invT_per_K", "arrhenius_variance_share_pct"])
    for i, t in enumerate(TEMPS):
        w.writerow([f"{t:.0f}", f"{TC[i]:+.0f}", f"{share_signed[i]:.6f}",
                    f"{share_var[i]:.6f}", f"{w_ols[i]:.9f}",
                    f"{XC[i]:.9e}", f"{share_var_arr[i]:.6f}"])
print("wrote results/alt_scaling_weights.tsv")

# machine-readable summary for the final report
pickle.dump({"rho": rho, "sgn": SGN, "icc": icc_rows, "full": full,
             "boot_ci": {n: ci(boot[n]) for n in SCALINGS},
             "delta": {n: (full[n] - full["rmsf320"], ci(delta[n])) for n in delta},
             "weight": {"share_var": share_var.tolist(), "share_signed": share_signed.tolist(),
                        "w_ols": w_ols.tolist(), "share_var_arr": share_var_arr.tolist()},
             "two_point": {"pearson": TWO_PEARSON,
                           "max_abs_diff": TWO_MAX,
                           "median_abs_diff": TWO_MED,
                           "median_abs_ols": TWO_MED_OLS}},
            open("results/alt_scaling_summary.pkl", "wb"))
print("wrote results/alt_scaling_summary.pkl")
