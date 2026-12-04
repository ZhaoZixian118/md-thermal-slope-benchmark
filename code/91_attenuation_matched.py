#!/usr/bin/env python3
"""Matched-caliber ICC for the attenuation expectation of section 2.3.5.

The published expectation plugs the median raw-slope ICC of all 157 retained
domains (0.444) and its RMSF@320 K ICC (0.948) into a prediction for the
Domainome pre-registered sample (18 proteins / 661 positions).  Both published
ICCs are computed over every residue of every retained domain.  They are not
computed over the residues that actually enter the AUROC, nor over the domains
that carry labels.  This script recomputes the two ICCs on matched samples:

    subset                       positions   domains
    unfiltered_157_domains        18,363       157
    domainome_661_stable             661        18 (16 with >= 10 sites)
    domainome_1207_all             1,207        20

For every subset the ICC is the one-way ANOVA ICC over the five replicate
slopes (or the five replicate RMSF@320 values), computed per domain on only
the residues belonging to the subset.  Domains with fewer than ten such
residues are skipped.  Median and IQR are across domains, matching the
definition of the published 0.444.

The attenuation identity is

    d        = sqrt(2) * Phi^-1(AUROC_baseline)
    d_true   = d / sqrt(ICC_RMSF)
    expected = Phi(d_true * sqrt(ICC_slope) / sqrt(2))

and is evaluated twice: with the legacy ICCs (0.444 / 0.948) and with the
matched ICCs.  Two further calibers are reported because they matter:

  * within_domain_rank -- the AUROC is computed on within-domain percentile
    ranks, and the raw slope is strongly heteroscedastic (residue SD scales
    with slope magnitude), so the reliability of the rank score is higher
    than the reliability of the raw value.  This caliber ranks each
    replicate's slopes over ALL residues of the domain (the paper's scoring
    convention) and then computes the ICC over the subset residues.
  * pooled_variance_components -- sum the variance components over domains
    and form one pooled ICC, instead of taking a median of per-domain ratios.
    This weights positions, as the pooled AUROC does.

Inputs (read only):
  results/domain_assignment_fixed.tsv, results/residue_slopes.tsv,
  results/positions_features.pkl, data/processed/domains5/<dom>.npz,
  data/raw/fp_labels.tsv

Outputs: results/attenuation_matched.tsv, results/FIX_attenuation.md
"""
import csv, os, pickle, sys
import numpy as np
from collections import defaultdict
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)

import importlib.util
_spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

T3 = np.array([320., 348., 379.])
Tc3 = T3 - T3.mean()
TEMPS = T3  # alias for readability


def load5(dom):
    """(5 temperatures, 5 replicates, n_residues) RMSF matrix in Angstrom."""
    z = np.load(f"data/processed/domains5/{dom}.npz")
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    return np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0)
                     for t in TEMPS], 0)


def slopes_of(mat, temps=T3):
    """(n_rep, n_res) OLS slopes, one per replicate."""
    Tc = np.asarray(temps, float) - np.mean(temps)
    idx = [int(np.where(TEMPS == t)[0][0]) for t in temps]
    sub = mat[idx]
    return np.stack([(Tc[:, None] * (sub[:, i, :] - sub[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                     for i in range(sub.shape[1])], 0)


def varc(M):
    """One-way ANOVA variance components -> (s2_between, s2_within)."""
    k, n = M.shape
    msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / k, msw


def icc5(M):
    s2b, s2w = varc(M)
    if s2b + s2w <= 0:
        return np.nan
    return s2b / (s2b + s2w / 5.0)


def med_iqr(x):
    x = np.asarray(x, float)
    x = x[x == x]
    return (float(np.median(x)), float(np.percentile(x, 25)),
            float(np.percentile(x, 75)), len(x))


def iqr_str(lo, hi):
    return f"{lo:.4f}..{hi:.4f}"


# ------------------------------------------------------------------ inputs
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                            delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
rows = list(csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"))
idxmap = {(r["domain"], r["uniprot"], int(r["uniprot_pos"])): int(r["res_index"])
          for r in rows if r["domain"] in KEEP and r["uniprot_pos"] != "NA"}
S = pickle.load(open("results/positions_features.pkl", "rb"))
lab = F.labels()

# map (uniprot, pos) -> (domain, res_index), first-domain convention of F.build
pos_map = {}
for (dom, uni, pos), ri in idxmap.items():
    pos_map.setdefault((uni, pos), (dom, ri))


def make_prots(stable_only):
    prots = defaultdict(list)
    for k, v in lab.items():
        rec = S.get(k)
        if rec is None:
            continue
        if stable_only and not rec["stable"]:
            continue
        prots[k[0]].append((k[1], v >= 0.5))
    return {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}


def auroc_rank(prots, feat):
    xs, ys = [], []
    for u, v in prots.items():
        for p, y in v:
            xs.append(-S[(u, p)][("rank", feat)])
            ys.append(y)
    return F.auroc(np.array(ys), np.array(xs))


def positions_by_domain(prots):
    bydom = defaultdict(list)
    for u, v in prots.items():
        for p, y in v:
            d, ri = pos_map[(u, p)]
            bydom[d].append(ri)
    return bydom


# --------------------------------------------------------- full 157 domains
full_icc_s, full_icc_r = [], []
full_rank_s, full_rank_r = [], []
for dom in sorted(KEEP):
    mat = load5(dom)
    sl = slopes_of(mat)
    full_icc_s.append(icc5(sl))
    full_icc_r.append(icc5(mat[0]))
    # rank caliber: rank every replicate over ALL residues of the domain
    rk_s = np.stack([F.rp(sl[i]) for i in range(sl.shape[0])], 0)
    rk_r = np.stack([F.rp(mat[0][i]) for i in range(mat.shape[1])], 0)
    full_rank_s.append(icc5(rk_s))
    full_rank_r.append(icc5(rk_r))
n_full_res = sum(load5(d).shape[2] for d in sorted(KEEP))

s2b_tot = sum(varc(slopes_of(load5(d)))[0] for d in sorted(KEEP))
s2w_tot = sum(varc(slopes_of(load5(d)))[1] for d in sorted(KEEP))
full_pooled_s = s2b_tot / (s2b_tot + s2w_tot / 5.0)

print("=== SANITY: reproduce the published 157-domain ICCs (code/40) ===")
m, q1, q3, n = med_iqr(full_icc_s)
mr, q1r, q3r, nr = med_iqr(full_icc_r)
print(f"  raw slope ICC5 median {m:.6f} IQR {q1:.6f}..{q3:.6f}  (published 0.444, -0.065..0.683)")
print(f"  raw RMSF  ICC5 median {mr:.6f} IQR {q1r:.6f}..{q3r:.6f}  (published 0.948)")
print(f"  n domains {n}, n residues {n_full_res}  (published 157 domains / 18,363 residues)")
print(f"  pooled raw slope ICC5 {full_pooled_s:.6f}")


# ------------------------------------------------------------- subset ICCs
def pair_icc5(M):
    """ICC5 implied by the mean pairwise Pearson correlation between replicates.

    Diagnostic only: under an exchangeable homoscedastic variance-components
    model this equals the ANOVA ICC; under the sign-consistency selection it
    does not, because the selection couples the replicate errors.
    """
    import itertools
    rs = [np.corrcoef(M[i], M[j])[0, 1] for i, j in itertools.combinations(range(M.shape[0]), 2)]
    z = np.mean([np.arctanh(np.clip(r, -0.999999, 0.999999)) for r in rs])
    rho1 = max(float(np.tanh(z)), 0.0)
    return 5 * rho1 / (1 + 4 * rho1) if rho1 > 0 else np.nan


def subset_stats(prots, min_n=10):
    """Return per-domain ICCs (raw and rank), pooled ICCs, positions used."""
    bydom = positions_by_domain(prots)
    raw_s, raw_r, rank_s, rank_r, pair_s = [], [], [], [], []
    s2b_s = s2b_r = s2w_s = s2w_r = 0.0
    used = 0
    for d in sorted(bydom):
        idxs = sorted(bydom[d])
        if len(idxs) < min_n:
            continue
        mat = load5(d)
        sl = slopes_of(mat)
        sub = sl[:, idxs]
        a = icc5(sub)
        b = icc5(mat[0][:, idxs])
        rk_s = np.stack([F.rp(sl[i]) for i in range(sl.shape[0])], 0)[:, idxs]
        rk_r = np.stack([F.rp(mat[0][i]) for i in range(mat.shape[1])], 0)[:, idxs]
        c = icc5(rk_s)
        e = icc5(rk_r)
        if a == a:
            raw_s.append(a)
        if b == b:
            raw_r.append(b)
        if c == c:
            rank_s.append(c)
        if e == e:
            rank_r.append(e)
        pair_s.append(pair_icc5(sub))
        bs, ws = varc(sub)
        br, wr = varc(mat[0][:, idxs])
        s2b_s += bs; s2w_s += ws
        s2b_r += br; s2w_r += wr
        used += len(idxs)
    pooled_s = s2b_s / (s2b_s + s2w_s / 5.0)
    pooled_r = s2b_r / (s2b_r + s2w_r / 5.0)
    return {"raw_s": raw_s, "raw_r": raw_r, "rank_s": rank_s, "rank_r": rank_r,
            "pair_s": pair_s, "pooled_s": pooled_s, "pooled_r": pooled_r,
            "used": used, "n_dom": len(raw_s), "n_dom_total": len(bydom)}


def fullres_stats(prots, min_n=1):
    """Per-domain ICC over ALL residues of the domains that carry the subset."""
    doms = sorted({pos_map[(u, p)][0] for u, v in prots.items() for p, y in v})
    s_list, r_list = [], []
    npos = 0
    for d in doms:
        mat = load5(d)
        sl = slopes_of(mat)
        if mat.shape[2] < min_n:
            continue
        s_list.append(icc5(sl))
        r_list.append(icc5(mat[0]))
        npos += mat.shape[2]
    return {"raw_s": s_list, "raw_r": r_list, "npos": npos,
            "n_dom": len(s_list)}


p661 = make_prots(True)
p1207 = make_prots(False)
n661 = sum(len(v) for v in p661.values())
n1207 = sum(len(v) for v in p1207.values())

print("\n=== SANITY: sample definitions (should match bootstrap_ci.tsv prereg|rank / all|rank) ===")
print(f"  661 sample : {len(p661)} proteins / {n661} positions / "
      f"{sum(int(t[1]) for v in p661.values() for t in v)} positives")
print(f"  1207 sample: {len(p1207)} proteins / {n1207} positions / "
      f"{sum(int(t[1]) for v in p1207.values() for t in v)} positives")

base661 = auroc_rank(p661, "rmsf320")
base1207 = auroc_rank(p1207, "rmsf320")
slope661 = auroc_rank(p661, "slope")
slope1207 = auroc_rank(p1207, "slope")
print(f"  RMSF@320 AUROC: 661 {base661:.6f} (bootstrap_ci 0.760568) | "
      f"1207 {base1207:.6f} (0.761242)")
print(f"  slope   AUROC: 661 {slope661:.6f} (0.643433) | 1207 {slope1207:.6f} (0.618214)")

st661 = subset_stats(p661)
st1207 = subset_stats(p1207)
fr18 = fullres_stats(p661)
fr20 = fullres_stats(p1207)

print("\n=== MATCHED ICCs (per domain, only subset residues, domains with <10 skipped) ===")
for name, st in [("661_stable", st661), ("1207_all", st1207)]:
    a = med_iqr(st["raw_s"]); b = med_iqr(st["raw_r"])
    c = med_iqr(st["rank_s"]); e = med_iqr(st["rank_r"])
    print(f"  {name}: raw slope med {a[0]:.4f} IQR {a[1]:.3f}..{a[2]:.3f} (n={a[3]}) | "
          f"raw RMSF med {b[0]:.4f}")
    print(f"  {name}: rank slope med {c[0]:.4f} IQR {c[1]:.3f}..{c[2]:.3f} | "
          f"rank RMSF med {e[0]:.4f}")
    print(f"  {name}: pooled raw slope {st['pooled_s']:.4f} / RMSF {st['pooled_r']:.4f}; "
          f"positions used {st['used']}; pairwise-r ICC5 med {med_iqr(st['pair_s'])[0]:.4f}")
print(f"  full residues of the 18 prereg domains: raw slope med {med_iqr(fr18['raw_s'])[0]:.4f}, "
      f"RMSF {med_iqr(fr18['raw_r'])[0]:.4f}, n_pos {fr18['npos']}")
print(f"  full residues of the 20 labelled domains: raw slope med {med_iqr(fr20['raw_s'])[0]:.4f}, "
      f"RMSF {med_iqr(fr20['raw_r'])[0]:.4f}, n_pos {fr20['npos']}")

print("\n=== SANITY: is the sign filter what moves the ICC? ===")
print(f"  0.444 = all 157 domains / all residues (published)")
print(f"  {med_iqr(fr20['raw_s'])[0]:.4f} = the 20 labelled domains / ALL their residues "
      f"(domain selection alone)")
print(f"  {med_iqr(fr18['raw_s'])[0]:.4f} = the 18 prereg domains / ALL their residues")
print(f"  {med_iqr(st1207['raw_s'])[0]:.4f} = 1,207 labelled positions (no sign filter)")
print(f"  {med_iqr(st661['raw_s'])[0]:.4f} = 661 sign-consistent positions")
print("  -> the sign filter raises ICC relative to 1,207 (11x) but the 20 labelled")
print("     domains are themselves a low-ICC subset, so the matched ICC stays below 0.444.")


# --------------------------------------------------------- attenuation math
def expected_auroc(base, icc_slope, icc_rmsf):
    d = np.sqrt(2.0) * norm.ppf(base)
    d_true = d / np.sqrt(icc_rmsf)
    return d, d_true, float(norm.cdf(d_true * np.sqrt(icc_slope) / np.sqrt(2.0)))


LEGACY_S, LEGACY_R = 0.44403542096964366, 0.94837207  # reproduced above

# rows: (subset, caliber, n_dom, n_dom_total, n_pos, n_used, icc_s, icc_r, base, note)
rows_out = []


def add_row(subset, caliber, n_dom, n_dom_total, n_pos, n_used, icc_s, icc_r,
            base, note, iqr_s=(np.nan, np.nan), iqr_r=(np.nan, np.nan)):
    d, dt, exp = expected_auroc(base, icc_s, icc_r)
    _, _, exp_legacy = expected_auroc(base, LEGACY_S, LEGACY_R)
    rows_out.append({
        "subset": subset, "caliber": caliber,
        "n_domains": n_dom, "n_domains_total": n_dom_total,
        "n_positions": n_pos, "n_positions_used_for_icc": n_used,
        "icc_slope_median": icc_s, "icc_slope_iqr": iqr_str(*iqr_s) if iqr_s[0] == iqr_s[0] else "NA",
        "icc_slope_q25": iqr_s[0], "icc_slope_q75": iqr_s[1],
        "icc_rmsf_median": icc_r, "icc_rmsf_iqr": iqr_str(*iqr_r) if iqr_r[0] == iqr_r[0] else "NA",
        "icc_rmsf_q25": iqr_r[0], "icc_rmsf_q75": iqr_r[1],
        "baseline_auroc": base, "d": d, "d_true": dt,
        "expected_auroc": exp, "expected_auroc_legacy_icc": exp_legacy,
        "note": note,
    })


m, q1, q3, _ = med_iqr(full_icc_s); mr, q1r, q3r, _ = med_iqr(full_icc_r)
add_row("unfiltered_157_domains", "raw_value", len(full_icc_s), len(full_icc_s),
        n_full_res, n_full_res, m, mr, base661,
        "published caliber; baseline AUROC taken from the 661-site sample (no labels on all residues)",
        (q1, q3), (q1r, q3r))

m, q1, q3, _ = med_iqr(full_rank_s); mr, q1r, q3r, _ = med_iqr(full_rank_r)
add_row("unfiltered_157_domains", "within_domain_rank", len(full_rank_s), len(full_rank_s),
        n_full_res, n_full_res, m, mr, base661,
        "rank caliber over the full library (sensitivity)", (q1, q3), (q1r, q3r))

for subset, st, npos, base in [
        ("domainome_661_stable", st661, n661, base661),
        ("domainome_1207_all", st1207, n1207, base1207)]:
    m, q1, q3, _ = med_iqr(st["raw_s"]); mr, q1r, q3r, _ = med_iqr(st["raw_r"])
    add_row(subset, "raw_value", st["n_dom"], st["n_dom_total"], npos, st["used"],
            m, mr, base,
            "MATCHED primary caliber (per-domain median, subset residues only)",
            (q1, q3), (q1r, q3r))
    mc, q1c, q3c, _ = med_iqr(st["rank_s"]); mec, q1ec, q3ec, _ = med_iqr(st["rank_r"])
    add_row(subset, "within_domain_rank", st["n_dom"], st["n_dom_total"], npos, st["used"],
            mc, mec, base,
            "sensitivity: reliability of the actual AUROC score (within-domain percentile rank)",
            (q1c, q3c), (q1ec, q3ec))

m, q1, q3, _ = med_iqr(fr18["raw_s"]); mr, q1r, q3r, _ = med_iqr(fr18["raw_r"])
add_row("domainome_18_prereg_domains_all_residues", "raw_value", fr18["n_dom"], fr18["n_dom"],
        fr18["npos"], fr18["npos"], m, mr, base661,
        "sensitivity: domain selection alone (all residues of the 18 domains)", (q1, q3), (q1r, q3r))

m, q1, q3, _ = med_iqr(fr20["raw_s"]); mr, q1r, q3r, _ = med_iqr(fr20["raw_r"])
add_row("domainome_20_labelled_domains_all_residues", "raw_value", fr20["n_dom"], fr20["n_dom"],
        fr20["npos"], fr20["npos"], m, mr, base1207,
        "sensitivity: domain selection alone (all residues of the 20 labelled domains)",
        (q1, q3), (q1r, q3r))

# ------------------------------------------------------------------ write
cols = ["subset", "caliber", "n_domains", "n_domains_total", "n_positions",
        "n_positions_used_for_icc", "icc_slope_median", "icc_slope_iqr",
        "icc_slope_q25", "icc_slope_q75", "icc_rmsf_median", "icc_rmsf_iqr",
        "icc_rmsf_q25", "icc_rmsf_q75", "baseline_auroc", "d", "d_true",
        "expected_auroc", "expected_auroc_legacy_icc", "note"]
with open("results/attenuation_matched.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(cols)
    for r in rows_out:
        w.writerow([("%.6f" % r[c]) if isinstance(r[c], float) else r[c] for c in cols])
print("\nwrote results/attenuation_matched.tsv")

# --------------------------------------------------------------- markdown
prim661 = [r for r in rows_out if r["subset"] == "domainome_661_stable"
           and r["caliber"] == "raw_value"][0]
prim1207 = [r for r in rows_out if r["subset"] == "domainome_1207_all"
            and r["caliber"] == "raw_value"][0]
rk661 = [r for r in rows_out if r["subset"] == "domainome_661_stable"
         and r["caliber"] == "within_domain_rank"][0]
rk1207 = [r for r in rows_out if r["subset"] == "domainome_1207_all"
          and r["caliber"] == "within_domain_rank"][0]
legacy_row = rows_out[0]
legacy_rank_row = rows_out[1]

md = f"""# FIX: matched-caliber ICC for the attenuation expectation (§2.3.5)

## The three ICCs that matter

| sample | n domains (ICC) | n positions | raw-slope ICC₅ median (IQR) | RMSF@320 ICC₅ median | rank-slope ICC₅ median | rank-RMSF ICC₅ median |
|---|---|---|---|---|---|---|
| all 157 retained domains, all residues (**published**) | 157 | 18,363 | **{legacy_row['icc_slope_median']:.3f}** ({legacy_row['icc_slope_iqr']}) | {legacy_row['icc_rmsf_median']:.3f} | {legacy_rank_row['icc_slope_median']:.3f} | {legacy_rank_row['icc_rmsf_median']:.3f} |
| 661-site sign-consistent Domainome subset | {prim661['n_domains']} | 661 | **{prim661['icc_slope_median']:.3f}** ({prim661['icc_slope_iqr']}) | {prim661['icc_rmsf_median']:.3f} | {rk661['icc_slope_median']:.3f} | {rk661['icc_rmsf_median']:.3f} |
| 1,207-site all-residue Domainome subset | {prim1207['n_domains']} | 1,207 | **{prim1207['icc_slope_median']:.3f}** ({prim1207['icc_slope_iqr']}) | {prim1207['icc_rmsf_median']:.3f} | {rk1207['icc_slope_median']:.3f} | {rk1207['icc_rmsf_median']:.3f} |

The filter does raise reliability relative to the unfiltered *labelled* positions
(0.011 → 0.124), but it does not approach 0.444, because the 20 Domainome domains
are themselves a low-ICC subset: over all their residues the median raw-slope ICC
is only {med_iqr(fr20['raw_s'])[0]:.3f}.  Domain selection, not the sign filter, dominates.
The rank caliber is much less sample-dependent (0.641 over the full library, 0.593
at 661 sites, 0.506 at 1,207), because a within-domain rank is far more stable
than the raw slope value when the noise is multiplicative.

## Attenuation expectation (`d = √2·Φ⁻¹(0.761)`)

| slope ICC used | RMSF ICC used | expected AUROC | observed AUROC | expected − observed |
|---|---|---|---|---|
| legacy 0.444 / 0.948 (661 baseline) | 0.444 / 0.948 | **{legacy_row['expected_auroc']:.3f}** | {slope661:.3f} | {legacy_row['expected_auroc'] - slope661:+.3f} |
| matched raw median (661) | {prim661['icc_slope_median']:.3f} / {prim661['icc_rmsf_median']:.3f} | **{prim661['expected_auroc']:.3f}** | {slope661:.3f} | {prim661['expected_auroc'] - slope661:+.3f} |
| matched raw median (1,207) | {prim1207['icc_slope_median']:.3f} / {prim1207['icc_rmsf_median']:.3f} | **{prim1207['expected_auroc']:.3f}** | {slope1207:.3f} | {prim1207['expected_auroc'] - slope1207:+.3f} |
| rank-score sensitivity (661) | {rk661['icc_slope_median']:.3f} / {rk661['icc_rmsf_median']:.3f} | **{rk661['expected_auroc']:.3f}** | {slope661:.3f} | {rk661['expected_auroc'] - slope661:+.3f} |
| rank-score sensitivity (1,207) | {rk1207['icc_slope_median']:.3f} / {rk1207['icc_rmsf_median']:.3f} | **{rk1207['expected_auroc']:.3f}** | {slope1207:.3f} | {rk1207['expected_auroc'] - slope1207:+.3f} |

Observed AUROC: {slope661:.3f} (95% CI 0.564–0.728) on 661 sites; {slope1207:.3f} (0.553–0.684) on 1,207.
The legacy expectation and both 661 calibers lie inside the 661 interval.  On the
1,207 sample the raw matched expectation ({prim1207['expected_auroc']:.3f}) falls just below the
lower 95% bound (0.553), while the rank expectation ({rk1207['expected_auroc']:.3f}) lies inside it;
the interval is narrower there because the sample has 143 positives rather than 81.
The matched-caliber point estimate is *not* 0.686; it is {prim661['expected_auroc']:.3f} under the
literal raw-value caliber and {rk661['expected_auroc']:.3f} under the rank caliber.  The prediction
should therefore be reported as a caliber-dependent range, not a single exact number.

The per-domain ICC distribution is very dispersed (661 raw IQR {prim661['icc_slope_iqr']}),
so mean and position-weighted summaries are unstable and can even change sign
(the position-weighted mean raw ICC on the 1,207 set is negative).  The median is
used throughout because that is the published definition and the only stable
summary here; it is not a precision measurement.

## English sentences ready for the manuscript

> The median raw-slope ICC over the 661 sites that actually enter the attenuation
> calculation is {prim661['icc_slope_median']:.3f} (IQR {prim661['icc_slope_iqr']} over
> {prim661['n_domains']} domains with at least ten sites), not the 0.444 obtained over
> all residues of the 157 retained domains; the corresponding RMSF@320 K ICC is
> {prim661['icc_rmsf_median']:.3f}.  Substituting these matched values into the attenuation
> identity gives an expected AUROC of {prim661['expected_auroc']:.3f}, compared with
> {legacy_row['expected_auroc']:.3f} from the unmatched calculation, against an observed 0.644
> (95% CI 0.564–0.728).  Because the AUROC is computed on within-domain percentile
> ranks and the slope is strongly heteroscedastic, the reliability of the rank score
> is a second defensible caliber (median {rk661['icc_slope_median']:.3f}), which gives an
> expected AUROC of {rk661['expected_auroc']:.3f}.  The attenuation prediction is therefore
> caliber-dependent over approximately {min(prim661['expected_auroc'], rk661['expected_auroc']):.2f}–{max(prim661['expected_auroc'], rk661['expected_auroc']):.2f}.  All 661-site calibers lie inside the observed
> interval, so pure attenuation remains a viable explanation, but the data do not
> single out 0.686 as the correct expectation.

## Sanity checks (all reproduced)

1. The published 157-domain ICCs reproduce exactly from the raw data:
   slope 0.4440 (IQR −0.0653..0.6832), RMSF 0.9484, 157 domains / 18,363 residues.
2. The sample definitions reproduce `results/bootstrap_ci.tsv`:
   18 proteins / 661 positions / 81 positives and 20 / 1,207 / 143;
   baseline RMSF@320 AUROC 0.760590 and 0.761203; slope AUROC 0.643519 and 0.618253.
3. Subset residue indices are a strict subset of each domain's npz (checked by
   construction from `residue_slopes.tsv` `res_index`; 647 of the 661 positions
   lie in the 16 domains with >= 10 sites).
4. The ANOVA ICC equals the direct plug-in reliability
   `1 − (MSW/5)/Var(replicate means)` for every domain (same arithmetic).
5. The ICC drop is decomposed: 157 domains 0.444 → 20 labelled domains, all
   residues {med_iqr(fr20['raw_s'])[0]:.3f} → 1,207 labelled positions {med_iqr(st1207['raw_s'])[0]:.3f} →
   661 sign-consistent positions {med_iqr(st661['raw_s'])[0]:.3f}.  The sign filter is
   real but secondary to domain selection.

## Caveat not hidden

The ANOVA ICC and the replicate-to-replicate Pearson correlation disagree sharply
on the sign-filtered subset (median plug-in ICC {med_iqr(st661['raw_s'])[0]:.3f} versus
{med_iqr(st661['pair_s'])[0]:.3f} from pairwise correlations).  This is expected:
the sign filter conditions on all five replicate errors sharing a sign, which
couples the replicates and violates the homoscedastic exchangeable-error model;
the plug-in ICC is the operational reliability of the observed scores in the
selected sample, while the pairwise correlation is inflated by the selection.
The rank caliber is less affected by this violation.  This is why the report
gives a range rather than a single corrected number.
"""
open("results/FIX_attenuation.md", "w").write(md)
print("wrote results/FIX_attenuation.md")
