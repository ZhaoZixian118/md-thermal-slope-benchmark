#!/usr/bin/env python3
"""Shared per-position feature table for the post-hoc analyses (71, 73, 75).

Each record is keyed by (uniprot accession, UniProt position) and holds, for both
scorings ('raw' = the feature value itself, 'rank' = its within-domain percentile
rank), every quantity the paper compares:

  MD      slope      mean per-replicate OLS slope over 320/348/379 K
          rmsf320    mean RMSF at 320 K
          t_rank     mean slope / (replicate SD / sqrt(5)), the pre-registered score
          resid      slope with the RMSF@320 component removed (within-domain regression)
          zdiff      mean over replicates of z_379 - z_320 (z-scored inside each replicate)
          rel        slope / RMSF@320, the "relative thermal sensitivity"
  static  rsa        relative solvent-accessible area (Biopython Shrake-Rupley)
          n8 / n12   number of CA atoms within 8 / 12 A
          gnm        GNM mean-square fluctuation
  sequence
          kd         Kyte-Doolittle hydropathy of the wild-type residue
          aa         wild-type three-letter code (categorical, used by 73)

`stable` follows the pre-registration: all five replicate slopes share a sign.

Run directly to refresh results/positions_features.pkl.
"""
import csv, os, pickle
import numpy as np
from collections import defaultdict

TEMPS = np.array([320., 348., 379.])
Tc = TEMPS - TEMPS.mean()
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5,
          L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)

MD_FEATS = ("slope", "rmsf320", "t_rank", "resid", "zdiff", "rel", "eb_het")
STATIC_FEATS = ("rsa", "n8", "n12", "gnm")

# "more rigid / more hydrophobic -> more damaging" (pre-registered)
SGN = {"rsa": -1, "n8": +1, "n12": +1, "gnm": -1, "slope": -1, "rmsf320": -1, "kd": +1,
       "t_rank": -1, "resid": -1, "zdiff": -1, "rel": -1, "eb_het": -1}
NICE = {"rsa": "relative SASA (static, ~1 s)", "n12": "12 A CA contact count (static)",
        "n8": "8 A CA contact count (static)", "gnm": "GNM mean-square fluctuation (static)",
        "rmsf320": "RMSF@320 K (MD)", "slope": "thermal slope, OLS (MD)",
        "zdiff": "z(379)-z(320) difference (MD)", "kd": "Kyte-Doolittle hydropathy (sequence only)",
        "resid": "slope orthogonal to RMSF@320 (MD)", "rel": "relative slope dln(RMSF)/dT (MD)",
        "t_rank": "t statistic of slope (MD, pre-registered)"}


def rp(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)


def auroc(y, x):
    """Mann-Whitney AUROC.

    NOTE (2026-11-26): the earlier implementation multiplied the 0.5-offset percentile
    rank rp() by n, giving ranks 0.5 .. n-0.5 instead of 1 .. n.  That shifts U by
    npos/2 and the AUROC by exactly 0.5/n_neg -- negligible in the pooled analyses
    (0.5/580 = 0.0009) but up to 0.125 in proteins with four negatives.  Ranks are now
    average ranks (ties get the mean rank), which also fixes tie handling that used to
    depend on row order.
    """
    try:
        from scipy.stats import rankdata
        r = rankdata(x, method="average")
    except ModuleNotFoundError:          # some envs (e.g. esmfold_env) have no scipy
        x = np.asarray(x, float)
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(len(x), float)
        sx = x[order]
        i = 0
        while i < len(sx):
            j = i
            while j + 1 < len(sx) and sx[j + 1] == sx[i]:
                j += 1
            ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        r = ranks
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(x, method="average")
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    run = 1.0
    for i in range(n - 1, -1, -1):
        run = min(run, p[o[i]] * n / (i + 1)); q[o[i]] = run
    return q


def build(keep_identity=0.90):
    KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
            if float(r["identity_fixed"]) >= keep_identity}
    rows_by_dom = defaultdict(list)
    for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
        if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
            rows_by_dom[r["domain"]].append(r)
    STATIC = pickle.load(open("results/static_features.pkl", "rb"))
    S = {}
    for dom, rs in rows_by_dom.items():
        rs = sorted(rs, key=lambda r: int(r["res_index"]))
        idx = [int(x["res_index"]) for x in rs]
        npz = f"data/processed/domains/{dom}.npz"
        if not os.path.exists(npz):
            continue
        z = np.load(npz)
        reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
        mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in TEMPS], 0)[:, :, idx]
        abs_slope = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                              for i in range(len(reps))], 0)
        mean_sl = abs_slope.mean(0)
        sd_sl = abs_slope.std(0, ddof=1)
        t_stat = mean_sl / (sd_sl / np.sqrt(len(reps)))
        b320 = mat[0].mean(0)
        zsc = np.empty_like(mat)
        for ti in range(mat.shape[0]):
            for ri in range(mat.shape[1]):
                v = mat[ti, ri]
                zsc[ti, ri] = (v - v.mean()) / (v.std() + 1e-12)
        zdiff = (zsc[2] - zsc[0]).mean(0)
        # relative thermal sensitivity = OLS slope of log(RMSF) on T (not a ratio:
        # matches code/50's `slope_log`, which produced the published 0.526)
        logmat = np.log(mat)
        log_slope = np.stack([(Tc[:, None] * (logmat[:, i, :] - logmat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                              for i in range(len(reps))], 0)
        rel = log_slope.mean(0)
        A = np.vstack([np.ones_like(b320), b320]).T
        beta, *_ = np.linalg.lstsq(A, mean_sl, rcond=None)
        resid = mean_sl - A @ beta
        lo, hi = abs_slope.min(0), abs_slope.max(0)
        stable = (lo > 0) | (hi < 0)
        # Heteroscedastic empirical-Bayes shrinkage.  A domain-constant shrinkage
        # factor would be a strictly increasing affine map and therefore ranks
        # identically to the raw slope (a tautology, not a result).  Here each
        # residue is shrunk by its own replicate variance, so the factor varies
        # within the domain and the encoding is a genuine alternative.
        sv2 = sd_sl ** 2
        tau2 = max(float(np.var(mean_sl) - np.mean(sv2 / len(reps))), 1e-12)
        w_i = tau2 / (tau2 + sv2 / len(reps))
        eb_het = mean_sl.mean() + w_i * (mean_sl - mean_sl.mean())
        raw = {"slope": mean_sl, "rmsf320": b320, "t_rank": t_stat, "resid": resid,
               "zdiff": zdiff, "rel": rel, "eb_het": eb_het,
               "kd": np.array([KD.get(x["aa"], np.nan) for x in rs], float)}
        rk = {k: rp(v) for k, v in raw.items() if (v == v).sum() > 2}
        f = STATIC.get(dom, {})
        for feat in STATIC_FEATS:
            m = f.get(feat, {})
            vals = np.array([(m.get(x["resseq"], np.nan) if isinstance(m, dict) else np.nan) for x in rs], float)
            raw[feat] = vals
            ok = vals == vals
            if ok.sum() > 2:
                r = np.full(len(vals), np.nan); r[ok] = rp(vals[ok])
                rk[feat] = r
        for i, x in enumerate(rs):
            rec = {"dom": dom, "uniprot": x["uniprot"], "pos": int(x["uniprot_pos"]),
                   "resseq": x["resseq"], "aa": x["aa"], "stable": bool(stable[i])}
            for k, v in raw.items():
                rec[("raw", k)] = float(v[i])
            for k, v in rk.items():
                rec[("rank", k)] = float(v[i])
            prev = S.get((x["uniprot"], int(x["uniprot_pos"])))
            if prev is not None and prev["dom"] != dom:
                # position seen in two domains: keep the first (matches 38's convention)
                continue
            S[(x["uniprot"], int(x["uniprot_pos"]))] = rec
    return S


def labels(kind="DOMAINOME_DDG"):
    lab = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] == kind:
            lab[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
    return {k: float(np.mean(v)) for k, v in lab.items()}


def table(S, sample, ranking, feats, lab=None):
    """-> {protein: [(pos, y, {feat: oriented value})]} filtered to complete rows."""
    lab = labels() if lab is None else lab
    prots = defaultdict(list)
    for k, v in lab.items():
        rec = S.get(k)
        if rec is None:
            continue
        if sample == "prereg" and not rec["stable"]:
            continue
        vals = {f: rec[(ranking, f)] for f in feats}
        if any(x != x for x in vals.values()):
            continue
        prots[k[0]].append((k[1], v >= 0.5, vals))
    return {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}


if __name__ == "__main__":
    S = build()
    pickle.dump(S, open("results/positions_features.pkl", "wb"))
    print(f"positions: {len(S)}  stable: {sum(r['stable'] for r in S.values())}")
    for s in ("prereg", "all"):
        for rk in ("raw", "rank"):
            t = table(S, s, rk, list(MD_FEATS) + list(STATIC_FEATS) + ["kd"])
            n = sum(len(v) for v in t.values())
            print(f"  {s:6s} {rk:4s}: {len(t)} proteins / {n} positions")
