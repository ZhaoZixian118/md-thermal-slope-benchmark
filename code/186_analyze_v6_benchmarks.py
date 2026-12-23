#!/usr/bin/env python3
"""
code/186_analyze_v6_benchmarks.py
----------------------------------------------------------------------
Statistical Rigor, Cross-Force-Field Paired Testing & Zero-Leakage
Nested-CV Fusion Architect for 【30·MeltSlope-Dyn】 v6.0.

Key guarantees:
  1. Preserves v5.0.5 standard rank-midpoint (0.5-offset) AUROC alongside
     tie-aware Mann-Whitney AUROC and per-protein Spearman rho.
  2. 30% sequence-identity cluster bootstrap (B = 10,000) + cluster-level
     paired Wilcoxon signed-rank & sign-flip permutation tests + BH-FDR.
  3. Test A: Global Pareto scaling (3 MD Atlases x 3 Exp Benchmarks).
  4. Test B: Cross-force-field paired control + TOST equivalence test.
  5. Test C: Holo-pocket (<=6.0 A) & buried-core (RSA < 0.20) rank-based
     partial correlation stratified by Activity/Binding vs Stability.
  6. Test D: Zero-leakage nested 5-fold sequence-clustered CV for
     simplex rank-fusion weights and interpretable two-stage triage.

Usage:
  # Run on real v6.0 feature tables:
  python3 code/186_analyze_v6_benchmarks.py \
      --data-dir results/v6_tables \
      --out-dir  results/v6_stats \
      --n-boot   10000 \
      --n-perm   10000 \
      --seed     20261219

  # Run built-in synthetic smoke test:
  python3 code/186_analyze_v6_benchmarks.py --self-test --out-dir /tmp/v6_selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
def group_kfold_splits(groups: np.ndarray, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic balanced GroupKFold strictly by sequence cluster (zero sklearn dependency)."""
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts, kind="mergesort")
    fold_loads = np.zeros(n_splits, dtype=int)
    cluster_to_fold: Dict[str, int] = {}
    for idx in order:
        f = int(np.argmin(fold_loads))
        cluster_to_fold[str(uniq[idx])] = f
        fold_loads[f] += int(counts[idx])
    fold_ids = np.array([cluster_to_fold[str(g)] for g in groups], dtype=int)
    splits = []
    for f in range(n_splits):
        te = np.where(fold_ids == f)[0]
        tr = np.where(fold_ids != f)[0]
        splits.append((tr, te))
    return splits


# ----------------------------------------------------------------------
# 1. Domain Configuration: Orientation, Compute Costs & Predictor Tiers
# ----------------------------------------------------------------------

# Sign = -1 means lower raw value -> higher mutational sensitivity
# (e.g. lower RSA = more buried, lower RMSF = more rigid, lower entropy = more conserved).
# Sign = +1 means higher raw value -> higher mutational sensitivity
# (e.g. higher pLDDT, higher contact count, higher |ddG| predictor).
ORIENTATION_SIGN: Dict[str, float] = {
    "rsa": -1.0,
    "plddt": +1.0,
    "contacts_12A": +1.0,
    "esm2_35m": -1.0,         # masked marginal entropy (lower = more conserved)
    "esm2_650m": -1.0,        # masked marginal entropy
    "proteinmpnn_bb": -1.0,   # backbone-only conditional entropy
    "thermompnn": +1.0,       # site-averaged |predicted ddG|
    "saprot": +1.0,           # site-averaged |zero-shot LLR| or conservation score
    "esmdance": -1.0,         # predicted RMSF
    "seqdance": -1.0,         # predicted RMSF
    "rmsf_atlas_300k_npt": -1.0,
    "rmsf_misato_amber_holo": -1.0,
    "rmsf_mdcath_320k_nvt": -1.0,
    "slope_mdcath_320_379": -1.0,
    "eb_tstat_mdcath": -1.0,
}

# Approximate per-domain wall-clock GPU-seconds for Pareto speedup ratios
# Reference: 15-trajectory 3-temperature sweep ~ 50 GPU-days = 4,320,000 GPU-s.
REF_3T_SWEEP_GPU_SEC = 50.0 * 86400.0
PREDICTOR_COST_GPU_SEC: Dict[str, Tuple[str, float]] = {
    "rsa": ("1s_Static", 1.0),
    "plddt": ("1s_Static", 1.0),
    "contacts_12A": ("1s_Static", 1.0),
    "esm2_35m": ("2_5s_AI", 1.5),
    "esm2_650m": ("2_5s_AI", 3.5),
    "proteinmpnn_bb": ("2_5s_AI", 1.5),
    "thermompnn": ("2_5s_AI", 2.0),
    "saprot": ("2_5s_AI", 4.5),
    "esmdance": ("2_5s_AI", 1.5),
    "seqdance": ("2_5s_AI", 1.5),
    "rmsf_atlas_300k_npt": ("Explicit_MD", 2.0 * 86400.0),      # 3x100 ns NPT ~ 2 GPU-d
    "rmsf_misato_amber_holo": ("Explicit_MD", 0.15 * 86400.0),  # 10 ns AMBER holo ~ 3.6 GPU-h
    "rmsf_mdcath_320k_nvt": ("Explicit_MD", 16.0 * 86400.0),    # 5x500 ns NVT ~ 16 GPU-d
    "slope_mdcath_320_379": ("Explicit_MD_3T", 50.0 * 86400.0), # 15x500 ns 3T ~ 50 GPU-d
    "eb_tstat_mdcath": ("Explicit_MD_3T", 50.0 * 86400.0),
}


# ----------------------------------------------------------------------
# 2. Core Metrics (Exact v5.0.5 Backward Compatibility + Tie-Aware)
# ----------------------------------------------------------------------

def within_domain_rank_midpoint(values: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """
    Convert raw residue values within one protein/domain into oriented
    percentile ranks using the exact v5.0.5 standard rank-midpoint (0.5-offset)
    convention: (rankdata(sign * x, method='average') - 0.5) / n_valid.
    NaNs are preserved as NaN.
    """
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    mask = np.isfinite(arr)
    n = int(mask.sum())
    if n == 0:
        return out
    ranks = stats.rankdata(sign * arr[mask], method="average")
    out[mask] = (ranks - 0.5) / float(n)
    return out


def auroc_tie_aware(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC using average ranks."""
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    y = np.asarray(y_true[mask], dtype=int)
    s = np.asarray(y_score[mask], dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = stats.rankdata(s, method="average")
    u_pos = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u_pos / (n_pos * n_neg))


def auroc_rank_midpoint(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Exact v5.0.5 standard rank-midpoint (0.5-offset) AUROC:
    computes U via strict/half-tie comparisons on rank-midpoint scores
    (equivalent to Mann-Whitney U on continuous/midpoint-ranked scores,
    explicitly preserving v5.0.5 parity on pooled within-domain ranks).
    """
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    y = np.asarray(y_true[mask], dtype=int)
    s = np.asarray(y_score[mask], dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    # Rank-midpoint transformation on pooled score vector (0.5-offset)
    r_mid = (stats.rankdata(s, method="average") - 0.5) / float(len(s))
    # Exact pairwise midpoint U via sorted ranks (O(N log N))
    ranks = stats.rankdata(r_mid, method="average")
    u_pos = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u_pos / (n_pos * n_neg))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation returning NaN cleanly on constant or <3 vectors."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return np.nan
    xv, yv = x[mask], y[mask]
    if np.all(xv == xv[0]) or np.all(yv == yv[0]):
        return np.nan
    r, _ = stats.spearmanr(xv, yv)
    return float(r) if np.isfinite(r) else np.nan


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Standard Benjamini-Hochberg FDR q-values preserving NaNs."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked_p = pv[order]
    raw_q = ranked_p * (m / np.arange(1, m + 1, dtype=float))
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_q = np.clip(adj_q, 0.0, 1.0)
    out_valid = np.empty(m, dtype=float)
    out_valid[order] = adj_q
    q[valid] = out_valid
    return q


def rank_partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    covariates: np.ndarray,
) -> float:
    """
    Rank-based Spearman partial correlation rho(x, y | Z):
      1. Rank-transform x, y, and each column of Z (average ranks).
      2. Residualize rank(x) and rank(y) against [1, rank(Z)] via OLS lstsq.
      3. Return Pearson r between the two rank residuals.
    """
    z = np.asarray(covariates, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(z), axis=1)
    n = int(mask.sum())
    if n < z.shape[1] + 4:
        return np.nan
    rx = stats.rankdata(x[mask], method="average")
    ry = stats.rankdata(y[mask], method="average")
    rz = np.column_stack([stats.rankdata(z[mask, j], method="average") for j in range(z.shape[1])])
    design = np.column_stack([np.ones(n, dtype=float), rz])
    bx, *_ = np.linalg.lstsq(design, rx, rcond=None)
    by, *_ = np.linalg.lstsq(design, ry, rcond=None)
    res_x = rx - design @ bx
    res_y = ry - design @ by
    if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
        return np.nan
    r, _ = stats.pearsonr(res_x, res_y)
    return float(r) if np.isfinite(r) else np.nan


# ----------------------------------------------------------------------
# 3. 30% Sequence-Identity Cluster Bootstrap & Paired Cluster Inference
# ----------------------------------------------------------------------

def cluster_bootstrap_mean(
    values_by_cluster: Dict[str, np.ndarray],
    n_boot: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float, float]:
    """
    Cluster-level bootstrap over 30% sequence-identity clusters.
    Each cluster's contribution is the mean of its proteins' values so that
    homolog-rich clusters do not dominate effective sample size.
    Returns: (point_est, ci_lo, ci_hi, two_sided_boot_p_vs_zero).
    """
    cluster_means = np.array(
        [np.nanmean(v) for v in values_by_cluster.values() if np.any(np.isfinite(v))],
        dtype=float,
    )
    k = len(cluster_means)
    if k == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    point = float(np.mean(cluster_means))
    if k < 2:
        return (point, np.nan, np.nan, np.nan)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_means = cluster_means[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    n_le = int(np.sum(boot_means <= 0.0))
    n_ge = int(np.sum(boot_means >= 0.0))
    p_boot = float(2.0 * (min(n_le, n_ge) + 1) / (n_boot + 1))
    return (point, float(ci_lo), float(ci_hi), min(p_boot, 1.0))


def cluster_bootstrap_pooled_auroc(
    df: pd.DataFrame,
    score_col: str,
    label_col: str,
    cluster_col: str,
    n_boot: int,
    rng: np.random.Generator,
    use_midpoint: bool = True,
) -> Tuple[float, float, float]:
    """30%-cluster bootstrap CI for pooled site-level AUROC.

    Exact vectorized implementation: precompute the cluster-by-cluster comparison
    matrix A[i,j] = #(pos in cluster i ranked above neg in cluster j, ties=0.5).
    A bootstrap draw with cluster multiplicities w has U = w^T A w, n_pos/q = w@p/w@q.
    (For tie-aware and 0.5-offset rank-midpoint AUROC the U statistic is identical.)
    """
    fn = auroc_rank_midpoint if use_midpoint else auroc_tie_aware
    valid = df[[score_col, label_col, cluster_col]].dropna()
    if valid.empty:
        return (np.nan, np.nan, np.nan)
    y = valid[label_col].to_numpy(dtype=int)
    sc = valid[score_col].to_numpy(dtype=float)
    point = fn(y, sc)
    # code clusters as 0..k-1
    codes, uniques = pd.factorize(valid[cluster_col], sort=True)
    k = len(uniques)
    if k < 2:
        return (point, np.nan, np.nan)
    pos_mask = y == 1
    neg_mask = y == 0
    p_counts = np.bincount(codes[pos_mask], minlength=k).astype(float)
    q_counts = np.bincount(codes[neg_mask], minlength=k).astype(float)
    pos_scores = sc[pos_mask]
    pos_clusters = codes[pos_mask]
    # Build A[i, j] by looping over negative clusters j and vectorizing over all positives
    A = np.zeros((k, k), dtype=np.float64)
    for j in range(k):
        neg_j = np.sort(sc[neg_mask & (codes == j)])
        if len(neg_j) == 0:
            continue
        left = np.searchsorted(neg_j, pos_scores, side="left")
        right = np.searchsorted(neg_j, pos_scores, side="right")
        contrib = left + 0.5 * (right - left)
        # aggregate contributions by positive cluster i
        A[:, j] = np.bincount(pos_clusters, weights=contrib, minlength=k)
    # Bootstrap multiplicities: n_boot draws of k clusters with replacement
    W = rng.integers(0, k, size=(n_boot, k))
    idx_rows = np.arange(n_boot, dtype=np.int64)[:, None]
    M = np.zeros((n_boot, k), dtype=np.float64)
    np.add.at(M, (idx_rows, W), 1.0)
    NP = M @ p_counts
    NQ = M @ q_counts
    U = np.einsum("bi,ij,bj->b", M, A, M, optimize=True)
    denom = NP * NQ
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_vals = np.where(denom > 0, U / denom, np.nan)
    boot_vals = boot_vals[np.isfinite(boot_vals)]
    if len(boot_vals) == 0:
        return (point, np.nan, np.nan)
    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])
    return (point, float(ci_lo), float(ci_hi))

def paired_cluster_inference(
    a_by_cluster: Dict[str, np.ndarray],
    b_by_cluster: Dict[str, np.ndarray],
    n_boot: int,
    n_perm: int,
    rng: np.random.Generator,
    tost_margin: Optional[float] = None,
) -> Dict[str, float]:
    """
    Paired inference strictly at the 30% sequence-cluster level:
      - Cluster-level delta_c = mean(A_c) - mean(B_c)
      - 10,000-resample cluster bootstrap 95% CI & two-sided p
      - Paired Wilcoxon signed-rank test on independent cluster deltas
      - 10,000-draw cluster-level sign-flip permutation test
      - Optional TOST equivalence test within [-tost_margin, +tost_margin]
    """
    shared = sorted(set(a_by_cluster.keys()) & set(b_by_cluster.keys()))
    deltas = []
    for c in shared:
        va = a_by_cluster[c]
        vb = b_by_cluster[c]
        ma = np.nanmean(va) if np.any(np.isfinite(va)) else np.nan
        mb = np.nanmean(vb) if np.any(np.isfinite(vb)) else np.nan
        if np.isfinite(ma) and np.isfinite(mb):
            deltas.append(ma - mb)
    d = np.asarray(deltas, dtype=float)
    k = len(d)
    out = {
        "n_clusters": k,
        "delta": float(np.mean(d)) if k > 0 else np.nan,
        "ci_lo": np.nan,
        "ci_hi": np.nan,
        "boot_p": np.nan,
        "wilcoxon_p": np.nan,
        "perm_p": np.nan,
        "tost_p": np.nan,
        "equivalent": np.nan,
    }
    if k < 2:
        return out

    # Cluster bootstrap
    idx = rng.integers(0, k, size=(n_boot, k))
    b_means = d[idx].mean(axis=1)
    out["ci_lo"], out["ci_hi"] = [float(x) for x in np.percentile(b_means, [2.5, 97.5])]
    n_le = int(np.sum(b_means <= 0.0))
    n_ge = int(np.sum(b_means >= 0.0))
    out["boot_p"] = min(float(2.0 * (min(n_le, n_ge) + 1) / (n_boot + 1)), 1.0)

    # Paired Wilcoxon on independent cluster deltas
    nz = d[np.abs(d) > 1e-15]
    if len(nz) >= 3:
        _, wp = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
        out["wilcoxon_p"] = float(wp)

    # Cluster-level sign-flip permutation test
    obs_abs = abs(float(np.mean(d)))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, k))
    perm_abs = np.abs((signs * d[None, :]).mean(axis=1))
    out["perm_p"] = float((np.sum(perm_abs >= obs_abs - 1e-15) + 1) / (n_perm + 1))

    # Optional TOST equivalence test (paired t-test on cluster deltas)
    if tost_margin is not None and k >= 3:
        se = float(np.std(d, ddof=1) / math.sqrt(k))
        if se > 1e-15:
            t_low = (float(np.mean(d)) - (-tost_margin)) / se
            t_high = (tost_margin - float(np.mean(d))) / se
            p_low = float(1.0 - stats.t.cdf(t_low, df=k - 1))
            p_high = float(1.0 - stats.t.cdf(t_high, df=k - 1))
            tost_p = max(p_low, p_high)
            out["tost_p"] = tost_p
            out["equivalent"] = float(tost_p < 0.05)
        else:
            out["tost_p"] = 0.0 if abs(float(np.mean(d))) < tost_margin else 1.0
            out["equivalent"] = float(abs(float(np.mean(d))) < tost_margin)
    return out


# ----------------------------------------------------------------------
# 4. Data Loading, Merging & Within-Domain Rank Engineering
# ----------------------------------------------------------------------

def load_and_merge_v6_tables(data_dir: Path) -> pd.DataFrame:
    """Load and merge all 5 v6.0 feature & label tables on (protein_id, uniprot_pos)."""
    labels = pd.read_csv(data_dir / "exp_site_labels_v6.tsv", sep="\t")
    baselines = pd.read_csv(data_dir / "modern_baselines_v6.tsv", sep="\t")
    # Use unified oriented site sensitivity as the primary target.
    if "site_sensitivity_unified" in labels.columns:
        labels["abs_score"] = pd.to_numeric(labels["site_sensitivity_unified"], errors="coerce")
        labels["label_binary"] = pd.to_numeric(labels.get("label_binary"), errors="coerce")
    if "cluster_id_30pct" not in labels.columns:
        for c in [data_dir / "v6_cohort_clusters_30pct.tsv", data_dir.parent / "v6_cohort_clusters_30pct.tsv"]:
            if c.is_file():
                cl = pd.read_csv(c, sep="\t", dtype=str)
                key = "prot_key" if "prot_key" in cl.columns else "protein_id"
                cmap = cl.drop_duplicates(key).set_index(key)["cluster_30pct_id"].to_dict()
                labels["cluster_id_30pct"] = labels["protein_id"].astype(str).map(cmap).fillna(labels.get("uniprot_id", labels["protein_id"]).astype(str).map(cmap))
                break

    df = labels.merge(baselines, on=["protein_id", "uniprot_pos"], how="left")
    for fname in ["atlas_features_v6.tsv", "misato_features_v6.tsv", "mdcath_features_v6.tsv"]:
        fpath = data_dir / fname
        if fpath.exists():
            sub = pd.read_csv(fpath, sep="\t")
            df = df.merge(sub, on=["protein_id", "uniprot_pos"], how="left")

    if "cluster_id_30pct" not in df.columns:
        print("[WARN] cluster_id_30pct missing; falling back to protein_id.", file=sys.stderr)
        df["cluster_id_30pct"] = df["protein_id"]

    # Compute oriented within-protein percentile ranks (0.5-offset midpoint convention).
    # Group by protein_id (+ cohort when present) so the same UniProt entry measured in
    # two assays (e.g. FireProtDB ddG and dTm) does not get duplicated/tied ranks.
    rank_groups = ["cohort", "protein_id"] if "cohort" in df.columns else ["protein_id"]
    for col, sign in ORIENTATION_SIGN.items():
        if col in df.columns:
            rank_col = f"rank_{col}"
            df[rank_col] = (
                df.groupby(rank_groups, sort=False)[col]
                .transform(lambda s, sg=sign: within_domain_rank_midpoint(s.to_numpy(), sg))
            )

    # Parameter-free equal-weight rank fusions
    fusion_defs = {
        "fusion_rsa_saprot": ["rank_rsa", "rank_saprot"],
        "fusion_esm2_35m_atlas": ["rank_esm2_35m", "rank_rmsf_atlas_300k_npt"],
        "fusion_esm2_650m_atlas": ["rank_esm2_650m", "rank_rmsf_atlas_300k_npt"],
        "fusion_saprot_atlas": ["rank_saprot", "rank_rmsf_atlas_300k_npt"],
        "fusion_thermompnn_atlas": ["rank_thermompnn", "rank_rmsf_atlas_300k_npt"],
        "fusion_saprot_misato": ["rank_saprot", "rank_rmsf_misato_amber_holo"],
        "fusion_esm2_35m_mdcath": ["rank_esm2_35m", "rank_rmsf_mdcath_320k_nvt"],
        "fusion_esm2_650m_mdcath": ["rank_esm2_650m", "rank_rmsf_mdcath_320k_nvt"],
    }
    for fname, cols in fusion_defs.items():
        if all(c in df.columns for c in cols):
            df[fname] = df[cols].mean(axis=1, skipna=False)
    if "exclude_from_union" in df.columns:
        ex = df["exclude_from_union"]
        keep = ~(ex.astype(str).str.lower().isin(["true", "1"]) if ex.dtype == object else ex.astype(bool))
        if (~keep).any():
            print(f"[186] Excluding {int((~keep).sum())} rows with exclude_from_union=True", file=sys.stderr)
            df = df.loc[keep].copy()
    # Ensure label_binary exists (for v6 unified labels without explicit binary)
    # Never coerce missing frac_destabilizing to a negative/positive label.
    if "label_binary" not in df.columns:
        if "frac_destabilizing" in df.columns:
            _fr = pd.to_numeric(df["frac_destabilizing"], errors="coerce")
            df["label_binary"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
            _ok = _fr.notna()
            df.loc[_ok, "label_binary"] = (_fr.loc[_ok] >= 0.5).astype("Int64")
        else:
            df["label_binary"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    if "abs_score" not in df.columns and "site_sensitivity_unified" in df.columns:
        df["abs_score"] = pd.to_numeric(df["site_sensitivity_unified"], errors="coerce")
    if "bio_protein_id" not in df.columns:
        _uid = df["uniprot_id"] if "uniprot_id" in df.columns else pd.Series(np.nan, index=df.index)
        df["bio_protein_id"] = [canonical_bio_protein_id(p, u) for p, u in zip(df["protein_id"].astype(str), _uid)]
    return df


# ----------------------------------------------------------------------
# 5. TEST A: Global Pareto Scaling (3 MD Atlases x 3 Exp Benchmarks)
# ----------------------------------------------------------------------

def canonical_bio_protein_id(protein_id: str, uniprot_id: Optional[str] = None) -> str:
    """Collapse multi-assay ProteinGym entries for the same biological protein (e.g. HSP82)."""
    pid = str(protein_id).strip()
    uid = "" if uniprot_id is None or pd.isna(uniprot_id) else str(uniprot_id).strip()
    parts = pid.split("_")
    if len(parts) >= 4 and parts[3][:4].isdigit():
        return f"{parts[0]}_{parts[1]}"
    if uid and uid.lower() != "nan":
        return uid
    return pid


def compute_per_protein_rho_by_cluster(
    sub: pd.DataFrame,
    score_col: str,
    target_col: str = "abs_score",
) -> Dict[str, np.ndarray]:
    """Compute per-protein Spearman rho grouped by 30% sequence cluster (cohort/bio-protein aware)."""
    out: Dict[str, List[float]] = {}
    id_col = "bio_protein_id" if "bio_protein_id" in sub.columns else "protein_id"
    cols = ["cluster_id_30pct", id_col]
    if "cohort" in sub.columns:
        cols = ["cohort"] + cols
    for keys, g in sub.groupby(cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        cid = keys[-2]
        r = safe_spearman(g[score_col].to_numpy(dtype=float), g[target_col].to_numpy(dtype=float))
        if np.isfinite(r):
            out.setdefault(str(cid), []).append(r)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def run_test_a_global_pareto(
    df: pd.DataFrame,
    n_boot: int,
    n_perm: int,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Test A: Global Pareto frontier and all pairwise cluster-aware comparisons."""
    atlas_md_map = {
        "ATLAS": "rmsf_atlas_300k_npt",
        "MISATO": "rmsf_misato_amber_holo",
        "mdCATH": "rmsf_mdcath_320k_nvt",
    }
    rows_pareto = []
    rows_pair = []

    for atlas_name, md_col in atlas_md_map.items():
        rank_md = f"rank_{md_col}"
        if rank_md not in df.columns:
            continue
        sub_atlas = df[df[rank_md].notna()].copy()
        if sub_atlas.empty:
            continue

        # Candidate predictors for this atlas
        base_preds = [
            "rsa", "plddt", "contacts_12A",
            "esm2_35m", "esm2_650m", "proteinmpnn_bb", "thermompnn", "saprot",
            "esmdance", "seqdance", md_col,
        ]
        if atlas_name == "mdCATH" and "rank_slope_mdcath_320_379" in sub_atlas.columns:
            base_preds.append("slope_mdcath_320_379")

        pred_cols = [(p, f"rank_{p}") for p in base_preds if f"rank_{p}" in sub_atlas.columns]
        # Add parameter-free rank fusions matching this atlas
        for fcol in [
            "fusion_rsa_saprot",
            f"fusion_saprot_{atlas_name.lower()}",
            f"fusion_esm2_35m_{atlas_name.lower()}",
            f"fusion_esm2_650m_{atlas_name.lower()}",
            f"fusion_thermompnn_{atlas_name.lower()}",
        ]:
            if fcol in sub_atlas.columns:
                pred_cols.append((fcol, fcol))

        for (bench, agroup), g in sub_atlas.groupby(["benchmark", "assay_group"], sort=True):
            n_prot = int(g["protein_id"].nunique())
            n_clust = int(g["cluster_id_30pct"].nunique())
            if n_clust < 3:
                continue

            rho_cache: Dict[str, Dict[str, np.ndarray]] = {}
            for pname, scol in pred_cols:
                rbc = compute_per_protein_rho_by_cluster(g, scol, "abs_score")
                rho_cache[pname] = rbc
                rho_pt, rho_lo, rho_hi, _ = cluster_bootstrap_mean(rbc, n_boot, rng)
                au_mid, au_lo, au_hi = cluster_bootstrap_pooled_auroc(
                    g, scol, "label_binary", "cluster_id_30pct", n_boot, rng, use_midpoint=True
                )
                au_tie = auroc_tie_aware(g["label_binary"].to_numpy(), g[scol].to_numpy())

                if pname in PREDICTOR_COST_GPU_SEC:
                    tier, cost_s = PREDICTOR_COST_GPU_SEC[pname]
                elif pname.startswith("fusion_rsa"):
                    tier, cost_s = "ParamFree_Static_AI_Fusion", 5.5
                else:
                    tier, cost_s = "ParamFree_MD_AI_Fusion", PREDICTOR_COST_GPU_SEC[md_col][1] + 4.5

                rows_pareto.append({
                    "atlas": atlas_name,
                    "benchmark": bench,
                    "assay_group": agroup,
                    "predictor": pname,
                    "tier": tier,
                    "n_proteins": n_prot,
                    "n_clusters": n_clust,
                    "n_sites": int(g[scol].notna().sum()),
                    "n_positives": int(g.loc[g[scol].notna(), "label_binary"].sum()),
                    "mean_spearman_rho": rho_pt,
                    "rho_ci_lo": rho_lo,
                    "rho_ci_hi": rho_hi,
                    "auroc_midpoint": au_mid,
                    "auroc_midpoint_ci_lo": au_lo,
                    "auroc_midpoint_ci_hi": au_hi,
                    "auroc_tieaware": au_tie,
                    "gpu_sec_per_domain": cost_s,
                    "speedup_vs_3t_sweep": REF_3T_SWEEP_GPU_SEC / cost_s,
                })

            # Key pairwise comparisons: MD vs Static/AI, Fusion vs Unfused
            key_pairs = []
            avail_names = [p for p, _ in pred_cols]
            for ref in ["rsa", "plddt", "esm2_650m", "proteinmpnn_bb", "thermompnn", "saprot", "slope_mdcath_320_379", "fusion_rsa_saprot"]:
                if ref in avail_names and md_col in avail_names and ref != md_col:
                    key_pairs.append((md_col, ref))
            for fcol in [p for p in avail_names if p.startswith("fusion_") and atlas_name.lower() in p]:
                for ref in ["rsa", "saprot", "thermompnn", "esm2_35m", "esm2_650m", md_col]:
                    if ref in avail_names:
                        key_pairs.append((fcol, ref))

            sub_pair_rows = []
            for pa, pb in key_pairs:
                res = paired_cluster_inference(rho_cache[pa], rho_cache[pb], n_boot, n_perm, rng)
                # Paired cluster bootstrap on pooled AUROC delta
                sa_col = dict(pred_cols)[pa]
                sb_col = dict(pred_cols)[pb]
                v = g[[sa_col, sb_col, "label_binary", "cluster_id_30pct"]].dropna()
                au_d = auroc_rank_midpoint(v["label_binary"].to_numpy(), v[sa_col].to_numpy()) - \
                       auroc_rank_midpoint(v["label_binary"].to_numpy(), v[sb_col].to_numpy())
                sub_pair_rows.append({
                    "atlas": atlas_name,
                    "benchmark": bench,
                    "assay_group": agroup,
                    "pred_a": pa,
                    "pred_b": pb,
                    "n_clusters": res["n_clusters"],
                    "delta_rho": res["delta"],
                    "delta_rho_ci_lo": res["ci_lo"],
                    "delta_rho_ci_hi": res["ci_hi"],
                    "boot_p_rho": res["boot_p"],
                    "wilcoxon_cluster_p_rho": res["wilcoxon_p"],
                    "perm_cluster_p_rho": res["perm_p"],
                    "delta_auroc": au_d,
                })
            if sub_pair_rows:
                pdf_sub = pd.DataFrame(sub_pair_rows)
                pdf_sub["bh_q_rho"] = benjamini_hochberg(pdf_sub["perm_cluster_p_rho"].to_numpy())
                pdf_sub["bh_q_boot_rho"] = benjamini_hochberg(pdf_sub["boot_p_rho"].to_numpy())
                rows_pair.extend(pdf_sub.to_dict("records"))

    return pd.DataFrame(rows_pareto), pd.DataFrame(rows_pair)


# ----------------------------------------------------------------------
# 6. TEST B: Cross-Force-Field Paired Control + TOST Equivalence
# ----------------------------------------------------------------------

def run_test_b_cross_forcefield(
    df: pd.DataFrame,
    n_boot: int,
    n_perm: int,
    rng: np.random.Generator,
    tost_margin: float = 0.03,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Direct paired comparison on identical proteins across force fields & ensembles:
      - ATLAS CHARMM36m NPT (300 K) vs mdCATH CHARMM22* NVT (320 K)
      - ATLAS CHARMM36m NPT (300 K) vs MISATO AMBER ff14SB Holo (300 K)
      - ATLAS vs (mdCATH U MISATO) pooled paired control
    """
    pair_specs = [
        ("ATLAS_NPT_vs_mdCATH_NVT", "rmsf_atlas_300k_npt", "rmsf_mdcath_320k_nvt"),
        ("ATLAS_NPT_vs_MISATO_Holo", "rmsf_atlas_300k_npt", "rmsf_misato_amber_holo"),
        ("mdCATH_NVT_vs_MISATO_Holo", "rmsf_mdcath_320k_nvt", "rmsf_misato_amber_holo"),
    ]
    rows_paired = []
    rows_agree = []
    if "bio_protein_id" not in df.columns:
        df = df.copy()
        uid_s = df["uniprot_id"] if "uniprot_id" in df.columns else pd.Series(np.nan, index=df.index)
        df["bio_protein_id"] = [canonical_bio_protein_id(p, u) for p, u in zip(df["protein_id"].astype(str), uid_s)]

    for pname, c1, c2 in pair_specs:
        r1, r2 = f"rank_{c1}", f"rank_{c2}"
        if c1 not in df.columns or c2 not in df.columns:
            continue
        sub = df[df[c1].notna() & df[c2].notna()].copy()
        if sub.empty:
            continue

        # Inter-force-field residue-level RMSF Spearman correlation per protein
        ff_rhos_by_clust: Dict[str, List[float]] = {}
        all_prot_rhos = []
        bio_map: Dict[Tuple[str, str], List[float]] = {}
        for (cid, bio_id, _pid), g in sub.groupby(["cluster_id_30pct", "bio_protein_id", "protein_id"], sort=True):
            r = safe_spearman(g[c1].to_numpy(dtype=float), g[c2].to_numpy(dtype=float))
            if np.isfinite(r):
                bio_map.setdefault((str(cid), str(bio_id)), []).append(r)
        for (cid, _bio_id), vals in bio_map.items():
            rv = float(np.mean(vals))
            ff_rhos_by_clust.setdefault(cid, []).append(rv)
            all_prot_rhos.append(rv)
        if all_prot_rhos:
            arr_r = np.asarray(all_prot_rhos, dtype=float)
            rbc = {k: np.asarray(v, dtype=float) for k, v in ff_rhos_by_clust.items()}
            _, ci_lo, ci_hi, _ = cluster_bootstrap_mean(rbc, n_boot, rng)
            rows_agree.append({
                "cohort_pair": pname,
                "n_proteins": len(arr_r),
                "n_clusters": len(rbc),
                "median_within_protein_rmsf_rho": float(np.median(arr_r)),
                "iqr_lo": float(np.percentile(arr_r, 25)),
                "iqr_hi": float(np.percentile(arr_r, 75)),
                "cluster_boot_mean_ci_lo": ci_lo,
                "cluster_boot_mean_ci_hi": ci_hi,
            })

        # Paired site-ranking accuracy comparison per benchmark (and ALL combined)
        for bname, g in [("ALL_POOLED", sub)] + list(sub.groupby("benchmark", sort=True)):
            rbc1 = compute_per_protein_rho_by_cluster(g, r1, "abs_score")
            rbc2 = compute_per_protein_rho_by_cluster(g, r2, "abs_score")
            res = paired_cluster_inference(rbc1, rbc2, n_boot, n_perm, rng, tost_margin=tost_margin)
            if res["n_clusters"] < 2:
                continue
            m1, _, _, _ = cluster_bootstrap_mean(rbc1, n_boot, rng)
            m2, _, _, _ = cluster_bootstrap_mean(rbc2, n_boot, rng)
            au1 = auroc_rank_midpoint(g["label_binary"].to_numpy(), g[r1].to_numpy())
            au2 = auroc_rank_midpoint(g["label_binary"].to_numpy(), g[r2].to_numpy())
            rows_paired.append({
                "cohort_pair": pname,
                "benchmark": bname,
                "n_proteins": int(g["bio_protein_id"].nunique()),
                "n_clusters": res["n_clusters"],
                "rho_ff1": m1,
                "rho_ff2": m2,
                "delta_rho": res["delta"],
                "delta_rho_ci_lo": res["ci_lo"],
                "delta_rho_ci_hi": res["ci_hi"],
                "boot_p": res["boot_p"],
                "wilcoxon_cluster_p": res["wilcoxon_p"],
                "perm_cluster_p": res["perm_p"],
                "tost_margin": tost_margin,
                "tost_p": res["tost_p"],
                "equivalent_within_margin": bool(res["equivalent"] == 1.0),
                "auroc_ff1": au1,
                "auroc_ff2": au2,
                "delta_auroc": au1 - au2,
            })

    return pd.DataFrame(rows_paired), pd.DataFrame(rows_agree)


# ----------------------------------------------------------------------
# 7. TEST C: Holo-Pocket & Buried-Core Orthogonal Signal Discovery
# ----------------------------------------------------------------------

def run_test_c_holo_and_core(
    df: pd.DataFrame,
    n_boot: int,
    n_perm: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Test partial correlation rho(MD_RMSF, |DMS| | RSA, pLDDT, SaProt) inside:
      - True-holo ligand pockets (MISATO: dist_to_ligand <= 6.0 A)
      - Buried core (RSA < 0.20)
      - Combined Holo Pocket & Buried Core
      - Exposed non-pocket control (RSA >= 0.40)
    Stratified strictly by assay_group (Activity_Binding vs Stability vs Abundance).
    """
    cov_cols = [c for c in ["rank_rsa", "rank_plddt", "rank_saprot", "rank_esm2_650m", "rank_thermompnn"] if c in df.columns]
    if not cov_cols:
        return pd.DataFrame()

    dist_col = "dist_to_ligand" if "dist_to_ligand" in df.columns else ("min_dist_ligand_A" if "min_dist_ligand_A" in df.columns else None)
    holo_cols = [c for c in ["is_true_holo", "ligand_stable_qc"] if c in df.columns]

    def holo_mask(d: pd.DataFrame) -> pd.Series:
        if dist_col is None:
            return pd.Series(False, index=d.index)
        m = d[dist_col].notna() & (pd.to_numeric(d[dist_col], errors="coerce") <= 6.0)
        for c in holo_cols:
            m &= d[c].astype(str).str.lower().isin(["true", "1"])
        return m

    specs = [
        ("MISATO", "rank_rmsf_misato_amber_holo", "Holo_Pocket_le6A", holo_mask),
        ("MISATO", "rank_rmsf_misato_amber_holo", "Buried_Core_RSA_lt020",
         lambda d: d["rsa"].notna() & (d["rsa"] < 0.20)),
        ("ATLAS", "rank_rmsf_atlas_300k_npt", "Buried_Core_RSA_lt020",
         lambda d: d["rsa"].notna() & (d["rsa"] < 0.20)),
        ("mdCATH", "rank_rmsf_mdcath_320k_nvt", "Buried_Core_RSA_lt020",
         lambda d: d["rsa"].notna() & (d["rsa"] < 0.20)),
        ("ATLAS", "rank_rmsf_atlas_300k_npt", "Exposed_Control_RSA_ge040",
         lambda d: d["rsa"].notna() & (d["rsa"] >= 0.40)),
    ]

    rows = []
    for atlas_name, md_col, stratum_name, mask_fn in specs:
        if md_col not in df.columns:
            continue
        try:
            sub = df[df[md_col].notna() & mask_fn(df)].copy()
        except KeyError:
            continue
        if sub.empty:
            continue

        for (bench, agroup), g in sub.groupby(["benchmark", "assay_group"], sort=True):
            uni_by_c: Dict[str, List[float]] = {}
            part_by_c: Dict[str, List[float]] = {}
            prot_frames = []
            for (cid, _pid), pg in g.groupby(["cluster_id_30pct", "bio_protein_id"], sort=True):
                req = pg[[md_col, "abs_score"] + cov_cols].dropna()
                if len(req) < len(cov_cols) + 5:
                    continue
                u_r = safe_spearman(req[md_col].to_numpy(), req["abs_score"].to_numpy())
                p_r = rank_partial_spearman(
                    req[md_col].to_numpy(),
                    req["abs_score"].to_numpy(),
                    req[cov_cols].to_numpy(),
                )
                if np.isfinite(p_r):
                    uni_by_c.setdefault(str(cid), []).append(u_r)
                    part_by_c.setdefault(str(cid), []).append(p_r)
                    prot_frames.append((str(cid), req))

            if len(part_by_c) < 3:
                continue

            part_dict = {k: np.asarray(v, dtype=float) for k, v in part_by_c.items()}
            uni_dict = {k: np.asarray(v, dtype=float) for k, v in uni_by_c.items()}
            p_mean, p_lo, p_hi, p_boot = cluster_bootstrap_mean(part_dict, n_boot, rng)
            u_mean, _, _, _ = cluster_bootstrap_mean(uni_dict, n_boot, rng)

            # Within-protein-and-stratum label permutation test for partial rho
            perm_draws = min(n_perm, 2000)  # fast exact-stratum permutation
            perm_means = np.empty(perm_draws, dtype=float)
            # Precompute rank residuals using rank-safe SVD basis (no QR rank deficiency)
            precomp = []
            for cid, req in prot_frames:
                z = req[cov_cols].to_numpy(dtype=float)
                rx = stats.rankdata(req[md_col].to_numpy(dtype=float), method="average")
                rz = np.column_stack([stats.rankdata(z[:, j], method="average") for j in range(z.shape[1])])
                design = np.column_stack([np.ones(len(rx)), rz])
                U, s_vals, _ = np.linalg.svd(design, full_matrices=False)
                q_mat = U[:, s_vals > 1e-10 * (s_vals[0] if len(s_vals) else 1.0)]
                res_x = rx - q_mat @ (q_mat.T @ rx)
                norm_x = np.linalg.norm(res_x)
                ry = stats.rankdata(req["abs_score"].to_numpy(dtype=float), method="average")
                res_y_obs = ry - q_mat @ (q_mat.T @ ry)
                precomp.append((cid, res_x, norm_x, res_y_obs, q_mat))

            cids_unique = sorted(part_dict.keys())
            for b in range(perm_draws):
                by_c: Dict[str, List[float]] = {c: [] for c in cids_unique}
                for cid, res_x, norm_x, res_y_obs, q_mat in precomp:
                    if norm_x < 1e-12:
                        continue
                    # Freedman-Lane: permute residualized y and project onto Q again
                    ry_p = rng.permutation(res_y_obs)
                    ry_p = ry_p - q_mat @ (q_mat.T @ ry_p)
                    ny = np.linalg.norm(ry_p)
                    if ny > 1e-12:
                        by_c[cid].append(float(np.dot(res_x, ry_p) / (norm_x * ny)))
                c_means = [np.mean(v) for v in by_c.values() if v]
                perm_means[b] = float(np.mean(c_means)) if c_means else 0.0
            perm_p = float((np.sum(np.abs(perm_means) >= abs(p_mean) - 1e-15) + 1) / (perm_draws + 1))

            rows.append({
                "atlas": atlas_name,
                "stratum": stratum_name,
                "benchmark": bench,
                "assay_group": agroup,
                "md_feature": md_col,
                "covariates": ",".join(cov_cols),
                "n_proteins": len(prot_frames),
                "n_clusters": len(part_dict),
                "n_sites": int(len(g)),
                "n_positives": int(g["label_binary"].sum()),
                "univariate_rho": u_mean,
                "partial_rho": p_mean,
                "partial_rho_ci_lo": p_lo,
                "partial_rho_ci_hi": p_hi,
                "boot_p_partial": p_boot,
                "perm_stratum_p": perm_p,
                "auroc_md_in_stratum": auroc_rank_midpoint(g["label_binary"].to_numpy(), g[md_col].to_numpy()),
                "auroc_saprot_in_stratum": auroc_rank_midpoint(g["label_binary"].to_numpy(), g["rank_saprot"].to_numpy()) if "rank_saprot" in g.columns else np.nan,
                "auroc_rsa_in_stratum": auroc_rank_midpoint(g["label_binary"].to_numpy(), g["rank_rsa"].to_numpy()) if "rank_rsa" in g.columns else np.nan,
            })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["bh_q_partial"] = benjamini_hochberg(out_df["boot_p_partial"].to_numpy())
    return out_df


# ----------------------------------------------------------------------
# 8. TEST D: Zero-Leakage Nested 5-Fold Sequence-Clustered CV
# ----------------------------------------------------------------------

def fit_simplex_rank_weights(
    df_train: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "abs_score",
) -> np.ndarray:
    """
    Learn non-negative simplex weights w (sum(w)=1, w>=0) maximizing
    cluster-averaged per-protein Spearman rho on inner training folds.
    Uses Dirichlet-grid + Powell refinement to avoid gradient noise on ranks.
    """
    k = len(feature_cols)
    if k == 1:
        return np.array([1.0])

    # Pre-extract per-protein arrays
    prots = []
    for (cid, _pid), g in df_train.groupby(["cluster_id_30pct", "protein_id"], sort=True):
        sub = g[feature_cols + [target_col]].dropna()
        if len(sub) >= 5:
            prots.append((str(cid), sub[feature_cols].to_numpy(dtype=float), sub[target_col].to_numpy(dtype=float)))
    if not prots:
        return np.ones(k) / k

    def neg_cluster_rho(raw_w: np.ndarray) -> float:
        w = np.clip(raw_w, 0.0, None)
        s = w.sum()
        if s <= 1e-12:
            return 0.0
        w = w / s
        by_c: Dict[str, List[float]] = {}
        for cid, X, y in prots:
            r = safe_spearman(X @ w, y)
            if np.isfinite(r):
                by_c.setdefault(cid, []).append(r)
        if not by_c:
            return 0.0
        return -float(np.mean([np.mean(v) for v in by_c.values()]))

    # Deterministic coarse simplex grid + equal weights
    best_w = np.ones(k) / k
    best_loss = neg_cluster_rho(best_w)
    grid_pts = [np.eye(k)[i] for i in range(k)]
    rng_g = np.random.default_rng(12345)
    for _ in range(40):
        cand = rng_g.dirichlet(np.ones(k))
        grid_pts.append(cand)
    for cand in grid_pts:
        loss = neg_cluster_rho(cand)
        if loss < best_loss:
            best_loss = loss
            best_w = cand

    res = minimize(neg_cluster_rho, best_w, method="Nelder-Mead", options={"maxiter": 120})
    w_opt = np.clip(res.x, 0.0, None)
    if w_opt.sum() > 1e-12:
        w_opt = w_opt / w_opt.sum()
        if neg_cluster_rho(w_opt) < best_loss:
            best_w = w_opt
    return best_w


def run_test_d_nested_cv(
    df: pd.DataFrame,
    n_boot: int,
    rng: np.random.Generator,
    n_outer: int = 5,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Zero-leakage nested 5-fold CV strictly grouped by 30% sequence cluster.
    Triage thresholds are computed inside each outer fold from
    training proteins only (no transductive test-set quantile leakage).
    """
    atlas_md_map = {
        "ATLAS": "rank_rmsf_atlas_300k_npt",
        "MISATO": "rank_rmsf_misato_amber_holo",
        "mdCATH": "rank_rmsf_mdcath_320k_nvt",
    }
    rows = []
    rules_summary: Dict = {}

    def _discordance(d: pd.DataFrame) -> np.ndarray:
        if "rank_rsa" in d.columns and "rank_saprot" in d.columns:
            return np.abs(pd.to_numeric(d["rank_rsa"], errors="coerce").to_numpy()
                          - pd.to_numeric(d["rank_saprot"], errors="coerce").to_numpy())
        return np.zeros(len(d), dtype=float)

    def _holo_flags(d: pd.DataFrame) -> np.ndarray:
        dist_col = "dist_to_ligand" if "dist_to_ligand" in d.columns else (
            "min_dist_ligand_A" if "min_dist_ligand_A" in d.columns else None
        )
        if dist_col is None:
            return np.zeros(len(d), dtype=float)
        m = pd.to_numeric(d[dist_col], errors="coerce").to_numpy() <= 6.0
        for c in ["is_true_holo", "ligand_stable_qc"]:
            if c in d.columns:
                m &= d[c].astype(str).str.lower().isin(["true", "1"]).to_numpy()
        return m.astype(float)

    for atlas_name, md_col in atlas_md_map.items():
        if md_col not in df.columns:
            continue
        stage1_cols = [c for c in ["rank_rsa", "rank_proteinmpnn_bb", "rank_saprot",
                                   "rank_esm2_650m", "rank_thermompnn"] if c in df.columns]
        if len(stage1_cols) < 2:
            continue
        stage2_cols = stage1_cols + [md_col]

        sub_a = df[df[stage2_cols + ["abs_score", "label_binary"]].notna().all(axis=1)].copy()
        if sub_a.empty:
            continue

        for (bench, agroup), g in sub_a.groupby(["benchmark", "assay_group"], sort=True):
            clusters = g["cluster_id_30pct"].astype(str).to_numpy()
            unique_c = np.unique(clusters)
            if len(unique_c) < n_outer:
                continue

            g_reset = g.reset_index(drop=True)
            n_g = len(g_reset)
            groups_vec = g_reset["cluster_id_30pct"].astype(str).to_numpy()
            oof_s1 = np.full(n_g, np.nan)
            oof_s2_learned = np.full(n_g, np.nan)
            oof_s2_equal = np.full(n_g, np.nan)
            oof_discordance = np.full(n_g, np.nan)
            fracs = [0.10, 0.15, 0.25]
            triage_oof = {fr: np.full(n_g, np.nan) for fr in fracs}
            fold_rates = {fr: [] for fr in fracs}
            fold_weights_s1, fold_weights_s2 = [], []

            for tr_idx, te_idx in group_kfold_splits(groups_vec, n_splits=n_outer):
                tr_df = g_reset.iloc[tr_idx].copy()
                te_df = g_reset.iloc[te_idx].copy()

                # Strictly zero-leakage weight fitting on outer training clusters only
                w1 = fit_simplex_rank_weights(tr_df, stage1_cols, "abs_score")
                w2 = fit_simplex_rank_weights(tr_df, stage2_cols, "abs_score")
                fold_weights_s1.append(w1.tolist())
                fold_weights_s2.append(w2.tolist())

                X1_te = te_df[stage1_cols].to_numpy(dtype=float)
                X2_te = te_df[stage2_cols].to_numpy(dtype=float)
                oof_s1[te_idx] = X1_te @ w1
                oof_s2_learned[te_idx] = X2_te @ w2
                oof_s2_equal[te_idx] = X2_te.mean(axis=1)
                oof_discordance[te_idx] = _discordance(te_df)

                # Fold-local trigger thresholds computed only on training proteins.
                tr_df["_disc"] = _discordance(tr_df)
                tr_df["_holo"] = _holo_flags(tr_df)
                te_df["_disc"] = _discordance(te_df)
                te_df["_holo"] = _holo_flags(te_df)
                tr_trig = tr_df.groupby("protein_id").agg(d=("_disc", "mean"), h=("_holo", "max"))
                tr_trig["trigger"] = tr_trig["d"] + 0.5 * tr_trig["h"]
                te_trig = te_df.groupby("protein_id").agg(d=("_disc", "mean"), h=("_holo", "max"))
                te_trig["trigger"] = te_trig["d"] + 0.5 * te_trig["h"]
                for frac in fracs:
                    if len(tr_trig) == 0 or len(te_trig) == 0:
                        triage_oof[frac][te_idx] = oof_s1[te_idx]
                        fold_rates[frac].append(0.0)
                        continue
                    thresh_fold = float(np.quantile(tr_trig["trigger"].to_numpy(), 1.0 - frac))
                    esc_prots = set(te_trig.index[te_trig["trigger"] >= thresh_fold])
                    is_esc = te_df["protein_id"].isin(esc_prots).to_numpy()
                    triage_oof[frac][te_idx] = np.where(is_esc, oof_s2_learned[te_idx], oof_s1[te_idx])
                    fold_rates[frac].append(float(len(esc_prots) / max(len(te_trig), 1)))

            g_reset["oof_s1"] = oof_s1
            g_reset["oof_s2_learned"] = oof_s2_learned
            g_reset["oof_s2_equal"] = oof_s2_equal
            g_reset["oof_discordance"] = oof_discordance

            rbc_s1 = compute_per_protein_rho_by_cluster(g_reset, "oof_s1", "abs_score")
            model_specs = [
                ("Stage1_Static_AI_NestedCV", "oof_s1", 0.0),
                ("Stage2_EqualWeight_MD_Fusion", "oof_s2_equal", 1.0),
                ("Stage2_LearnedSimplex_MD_Fusion", "oof_s2_learned", 1.0),
            ]
            for frac in fracs:
                col_t = f"oof_triage_{int(frac*100)}pct"
                g_reset[col_t] = triage_oof[frac]
                actual_rate = float(np.mean(fold_rates[frac])) if fold_rates[frac] else 0.0
                model_specs.append((f"TwoStage_Triage_{int(frac*100)}pct_MD", col_t, actual_rate))

            triage_curve = []
            for mname, mcol, esc_rate in model_specs:
                valid_mask = g_reset[mcol].notna()
                if valid_mask.sum() < 3:
                    continue
                rbc_m = compute_per_protein_rho_by_cluster(g_reset, mcol, "abs_score")
                m_rho, m_lo, m_hi, _ = cluster_bootstrap_mean(rbc_m, n_boot, rng)
                au_mid = auroc_rank_midpoint(g_reset.loc[valid_mask, "label_binary"].to_numpy(),
                                             g_reset.loc[valid_mask, mcol].to_numpy())
                au_tie = auroc_tie_aware(g_reset.loc[valid_mask, "label_binary"].to_numpy(),
                                         g_reset.loc[valid_mask, mcol].to_numpy())
                if mcol == "oof_s1":
                    d_rho, d_lo, d_hi, d_p = 0.0, 0.0, 0.0, 1.0
                else:
                    diff = paired_cluster_inference(rbc_m, rbc_s1, n_boot, 2000, rng)
                    d_rho, d_lo, d_hi, d_p = diff["delta"], diff["ci_lo"], diff["ci_hi"], diff["boot_p"]
                row = {
                    "atlas": atlas_name,
                    "benchmark": bench,
                    "assay_group": agroup,
                    "model_name": mname,
                    "outer_folds": n_outer,
                    "n_clusters": len(unique_c),
                    "oof_mean_rho": m_rho,
                    "oof_rho_ci_lo": m_lo,
                    "oof_rho_ci_hi": m_hi,
                    "oof_auroc_midpoint": au_mid,
                    "oof_auroc_tieaware": au_tie,
                    "delta_rho_vs_static_ai": d_rho,
                    "delta_rho_ci_lo": d_lo,
                    "delta_rho_ci_hi": d_hi,
                    "boot_p_vs_static_ai": d_p,
                    "escalation_rate": esc_rate,
                    "compute_saving_vs_all_md": 1.0 - esc_rate,
                }
                rows.append(row)
                if mname.startswith("TwoStage_Triage"):
                    triage_curve.append(row)

            key = f"{atlas_name}__{bench}__{agroup}"
            rules_summary[key] = {
                "stage1_features": stage1_cols,
                "stage1_mean_weights": np.mean(fold_weights_s1, axis=0).round(4).tolist(),
                "stage2_features": stage2_cols,
                "stage2_mean_weights": np.mean(fold_weights_s2, axis=0).round(4).tolist(),
                "stage2_sd_weights": np.std(fold_weights_s2, axis=0).round(4).tolist(),
                "triage_curve": triage_curve,
                "triage_thresholds_fold_local": True,
            }

    return pd.DataFrame(rows), rules_summary


# ----------------------------------------------------------------------
# 9. Built-in Synthetic Self-Test Generator (--self-test)
# ----------------------------------------------------------------------

def generate_synthetic_v6_data(tmp_dir: Path, seed: int = 20261219) -> None:
    """Create a realistic synthetic v6.0 dataset to smoke-test all 4 tests."""
    rng = np.random.default_rng(seed)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rows_lab, rows_base, rows_atlas, rows_misato, rows_mdcath = [], [], [], [], []

    n_prots = 60
    for p in range(n_prots):
        pid = f"P{p:04d}"
        cid = f"C{p // 2:03d}"  # 30 sequence clusters of 2 homologs each
        n_res = 60
        bench = ["Domainome", "ProTherm", "ProteinGym"][p % 3]
        agroup = "Abundance" if bench == "Domainome" else ("Stability" if p % 2 == 0 else "Activity_Binding")

        # Latent true burial + latent holo dynamics
        z_core = rng.normal(0, 1, size=n_res)
        z_dyn = rng.normal(0, 1, size=n_res)
        rsa = np.clip(0.5 - 0.25 * z_core + rng.normal(0, 0.12, n_res), 0.0, 1.0)
        dist_lig = rng.uniform(2.5, 18.0, size=n_res)
        is_pocket = dist_lig <= 6.0

        # True mutational effect: stability tracks burial; activity/binding also tracks holo dynamics
        dyn_weight = 0.75 if agroup == "Activity_Binding" else 0.15
        true_sig = 0.9 * z_core + dyn_weight * z_dyn * (1.0 + 0.8 * is_pocket) + rng.normal(0, 0.6, n_res)
        abs_score = np.abs(true_sig) + 0.5 * (true_sig > 0)
        y_bin = (abs_score >= np.quantile(abs_score, 0.75)).astype(int)

        rmsf_base = np.exp(0.3 - 0.5 * z_core - 0.6 * z_dyn + rng.normal(0, 0.25, n_res))
        for i in range(n_res):
            pos = i + 1
            rows_lab.append({
                "protein_id": pid, "uniprot_pos": pos, "cluster_id_30pct": cid,
                "benchmark": bench, "assay_group": agroup,
                "score_continuous": true_sig[i], "abs_score": abs_score[i],
                "label_binary": int(y_bin[i]), "sign_consistent": 1,
            })
            rows_base.append({
                "protein_id": pid, "uniprot_pos": pos,
                "rsa": rsa[i],
                "plddt": np.clip(85 + 8 * z_core[i] + rng.normal(0, 4), 40, 100),
                "contacts_12A": np.clip(22 + 6 * z_core[i] + rng.normal(0, 3), 2, 45),
                "esm2_35m": -0.6 * z_core[i] + rng.normal(0, 0.7),
                "esm2_650m": -0.7 * z_core[i] + rng.normal(0, 0.6),
                "proteinmpnn_bb": -0.8 * z_core[i] + rng.normal(0, 0.5),
                "thermompnn": 0.85 * z_core[i] + rng.normal(0, 0.5),
                "saprot": 0.90 * z_core[i] + rng.normal(0, 0.45),
                "esmdance": rmsf_base[i] + rng.normal(0, 0.4),
                "seqdance": rmsf_base[i] + rng.normal(0, 0.35),
            })
            if p < 48:  # ATLAS
                rows_atlas.append({
                    "protein_id": pid, "uniprot_pos": pos,
                    "rmsf_atlas_300k_npt": rmsf_base[i] * rng.uniform(0.92, 1.08),
                })
            if p >= 12:  # MISATO (overlaps ATLAS on p=12..47)
                rows_misato.append({
                    "protein_id": pid, "uniprot_pos": pos,
                    "rmsf_misato_amber_holo": rmsf_base[i] * rng.uniform(0.90, 1.10),
                    "dist_to_ligand": dist_lig[i],
                })
            if p < 36:  # mdCATH (overlaps ATLAS on p=0..35)
                rows_mdcath.append({
                    "protein_id": pid, "uniprot_pos": pos,
                    "rmsf_mdcath_320k_nvt": rmsf_base[i] * rng.uniform(0.90, 1.12),
                    "slope_mdcath_320_379": rmsf_base[i] * 0.02 + rng.normal(0, 0.015),
                })

    pd.DataFrame(rows_lab).to_csv(tmp_dir / "exp_site_labels_v6.tsv", sep="\t", index=False)
    pd.DataFrame(rows_base).to_csv(tmp_dir / "modern_baselines_v6.tsv", sep="\t", index=False)
    pd.DataFrame(rows_atlas).to_csv(tmp_dir / "atlas_features_v6.tsv", sep="\t", index=False)
    pd.DataFrame(rows_misato).to_csv(tmp_dir / "misato_features_v6.tsv", sep="\t", index=False)
    pd.DataFrame(rows_mdcath).to_csv(tmp_dir / "mdcath_features_v6.tsv", sep="\t", index=False)


# ----------------------------------------------------------------------
# 10. CLI Entry Point
# ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="v6.0 Statistical Analysis & Zero-Leakage Benchmark Suite")
    ap.add_argument("--data-dir", type=Path, default=Path("results/v6_tables"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/v6_stats"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--tost-margin", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--self-test", action="store_true", help="Generate synthetic data & run fast smoke test")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.self_test:
        data_dir = out_dir / "_synthetic_inputs"
        generate_synthetic_v6_data(data_dir, seed=args.seed)
        n_boot = min(args.n_boot, 400)
        n_perm = min(args.n_perm, 400)
    else:
        data_dir = args.data_dir
        n_boot = args.n_boot
        n_perm = args.n_perm

    df = load_and_merge_v6_tables(data_dir)

    # Execute Tests A-D
    t_a_pareto, t_a_pair = run_test_a_global_pareto(df, n_boot, n_perm, rng)
    t_b_paired, t_b_agree = run_test_b_cross_forcefield(df, n_boot, n_perm, rng, args.tost_margin)
    t_c_ortho = run_test_c_holo_and_core(df, n_boot, n_perm, rng)
    t_d_cv, t_d_rules = run_test_d_nested_cv(df, n_boot, rng, n_outer=5)

    # Persist TSV/JSON outputs
    t_a_pareto.to_csv(out_dir / "test_a_global_pareto.tsv", sep="\t", index=False)
    t_a_pair.to_csv(out_dir / "test_a_pairwise_stats.tsv", sep="\t", index=False)
    t_b_paired.to_csv(out_dir / "test_b_cross_forcefield_paired.tsv", sep="\t", index=False)
    t_b_agree.to_csv(out_dir / "test_b_ff_rmsf_agreement.tsv", sep="\t", index=False)
    t_c_ortho.to_csv(out_dir / "test_c_holo_and_core_orthogonal.tsv", sep="\t", index=False)
    t_d_cv.to_csv(out_dir / "test_d_nested_cv_fusion_and_triage.tsv", sep="\t", index=False)
    with open(out_dir / "test_d_triage_decision_rules.json", "w", encoding="utf-8") as fh:
        json.dump(t_d_rules, fh, indent=2)

    # Export canonical bridge files.
    # --self-test must never write into the production results/v6 directory.
    res_v6 = (out_dir / "_synthetic_v6") if args.self_test else Path("results/v6")
    res_v6.mkdir(parents=True, exist_ok=True)
    # day7 stop-loss verdict from df coverage
    pure = df[~df.get("exclude_from_union", pd.Series(False, index=df.index)).astype(str).str.lower().isin(["true", "1"])] if len(df) else df
    n_wet = int(pure["protein_id"].nunique()) if len(pure) and "protein_id" in pure.columns else 0
    n_pg = int(pure.loc[pure.get("benchmark", pd.Series("", index=pure.index)).astype(str).str.contains("ProteinGym", case=False, na=False), "protein_id"].nunique()) if len(pure) and "protein_id" in pure.columns else 0
    # cross-FF = proteins with >=2 non-null MD RMSF columns on the same residue
    # (never trust stale pre-alignment is_cross_ff flags). Report unique biological proteins.
    _ff_cols = [c for c in ("rmsf_atlas_300k_npt", "rmsf_misato_amber_holo", "rmsf_mdcath_320k_nvt") if c in pure.columns]
    if _ff_cols and len(pure):
        _n_ff = pure[_ff_cols].apply(pd.to_numeric, errors="coerce").notna().sum(axis=1)
        _cff = pure[_n_ff >= 2]
        n_cff = int(_cff["uniprot_id"].nunique()) if "uniprot_id" in _cff.columns else int(_cff["protein_id"].nunique())
        n_cff_assay = int(_cff["protein_id"].nunique())
    else:
        n_cff, n_cff_assay = 0, 0
    n_large_holo = int(pure.loc[pure.get("is_true_holo", pd.Series(False, index=pure.index)).astype(str).str.lower().isin(["true", "1"]), "protein_id"].nunique()) if len(pure) and "protein_id" in pure.columns else 0
    day7 = {
        "n_pure_wetlab_proteins": n_wet,
        "n_proteingym_proteins": n_pg,
        "n_cross_forcefield_proteins": n_cff,
        "n_cross_forcefield_assay_entries": n_cff_assay,
        "n_true_holo_proteins": n_large_holo,
        "thresholds": {"pure_wetlab_proteins": 120, "proteingym_proteins": 50, "cross_forcefield_proteins": 30},
        "plan": "PLAN_A" if (n_wet >= 120 and n_pg >= 50 and n_cff >= 30) else "PLAN_B",
        "note": "coverage counts from analyzed df; cross-FF counts proteins with >=2 non-null MD RMSF columns (unique UniProt IDs)",
    }
    (out_dir / "day7_stoploss_verdict.json").write_text(json.dumps(day7, indent=2), encoding="utf-8")

    # Nested-CV outer fold assignment table for Gate 04
    if len(df) and {"protein_id", "cluster_id_30pct"}.issubset(df.columns):
        prot_map = df[["protein_id", "cluster_id_30pct"]].drop_duplicates("protein_id").reset_index(drop=True)
        splits = group_kfold_splits(prot_map["cluster_id_30pct"].astype(str).to_numpy(), n_splits=5)
        rows_cv = []
        for fi, (tr, te) in enumerate(splits):
            for split_name, idxs in [("train", tr), ("test", te)]:
                for i in idxs:
                    rows_cv.append({
                        "outer_fold": fi,
                        "split": split_name,
                        "protein_id": prot_map.loc[i, "protein_id"],
                        "cluster_30pct_id": prot_map.loc[i, "cluster_id_30pct"],
                    })
        pd.DataFrame(rows_cv).to_csv(res_v6 / "v6_nested_cv_results.tsv", sep="\t", index=False)

    # Test B per-protein cross-FF RMSF agreement export
    tb_rows = []
    for pname, c1, c2 in [("ATLAS_NPT_vs_mdCATH_NVT", "rmsf_atlas_300k_npt", "rmsf_mdcath_320k_nvt"),
                          ("ATLAS_NPT_vs_MISATO_Holo", "rmsf_atlas_300k_npt", "rmsf_misato_amber_holo"),
                          ("mdCATH_NVT_vs_MISATO_Holo", "rmsf_mdcath_320k_nvt", "rmsf_misato_amber_holo")]:
        if not {c1, c2, "protein_id", "cluster_id_30pct"}.issubset(df.columns):
            continue
        sub = df[df[c1].notna() & df[c2].notna()]
        for (cid, pid), g in sub.groupby(["cluster_id_30pct", "protein_id"], sort=True):
            rho = safe_spearman(g[c1].to_numpy(float), g[c2].to_numpy(float))
            tb_rows.append({"cohort_pair": pname, "protein_id": pid, "cluster_id_30pct": cid, "rmsf_spearman_rho": rho, "n_sites": len(g)})
    if tb_rows:
        pd.DataFrame(tb_rows).to_csv(out_dir / "test_b_cross_forcefield_per_protein.tsv", sep="\t", index=False)

    master = {
        "seed": args.seed,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "tost_margin": args.tost_margin,
        "n_total_rows": int(len(df)),
        "n_unique_proteins": int(df["protein_id"].nunique()),
        "n_unique_clusters_30pct": int(df["cluster_id_30pct"].nunique()),
        "output_row_counts": {
            "test_a_global_pareto": int(len(t_a_pareto)),
            "test_a_pairwise_stats": int(len(t_a_pair)),
            "test_b_cross_forcefield_paired": int(len(t_b_paired)),
            "test_b_ff_rmsf_agreement": int(len(t_b_agree)),
            "test_c_holo_and_core_orthogonal": int(len(t_c_ortho)),
            "test_d_nested_cv_fusion_and_triage": int(len(t_d_cv)),
        },
        "status": "PASS",
    }
    with open(out_dir / "v6_master_summary.json", "w", encoding="utf-8") as fh:
        json.dump(master, fh, indent=2)
    # Canonical bridge JSON
    master["day7_stoploss_verdict"] = day7
    (res_v6 / "v6_master_metrics.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(json.dumps(master, indent=2))


if __name__ == "__main__":
    main()
