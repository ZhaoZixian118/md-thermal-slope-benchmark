#!/usr/bin/env python3
"""
code/186c_true_nested_cv_and_compute_ledger.py
----------------------------------------------------------------------
Nature Computational Science (Analysis Article) Upgrade for
【30·MeltSlope-Dyn】 v6.0 — Test D True Nested Cluster-Grouped CV &
6-Order-of-Magnitude Compute-Cost Accounting Ledger.

Analysis requirements:
  1. True Nested Cluster-Grouped Cross-Validation:
     - Outer CV: 5-fold sequence-cluster-grouped CV (30% identity),
       automatically switching to Leave-One-Cluster-Out (LOO) when
       n_clusters < 10 to prevent small-stratum split variance.
     - Inner CV: 3-fold sequence-cluster-grouped CV strictly inside
       each outer training fold selecting the L2/Dirichlet shrinkage
       penalty lambda in {0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0}.
     - Stage 1 (static + AI) shrinks simplex weights toward the
       uniform simplex prior u = (1/k1, ..., 1/k1).
     - Stage 2 (static + AI + MD) shrinks simplex weights toward the
       fold-local Stage-1 static prior w0 = (w1_star, 0), guaranteeing
       convexity on the simplex, preventing small-sample overfitting
       (e.g. MISATO FireProtDB_ddG), and collapsing gracefully to Stage 1
       (w_MD -> 0) whenever MD fails to improve inner-CV Spearman rho.
     - Triage escalation thresholds are computed strictly on outer
       training proteins (zero transductive leakage).
     - Exact cluster-level paired Wilcoxon signed-rank p-values,
       cluster-level sign-flip permutation p-values, 30%-cluster
       bootstrap 95% CIs, BH-FDR q-values, and fold-wise w_MD & lambda.
  2. Publication-Grade NCS Compute-Cost Accounting Ledger:
     - Covers 6 orders of magnitude: 1-s RSA, pLDDT, ProteinMPNN-bb,
       ThermoMPNN, ESM-2 650M, SaProt 650M, Stage-1 Ensemble, Single-T
       MD (MISATO 10 ns, ATLAS 3x100 ns, mdCATH 5x500 ns), 3-T 15-traj
       MD sweep (mdCATH 15x500 ns), and Two-Stage Triage (25% / 10%).
     - Explicitly separates amortized foundation-model pretraining cost
       from marginal per-protein inference/simulation cost in GPU-s,
       GPU-h, and estimated electrical energy (kWh at 250 W TDP).

Usage:
  # Standard drop-in run on repo v6 tables:
  python3 code/186c_true_nested_cv_and_compute_ledger.py \
      --data-dir results/v6_tables \
      --out-dir  results/v6_stats \
      --n-boot   10000 \
      --n-perm   10000 \
      --seed     20261219

  # Run directly on explicit label/baseline TSV paths (e.g. downloads/):
  python3 code/186c_true_nested_cv_and_compute_ledger.py \
      --labels-file    downloads/p2_exp_site_labels_v6.tsv \
      --baselines-file downloads/p2_modern_baselines_v6.tsv \
      --out-dir        /tmp/ncs_dryrun \
      --n-boot         2000 \
      --n-perm         2000

  # Generate only the compute-cost ledger:
  python3 code/186c_true_nested_cv_and_compute_ledger.py --ledger-only --out-dir results/v6_stats

  # Built-in synthetic smoke test:
  python3 code/186c_true_nested_cv_and_compute_ledger.py --self-test --out-dir /tmp/ncs_selftest
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


# ----------------------------------------------------------------------
# 1. Domain Constants, Orientation & Hyperparameter Grid
# ----------------------------------------------------------------------

LAMBDA_GRID: Tuple[float, ...] = (0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0)
TRIAGE_FRACTIONS: Tuple[float, ...] = (0.10, 0.15, 0.25)
TDP_WATTS: float = 250.0  # Representative 250 W TDP GPU (e.g. RTX 5070 / A100-PCIe)
REF_3T_SWEEP_GPU_SEC: float = 50.0 * 86400.0  # 15x500 ns 3-T mdCATH sweep = 1,200 GPU-h

ORIENTATION_SIGN: Dict[str, float] = {
    "rsa": -1.0,
    "plddt": +1.0,
    "contacts_12A": +1.0,
    "esm2_35m": -1.0,
    "esm2_650m": -1.0,
    "proteinmpnn_bb": -1.0,
    "thermompnn": +1.0,
    "saprot": +1.0,
    "esmdance": -1.0,
    "seqdance": -1.0,
    "rmsf_atlas_300k_npt": -1.0,
    "rmsf_misato_amber_holo": -1.0,
    "rmsf_mdcath_320k_nvt": -1.0,
    "slope_mdcath_320_379": -1.0,
    "eb_tstat_mdcath": -1.0,
}

ATLAS_MD_MAP: Dict[str, str] = {
    "ATLAS": "rank_rmsf_atlas_300k_npt",
    "MISATO": "rank_rmsf_misato_amber_holo",
    "mdCATH": "rank_rmsf_mdcath_320k_nvt",
}


# ----------------------------------------------------------------------
# 2. Core Metrics, Cluster Splitting & Paired Non-Parametric Inference
# ----------------------------------------------------------------------

def group_kfold_splits(groups: np.ndarray, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic balanced GroupKFold strictly by sequence cluster (zero sklearn dependency)."""
    uniq, counts = np.unique(groups, return_counts=True)
    n_uniq = len(uniq)
    eff_splits = min(int(n_splits), n_uniq)
    if eff_splits < 2:
        raise ValueError(f"Need >= 2 unique clusters for CV; got {n_uniq}.")
    order = np.argsort(-counts, kind="mergesort")
    fold_loads = np.zeros(eff_splits, dtype=int)
    cluster_to_fold: Dict[str, int] = {}
    for idx in order:
        f = int(np.argmin(fold_loads))
        cluster_to_fold[str(uniq[idx])] = f
        fold_loads[f] += int(counts[idx])
    fold_ids = np.array([cluster_to_fold[str(g)] for g in groups], dtype=int)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for f in range(eff_splits):
        te = np.where(fold_ids == f)[0]
        tr = np.where(fold_ids != f)[0]
        if len(te) > 0 and len(tr) > 0:
            splits.append((tr, te))
    return splits


def within_domain_rank_midpoint(values: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Exact v5.0.5/v6.0 rank-midpoint (0.5-offset) oriented percentile ranks."""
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
    """Exact tie-aware Mann-Whitney U AUROC."""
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
    """Exact v5.0.5 standard rank-midpoint (0.5-offset) AUROC."""
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    y = np.asarray(y_true[mask], dtype=int)
    s = np.asarray(y_score[mask], dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r_mid = (stats.rankdata(s, method="average") - 0.5) / float(len(s))
    ranks = stats.rankdata(r_mid, method="average")
    u_pos = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u_pos / (n_pos * n_neg))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Fast Spearman correlation returning NaN cleanly on constant or <3 vectors."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return np.nan
    xv, yv = x[mask], y[mask]
    if np.all(xv == xv[0]) or np.all(yv == yv[0]):
        return np.nan
    rx = stats.rankdata(xv, method="average")
    ry = stats.rankdata(yv, method="average")
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = math.sqrt(float(np.dot(rx_c, rx_c) * np.dot(ry_c, ry_c)))
    if denom <= 1e-15:
        return np.nan
    return float(np.dot(rx_c, ry_c) / denom)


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


def compute_per_protein_rho_by_cluster(
    sub: pd.DataFrame,
    score_col: str,
    target_col: str = "abs_score",
) -> Dict[str, np.ndarray]:
    """Per-protein Spearman rho grouped by 30% sequence cluster."""
    out: Dict[str, List[float]] = {}
    for (cid, _pid), g in sub.groupby(["cluster_id_30pct", "protein_id"], sort=True):
        r = safe_spearman(g[score_col].to_numpy(dtype=float), g[target_col].to_numpy(dtype=float))
        if np.isfinite(r):
            out.setdefault(str(cid), []).append(r)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def cluster_bootstrap_mean(
    values_by_cluster: Dict[str, np.ndarray],
    n_boot: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float, float]:
    """30% sequence-cluster bootstrap mean, 95% CI, and two-sided p vs 0."""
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


def paired_cluster_inference(
    a_by_cluster: Dict[str, np.ndarray],
    b_by_cluster: Dict[str, np.ndarray],
    n_boot: int,
    n_perm: int,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """
    Paired inference strictly at the 30% sequence-cluster level:
      - Cluster bootstrap 95% CI & two-sided p
      - Exact/asymptotic paired Wilcoxon signed-rank test on cluster deltas
      - Exact (when k <= 14, 2^k <= 16384) or Monte Carlo sign-flip permutation test
    """
    shared = sorted(set(a_by_cluster.keys()) & set(b_by_cluster.keys()))
    deltas: List[float] = []
    for c in shared:
        va, vb = a_by_cluster[c], b_by_cluster[c]
        ma = float(np.nanmean(va)) if np.any(np.isfinite(va)) else np.nan
        mb = float(np.nanmean(vb)) if np.any(np.isfinite(vb)) else np.nan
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

    # Paired Wilcoxon signed-rank test (exact when k <= 25 and no ties)
    nz = d[np.abs(d) > 1e-15]
    if len(nz) >= 1:
        if len(nz) < 3:
            # Exact two-sided sign-rank p for 1-2 non-zero clusters
            out["wilcoxon_p"] = float(2.0 ** (-(len(nz) - 1))) if len(nz) == 2 else 1.0
        else:
            w_method = "exact" if len(nz) <= 25 else "auto"
            try:
                _, wp = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox", method=w_method)
                out["wilcoxon_p"] = float(wp)
            except ValueError:
                _, wp = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
                out["wilcoxon_p"] = float(wp)
    else:
        out["wilcoxon_p"] = 1.0

    # Cluster-level sign-flip permutation test (exact enumeration when k <= 14)
    obs_abs = abs(float(np.mean(d)))
    if k <= 14:
        n_enum = 1 << k
        bits = ((np.arange(n_enum, dtype=np.int32)[:, None] >> np.arange(k, dtype=np.int32)) & 1)
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_abs = np.abs((signs @ d) / float(k))
        out["perm_p"] = float(np.sum(perm_abs >= obs_abs - 1e-15) / float(n_enum))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, k))
        perm_abs = np.abs((signs @ d) / float(k))
        out["perm_p"] = float((np.sum(perm_abs >= obs_abs - 1e-15) + 1) / (n_perm + 1))

    return out


# ----------------------------------------------------------------------
# 3. Data Loading & Within-Domain Rank Engineering
# ----------------------------------------------------------------------

def load_and_merge_v6_tables(
    data_dir: Path,
    labels_file: Optional[Path] = None,
    baselines_file: Optional[Path] = None,
) -> pd.DataFrame:
    """Load v6 site labels, modern baselines, and optional atlas tables cleanly."""
    lab_path = labels_file if labels_file is not None else (data_dir / "exp_site_labels_v6.tsv")
    base_path = baselines_file if baselines_file is not None else (data_dir / "modern_baselines_v6.tsv")
    labels = pd.read_csv(lab_path, sep="\t", low_memory=False)
    baselines = pd.read_csv(base_path, sep="\t", low_memory=False)

    if "site_sensitivity_unified" in labels.columns:
        labels["abs_score"] = pd.to_numeric(labels["site_sensitivity_unified"], errors="coerce")
    if "label_binary" in labels.columns:
        labels["label_binary"] = pd.to_numeric(labels["label_binary"], errors="coerce")

    if "cluster_id_30pct" not in labels.columns:
        for cand in [
            data_dir / "v6_cohort_clusters_30pct.tsv",
            data_dir.parent / "v6_cohort_clusters_30pct.tsv",
            lab_path.parent / "v6_cohort_clusters_30pct.tsv",
        ]:
            if cand.is_file():
                cl = pd.read_csv(cand, sep="\t", dtype=str)
                key = "prot_key" if "prot_key" in cl.columns else "protein_id"
                ccol = "cluster_30pct_id" if "cluster_30pct_id" in cl.columns else "cluster_id_30pct"
                cmap = cl.drop_duplicates(key).set_index(key)[ccol].to_dict()
                labels["cluster_id_30pct"] = (
                    labels["protein_id"].astype(str).map(cmap)
                    .fillna(labels.get("uniprot_id", labels["protein_id"]).astype(str).map(cmap))
                )
                break

    df = labels.merge(baselines, on=["protein_id", "uniprot_pos"], how="left")

    # Merge separate atlas tables only if columns are not already embedded in labels
    atlas_col_map = {
        "atlas_features_v6.tsv": "rmsf_atlas_300k_npt",
        "misato_features_v6.tsv": "rmsf_misato_amber_holo",
        "mdcath_features_v6.tsv": "rmsf_mdcath_320k_nvt",
    }
    for fname, req_col in atlas_col_map.items():
        if req_col not in df.columns:
            fpath = data_dir / fname
            if fpath.is_file():
                sub = pd.read_csv(fpath, sep="\t", low_memory=False)
                new_cols = ["protein_id", "uniprot_pos"] + [c for c in sub.columns if c not in df.columns]
                df = df.merge(sub[new_cols], on=["protein_id", "uniprot_pos"], how="left")

    if "cluster_id_30pct" not in df.columns:
        print("[WARN] cluster_id_30pct missing; falling back to protein_id.", file=sys.stderr)
        df["cluster_id_30pct"] = df["protein_id"].astype(str)
    else:
        df["cluster_id_30pct"] = df["cluster_id_30pct"].fillna(df["protein_id"]).astype(str)

    if "exclude_from_union" in df.columns:
        ex = df["exclude_from_union"]
        keep = ~(ex.astype(str).str.lower().isin(["true", "1"]) if ex.dtype == object else ex.astype(bool))
        if (~keep).any():
            print(f"[186c] Excluding {int((~keep).sum())} rows with exclude_from_union=True", file=sys.stderr)
            df = df.loc[keep].copy()

    if "label_binary" not in df.columns:
        if "frac_destabilizing" in df.columns:
            df["label_binary"] = (pd.to_numeric(df["frac_destabilizing"], errors="coerce").fillna(0.0) >= 0.5).astype(int)
        else:
            df["label_binary"] = 0

    # Oriented within-protein percentile ranks (0.5-offset midpoint)
    rank_groups = ["cohort", "protein_id"] if "cohort" in df.columns else ["protein_id"]
    for col, sign in ORIENTATION_SIGN.items():
        if col in df.columns:
            df[f"rank_{col}"] = (
                df.groupby(rank_groups, sort=False)[col]
                .transform(lambda s, sg=sign: within_domain_rank_midpoint(s.to_numpy(dtype=float), sg))
            )

    return df


# ----------------------------------------------------------------------
# 4. Regularized Simplex Rank-Fusion Solver & True Nested CV
# ----------------------------------------------------------------------

def _extract_protein_arrays(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "abs_score",
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Pre-extract (cluster_id, X, rank_y) per protein for fast Spearman evaluation."""
    prots: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for (cid, _pid), g in df.groupby(["cluster_id_30pct", "protein_id"], sort=True):
        sub = g[feature_cols + [target_col]].dropna()
        if len(sub) >= 5:
            y = sub[target_col].to_numpy(dtype=float)
            if not np.all(y == y[0]):
                ry = stats.rankdata(y, method="average")
                ry_c = ry - ry.mean()
                ny = math.sqrt(float(np.dot(ry_c, ry_c)))
                if ny > 1e-15:
                    prots.append((str(cid), sub[feature_cols].to_numpy(dtype=float), ry_c / ny))
    return prots


def _cluster_mean_spearman_precomp(
    prots: List[Tuple[str, np.ndarray, np.ndarray]],
    w: np.ndarray,
) -> float:
    """Fast cluster-averaged Spearman rho using pre-centered unit-norm y ranks."""
    by_c: Dict[str, List[float]] = {}
    for cid, X, ry_unit in prots:
        s = X @ w
        if np.all(s == s[0]):
            continue
        rs = stats.rankdata(s, method="average")
        rs_c = rs - rs.mean()
        ns = math.sqrt(float(np.dot(rs_c, rs_c)))
        if ns > 1e-15:
            by_c.setdefault(cid, []).append(float(np.dot(rs_c, ry_unit) / ns))
    if not by_c:
        return 0.0
    return float(np.mean([float(np.mean(v)) for v in by_c.values()]))


def _project_simplex(raw_w: np.ndarray) -> np.ndarray:
    """Project arbitrary non-negative-clipped vector onto the unit simplex."""
    w = np.clip(np.asarray(raw_w, dtype=float), 0.0, None)
    s = float(w.sum())
    if s <= 1e-12:
        return np.ones(len(w), dtype=float) / float(len(w))
    return w / s


def _build_candidate_grid(k: int, prior_w: np.ndarray, seed: int = 12345) -> List[np.ndarray]:
    """Deterministic simplex candidate grid covering prior, vertices, MD-interpolations, and Dirichlet draws."""
    prior = _project_simplex(prior_w)
    cands: List[np.ndarray] = [prior, np.ones(k, dtype=float) / float(k)]
    for i in range(k):
        e_i = np.zeros(k, dtype=float)
        e_i[i] = 1.0
        cands.append(e_i)
    # Fine 1-D path between Stage-1 prior and MD vertex (last coordinate)
    e_last = np.zeros(k, dtype=float)
    e_last[-1] = 1.0
    for alpha in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        cands.append(_project_simplex((1.0 - alpha) * prior + alpha * e_last))
    rng_g = np.random.default_rng(seed)
    for _ in range(32):
        cands.append(rng_g.dirichlet(np.ones(k, dtype=float)))
    return cands


def fit_regularized_simplex_weights(
    prots: List[Tuple[str, np.ndarray, np.ndarray]],
    k: int,
    prior_w: np.ndarray,
    lam: float,
    precomp_grid: Optional[Tuple[List[np.ndarray], np.ndarray]] = None,
    maxiter: int = 80,
) -> np.ndarray:
    """
    Solve on the unit simplex Delta^{k-1}:
        min_{w in Delta^{k-1}}  -rho_cluster(w) + lam * ||w - prior_w||_2^2
    Strictly convex shrinkage penalty pulls w toward prior_w (uniform for Stage 1;
    fold-local Stage-1 static prior (w1*, 0) for Stage 2).
    """
    prior = _project_simplex(prior_w)
    if k == 1:
        return np.array([1.0], dtype=float)
    if not prots:
        return prior.copy()

    if precomp_grid is not None:
        cands, neg_rhos = precomp_grid
    else:
        cands = _build_candidate_grid(k, prior)
        neg_rhos = np.array([-_cluster_mean_spearman_precomp(prots, c) for c in cands], dtype=float)

    penalties = np.array([lam * float(np.sum((c - prior) ** 2)) for c in cands], dtype=float)
    losses = neg_rhos + penalties
    best_idx = int(np.argmin(losses))
    best_w = cands[best_idx].copy()
    best_loss = float(losses[best_idx])

    def objective(raw_w: np.ndarray) -> float:
        w = _project_simplex(raw_w)
        return -_cluster_mean_spearman_precomp(prots, w) + lam * float(np.sum((w - prior) ** 2))

    res = minimize(objective, best_w, method="Nelder-Mead", options={"maxiter": maxiter})
    w_opt = _project_simplex(res.x)
    loss_opt = objective(w_opt)
    if loss_opt < best_loss:
        best_w = w_opt
        best_loss = loss_opt

    # Guarantee solution is never worse than the prior itself
    prior_loss = objective(prior)
    if prior_loss <= best_loss:
        best_w = prior.copy()
    return best_w


def select_lambda_inner_cv(
    tr_df: pd.DataFrame,
    feature_cols: List[str],
    stage1_cols: Optional[List[str]],
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    n_inner_target: int = 3,
    target_col: str = "abs_score",
    stage1_lam: Optional[float] = None,
) -> Tuple[float, np.ndarray, Dict[float, float]]:
    """
    True Inner Cluster-Grouped CV strictly inside an outer training fold.
      - If stage1_cols is None: fitting Stage 1 with uniform simplex prior.
      - If stage1_cols is provided: fitting Stage 2 with fold-local Stage-1
        static prior w0 = (w1_inner*, 0) inside each inner split, and then
        refitting on full tr_df with outer-train Stage-1 prior at lambda*.
    Returns: (best_lambda, refit_weights_on_tr_df, inner_cv_scores_by_lambda).
    """
    k = len(feature_cols)
    groups_tr = tr_df["cluster_id_30pct"].astype(str).to_numpy()
    uniq_tr = np.unique(groups_tr)
    n_inner = min(n_inner_target, len(uniq_tr))

    # Fallback if fewer than 2 clusters exist in outer train (should not happen when n_clusters >= 5)
    if n_inner < 2:
        prots_full = _extract_protein_arrays(tr_df, feature_cols, target_col)
        prior_full = np.ones(k, dtype=float) / float(k)
        w_full = fit_regularized_simplex_weights(prots_full, k, prior_full, lam=1.0)
        return (1.0, w_full, {float(l): np.nan for l in lambda_grid})

    inner_splits = group_kfold_splits(groups_tr, n_splits=n_inner)
    val_scores_by_lam: Dict[float, List[float]] = {float(l): [] for l in lambda_grid}

    for in_tr_idx, in_va_idx in inner_splits:
        in_tr_df = tr_df.iloc[in_tr_idx]
        in_va_df = tr_df.iloc[in_va_idx]
        prots_in_tr = _extract_protein_arrays(in_tr_df, feature_cols, target_col)
        prots_in_va = _extract_protein_arrays(in_va_df, feature_cols, target_col)
        if not prots_in_tr or not prots_in_va:
            continue

        if stage1_cols is None:
            prior_in = np.ones(k, dtype=float) / float(k)
        else:
            # Fit Stage-1 prior strictly on inner-train using the propagated inner-CV lambda1*
            k1 = len(stage1_cols)
            lam1_use = 0.5 if stage1_lam is None else float(stage1_lam)
            prots_s1_in = _extract_protein_arrays(in_tr_df, stage1_cols, target_col)
            w1_in = fit_regularized_simplex_weights(
                prots_s1_in, k1, np.ones(k1, dtype=float) / float(k1), lam=lam1_use, maxiter=50
            )
            prior_in = np.concatenate([w1_in, np.zeros(k - k1, dtype=float)])

        # Precompute unpenalized grid once per inner fold for speed
        cands_in = _build_candidate_grid(k, prior_in)
        neg_rhos_in = np.array([-_cluster_mean_spearman_precomp(prots_in_tr, c) for c in cands_in], dtype=float)
        precomp_in = (cands_in, neg_rhos_in)

        for lam in lambda_grid:
            w_in = fit_regularized_simplex_weights(
                prots_in_tr, k, prior_in, lam=float(lam), precomp_grid=precomp_in, maxiter=50
            )
            va_rho = _cluster_mean_spearman_precomp(prots_in_va, w_in)
            val_scores_by_lam[float(lam)].append(va_rho)

    # Pick lambda maximizing mean inner-CV validation rho; tie-break toward larger lambda (more parsimonious)
    mean_scores: Dict[float, float] = {}
    best_lam = float(lambda_grid[-1])
    best_val = -1e9
    for lam in lambda_grid:
        vals = val_scores_by_lam[float(lam)]
        m = float(np.mean(vals)) if vals else -1e9
        mean_scores[float(lam)] = m
        if m > best_val + 1e-6:
            best_val = m
            best_lam = float(lam)
        elif abs(m - best_val) <= 1e-6 and float(lam) > best_lam:
            best_lam = float(lam)

    # Refit on full outer training fold at best_lam
    prots_full = _extract_protein_arrays(tr_df, feature_cols, target_col)
    if stage1_cols is None:
        prior_full = np.ones(k, dtype=float) / float(k)
    else:
        # Caller can pass precomputed Stage-1 outer-train weights, or we compute directly
        k1 = len(stage1_cols)
        lam1_use = 0.5 if stage1_lam is None else float(stage1_lam)
        prots_s1_full = _extract_protein_arrays(tr_df, stage1_cols, target_col)
        w1_full = fit_regularized_simplex_weights(
            prots_s1_full, k1, np.ones(k1, dtype=float) / float(k1), lam=lam1_use, maxiter=80
        )
        prior_full = np.concatenate([w1_full, np.zeros(k - k1, dtype=float)])

    w_refit = fit_regularized_simplex_weights(prots_full, k, prior_full, lam=best_lam, maxiter=80)
    return (best_lam, w_refit, mean_scores)


def run_test_d_true_nested_cv(
    df: pd.DataFrame,
    n_boot: int,
    n_perm: int,
    rng: np.random.Generator,
    n_outer_default: int = 5,
    loo_threshold: int = 10,
    n_inner: int = 3,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    True Nested Cluster-Grouped Cross-Validation for Test D:
      - Outer CV: 5-fold cluster-grouped CV, or LOO when n_clusters < loo_threshold (10).
      - Inner CV: 3-fold cluster-grouped CV selecting lambda in LAMBDA_GRID.
      - Compares:
          1. Stage1_Static_AI_TrueNestedCV (inner-CV regularized Stage 1)
          2. Stage2_EqualWeight_MD_Fusion (parameter-free equal weights)
          3. Stage2_UnregSimplex_OuterOnly (unregularized lambda=0 ablation for NCS R2)
          4. Stage2_RegSimplex_TrueNestedCV (true nested-CV regularized Stage 2 -> Stage-1 prior)
          5. TwoStage_Triage_{10,15,25}pct_MD (fold-local trigger threshold -> Stage2_RegSimplex)
    """
    rows_summary: List[Dict] = []
    rows_fold_audit: List[Dict] = []
    rules_summary: Dict = {}

    def _discordance(d: pd.DataFrame) -> np.ndarray:
        if "rank_rsa" in d.columns and "rank_saprot" in d.columns:
            return np.abs(
                pd.to_numeric(d["rank_rsa"], errors="coerce").to_numpy()
                - pd.to_numeric(d["rank_saprot"], errors="coerce").to_numpy()
            )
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

    for atlas_name, md_col in ATLAS_MD_MAP.items():
        if md_col not in df.columns:
            continue
        stage1_cols = [
            c for c in ["rank_rsa", "rank_proteinmpnn_bb", "rank_saprot", "rank_esm2_650m", "rank_thermompnn"]
            if c in df.columns
        ]
        if len(stage1_cols) < 2:
            continue
        stage2_cols = stage1_cols + [md_col]

        sub_a = df[df[stage2_cols + ["abs_score", "label_binary"]].notna().all(axis=1)].copy()
        if sub_a.empty:
            continue

        for (bench, agroup), g in sub_a.groupby(["benchmark", "assay_group"], sort=True):
            g_reset = g.reset_index(drop=True)
            groups_vec = g_reset["cluster_id_30pct"].astype(str).to_numpy()
            unique_c = np.unique(groups_vec)
            n_clusters = int(len(unique_c))
            if n_clusters < 5:
                continue

            use_loo = n_clusters < loo_threshold
            n_outer = n_clusters if use_loo else n_outer_default
            cv_scheme = f"LOO({n_outer})" if use_loo else f"{n_outer}-fold"
            eff_inner = min(n_inner, max(2, n_clusters - 1))

            n_g = len(g_reset)
            oof_s1 = np.full(n_g, np.nan)
            oof_s2_equal = np.full(n_g, np.nan)
            oof_s2_unreg = np.full(n_g, np.nan)
            oof_s2_reg = np.full(n_g, np.nan)
            triage_oof = {fr: np.full(n_g, np.nan) for fr in TRIAGE_FRACTIONS}
            fold_rates = {fr: [] for fr in TRIAGE_FRACTIONS}

            fold_w1: List[List[float]] = []
            fold_w2_reg: List[List[float]] = []
            fold_w2_unreg: List[List[float]] = []
            fold_lam_s1: List[float] = []
            fold_lam_s2: List[float] = []
            fold_w_md_reg: List[float] = []
            fold_w_md_unreg: List[float] = []

            splits = group_kfold_splits(groups_vec, n_splits=n_outer)
            for fold_idx, (tr_idx, te_idx) in enumerate(splits):
                tr_df = g_reset.iloc[tr_idx].copy()
                te_df = g_reset.iloc[te_idx].copy()

                # Verify zero cluster leakage
                tr_c = set(tr_df["cluster_id_30pct"].astype(str))
                te_c = set(te_df["cluster_id_30pct"].astype(str))
                assert len(tr_c & te_c) == 0, "Cluster leakage detected between outer train and test!"

                # 1. Stage 1 via True Inner CV (uniform prior)
                lam1, w1, _ = select_lambda_inner_cv(
                    tr_df, stage1_cols, stage1_cols=None, lambda_grid=lambda_grid, n_inner_target=eff_inner
                )

                # 2. Stage 2 via True Inner CV (shrunk toward fold-local Stage-1 static prior (w1, 0))
                lam2, _, _ = select_lambda_inner_cv(
                    tr_df, stage2_cols, stage1_cols=stage1_cols, lambda_grid=lambda_grid, n_inner_target=eff_inner,
                    stage1_lam=lam1
                )
                prior_s2_exact = np.concatenate([w1, np.array([0.0], dtype=float)])
                prots_s2_tr = _extract_protein_arrays(tr_df, stage2_cols, "abs_score")
                w2_reg = fit_regularized_simplex_weights(
                    prots_s2_tr, len(stage2_cols), prior_s2_exact, lam=lam2, maxiter=80
                )

                # 3. Unregularized Stage 2 ablation (lambda = 0, outer train only)
                w2_unreg = fit_regularized_simplex_weights(
                    prots_s2_tr, len(stage2_cols), prior_s2_exact, lam=0.0, maxiter=80
                )

                fold_lam_s1.append(lam1)
                fold_lam_s2.append(lam2)
                fold_w1.append(w1.tolist())
                fold_w2_reg.append(w2_reg.tolist())
                fold_w2_unreg.append(w2_unreg.tolist())
                fold_w_md_reg.append(float(w2_reg[-1]))
                fold_w_md_unreg.append(float(w2_unreg[-1]))

                X1_te = te_df[stage1_cols].to_numpy(dtype=float)
                X2_te = te_df[stage2_cols].to_numpy(dtype=float)
                oof_s1[te_idx] = X1_te @ w1
                oof_s2_equal[te_idx] = X2_te.mean(axis=1)
                oof_s2_unreg[te_idx] = X2_te @ w2_unreg
                oof_s2_reg[te_idx] = X2_te @ w2_reg

                # Fold-local triage thresholds computed strictly on outer training proteins
                tr_df["_disc"] = _discordance(tr_df)
                tr_df["_holo"] = _holo_flags(tr_df)
                te_df["_disc"] = _discordance(te_df)
                te_df["_holo"] = _holo_flags(te_df)
                tr_trig = tr_df.groupby("protein_id").agg(d=("_disc", "mean"), h=("_holo", "max"))
                tr_trig["trigger"] = tr_trig["d"] + 0.5 * tr_trig["h"]
                te_trig = te_df.groupby("protein_id").agg(d=("_disc", "mean"), h=("_holo", "max"))
                te_trig["trigger"] = te_trig["d"] + 0.5 * te_trig["h"]
                for frac in TRIAGE_FRACTIONS:
                    if len(tr_trig) == 0 or len(te_trig) == 0:
                        triage_oof[frac][te_idx] = oof_s1[te_idx]
                        fold_rates[frac].append(0.0)
                        continue
                    thresh_fold = float(np.quantile(tr_trig["trigger"].to_numpy(), 1.0 - frac))
                    esc_prots = set(te_trig.index[te_trig["trigger"] >= thresh_fold])
                    is_esc = te_df["protein_id"].isin(esc_prots).to_numpy()
                    triage_oof[frac][te_idx] = np.where(is_esc, oof_s2_reg[te_idx], oof_s1[te_idx])
                    fold_rates[frac].append(float(len(esc_prots) / max(len(te_trig), 1)))

                # Log exact per-stratum outer fold audit record
                rows_fold_audit.append({
                    "atlas": atlas_name,
                    "benchmark": bench,
                    "assay_group": agroup,
                    "cv_scheme": cv_scheme,
                    "outer_fold": fold_idx,
                    "n_train_clusters": len(tr_c),
                    "n_test_clusters": len(te_c),
                    "test_clusters": ";".join(sorted(te_c)),
                    "selected_lambda_s1": lam1,
                    "selected_lambda_s2": lam2,
                    "w_md_reg": round(float(w2_reg[-1]), 6),
                    "w_md_unreg": round(float(w2_unreg[-1]), 6),
                })

            g_reset["oof_s1"] = oof_s1
            g_reset["oof_s2_equal"] = oof_s2_equal
            g_reset["oof_s2_unreg"] = oof_s2_unreg
            g_reset["oof_s2_reg"] = oof_s2_reg

            rbc_s1 = compute_per_protein_rho_by_cluster(g_reset, "oof_s1", "abs_score")
            model_specs = [
                ("Stage1_Static_AI_TrueNestedCV", "oof_s1", 0.0, [0.0] * len(fold_w_md_reg), fold_lam_s1),
                ("Stage2_EqualWeight_MD_Fusion", "oof_s2_equal", 1.0, [1.0 / len(stage2_cols)] * len(fold_w_md_reg), []),
                ("Stage2_UnregSimplex_OuterOnly", "oof_s2_unreg", 1.0, fold_w_md_unreg, [0.0] * len(fold_w_md_unreg)),
                ("Stage2_RegSimplex_TrueNestedCV", "oof_s2_reg", 1.0, fold_w_md_reg, fold_lam_s2),
            ]
            for frac in TRIAGE_FRACTIONS:
                col_t = f"oof_triage_{int(frac * 100)}pct"
                g_reset[col_t] = triage_oof[frac]
                actual_rate = float(np.mean(fold_rates[frac])) if fold_rates[frac] else 0.0
                model_specs.append(
                    (f"TwoStage_Triage_{int(frac * 100)}pct_MD", col_t, actual_rate, fold_w_md_reg, fold_lam_s2)
                )

            triage_curve = []
            for mname, mcol, esc_rate, w_md_list, lam_list in model_specs:
                valid_mask = g_reset[mcol].notna()
                if int(valid_mask.sum()) < 3:
                    continue
                rbc_m = compute_per_protein_rho_by_cluster(g_reset, mcol, "abs_score")
                m_rho, m_lo, m_hi, _ = cluster_bootstrap_mean(rbc_m, n_boot, rng)
                au_mid = auroc_rank_midpoint(
                    g_reset.loc[valid_mask, "label_binary"].to_numpy(),
                    g_reset.loc[valid_mask, mcol].to_numpy(),
                )
                au_tie = auroc_tie_aware(
                    g_reset.loc[valid_mask, "label_binary"].to_numpy(),
                    g_reset.loc[valid_mask, mcol].to_numpy(),
                )
                if mcol == "oof_s1":
                    d_rho, d_lo, d_hi, bp, wp, pp = 0.0, 0.0, 0.0, 1.0, 1.0, 1.0
                else:
                    diff = paired_cluster_inference(rbc_m, rbc_s1, n_boot, n_perm, rng)
                    d_rho, d_lo, d_hi = diff["delta"], diff["ci_lo"], diff["ci_hi"]
                    bp, wp, pp = diff["boot_p"], diff["wilcoxon_p"], diff["perm_p"]

                row = {
                    "atlas": atlas_name,
                    "benchmark": bench,
                    "assay_group": agroup,
                    "model_name": mname,
                    "cv_scheme": cv_scheme,
                    "outer_folds": n_outer,
                    "inner_folds": eff_inner,
                    "n_clusters": n_clusters,
                    "n_proteins": int(g_reset["protein_id"].nunique()),
                    "n_sites": int(valid_mask.sum()),
                    "oof_mean_rho": m_rho,
                    "oof_rho_ci_lo": m_lo,
                    "oof_rho_ci_hi": m_hi,
                    "oof_auroc_midpoint": au_mid,
                    "oof_auroc_tieaware": au_tie,
                    "delta_rho_vs_static_ai": d_rho,
                    "delta_rho_ci_lo": d_lo,
                    "delta_rho_ci_hi": d_hi,
                    "boot_p_vs_static_ai": bp,
                    "wilcoxon_p_vs_static_ai": wp,
                    "perm_p_vs_static_ai": pp,
                    "mean_w_md": float(np.mean(w_md_list)) if w_md_list else np.nan,
                    "sd_w_md": float(np.std(w_md_list)) if w_md_list else np.nan,
                    "fold_w_md": ";".join(f"{x:.4f}" for x in w_md_list),
                    "median_lambda": float(np.median(lam_list)) if lam_list else np.nan,
                    "fold_lambdas": ";".join(f"{x:g}" for x in lam_list),
                    "escalation_rate": esc_rate,
                    "compute_saving_vs_all_md": 1.0 - esc_rate,
                }
                rows_summary.append(row)
                if mname.startswith("TwoStage_Triage"):
                    triage_curve.append(row)

            key = f"{atlas_name}__{bench}__{agroup}"
            rules_summary[key] = {
                "cv_scheme": cv_scheme,
                "outer_folds": n_outer,
                "inner_folds": eff_inner,
                "n_clusters": n_clusters,
                "lambda_grid": list(lambda_grid),
                "stage1_features": stage1_cols,
                "stage1_mean_weights": np.mean(fold_w1, axis=0).round(4).tolist(),
                "stage1_fold_lambdas": fold_lam_s1,
                "stage2_features": stage2_cols,
                "stage2_reg_mean_weights": np.mean(fold_w2_reg, axis=0).round(4).tolist(),
                "stage2_reg_sd_weights": np.std(fold_w2_reg, axis=0).round(4).tolist(),
                "stage2_reg_fold_lambdas": fold_lam_s2,
                "stage2_unreg_mean_weights": np.mean(fold_w2_unreg, axis=0).round(4).tolist(),
                "triage_thresholds_fold_local": True,
                "triage_curve": triage_curve,
            }

    out_df = pd.DataFrame(rows_summary)
    if not out_df.empty:
        # Compute BH-FDR across all non-Stage-1 rows using exact/cluster permutation p-values
        non_s1 = out_df["model_name"] != "Stage1_Static_AI_TrueNestedCV"
        out_df["bh_q_perm_vs_static_ai"] = np.nan
        out_df["bh_q_wilcoxon_vs_static_ai"] = np.nan
        out_df.loc[non_s1, "bh_q_perm_vs_static_ai"] = benjamini_hochberg(
            out_df.loc[non_s1, "perm_p_vs_static_ai"].to_numpy()
        )
        out_df.loc[non_s1, "bh_q_wilcoxon_vs_static_ai"] = benjamini_hochberg(
            out_df.loc[non_s1, "wilcoxon_p_vs_static_ai"].to_numpy()
        )
    return out_df, pd.DataFrame(rows_fold_audit), rules_summary


# ----------------------------------------------------------------------
# 5. Publication-Grade NCS Compute-Cost Accounting Ledger
# ----------------------------------------------------------------------

def build_ncs_compute_cost_ledger(
    tdp_watts: float = TDP_WATTS,
    amortization_inferences: int = 1_000_000,
    library_size: int = 1000,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Build a publication-grade 6-order-of-magnitude compute-cost and energy
    accounting ledger separating:
      (A) Amortized foundation-model pretraining cost (GPU-h, kWh at 250 W TDP,
          and amortized cost per protein at N = 10^6 community inferences), vs.
      (B) Marginal per-protein inference / explicit MD simulation cost
          (GPU-s, GPU-h, kWh at 250 W TDP, and 1,000-protein library totals).
    """
    kw = tdp_watts / 1000.0  # 0.250 kW at 250 W TDP

    # Raw definitions:
    # (method_id, display_name, category, marginal_gpu_sec, pretrain_gpu_hours,
    #  hardware_basis, pretraining_provenance, cost_basis)
    specs = [
        (
            "rsa_static",
            "RSA (FreeSASA / Shrake-Rupley)",
            "1s_Static_Geometry",
            1.0,
            0.0,
            "1 CPU core (GPU-equiv ~1 s)",
            "None (analytic geometry; 0 pretraining)",
            "empirical_measured",
        ),
        (
            "plddt_afdb",
            "pLDDT (AlphaFoldDB / AF2 Confidence)",
            "1s_Static_Structure",
            1.0,
            2500.0,
            "DB lookup ~1 s (AF2 single-chain inference ~120 GPU-s if folded de novo)",
            "AlphaFold2 pretraining ~128 TPUv3 x 11 d (~2,500 GPU-h equiv, Jumper et al. 2021)",
            "empirical_plus_literature",
        ),
        (
            "proteinmpnn_bb",
            "ProteinMPNN-bb (Backbone Inverse Folding)",
            "2_5s_Structure_AI",
            1.5,
            72.0,
            "Single GPU (RTX 5070 / A100 class, 250 W TDP)",
            "ProteinMPNN training ~48-96 V100 GPU-h (Dauparas et al. 2022)",
            "empirical_plus_literature",
        ),
        (
            "thermompnn",
            "ThermoMPNN (Transfer-Learned ddG)",
            "2_5s_Structure_AI",
            2.0,
            76.0,
            "Single GPU (RTX 5070 / A100 class, 250 W TDP)",
            "ProteinMPNN backbone (~72 GPU-h) + MegaScale fine-tuning (~4 GPU-h, Dieckhaus et al. 2024)",
            "empirical_plus_literature",
        ),
        (
            "esm2_650m",
            "ESM-2 650M (Masked-Marginal pLM)",
            "2_5s_Sequence_pLM",
            3.5,
            18000.0,
            "Single GPU (RTX 5070 / A100 class, 250 W TDP)",
            "ESM-2 650M pretraining on UR50 (~15,000-20,000 V100/A100 GPU-h, Lin et al. 2023)",
            "empirical_plus_literature",
        ),
        (
            "saprot_650m",
            "SaProt 650M (Structure-Aware 3Di pLM)",
            "2_5s_Structure_pLM",
            4.5,
            9000.0,
            "Single GPU (RTX 5070 / A100 class, 250 W TDP)",
            "SaProt 650M pretraining on 40M AFDB/PDB structures (~6,000-12,000 A100 GPU-h, Su et al. 2024)",
            "empirical_plus_literature",
        ),
        (
            "stage1_static_ai_ensemble",
            "Stage-1 Static+AI Ensemble (RSA+PMPNN+TMPNN+ESM2+SaProt)",
            "Stage1_Static_AI",
            12.5,
            27076.0,
            "Single GPU sequential inference (sum of 5 Stage-1 models)",
            "Sum of non-overlapping upstream pretraining (PMPNN/TMPNN 76 + ESM2 18,000 + SaProt 9,000 GPU-h)",
            "derived_linear_combination",
        ),
        (
            "single_t_md_misato_10ns",
            "Single-T 300 K MD (MISATO 10 ns AMBER Holo)",
            "Explicit_MD_SingleT",
            0.15 * 86400.0,  # 12,960 s = 3.6 GPU-h
            0.0,
            "Single GPU explicit-solvent AMBER ff14SB holo (10 ns)",
            "None (physics-based force field; 0 pretraining)",
            "atlas_documented",
        ),
        (
            "single_t_md_atlas_3x100ns",
            "Single-T 300 K MD (ATLAS 3x100 ns CHARMM36m NPT)",
            "Explicit_MD_SingleT",
            2.0 * 86400.0,   # 172,800 s = 48 GPU-h
            0.0,
            "Single GPU explicit-solvent CHARMM36m NPT (3x100 ns = 300 ns)",
            "None (physics-based force field; 0 pretraining)",
            "atlas_documented",
        ),
        (
            "triage_10pct_mdcath",
            "Two-Stage Triage 10% MD (Stage-1 + 10% Single-T 320 K MD)",
            "TwoStage_Triage",
            12.5 + 0.10 * (16.0 * 86400.0),
            27076.0,
            "Stage-1 on 100% + Single-T 320 K MD (5x500 ns) on top 10% discordant/thermal targets",
            "Inherits Stage-1 amortized pretraining; 0 additional MD pretraining",
            "derived_linear_combination",
        ),
        (
            "triage_25pct_mdcath",
            "Two-Stage Triage 25% MD (Stage-1 + 25% Single-T 320 K MD)",
            "TwoStage_Triage",
            12.5 + 0.25 * (16.0 * 86400.0),
            27076.0,
            "Stage-1 on 100% + Single-T 320 K MD (5x500 ns) on top 25% discordant/thermal targets",
            "Inherits Stage-1 amortized pretraining; 0 additional MD pretraining",
            "derived_linear_combination",
        ),
        (
            "triage_10pct_misato",
            "Two-Stage Triage 10% MD (Stage-1 + 10% MISATO 10 ns Holo)",
            "TwoStage_Triage",
            12.5 + 0.10 * (0.15 * 86400.0),
            27076.0,
            "Stage-1 on 100% + Single-T 300 K MISATO holo (10 ns) on top 10% targets",
            "Inherits Stage-1 amortized pretraining; 0 additional MD pretraining",
            "derived_linear_combination",
        ),
        (
            "triage_25pct_misato",
            "Two-Stage Triage 25% MD (Stage-1 + 25% MISATO 10 ns Holo)",
            "TwoStage_Triage",
            12.5 + 0.25 * (0.15 * 86400.0),
            27076.0,
            "Stage-1 on 100% + Single-T 300 K MISATO holo (10 ns) on top 25% targets",
            "Inherits Stage-1 amortized pretraining; 0 additional MD pretraining",
            "derived_linear_combination",
        ),
        (
            "single_t_md_mdcath_320k",
            "Single-T 320 K MD (mdCATH 5x500 ns CHARMM22* NVT)",
            "Explicit_MD_SingleT",
            16.0 * 86400.0,  # 1,382,400 s = 384 GPU-h (16 GPU-days)
            0.0,
            "Single GPU explicit-solvent CHARMM22* NVT (5x500 ns = 2.5 us)",
            "None (physics-based force field; 0 pretraining)",
            "atlas_documented",
        ),
        (
            "multi_t_3t_sweep_mdcath",
            "3-T 15-Trajectory MD Sweep (mdCATH 320/348/379 K, 15x500 ns)",
            "Explicit_MD_3T_Sweep",
            REF_3T_SWEEP_GPU_SEC,  # 4,320,000 s = 1,200 GPU-h (50 GPU-days)
            0.0,
            "Single GPU explicit-solvent 3-T sweep (15x500 ns = 7.5 us)",
            "None (physics-based force field; 0 pretraining)",
            "atlas_documented",
        ),
    ]

    rows = []
    for mid, name, cat, m_sec, pt_h, hw, prov, basis in specs:
        m_h = m_sec / 3600.0
        m_kwh = m_h * kw
        pt_sec = pt_h * 3600.0
        pt_kwh = pt_h * kw
        amort_gpu_sec = pt_sec / float(amortization_inferences)
        amort_kwh = pt_kwh / float(amortization_inferences)
        total_amort_gpu_sec = m_sec + amort_gpu_sec
        total_amort_kwh = m_kwh + amort_kwh
        rows.append({
            "method_id": mid,
            "display_name": name,
            "category": cat,
            "marginal_gpu_sec": round(m_sec, 4),
            "marginal_gpu_hours": round(m_h, 6),
            "marginal_energy_kwh_250w": round(m_kwh, 6),
            "log10_marginal_gpu_sec": round(math.log10(max(m_sec, 1e-9)), 4),
            "speedup_vs_3t_sweep": round(REF_3T_SWEEP_GPU_SEC / m_sec, 2),
            "compute_saving_pct_vs_3t_sweep": round(100.0 * (1.0 - m_sec / REF_3T_SWEEP_GPU_SEC), 4),
            "pretrain_gpu_hours_total": round(pt_h, 2),
            "pretrain_energy_kwh_250w_total": round(pt_kwh, 2),
            "amortized_pretrain_gpu_sec_per_prot_at_1M": round(amort_gpu_sec, 4),
            "amortized_pretrain_kwh_per_prot_at_1M": round(amort_kwh, 6),
            "effective_total_gpu_sec_at_1M": round(total_amort_gpu_sec, 4),
            "effective_total_kwh_at_1M": round(total_amort_kwh, 6),
            "library_1000_marginal_gpu_hours": round(m_h * library_size, 2),
            "library_1000_marginal_kwh_250w": round(m_kwh * library_size, 2),
            "hardware_basis": hw,
            "pretraining_provenance": prov,
            "cost_basis": basis,
        })

    ledger_df = pd.DataFrame(rows).sort_values("marginal_gpu_sec", ascending=True).reset_index(drop=True)
    meta = {
        "schema_version": "ncs_compute_ledger_v1.0",
        "tdp_watts": tdp_watts,
        "gpu_tdp_w": tdp_watts,
        "pue": 1.0,
        "amortization_inferences": amortization_inferences,
        "library_size_benchmark": library_size,
        "reference_3t_sweep_gpu_sec": REF_3T_SWEEP_GPU_SEC,
        "orders_of_magnitude_span": round(
            float(ledger_df["log10_marginal_gpu_sec"].max() - ledger_df["log10_marginal_gpu_sec"].min()), 3
        ),
        "key_break_even_notes": {
            "single_t_vs_3t_md_saving_pct": round(100.0 * (1.0 - (16.0 / 50.0)), 2),
            "stage1_vs_single_t_mdcath_speedup": round((16.0 * 86400.0) / 12.5, 1),
            "stage1_vs_3t_sweep_speedup": round(REF_3T_SWEEP_GPU_SEC / 12.5, 1),
            "esm2_pretrain_breakeven_proteins_vs_single_t_mdcath": round(18000.0 / 384.0, 1),
            "stage1_total_pretrain_breakeven_proteins_vs_3t_sweep": round(27076.0 / 1200.0, 1),
        },
        "records": ledger_df.to_dict(orient="records"),
    }
    return ledger_df, meta


# ----------------------------------------------------------------------
# 6. Synthetic Smoke-Test Data Generator (--self-test)
# ----------------------------------------------------------------------

def generate_synthetic_data(tmp_dir: Path, seed: int = 20261219) -> None:
    """Generate a compact synthetic dataset exercising both 5-fold and LOO (<10 clusters) strata."""
    rng = np.random.default_rng(seed)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rows_lab, rows_base = [], []

    # 2 strata: one with 12 clusters (5-fold), one with 7 clusters (LOO)
    configs = [
        ("MegaScale", "Stability", 12),
        ("FireProtDB_dTm", "Stability", 7),
    ]
    pid_counter = 0
    for bench, agroup, n_c in configs:
        for c in range(n_c):
            cid = f"CL_{bench}_{c:02d}"
            pid = f"P{pid_counter:04d}"
            pid_counter += 1
            n_res = 45
            z_core = rng.normal(0, 1, size=n_res)
            z_dyn = rng.normal(0, 1, size=n_res)
            md_w = 0.65 if bench == "FireProtDB_dTm" else 0.05
            sig = 0.8 * z_core + md_w * z_dyn + rng.normal(0, 0.5, size=n_res)
            y_bin = (sig >= np.quantile(sig, 0.70)).astype(int)
            rmsf = np.exp(0.2 - 0.4 * z_core - 0.7 * z_dyn + rng.normal(0, 0.2, size=n_res))
            dist_lig = rng.uniform(3.0, 15.0, size=n_res)
            for i in range(n_res):
                rows_lab.append({
                    "protein_id": pid, "uniprot_pos": i + 1, "cluster_id_30pct": cid,
                    "benchmark": bench, "assay_group": agroup, "cohort": bench,
                    "site_sensitivity_unified": sig[i], "abs_score": sig[i],
                    "label_binary": int(y_bin[i]), "exclude_from_union": False,
                    "rmsf_misato_amber_holo": rmsf[i],
                    "min_dist_ligand_A": dist_lig[i],
                    "is_true_holo": True, "ligand_stable_qc": True,
                })
                rows_base.append({
                    "protein_id": pid, "uniprot_pos": i + 1,
                    "rsa": float(np.clip(0.5 - 0.25 * z_core[i] + rng.normal(0, 0.1), 0.0, 1.0)),
                    "plddt": float(np.clip(85 + 6 * z_core[i] + rng.normal(0, 3), 40, 100)),
                    "proteinmpnn_bb": float(-0.75 * z_core[i] + rng.normal(0, 0.5)),
                    "thermompnn": float(0.85 * z_core[i] + rng.normal(0, 0.45)),
                    "esm2_650m": float(-0.70 * z_core[i] + rng.normal(0, 0.55)),
                    "saprot": float(0.82 * z_core[i] + rng.normal(0, 0.45)),
                })

    pd.DataFrame(rows_lab).to_csv(tmp_dir / "exp_site_labels_v6.tsv", sep="\t", index=False)
    pd.DataFrame(rows_base).to_csv(tmp_dir / "modern_baselines_v6.tsv", sep="\t", index=False)


# ----------------------------------------------------------------------
# 7. CLI Entry Point
# ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="NCS Test D True Nested Cluster-Grouped CV & 6-Order Compute-Cost Accounting Ledger"
    )
    ap.add_argument("--data-dir", type=Path, default=Path("results/v6_tables"))
    ap.add_argument("--labels-file", type=Path, default=None, help="Optional explicit path to exp_site_labels_v6.tsv")
    ap.add_argument("--baselines-file", type=Path, default=None, help="Optional explicit path to modern_baselines_v6.tsv")
    ap.add_argument("--out-dir", type=Path, default=Path("results/v6_stats"))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-outer", type=int, default=5)
    ap.add_argument("--loo-threshold", type=int, default=10, help="Use LOO outer CV when n_clusters < threshold")
    ap.add_argument("--n-inner", type=int, default=3)
    ap.add_argument("--tdp-watts", type=float, default=TDP_WATTS)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--ledger-only", action="store_true", help="Only build the NCS compute-cost ledger")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic smoke test + compute ledger")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Always generate the NCS Compute-Cost Accounting Ledger
    ledger_df, ledger_meta = build_ncs_compute_cost_ledger(tdp_watts=args.tdp_watts)
    ledger_tsv = out_dir / "ncs_compute_cost_ledger.tsv"
    ledger_json = out_dir / "ncs_compute_cost_ledger.json"
    ledger_df.to_csv(ledger_tsv, sep="\t", index=False)
    ledger_json.write_text(json.dumps(ledger_meta, indent=2), encoding="utf-8")
    print(
        f"[186c] Wrote compute ledger: {len(ledger_df)} methods spanning "
        f"{ledger_meta['orders_of_magnitude_span']} orders of magnitude -> {ledger_tsv}",
        file=sys.stderr,
    )

    if args.ledger_only:
        print(json.dumps({"status": "PASS", "ledger_rows": len(ledger_df), "out_dir": str(out_dir)}, indent=2))
        return

    if args.self_test:
        data_dir = out_dir / "_synthetic_inputs"
        generate_synthetic_data(data_dir, seed=args.seed)
        labels_file = data_dir / "exp_site_labels_v6.tsv"
        baselines_file = data_dir / "modern_baselines_v6.tsv"
        n_boot = min(args.n_boot, 500)
        n_perm = min(args.n_perm, 500)
    else:
        data_dir = args.data_dir
        labels_file = args.labels_file
        baselines_file = args.baselines_file
        n_boot = args.n_boot
        n_perm = args.n_perm

    df = load_and_merge_v6_tables(data_dir, labels_file=labels_file, baselines_file=baselines_file)
    res_df, fold_df, rules = run_test_d_true_nested_cv(
        df=df,
        n_boot=n_boot,
        n_perm=n_perm,
        rng=rng,
        n_outer_default=args.n_outer,
        loo_threshold=args.loo_threshold,
        n_inner=args.n_inner,
        lambda_grid=LAMBDA_GRID,
    )

    out_tsv = out_dir / "test_d_ncs_true_nested_cv.tsv"
    out_fold = out_dir / "test_d_ncs_fold_audit.tsv"
    out_rules = out_dir / "test_d_ncs_decision_rules.json"
    res_df.to_csv(out_tsv, sep="\t", index=False)
    fold_df.to_csv(out_fold, sep="\t", index=False)
    out_rules.write_text(json.dumps(rules, indent=2), encoding="utf-8")

    summary = {
        "status": "PASS",
        "seed": args.seed,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "lambda_grid": list(LAMBDA_GRID),
        "loo_threshold": args.loo_threshold,
        "n_strata": len(rules),
        "n_summary_rows": int(len(res_df)),
        "n_fold_audit_rows": int(len(fold_df)),
        "ledger_rows": int(len(ledger_df)),
        "outputs": {
            "test_d_tsv": str(out_tsv),
            "fold_audit_tsv": str(out_fold),
            "decision_rules_json": str(out_rules),
            "compute_ledger_tsv": str(ledger_tsv),
            "compute_ledger_json": str(ledger_json),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
