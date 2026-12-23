#!/usr/bin/env python3
"""
code/186b_ncs_statistical_upgrades.py
----------------------------------------------------------------------
Drop-in statistical upgrade for 【30·MeltSlope-Dyn】 v6.0 targeting
Nature Computational Science (Analysis Article).

Upgrades implemented:
  1. Test C — Progressive Covariate Ladder (M1 -> M4):
       - M1_static      : RSA + pLDDT
       - M2_saprot      : RSA + pLDDT + SaProt
       - M3_saprot_esm2 : RSA + pLDDT + SaProt + ESM2_650M
       - M4_full_modern : RSA + pLDDT + SaProt + ESM2_650M + ThermoMPNN
     Uses Freedman-Lane within-protein residual permutation p-value (`perm_p`)
     as the PRIMARY p-value for Benjamini-Hochberg FDR (`bh_q`), paired with
     exact Wilcoxon signed-rank (`wilcoxon_p`, highlighted when n_clusters < 10)
     and cluster-level sign-flip permutation (`cluster_signflip_p`). Cluster
     bootstrap is used ONLY for 95% confidence intervals (never as primary p).
  2. Test B — Exact Unique Cross-FF Deduplication & Honest Context-vs-FF Report:
     Resolves cluster fallbacks (HSP82_YEAST multi-assay double-counting, 1I2T,
     2K1B, CALM1, CASP7) via v6_cohort_clusters_30pct.tsv, computes exact unique
     post-alignment cross-FF counts (fixing the 33 -> 19 manifest mirage), and
     reports exact Wilcoxon + sign-flip permutation p-values + TOST equivalence.

Usage (inside repository root):
  python3 code/186b_ncs_statistical_upgrades.py --repo-root .

Usage (standalone / custom paths):
  python3 code/186b_ncs_statistical_upgrades.py \
      --labels-tsv /path/to/exp_site_labels_v6.tsv \
      --baselines-tsv /path/to/modern_baselines_v6.tsv \
      --clusters-tsv /path/to/v6_cohort_clusters_30pct.tsv \
      --out-dir /path/to/out_dir
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------
# 1. Orientation & Progressive Covariate Ladder Specification
# ----------------------------------------------------------------------

ORIENTATION_SIGN: Dict[str, float] = {
    "rsa": -1.0,
    "plddt": +1.0,
    "contacts_12A": +1.0,
    "esm2_35m": -1.0,
    "esm2_650m": -1.0,
    "proteinmpnn_bb": -1.0,
    "thermompnn": +1.0,
    "saprot": +1.0,
    "rmsf_atlas_300k_npt": -1.0,
    "rmsf_misato_amber_holo": -1.0,
    "rmsf_mdcath_320k_nvt": -1.0,
    "slope_mdcath_320_379": -1.0,
}

COVARIATE_LADDER: List[Tuple[str, List[str]]] = [
    ("M1_static", ["rank_rsa", "rank_plddt"]),
    ("M2_saprot", ["rank_rsa", "rank_plddt", "rank_saprot"]),
    ("M3_saprot_esm2", ["rank_rsa", "rank_plddt", "rank_saprot", "rank_esm2_650m"]),
    ("M4_full_modern", ["rank_rsa", "rank_plddt", "rank_saprot", "rank_esm2_650m", "rank_thermompnn"]),
]

CONTEXT_CONFOUNDING_NOTES: Dict[str, str] = {
    "ATLAS_NPT_vs_mdCATH_NVT": (
        "Confounded: CHARMM36m 300K NPT full-chain (ATLAS) vs CHARMM22* 320K NVT isolated CATH domain (mdCATH)"
    ),
    "ATLAS_NPT_vs_MISATO_Holo": (
        "Confounded: CHARMM36m 300K NPT apo (ATLAS) vs AMBER ff14SB 300K holo complex (MISATO)"
    ),
    "mdCATH_NVT_vs_MISATO_Holo": (
        "Confounded: CHARMM22* 320K NVT isolated apo domain (mdCATH) vs AMBER ff14SB 300K holo complex (MISATO)"
    ),
}


# ----------------------------------------------------------------------
# 2. Core Statistical Utilities (Exact v6 Parity + Exact Small-k Tests)
# ----------------------------------------------------------------------

def within_domain_rank_midpoint(values: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Exact 0.5-offset oriented within-protein percentile rank."""
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    mask = np.isfinite(arr)
    n = int(mask.sum())
    if n == 0:
        return out
    ranks = stats.rankdata(sign * arr[mask], method="average")
    out[mask] = (ranks - 0.5) / float(n)
    return out


def auroc_rank_midpoint(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware / 0.5-offset rank-midpoint AUROC."""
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


def rank_partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> float:
    """Rank-based partial Spearman correlation rho(x, y | Z) via SVD orthogonal projection."""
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
    U, s_vals, _ = np.linalg.svd(design, full_matrices=False)
    q_mat = U[:, s_vals > 1e-10 * (s_vals[0] if len(s_vals) else 1.0)]
    res_x = rx - q_mat @ (q_mat.T @ rx)
    res_y = ry - q_mat @ (q_mat.T @ ry)
    nx = np.linalg.norm(res_x)
    ny = np.linalg.norm(res_y)
    if nx < 1e-12 or ny < 1e-12:
        return np.nan
    r = float(np.dot(res_x, res_y) / (nx * ny))
    return r if np.isfinite(r) else np.nan


def exact_wilcoxon_p(values: np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value on non-zero independent cluster values."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    nz = arr[np.abs(arr) > 1e-15]
    if len(nz) < 3:
        return np.nan
    try:
        _, wp = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox", method="exact")
    except TypeError:
        _, wp = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    return float(wp)


def cluster_signflip_perm_p(values: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    """
    Two-sided cluster-level sign-flip permutation p-value.
    Uses exact enumeration over all 2^k sign vectors when k <= 14 (2^14 = 16,384),
    and Monte Carlo draws otherwise.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    k = len(arr)
    if k < 2:
        return np.nan
    obs_abs = abs(float(np.mean(arr)))
    if k <= 14:
        # Exact sign-flip enumeration
        all_signs = np.array(list(itertools.product([-1.0, 1.0], repeat=k)), dtype=float)
        perm_abs = np.abs((all_signs @ arr) / float(k))
        return float(np.mean(perm_abs >= obs_abs - 1e-15))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, k))
    perm_abs = np.abs((signs @ arr) / float(k))
    return float((np.sum(perm_abs >= obs_abs - 1e-15) + 1) / (n_perm + 1))


def cluster_bootstrap_ci(
    cluster_means: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float]:
    """Return (mean, ci_lo, ci_hi) via 30%-cluster bootstrap. Never returns a primary p-value."""
    arr = np.asarray(cluster_means, dtype=float)
    arr = arr[np.isfinite(arr)]
    k = len(arr)
    if k == 0:
        return (np.nan, np.nan, np.nan)
    pt = float(np.mean(arr))
    if k < 2:
        return (pt, np.nan, np.nan)
    idx = rng.integers(0, k, size=(n_boot, k))
    b_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    return (pt, float(lo), float(hi))


def tost_paired_equivalence(deltas: np.ndarray, margin: float = 0.03) -> Tuple[float, bool]:
    """Paired-cluster TOST equivalence test within [-margin, +margin]."""
    d = np.asarray(deltas, dtype=float)
    d = d[np.isfinite(d)]
    k = len(d)
    if k < 3:
        return (np.nan, False)
    mean_d = float(np.mean(d))
    se = float(np.std(d, ddof=1) / math.sqrt(k))
    if se <= 1e-15:
        eq = abs(mean_d) < margin
        return (0.0 if eq else 1.0, eq)
    t_low = (mean_d - (-margin)) / se
    t_high = (margin - mean_d) / se
    p_low = float(1.0 - stats.t.cdf(t_low, df=k - 1))
    p_high = float(1.0 - stats.t.cdf(t_high, df=k - 1))
    tost_p = max(p_low, p_high)
    return (tost_p, bool(tost_p < 0.05))


# ----------------------------------------------------------------------
# 3. Canonical Biological Protein & 30%-Cluster Deduplication
# ----------------------------------------------------------------------

def canonical_bio_protein_id(protein_id: str, uniprot_id: Optional[str] = None) -> str:
    """
    Collapse multi-assay ProteinGym entries that assay the exact same biological
    protein (e.g., HSP82_YEAST_Flynn_2019 & HSP82_YEAST_Mishra_2016 -> HSP82_YEAST)
    while preserving distinct UniProt/PDB identifiers.
    """
    pid = str(protein_id).strip()
    uid = "" if uniprot_id is None or pd.isna(uniprot_id) else str(uniprot_id).strip()
    parts = pid.split("_")
    # ProteinGym assay IDs follow GENE_SPECIES_Author_Year(_suffix)
    if len(parts) >= 4 and parts[3][:4].isdigit():
        return f"{parts[0]}_{parts[1]}"
    if uid and uid.lower() != "nan":
        return uid
    return pid


def resolve_clusters_and_bio_ids(
    df: pd.DataFrame,
    clusters_tsv: Optional[Path],
) -> pd.DataFrame:
    """
    Fix cluster_id_30pct fallback bugs (HSP82_YEAST, 1I2T, 2K1B, CALM1, CASP7)
    using v6_cohort_clusters_30pct.tsv and add `bio_protein_id` for exact unique
    biological protein counting.
    """
    out = df.copy()
    uid_series = out["uniprot_id"] if "uniprot_id" in out.columns else pd.Series(np.nan, index=out.index)
    out["bio_protein_id"] = [
        canonical_bio_protein_id(p, u) for p, u in zip(out["protein_id"].astype(str), uid_series)
    ]

    if clusters_tsv is not None and clusters_tsv.is_file():
        cl = pd.read_csv(clusters_tsv, sep="\t", dtype=str)
        cl_col = "cluster_id_30pct" if "cluster_id_30pct" in cl.columns else "cluster_30pct_id"
        cmap: Dict[str, str] = {}
        for _, row in cl.iterrows():
            cid = str(row[cl_col]).strip()
            if not cid or cid.lower() == "nan":
                continue
            for kcol in ["exp_entry_id", "protein_id", "uniprot_id"]:
                if kcol in cl.columns:
                    val = str(row[kcol]).strip()
                    if val and val.lower() != "nan":
                        cmap[val] = cid
                        if val.startswith("MegaScale:"):
                            cmap[val.split("MegaScale:", 1)[1]] = cid
                        # Also map GENE_SPECIES and GENE prefixes for ProteinGym multi-assays
                        parts = val.split("_")
                        if len(parts) >= 4 and parts[3][:4].isdigit():
                            cmap[f"{parts[0]}_{parts[1]}"] = cid
                            cmap[parts[0]] = cid

        def _lookup(row_pid: str, row_uid: str, row_bio: str, cur_cid: str) -> str:
            if cur_cid.startswith("CL30_"):
                return cur_cid
            for cand in [
                row_pid,
                f"MegaScale:{row_pid}",
                row_uid,
                row_bio,
                row_pid.split("_")[0] if "_" in row_pid else "",
            ]:
                if cand and cand in cmap:
                    return cmap[cand]
            if cur_cid and cur_cid.lower() != "nan":
                return cur_cid
            print(f"[186b][WARN] UNMAPPED_CLUSTER for row_pid={row_pid} row_uid={row_uid} row_bio={row_bio}", file=sys.stderr)
            return f"UNMAPPED_CLUSTER:{row_bio or row_pid}"

        cur_cids = (
            out["cluster_id_30pct"].astype(str)
            if "cluster_id_30pct" in out.columns
            else pd.Series("", index=out.index)
        )
        out["cluster_id_30pct"] = [
            _lookup(p, "" if pd.isna(u) else str(u), b, c)
            for p, u, b, c in zip(
                out["protein_id"].astype(str),
                uid_series,
                out["bio_protein_id"].astype(str),
                cur_cids,
            )
        ]

    return out


# ----------------------------------------------------------------------
# 4. Data Loader (Repo-Native + Standalone Override Support)
# ----------------------------------------------------------------------

def resolve_input_paths(args: argparse.Namespace) -> Tuple[Path, Path, Optional[Path], Path]:
    """Locate labels, baselines, clusters, and output directory from CLI or --repo-root."""
    root = Path(args.repo_root).resolve()

    def _first_existing(cands: List[Path]) -> Optional[Path]:
        for c in cands:
            if c is not None and c.is_file():
                return c
        return None

    labels_path = args.labels_tsv or _first_existing([
        root / "results/v6_tables/exp_site_labels_v6.tsv",
        root / "results/v6/exp_site_labels_v6.tsv",
        root / "p2_exp_site_labels_v6.tsv",
        root / "exp_site_labels_v6.tsv",
    ])
    baselines_path = args.baselines_tsv or _first_existing([
        root / "results/v6_tables/modern_baselines_v6.tsv",
        root / "results/v6/modern_baselines_v6.tsv",
        root / "p2_modern_baselines_v6.tsv",
        root / "modern_baselines_v6.tsv",
    ])
    clusters_path = args.clusters_tsv or _first_existing([
        root / "results/v6_tables/v6_cohort_clusters_30pct.tsv",
        root / "results/v6/v6_cohort_clusters_30pct.tsv",
        root / "v6_cohort_clusters_30pct.tsv",
    ])

    if labels_path is None or not labels_path.is_file():
        raise FileNotFoundError(f"Could not locate exp_site_labels_v6.tsv under {root}")
    if baselines_path is None or not baselines_path.is_file():
        raise FileNotFoundError(f"Could not locate modern_baselines_v6.tsv under {root}")

    out_dir = args.out_dir if args.out_dir is not None else (root / "results/v6_stats")
    return labels_path, baselines_path, clusters_path, out_dir


def load_and_prepare_dataframe(
    labels_path: Path,
    baselines_path: Path,
    clusters_path: Optional[Path],
) -> pd.DataFrame:
    """Load, merge, deduplicate clusters, exclude Domainome, and compute within-protein ranks."""
    labels = pd.read_csv(labels_path, sep="\t", low_memory=False)
    baselines = pd.read_csv(baselines_path, sep="\t", low_memory=False)

    if "site_sensitivity_unified" in labels.columns:
        labels["abs_score"] = pd.to_numeric(labels["site_sensitivity_unified"], errors="coerce")
    if "label_binary" in labels.columns:
        labels["label_binary"] = pd.to_numeric(labels["label_binary"], errors="coerce")

    df = labels.merge(baselines, on=["protein_id", "uniprot_pos"], how="left")

    # Optional separate MD feature tables ONLY if corresponding RMSF col is missing from labels
    extra_specs = [
        ("atlas_features_v6.tsv", "rmsf_atlas_300k_npt"),
        ("misato_features_v6.tsv", "rmsf_misato_amber_holo"),
        ("mdcath_features_v6.tsv", "rmsf_mdcath_320k_nvt"),
    ]
    for extra, req_col in extra_specs:
        if req_col in df.columns and df[req_col].notna().any():
            continue
        ep = labels_path.parent / extra
        if ep.is_file():
            sub = pd.read_csv(ep, sep="\t", low_memory=False)
            new_cols = [c for c in sub.columns if c not in df.columns or c in ("protein_id", "uniprot_pos")]
            if len(new_cols) > 2:
                df = df.merge(sub[new_cols], on=["protein_id", "uniprot_pos"], how="left")

    # Exclude Domainome / flagged non-union rows (exact v6 parity)
    if "exclude_from_union" in df.columns:
        ex = df["exclude_from_union"]
        keep = ~(ex.astype(str).str.lower().isin(["true", "1"]) if ex.dtype == object else ex.astype(bool))
        n_ex = int((~keep).sum())
        if n_ex > 0:
            print(f"[186b] Excluding {n_ex} rows with exclude_from_union=True", file=sys.stderr)
            df = df.loc[keep].copy()

    # Resolve cluster_id_30pct fallbacks and canonical bio_protein_id
    df = resolve_clusters_and_bio_ids(df, clusters_path)

    # Compute oriented within-protein percentile ranks (0.5-offset midpoint convention)
    rank_groups = ["cohort", "protein_id"] if "cohort" in df.columns else ["protein_id"]
    for col, sign in ORIENTATION_SIGN.items():
        if col in df.columns:
            df[f"rank_{col}"] = (
                df.groupby(rank_groups, sort=False)[col]
                .transform(lambda s, sg=sign: within_domain_rank_midpoint(s.to_numpy(dtype=float), sg))
            )

    return df


# ----------------------------------------------------------------------
# 5. UPGRADED TEST C: Progressive Covariate Ladder (M1 -> M4)
# ----------------------------------------------------------------------

def run_test_c_progressive_ladder(
    df: pd.DataFrame,
    n_boot: int,
    n_perm: int,
    rng: np.random.Generator,
    fixed_intersection: bool = False,
) -> pd.DataFrame:
    """
    Progressive nested covariate ladder (M1_static -> M4_full_modern) for
    partial Spearman rho(MD_RMSF, abs_score | Z) in Buried_Core, Holo_Pocket,
    and Exposed_Control. Primary inference: Freedman-Lane perm_p + BH-FDR,
    paired with exact Wilcoxon signed-rank p and cluster sign-flip perm_p.
    """
    dist_cands = [c for c in ["min_dist_ligand_A", "dist_to_ligand"] if c in df.columns]
    dist_col = max(dist_cands, key=lambda c: int(df[c].notna().sum())) if dist_cands else None
    holo_cols = [c for c in ["is_true_holo", "ligand_stable_qc"] if c in df.columns]

    def holo_mask(d: pd.DataFrame) -> pd.Series:
        if dist_col is None:
            return pd.Series(False, index=d.index)
        m = d[dist_col].notna() & (pd.to_numeric(d[dist_col], errors="coerce") <= 6.0)
        for c in holo_cols:
            m &= d[c].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
        return m

    specs = [
        ("MISATO", "rank_rmsf_misato_amber_holo", "Holo_Pocket_le6A", holo_mask),
        ("MISATO", "rank_rmsf_misato_amber_holo", "Buried_Core_RSA_lt020", lambda d: d["rsa"].notna() & (d["rsa"] < 0.20)),
        ("ATLAS", "rank_rmsf_atlas_300k_npt", "Buried_Core_RSA_lt020", lambda d: d["rsa"].notna() & (d["rsa"] < 0.20)),
        ("mdCATH", "rank_rmsf_mdcath_320k_nvt", "Buried_Core_RSA_lt020", lambda d: d["rsa"].notna() & (d["rsa"] < 0.20)),
        ("ATLAS", "rank_rmsf_atlas_300k_npt", "Exposed_Control_RSA_ge040", lambda d: d["rsa"].notna() & (d["rsa"] >= 0.40)),
    ]

    perm_draws = min(n_perm, 2000)
    rows: List[Dict] = []

    for atlas_name, md_col, stratum_name, mask_fn in specs:
        if md_col not in df.columns:
            continue
        sub = df[df[md_col].notna() & mask_fn(df)].copy()
        if sub.empty:
            continue

        for (bench, agroup), g in sub.groupby(["benchmark", "assay_group"], sort=True):
            if fixed_intersection:
                cl_sets = []
                for _, raw_covs in COVARIATE_LADDER:
                    covs = [c for c in raw_covs if c in g.columns]
                    if len(covs) != len(raw_covs):
                        continue
                    ok = g.dropna(subset=[md_col, "abs_score"] + covs)
                    cl_sets.append(set(ok["cluster_id_30pct"].astype(str)))
                if cl_sets:
                    common = set.intersection(*cl_sets)
                    g = g[g["cluster_id_30pct"].astype(str).isin(common)]
                    if g.empty:
                        continue
            for model_id, raw_covs in COVARIATE_LADDER:
                cov_cols = [c for c in raw_covs if c in g.columns]
                if len(cov_cols) != len(raw_covs):
                    continue

                uni_by_c: Dict[str, List[float]] = {}
                part_by_c: Dict[str, List[float]] = {}
                prot_frames: List[Tuple[str, pd.DataFrame]] = []
                bio_prots_used = set()

                for (cid, _pid), pg in g.groupby(["cluster_id_30pct", "protein_id"], sort=True):
                    req = pg[[md_col, "abs_score"] + cov_cols].dropna()
                    if len(req) < len(cov_cols) + 5:
                        continue
                    u_r = safe_spearman(req[md_col].to_numpy(dtype=float), req["abs_score"].to_numpy(dtype=float))
                    p_r = rank_partial_spearman(
                        req[md_col].to_numpy(dtype=float),
                        req["abs_score"].to_numpy(dtype=float),
                        req[cov_cols].to_numpy(dtype=float),
                    )
                    if np.isfinite(p_r):
                        uni_by_c.setdefault(str(cid), []).append(u_r)
                        part_by_c.setdefault(str(cid), []).append(p_r)
                        prot_frames.append((str(cid), req))
                        bio_prots_used.update(pg["bio_protein_id"].astype(str).unique().tolist())

                k_clust = len(part_by_c)
                if k_clust < 3:
                    continue

                cids_unique = sorted(part_by_c.keys())
                part_c_means = np.array([float(np.mean(part_by_c[c])) for c in cids_unique], dtype=float)
                uni_c_means = np.array([float(np.mean(uni_by_c[c])) for c in cids_unique], dtype=float)

                p_mean, p_lo, p_hi = cluster_bootstrap_ci(part_c_means, n_boot, rng)
                u_mean = float(np.mean(uni_c_means))
                wilcox_p = exact_wilcoxon_p(part_c_means)
                signflip_p = cluster_signflip_perm_p(part_c_means, n_perm, rng)

                # Freedman-Lane within-protein-and-stratum residual permutation (PRIMARY p)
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

                perm_means = np.empty(perm_draws, dtype=float)
                for b in range(perm_draws):
                    by_c: Dict[str, List[float]] = {c: [] for c in cids_unique}
                    for cid, res_x, norm_x, res_y_obs, q_mat in precomp:
                        if norm_x < 1e-12:
                            continue
                        ry_p = rng.permutation(res_y_obs)
                        ry_p = ry_p - q_mat @ (q_mat.T @ ry_p)
                        ny = np.linalg.norm(ry_p)
                        if ny > 1e-12:
                            by_c[cid].append(float(np.dot(res_x, ry_p) / (norm_x * ny)))
                    c_means_b = [float(np.mean(v)) for v in by_c.values() if v]
                    perm_means[b] = float(np.mean(c_means_b)) if c_means_b else 0.0

                fl_perm_p = float((np.sum(np.abs(perm_means) >= abs(p_mean) - 1e-15) + 1) / (perm_draws + 1))

                g_eval = g.dropna(subset=[md_col, "label_binary"])
                y_bin = g_eval["label_binary"].to_numpy(dtype=float)
                rows.append({
                    "atlas": atlas_name,
                    "stratum": stratum_name,
                    "benchmark": bench,
                    "assay_group": agroup,
                    "model_id": model_id,
                    "covariates": ",".join(cov_cols),
                    "n_assay_entries": len(prot_frames),
                    "n_unique_proteins": len(bio_prots_used),
                    "n_clusters": k_clust,
                    "small_k_flag": bool(k_clust < 10),
                    "n_sites": int(len(g_eval)),
                    "n_positives": int(np.nansum(y_bin == 1)),
                    "univariate_rho": u_mean,
                    "partial_rho": p_mean,
                    "partial_rho_ci_lo": p_lo,
                    "partial_rho_ci_hi": p_hi,
                    "freedman_lane_within_protein_p": fl_perm_p,
                    "perm_p": fl_perm_p,
                    "wilcoxon_p": wilcox_p,
                    "cluster_signflip_p": signflip_p,
                    "primary_p_basis": "freedman_lane_within_protein_p",
                    "auroc_md": auroc_rank_midpoint(y_bin, g_eval[md_col].to_numpy(dtype=float)),
                    "auroc_rsa": auroc_rank_midpoint(y_bin, g_eval["rank_rsa"].to_numpy(dtype=float)) if "rank_rsa" in g_eval.columns else np.nan,
                    "auroc_saprot": auroc_rank_midpoint(y_bin, g_eval["rank_saprot"].to_numpy(dtype=float)) if "rank_saprot" in g_eval.columns else np.nan,
                    "auroc_esm2_650m": auroc_rank_midpoint(y_bin, g_eval["rank_esm2_650m"].to_numpy(dtype=float)) if "rank_esm2_650m" in g_eval.columns else np.nan,
                    "auroc_thermompnn": auroc_rank_midpoint(y_bin, g_eval["rank_thermompnn"].to_numpy(dtype=float)) if "rank_thermompnn" in g_eval.columns else np.nan,
                })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        # Primary BH-FDR computed per covariate model family strictly on Freedman-Lane perm_p
        out_df["bh_q"] = np.nan
        for mid, idx in out_df.groupby("model_id").groups.items():
            out_df.loc[idx, "bh_q"] = benjamini_hochberg(out_df.loc[idx, "perm_p"].to_numpy(dtype=float))
        out_df["bh_q_all_models"] = benjamini_hochberg(out_df["perm_p"].to_numpy(dtype=float))
    return out_df


# ----------------------------------------------------------------------
# 6. UPGRADED TEST B: Exact Cross-FF Deduplication & Honest Context Report
# ----------------------------------------------------------------------

def run_test_b_deduplicated(
    df: pd.DataFrame,
    n_boot: int,
    n_perm: int,
    rng: np.random.Generator,
    tost_margin: float = 0.03,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Exact post-alignment cross-FF deduplication:
      - Fixes manifest 33 -> 19 mirage by counting only residues with >=2 non-null RMSF.
      - Collapses HSP82_YEAST multi-assay double-counting to 1 biological protein / 1 cluster.
      - Uses exact Wilcoxon + sign-flip permutation p-values (never boot_p as primary).
    """
    pair_specs = [
        ("ATLAS_NPT_vs_mdCATH_NVT", "rmsf_atlas_300k_npt", "rmsf_mdcath_320k_nvt"),
        ("ATLAS_NPT_vs_MISATO_Holo", "rmsf_atlas_300k_npt", "rmsf_misato_amber_holo"),
        ("mdCATH_NVT_vs_MISATO_Holo", "rmsf_mdcath_320k_nvt", "rmsf_misato_amber_holo"),
    ]

    # Global exact post-alignment >=2 FF overlap count
    md_cols = [c for c in ["rmsf_atlas_300k_npt", "rmsf_mdcath_320k_nvt", "rmsf_misato_amber_holo"] if c in df.columns]
    n_nonnull_ff = df[md_cols].notna().sum(axis=1)
    overlap_any = df[n_nonnull_ff >= 2].copy()
    global_audit = {
        "manifest_flagged_is_cross_ff_proteins": int(
            df.loc[df.get("is_cross_ff", pd.Series(False, index=df.index)).astype(str).str.lower().isin(["true", "1"]), "protein_id"].nunique()
        ) if "is_cross_ff" in df.columns else None,
        "post_alignment_assay_entries_ge2ff": int(overlap_any["protein_id"].nunique()),
        "post_alignment_unique_bio_proteins_ge2ff": int(overlap_any["bio_protein_id"].nunique()),
        "post_alignment_unique_clusters_30pct_ge2ff": int(overlap_any["cluster_id_30pct"].nunique()),
        "day7_threshold": 30,
        "day7_true_pass": bool(overlap_any["bio_protein_id"].nunique() >= 30),
        "dedup_examples": sorted(
            overlap_any.groupby("bio_protein_id")["protein_id"]
            .unique()
            .loc[lambda s: s.map(len) > 1]
            .map(list)
            .to_dict()
            .items()
        ),
    }

    rows: List[Dict] = []
    for pname, c1, c2 in pair_specs:
        r1, r2 = f"rank_{c1}", f"rank_{c2}"
        if c1 not in df.columns or c2 not in df.columns:
            continue
        sub = df[df[c1].notna() & df[c2].notna()].copy()
        if sub.empty:
            continue

        # Label-free inter-FF RMSF Spearman per unique biological protein (averaged if multi-assay)
        bio_rmsf_rhos: Dict[str, List[float]] = {}
        clust_rmsf_rhos: Dict[str, List[float]] = {}
        for (cid, bio_id, _pid), g in sub.groupby(["cluster_id_30pct", "bio_protein_id", "protein_id"], sort=True):
            r = safe_spearman(g[c1].to_numpy(dtype=float), g[c2].to_numpy(dtype=float))
            if np.isfinite(r):
                bio_rmsf_rhos.setdefault(str(bio_id), []).append(r)
                clust_rmsf_rhos.setdefault(str(cid), []).append(r)

        dedup_bio_rhos = np.array([float(np.mean(v)) for v in bio_rmsf_rhos.values()], dtype=float)
        dedup_clust_rhos = np.array([float(np.mean(v)) for v in clust_rmsf_rhos.values()], dtype=float)
        med_rmsf_rho = float(np.median(dedup_bio_rhos)) if len(dedup_bio_rhos) else np.nan
        iqr_lo = float(np.percentile(dedup_bio_rhos, 25)) if len(dedup_bio_rhos) else np.nan
        iqr_hi = float(np.percentile(dedup_bio_rhos, 75)) if len(dedup_bio_rhos) else np.nan
        _, rmsf_ci_lo, rmsf_ci_hi = cluster_bootstrap_ci(dedup_clust_rhos, n_boot, rng)

        for bname, g in [("ALL_POOLED", sub)] + list(sub.groupby("benchmark", sort=True)):
            # Compute per-assay rho, then average within (cluster, bio_protein_id), then within cluster
            c_rho1: Dict[str, Dict[str, List[float]]] = {}
            c_rho2: Dict[str, Dict[str, List[float]]] = {}
            for (cid, bio_id, _pid), pg in g.groupby(["cluster_id_30pct", "bio_protein_id", "protein_id"], sort=True):
                v1 = safe_spearman(pg[r1].to_numpy(dtype=float), pg["abs_score"].to_numpy(dtype=float))
                v2 = safe_spearman(pg[r2].to_numpy(dtype=float), pg["abs_score"].to_numpy(dtype=float))
                if np.isfinite(v1) and np.isfinite(v2):
                    c_rho1.setdefault(str(cid), {}).setdefault(str(bio_id), []).append(v1)
                    c_rho2.setdefault(str(cid), {}).setdefault(str(bio_id), []).append(v2)

            shared_c = sorted(set(c_rho1.keys()) & set(c_rho2.keys()))
            k_clust = len(shared_c)
            if k_clust < 2:
                continue

            m1_vec = np.array([np.mean([np.mean(vs) for vs in c_rho1[c].values()]) for c in shared_c], dtype=float)
            m2_vec = np.array([np.mean([np.mean(vs) for vs in c_rho2[c].values()]) for c in shared_c], dtype=float)
            deltas = m1_vec - m2_vec

            d_mean, d_lo, d_hi = cluster_bootstrap_ci(deltas, n_boot, rng)
            wilcox_p = exact_wilcoxon_p(deltas)
            perm_p = cluster_signflip_perm_p(deltas, n_perm, rng)
            tost_p, eq_flag = tost_paired_equivalence(deltas, margin=tost_margin)

            au1 = auroc_rank_midpoint(g["label_binary"].to_numpy(dtype=float), g[r1].to_numpy(dtype=float))
            au2 = auroc_rank_midpoint(g["label_binary"].to_numpy(dtype=float), g[r2].to_numpy(dtype=float))

            rows.append({
                "cohort_pair": pname,
                "benchmark": bname,
                "n_assay_entries": int(g["protein_id"].nunique()),
                "n_unique_proteins": int(g["bio_protein_id"].nunique()),
                "n_unique_clusters": k_clust,
                "small_k_flag": bool(k_clust < 10),
                "median_rmsf_rho_pair": med_rmsf_rho if bname == "ALL_POOLED" else np.nan,
                "rmsf_rho_iqr_lo": iqr_lo if bname == "ALL_POOLED" else np.nan,
                "rmsf_rho_iqr_hi": iqr_hi if bname == "ALL_POOLED" else np.nan,
                "rmsf_rho_boot_ci_lo": rmsf_ci_lo if bname == "ALL_POOLED" else np.nan,
                "rmsf_rho_boot_ci_hi": rmsf_ci_hi if bname == "ALL_POOLED" else np.nan,
                "rho_ff1": float(np.mean(m1_vec)),
                "rho_ff2": float(np.mean(m2_vec)),
                "delta_rho": d_mean,
                "delta_rho_ci_lo": d_lo,
                "delta_rho_ci_hi": d_hi,
                "wilcoxon_p": wilcox_p,
                "perm_p": perm_p,
                "primary_p": wilcox_p if np.isfinite(wilcox_p) else perm_p,
                "tost_margin": tost_margin,
                "tost_p": tost_p,
                "tost_testable": bool(k_clust >= 3),
                "equivalent_within_margin": eq_flag,
                "auroc_ff1": au1,
                "auroc_ff2": au2,
                "delta_auroc": au1 - au2,
                "context_confounding_note": CONTEXT_CONFOUNDING_NOTES.get(pname, ""),
            })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["bh_q_perm"] = benjamini_hochberg(out_df["perm_p"].to_numpy(dtype=float))
        global_audit["tost_rows_total"] = int(len(out_df))
        global_audit["tost_testable_rows"] = int(out_df["tost_testable"].sum())
        global_audit["tost_untestable_rows"] = int((~out_df["tost_testable"]).sum())
        global_audit["tost_equivalent_rows"] = int(out_df["equivalent_within_margin"].sum())
    return out_df, global_audit


# ----------------------------------------------------------------------
# 7. CLI Entry Point
# ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="NCS Analysis statistical upgrades for MeltSlope-Dyn v6.0 (Test C ladder + Test B dedup)"
    )
    ap.add_argument("--repo-root", type=Path, default=Path("."), help="Repository root directory")
    ap.add_argument("--labels-tsv", type=Path, default=None, help="Explicit path to exp_site_labels_v6.tsv")
    ap.add_argument("--baselines-tsv", type=Path, default=None, help="Explicit path to modern_baselines_v6.tsv")
    ap.add_argument("--clusters-tsv", type=Path, default=None, help="Explicit path to v6_cohort_clusters_30pct.tsv")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <repo-root>/results/v6_stats)")
    ap.add_argument("--n-boot", type=int, default=10000, help="Cluster bootstrap resamples for 95%% CIs")
    ap.add_argument("--n-perm", type=int, default=2000, help="Freedman-Lane permutation draws")
    ap.add_argument("--tost-margin", type=float, default=0.03, help="TOST equivalence margin on delta_rho")
    ap.add_argument("--seed", type=int, default=20261219, help="Random seed")
    ap.add_argument("--fixed-intersection", action="store_true", help="Restrict Test C models to common clusters across M1-M4")
    args = ap.parse_args()

    labels_path, baselines_path, clusters_path, out_dir = resolve_input_paths(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"[186b] Labels    : {labels_path}", file=sys.stderr)
    print(f"[186b] Baselines : {baselines_path}", file=sys.stderr)
    print(f"[186b] Clusters  : {clusters_path}", file=sys.stderr)
    print(f"[186b] Output Dir: {out_dir}", file=sys.stderr)

    df = load_and_prepare_dataframe(labels_path, baselines_path, clusters_path)

    test_c_df = run_test_c_progressive_ladder(df, n_boot=args.n_boot, n_perm=args.n_perm, rng=rng, fixed_intersection=args.fixed_intersection)
    test_b_df, test_b_audit = run_test_b_deduplicated(
        df, n_boot=args.n_boot, n_perm=args.n_perm, rng=rng, tost_margin=args.tost_margin
    )

    c_out = out_dir / "test_c_ncs_full_covariates.tsv"
    b_out = out_dir / "test_b_ncs_dedup_summary.tsv"
    a_out = out_dir / "test_b_ncs_dedup_audit.json"

    test_c_df.to_csv(c_out, sep="\t", index=False)
    test_b_df.to_csv(b_out, sep="\t", index=False)
    a_out.write_text(json.dumps(test_b_audit, indent=2), encoding="utf-8")

    summary = {
        "status": "PASS",
        "test_c_rows": int(len(test_c_df)),
        "test_b_rows": int(len(test_b_df)),
        "test_b_global_audit": test_b_audit,
        "outputs": {
            "test_c_ncs_full_covariates": str(c_out),
            "test_b_ncs_dedup_summary": str(b_out),
            "test_b_ncs_dedup_audit": str(a_out),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
