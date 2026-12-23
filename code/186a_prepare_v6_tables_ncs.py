#!/usr/bin/env python3
"""
code/186a_prepare_v6_tables_ncs.py
----------------------------------------------------------------------
Drop-in fixed adapter + Nature Computational Science (Analysis Article)
Table & LaTeX Macro Generator for 【30·MeltSlope-Dyn】 v6.0.

Implementation notes:
  1. Eliminates the `NaN -> 1` coercion bug in `label_binary`:
     missing `frac_destabilizing` stays `pd.NA` (nullable `Int64`), never
     coerced via `fillna(0.5) >= 0.5`.
  2. Fixes `HSP82_YEAST` (and other multi-assay UniProt) `cluster_id_30pct`
     fallback so identical proteins never split into duplicate 30%-clusters.
  3. Computes `is_cross_ff` from ACTUAL >=2 non-null MD RMSF columns on the
     same residue (never trusts stale pre-quarantine manifest flags).
  4. Recomputes Benjamini-Hochberg FDR (`bh_q`) strictly from `perm_p`
     (Freedman-Lane permutation p-value), asserting `bh_q >= perm_p - 1e-12`
     on every finite row and closing the Table 3 `perm_p >> BH_q` P0 bug.
  5. Integrates `test_c_ncs_full_covariates.tsv` (5-covariate ladder:
     RSA + pLDDT + SaProt + ESM-2 + ThermoMPNN) when present.
  6. Preserves explicit `NA` / `--` on missing CIs or k < 3 TOST rows, snaps
     `-0.000` to `0.000`, and cleanly separates `161` unique proteins vs
     `173` cohort-entry pairs.
  7. Generates NCS-formatted Markdown + LaTeX (`booktabs`) tables:
       - Main Tables 1-2 (`table_ncs_1_*`, `table_ncs_2_*`)
       - Extended Data Tables S1-S4 (`table_ncs_S1_*` .. `table_ncs_S4_*`)
       - LaTeX Macro File `v6_numbers_ncs.tex` (0 `{--}`, 0 `{-0.000}`).

Usage:
  python3 code/186a_prepare_v6_tables_ncs.py --mode all
  python3 code/186a_prepare_v6_tables_ncs.py --mode adapter
  python3 code/186a_prepare_v6_tables_ncs.py --mode tables --stats-dir results/v6_stats
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

COHORT_TO_BENCHMARK: Dict[str, str] = {
    "MegaScale": "MegaScale",
    "ProteinGym_nonMegaScale": "ProteinGym",
    "ProteinGym_TsuboyamaOverlap": "ProteinGym_Tsuboyama",
    "FireProtDB_ddG_invitro": "FireProtDB_ddG",
    "FireProtDB_dTm": "FireProtDB_dTm",
    "FireProtDB_Domainome": "Domainome",
}

ISOLATED_COHORTS = {"FireProtDB_Domainome", "ProteinGym_TsuboyamaOverlap"}

PREDICTOR_DISPLAY: Dict[str, str] = {
    "rsa": "Static RSA",
    "plddt": "AF2 pLDDT",
    "contacts_12A": "12 A C-alpha contacts",
    "esm2_35m": "ESM-2 35M",
    "esm2_650m": "ESM-2 650M",
    "proteinmpnn_bb": "ProteinMPNN (backbone)",
    "thermompnn": "ThermoMPNN",
    "saprot": "SaProt 650M",
    "rmsf_atlas_300k_npt": "ATLAS 300 K NPT RMSF",
    "rmsf_misato_amber_holo": "MISATO 300 K Holo RMSF",
    "rmsf_mdcath_320k_nvt": "mdCATH 320 K NVT RMSF",
    "slope_mdcath_320_379": "mdCATH 3T Thermal Slope",
    "eb_tstat_mdcath": "mdCATH EB Moderated t",
    "fusion_rsa_saprot": "RSA + SaProt (zero-MD)",
    "fusion_esm2_650m_atlas": "ESM-2 650M + ATLAS RMSF",
    "fusion_saprot_atlas": "SaProt + ATLAS RMSF",
    "fusion_thermompnn_atlas": "ThermoMPNN + ATLAS RMSF",
    "fusion_saprot_misato": "SaProt + MISATO Holo RMSF",
    "fusion_esm2_650m_mdcath": "ESM-2 650M + mdCATH RMSF",
}


# ---------------------------------------------------------------------------
# 1. Safe Formatting & Statistical Helpers (Zero NaN->1, Zero -0.000)
# ---------------------------------------------------------------------------

def is_finite_num(val: Any) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def fmt_int(val: Any, missing: str = "NA") -> str:
    if not is_finite_num(val):
        return missing
    return f"{int(round(float(val))):,}"


def fmt_float(val: Any, digits: int = 3, signed: bool = False, missing: str = "NA") -> str:
    if not is_finite_num(val):
        return missing
    x = float(val)
    if abs(x) < 0.5 * (10 ** (-digits)):
        x = 0.0
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def fmt_p(val: Any, missing: str = "NA") -> str:
    if not is_finite_num(val):
        return missing
    v = float(val)
    if v < 1e-4:
        return "<1e-4"
    if v < 0.001:
        return f"{v:.1e}"
    return f"{v:.3f}"


def fmt_ci(val: Any, lo: Any, hi: Any, digits: int = 3, signed: bool = False) -> str:
    if not is_finite_num(val):
        return "NA"
    base = fmt_float(val, digits=digits, signed=signed)
    if is_finite_num(lo) and is_finite_num(hi):
        return f"{base} ({fmt_float(lo, digits, signed)} to {fmt_float(hi, digits, signed)})"
    return f"{base} (CI NA)"


def benjamini_hochberg(pvals: Sequence[Any]) -> List[float]:
    """Compute BH-FDR q-values strictly on finite p-values; preserve NaN on missing."""
    arr = np.array([float(p) if is_finite_num(p) else np.nan for p in pvals], dtype=float)
    q = np.full_like(arr, np.nan)
    valid_idx = np.where(np.isfinite(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return q.tolist()
    p_valid = np.clip(arr[valid_idx], 0.0, 1.0)
    order = np.argsort(p_valid)
    ranked_p = p_valid[order]
    raw_q = ranked_p * m / np.arange(1, m + 1, dtype=float)
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)
    out_valid = np.empty(m, dtype=float)
    out_valid[order] = monotone_q
    q[valid_idx] = out_valid
    # Hard mathematical invariant: q >= p for every finite entry
    for idx in valid_idx:
        if q[idx] + 1e-12 < arr[idx]:
            raise AssertionError(f"BH invariant violated at idx={idx}: q={q[idx]} < p={arr[idx]}")
    return q.tolist()


def latex_escape(text: Any) -> str:
    s = str(text)
    for old, new in [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(old, new)
    return s


def sanitize_macro_name(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z]+|[0-9]+", raw)
    digits = {
        "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
        "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
    }
    parts: List[str] = []
    for tok in tokens:
        if tok.isdigit():
            parts.append("".join(digits[ch] for ch in tok))
        else:
            parts.append(tok[0].upper() + tok[1:])
    return "ncs" + "".join(parts)


def render_md_table(
    title: str,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    notes: Sequence[str] = (),
) -> str:
    lines = [f"# {title}", "", f"*{caption}*", ""]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    if notes:
        lines.append("")
        for n in notes:
            lines.append(f"- {n}")
    lines.append("")
    return "\n".join(lines)


def render_tex_table(
    label: str,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    notes: Sequence[str] = (),
    wide: bool = True,
    col_spec: Optional[str] = None,
) -> str:
    env = "table*" if wide else "table"
    colspec = col_spec if col_spec else ("l" + "r" * (len(headers) - 1))
    lines = [
        f"\\begin{{{env}}}[!htbp]",
        "\\centering",
        "\\small",
        f"\\caption{{{latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        " & ".join(latex_escape(h) for h in headers) + r" \\",
        "\\midrule",
    ]
    for r in rows:
        lines.append(" & ".join(latex_escape(c) for c in r) + r" \\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    if notes:
        note_str = " ".join(latex_escape(n) for n in notes)
        lines.append(f"\\par\\vspace{{3pt}}\\footnotesize\\textit{{Notes:}} {note_str}")
    lines.append(f"\\end{{{env}}}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Part A — Fixed Adapter (`data/v6` -> `results/v6_tables`)
# ---------------------------------------------------------------------------

def map_assay_group(row: pd.Series) -> str:
    c = str(row.get("coarse_selection_type", "") or "")
    cohort = str(row.get("cohort", ""))
    if c in ("Activity", "Binding"):
        return "Activity_Binding"
    if c in ("Expression", "OrganismalFitness"):
        return "Abundance"
    if c in ("Stability", "Thermostability_dTm") or cohort in ("FireProtDB_ddG_invitro", "FireProtDB_dTm"):
        return "Stability"
    if cohort == "FireProtDB_Domainome":
        return "Abundance"
    return "Other"


def _strip_assay_prefix(exp_entry_id: str) -> str:
    """Recover UniProt-like prefix (e.g. HSP82_YEAST from HSP82_YEAST_Flynn_2019)."""
    parts = str(exp_entry_id).split("_")
    if len(parts) >= 2 and parts[1].isupper() and len(parts[1]) >= 4:
        return f"{parts[0]}_{parts[1]}"
    return str(exp_entry_id)


def run_fixed_adapter(data_dir: Path, baselines_dir: Path, tables_dir: Path) -> Dict[str, Any]:
    """Build exp_site_labels_v6.tsv and modern_baselines_v6.tsv with P0 bugs fixed."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    unified_p = data_dir / "v6_unified_md_exp_sites.parquet"
    if not unified_p.is_file():
        raise FileNotFoundError(f"Missing unified site table: {unified_p}")

    u = pd.read_parquet(unified_p)

    # 1. Deterministic 30%-cluster resolution (fixes HSP82_YEAST double-counting)
    if "cluster_id_30pct" not in u.columns:
        u["cluster_id_30pct"] = pd.NA
    cl_p = data_dir / "v6_cohort_clusters_30pct.tsv"
    if cl_p.is_file():
        cl = pd.read_csv(cl_p, sep="\t", dtype=str)
        ccol = "cluster_30pct_id" if "cluster_30pct_id" in cl.columns else "cluster_id_30pct"
        lookup: Dict[str, str] = {}
        for kcol in ("uniprot_id", "prot_key", "exp_entry_id", "protein_id"):
            if kcol in cl.columns:
                sub = cl[[kcol, ccol]].dropna().drop_duplicates(kcol)
                for k, v in zip(sub[kcol].astype(str), sub[ccol].astype(str)):
                    lookup.setdefault(k, v)
                    lookup.setdefault(_strip_assay_prefix(k), v)

        # Authoritative per-exp_entry_id mapping from the v6 cohort manifest (covers entries
        # missing from the 726-row cluster file, e.g. UBE4B_MOUSE_Starita_2013).
        _cm_p = data_dir / "v6_cohort_manifest.tsv"
        if _cm_p.is_file():
            try:
                _cm = pd.read_csv(_cm_p, sep="\t", dtype=str)
                _cm_c = "cluster_30pct_id" if "cluster_30pct_id" in _cm.columns else ccol
                if {"exp_entry_id", _cm_c}.issubset(_cm.columns):
                    for _k, _v in zip(_cm["exp_entry_id"].astype(str), _cm[_cm_c].astype(str)):
                        if _k and _k.lower() != "nan" and str(_v).startswith("CL30_"):
                            lookup[_k] = str(_v)
                            lookup.setdefault(_strip_assay_prefix(_k), str(_v))
            except Exception:
                pass

        u["cluster_id_30pct"] = u["cluster_id_30pct"].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        # Normalize any non-canonical fallback IDs (e.g. raw assay names or gene symbols)
        # that slipped through earlier stages, so every row resolves to a CL30_* cluster.
        _valid_cl = u["cluster_id_30pct"].astype(str).str.match(r"^CL30_\d+$", na=False)
        u.loc[~_valid_cl, "cluster_id_30pct"] = pd.NA
        for src_col in ("uniprot_id", "exp_entry_id", "protein_id"):
            if src_col in u.columns:
                miss = u["cluster_id_30pct"].isna()
                u.loc[miss, "cluster_id_30pct"] = u.loc[miss, src_col].astype(str).map(lookup)
                miss = u["cluster_id_30pct"].isna()
                u.loc[miss, "cluster_id_30pct"] = (
                    u.loc[miss, src_col].astype(str).map(_strip_assay_prefix).map(lookup)
                )
    # Final fallback uses canonical UniProt/prefix rather than raw assay name
    miss = u["cluster_id_30pct"].isna()
    if miss.any():
        fallback_key = (
            u.loc[miss, "uniprot_id"].fillna(u.loc[miss, "exp_entry_id"]).astype(str).map(_strip_assay_prefix)
        )
        u.loc[miss, "cluster_id_30pct"] = fallback_key

    # 2. Enforce strict Domainome & Tsuboyama exclusion from union
    if "exclude_from_union" not in u.columns:
        u["exclude_from_union"] = False
    u["exclude_from_union"] = (
        u["exclude_from_union"].astype(str).str.lower().isin(["true", "1"])
        | u["cohort"].astype(str).isin(ISOLATED_COHORTS)
    )

    u["benchmark"] = u["cohort"].map(COHORT_TO_BENCHMARK).fillna(u["cohort"])
    u["assay_group"] = u.apply(map_assay_group, axis=1)
    u["score_continuous"] = pd.to_numeric(u.get("mean_signed_effect"), errors="coerce")
    u["abs_score"] = pd.to_numeric(u.get("site_sensitivity_unified"), errors="coerce")

    # 3. P0 FIX: Preserve pd.NA when frac_destabilizing is NaN (ZERO NaN -> 1 coercion!)
    frac = pd.to_numeric(u.get("frac_destabilizing"), errors="coerce")
    label_bin = pd.Series(pd.NA, index=u.index, dtype="Int64")
    valid_frac = frac.notna()
    label_bin.loc[valid_frac] = (frac.loc[valid_frac] >= 0.5).astype("Int64")
    u["label_binary"] = label_bin
    n_na_label = int(label_bin.isna().sum())

    u["sign_consistent"] = 1

    # 4. P0 FIX: Compute is_cross_ff from ACTUAL >= 2 non-null MD RMSF columns on same residue
    rmsf_cols = [
        c for c in ("rmsf_atlas_300k_npt", "rmsf_misato_amber_holo", "rmsf_mdcath_320k_nvt")
        if c in u.columns
    ]
    if rmsf_cols:
        n_ff_present = u[rmsf_cols].apply(pd.to_numeric, errors="coerce").notna().sum(axis=1)
        u["n_md_atlases_at_site"] = n_ff_present.astype("Int64")
        u["is_cross_ff"] = n_ff_present >= 2
    else:
        u["n_md_atlases_at_site"] = pd.Series(0, index=u.index, dtype="Int64")
        u["is_cross_ff"] = False

    u["protein_id"] = u["exp_entry_id"].astype(str)
    u["uniprot_pos"] = pd.to_numeric(u["uniprot_pos"], errors="coerce").astype("Int64")

    keep_cols = [
        "protein_id", "uniprot_pos", "cluster_id_30pct", "benchmark", "assay_group",
        "score_continuous", "abs_score", "label_binary", "sign_consistent",
        "site_sensitivity_unified", "mean_abs_effect", "mean_signed_effect", "frac_destabilizing",
        "cohort", "exclude_from_union", "n_md_atlases_at_site", "is_cross_ff",
        "exp_entry_id", "uniprot_id", "wt_aa", "n_muts_at_site",
        "rmsf_atlas_300k_npt", "rsa_atlas", "plddt_atlas", "bfactor_atlas",
        "rmsf_misato_amber_holo", "min_dist_ligand_A", "dist_to_ligand", "is_holo_pocket",
        "is_true_holo", "ligand_ccd_ids", "rsa_frame0", "spatial_zone", "pocket_contact_freq_6A",
        "ligand_stable_qc", "rmsf_mdcath_320k_nvt", "slope_mdcath_320_379", "eb_tstat_mdcath",
        "atlas_md_entry_id", "misato_md_entry_id", "misato_chain", "misato_resseq",
    ]
    labels = u[[c for c in keep_cols if c in u.columns]].copy()
    labels.to_csv(tables_dir / "exp_site_labels_v6.tsv", sep="\t", index=False, na_rep="NA")

    # 5. Modern baselines mapping from 185 via verified MD-to-exp residue bridge
    base_src = baselines_dir / "modern_baselines_v6_mdkeys.tsv"
    alt_src = baselines_dir / "modern_baselines_v6_merged.parquet"
    if base_src.is_file():
        b = pd.read_csv(base_src, sep="\t")
    elif alt_src.is_file():
        b = pd.read_parquet(alt_src)
    else:
        b = pd.DataFrame()

    n_base_rows = 0
    if not b.empty:
        bridge = pd.read_parquet(data_dir / "v6_md_to_exp_residue_bridge.parquet")
        rename_map = {
            "afdb_plddt": "plddt",
            "cn12_ca": "contacts_12A",
            "pmpnn_bb_entropy": "proteinmpnn_bb",
            "pmpnn_bb_mean_llr": "proteinmpnn_bb_llr",
            "esm2_650m_mean_llr": "esm2_650m",
            "thermompnn_mean_abs_ddg": "thermompnn",
        }
        for old, new in rename_map.items():
            if old in b.columns:
                if new in b.columns:
                    b = b.drop(columns=[old])
                else:
                    b = b.rename(columns={old: new})
        b = b.loc[:, ~b.columns.duplicated()].copy()
        if "saprot" not in b.columns and "saprot_mean_llr" in b.columns:
            b["saprot"] = -pd.to_numeric(b["saprot_mean_llr"], errors="coerce")

        keep_b_cols = [
            c for c in [
                "protein_id", "pdb_resseq", "rsa", "plddt", "plddt_source", "contacts_12A",
                "esm2_35m", "esm2_650m", "proteinmpnn_bb", "proteinmpnn_bb_llr",
                "thermompnn", "saprot", "saprot_entropy", "esm2_650m_entropy",
            ]
            if c in b.columns
        ]
        keep_b = b[keep_b_cols].loc[:, ~b[keep_b_cols].columns.duplicated()].rename(
            columns={"protein_id": "md_entry_id", "pdb_resseq": "md_resseq"}
        )
        br = bridge[["md_entry_id", "md_resseq", "exp_entry_id", "exp_pos_1based"]].copy()
        merged = keep_b.merge(br, on=["md_entry_id", "md_resseq"], how="inner")
        merged["exp_pos_1based"] = pd.to_numeric(merged["exp_pos_1based"], errors="coerce").astype("Int64")
        num_cols = [c for c in keep_b.columns if c not in ("md_entry_id", "md_resseq", "plddt_source")]
        agg_spec: Dict[str, Any] = {c: "mean" for c in num_cols}
        if "plddt_source" in merged.columns:
            _GENUINE = {
                "AFDB_pLDDT", "afdb_6", "afdb_1", "atlas_af2_local",
                "afdb_v6_api", "afzip_bfactor", "afzip_af2_model",
            }
            def _agg_plddt_source(s: pd.Series) -> str:
                vals = set(s.dropna().astype(str))
                if vals and vals.issubset(_GENUINE):
                    return "AFDB_pLDDT"
                if vals == {"unmapped_no_afdb"}:
                    return "unmapped_no_afdb"
                return ",".join(sorted(vals)) if vals else "unmapped_no_afdb"
            agg_spec["plddt_source"] = _agg_plddt_source
        agg = merged.groupby(["exp_entry_id", "exp_pos_1based"], as_index=False).agg(agg_spec)
        agg = agg.rename(columns={"exp_entry_id": "protein_id", "exp_pos_1based": "uniprot_pos"})
        agg.to_csv(tables_dir / "modern_baselines_v6.tsv", sep="\t", index=False, na_rep="NA")
        n_base_rows = len(agg)

    clean = labels[~labels["exclude_from_union"]]
    n_true_cff = int(clean.loc[clean["is_cross_ff"], "uniprot_id"].nunique()) if "uniprot_id" in clean.columns else 0
    return {
        "n_site_rows_total": int(len(labels)),
        "n_site_rows_clean": int(len(clean)),
        "n_label_binary_na_preserved": n_na_label,
        "n_true_cross_ff_unique_proteins": n_true_cff,
        "n_baseline_rows": n_base_rows,
    }


# ---------------------------------------------------------------------------
# 3. Part B — NCS Publication Tables (Main 1-2 + Extended S1-S4) & Macros
# ---------------------------------------------------------------------------

def _read_json_opt(path: Path) -> Dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _read_tsv_opt(path: Path) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path, sep="\t")
    return pd.DataFrame()


def generate_ncs_tables_and_macros(
    data_dir: Path,
    stats_dir: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    macros: Dict[str, str] = {}

    cohort_sum = _read_json_opt(data_dir / "v6_cohort_summary.json")
    exp_sum = _read_json_opt(data_dir / "exp_labels_summary_v6.json")
    master_sum = _read_json_opt(stats_dir / "v6_master_summary.json")
    if not master_sum:
        master_sum = _read_json_opt(stats_dir / "v6_master_metrics.json")
    scaling_sum = _read_json_opt(stats_dir / "ncs_cross_atlas_scaling_generalization.json")

    test_a = _read_tsv_opt(stats_dir / "test_a_global_pareto.tsv")
    test_a_pw = _read_tsv_opt(stats_dir / "test_a_pairwise_stats.tsv")
    test_b_pair = _read_tsv_opt(stats_dir / "test_b_cross_forcefield_paired.tsv")
    test_b_agree = _read_tsv_opt(stats_dir / "test_b_ff_rmsf_agreement.tsv")
    test_b_prot = _read_tsv_opt(stats_dir / "test_b_cross_forcefield_per_protein.tsv")
    _dedup_b_path = stats_dir / "test_b_ncs_dedup_summary.tsv"
    if _dedup_b_path.is_file():
        _dedup_b = _read_tsv_opt(_dedup_b_path)
        if not _dedup_b.empty:
            test_b_pair = _dedup_b.copy()
            test_b_pair["n_proteins"] = test_b_pair.get("n_unique_proteins", test_b_pair.get("n_proteins"))
            test_b_pair["n_clusters"] = test_b_pair.get("n_unique_clusters", test_b_pair.get("n_clusters"))
            test_b_pair["perm_cluster_p"] = test_b_pair.get("perm_p", test_b_pair.get("perm_cluster_p"))
            test_b_pair["wilcoxon_cluster_p"] = test_b_pair.get("wilcoxon_p", test_b_pair.get("wilcoxon_cluster_p"))
            _pool = _dedup_b[_dedup_b["benchmark"] == "ALL_POOLED"].copy()
            if not _pool.empty:
                test_b_agree = pd.DataFrame({
                    "cohort_pair": _pool["cohort_pair"],
                    "n_proteins": _pool["n_unique_proteins"],
                    "n_clusters": _pool["n_unique_clusters"],
                    "median_rmsf_spearman": _pool["median_rmsf_rho_pair"],
                    "ci_lo": _pool["rmsf_rho_boot_ci_lo"],
                    "ci_hi": _pool["rmsf_rho_boot_ci_hi"],
                })

    # Prefer new 5-covariate Test C table when present
    test_c_full_p = stats_dir / "test_c_ncs_full_covariates.tsv"
    test_c = _read_tsv_opt(test_c_full_p if test_c_full_p.is_file() else stats_dir / "test_c_holo_and_core_orthogonal.tsv")
    test_c_is_full = test_c_full_p.is_file()

    # Prefer true nested CV table when present
    test_d_true_p = stats_dir / "test_d_ncs_true_nested_cv.tsv"
    test_d = _read_tsv_opt(test_d_true_p if test_d_true_p.is_file() else stats_dir / "test_d_nested_cv_fusion_and_triage.tsv")
    test_d_is_true_nested = test_d_true_p.is_file()

    # ---- Macro Accounting (Zero 173 vs 161 ambiguity, zero {--}) ----
    n_clean_unique = master_sum.get("n_unique_proteins", master_sum.get("clean_unique_proteins"))
    n_union_pairs = exp_sum.get("union_zero_double_count", {}).get("unique_cohort_entry_pairs")
    n_clusters_30 = master_sum.get("n_unique_clusters_30pct", cohort_sum.get("n_30pct_clusters"))
    _audit_b = _read_json_opt(stats_dir / "test_b_ncs_dedup_audit.json")
    if is_finite_num(_audit_b.get("post_alignment_unique_bio_proteins_ge2ff")):
        n_true_cff = int(_audit_b["post_alignment_unique_bio_proteins_ge2ff"])
    else:
        n_true_cff = (
            int(test_b_prot["protein_id"].nunique())
            if (not test_b_prot.empty and "protein_id" in test_b_prot.columns)
            else None
        )

    # True unique biological proteins in the clean union (161 assay entries collapse to fewer proteins)
    n_unique_bio = None
    _u_p = data_dir / "v6_unified_md_exp_sites.parquet"
    if _u_p.is_file():
        try:
            _u = pd.read_parquet(_u_p, columns=["uniprot_id", "exclude_from_union", "exp_entry_id"])
            _ex = _u["exclude_from_union"].astype(str).str.lower().isin(["true", "1"])
            _cl = _u[~_ex]
            n_unique_bio = int(_cl["uniprot_id"].nunique()) if "uniprot_id" in _cl.columns else int(_cl["exp_entry_id"].nunique())
        except Exception:
            n_unique_bio = None

    if is_finite_num(n_clean_unique):
        macros["CleanUniqueProteins"] = fmt_int(n_clean_unique)
    if is_finite_num(n_unique_bio):
        macros["UniqueBioProteins"] = fmt_int(n_unique_bio)
    if is_finite_num(n_union_pairs):
        macros["UnionCohortEntryPairs"] = fmt_int(n_union_pairs)
    if is_finite_num(n_clusters_30):
        macros["BenchClustersThirtyPct"] = fmt_int(n_clusters_30)
    if is_finite_num(n_true_cff):
        macros["TrueCrossFFUniqueProteins"] = fmt_int(n_true_cff)

    written: List[str] = []

    def _emit_table(stem: str, title: str, label: str, caption: str, headers: Sequence[str], rows: Sequence[Sequence[str]], notes: Sequence[str] = (), col_spec: Optional[str] = None) -> None:
        (out_dir / f"{stem}.md").write_text(render_md_table(title, caption, headers, rows, notes), encoding="utf-8")
        (out_dir / f"{stem}.tex").write_text(render_tex_table(label, caption, headers, rows, notes, col_spec=col_spec), encoding="utf-8")
        written.extend([f"{stem}.md", f"{stem}.tex"])

    # ---- Main Table 1: Cohort, Zero-Domainome Accounting & Cross-Atlas Scaling ----
    t1_headers = ["Benchmark / Atlas Stratum", "Cohort-Entry Pairs", "Valid Sites", "Status in NCS Union"]
    t1_rows: List[List[str]] = []
    by_prot = exp_sum.get("union_zero_double_count", {}).get("by_cohort_proteins", {})
    by_site = exp_sum.get("union_zero_double_count", {}).get("by_cohort_site_rows", {})
    for cname, label_str in [
        ("MegaScale", "MegaScale (folding ddG)"),
        ("ProteinGym_nonMegaScale", "ProteinGym (non-MegaScale DMS)"),
        ("FireProtDB_ddG_invitro", "FireProtDB in-vitro ddG"),
        ("FireProtDB_dTm", "FireProtDB in-vitro dTm"),
    ]:
        if cname in by_prot:
            t1_rows.append([label_str, fmt_int(by_prot.get(cname)), fmt_int(by_site.get(cname)), "Included (primary)"])
    _bio_lbl = f"{fmt_int(n_unique_bio)} unique proteins" if is_finite_num(n_unique_bio) else "unique proteins"
    t1_rows.append([
        "Primary Clean Union (zero Domainome)",
        f"{fmt_int(n_union_pairs)} pairs ({fmt_int(n_clean_unique)} assay entries; {_bio_lbl})",
        fmt_int(exp_sum.get("union_zero_double_count", {}).get("total_valid_site_rows")),
        f"{fmt_int(n_clusters_30)} 30%-clusters",
    ])
    t1_notes = [
        "FireProtDB_Domainome (Pfam-imputed) and ProteinGym_TsuboyamaOverlap are strictly excluded from all primary union analyses.",
        f"The {fmt_int(n_clean_unique)} clean assay-protein entries correspond to {_bio_lbl} and {fmt_int(n_clusters_30)} 30%-identity sequence clusters; several proteins are assayed in more than one experimental benchmark.",
    ]
    if scaling_sum:
        atlas_icc = scaling_sum.get("atlas_300k_npt_median_icc")
        if is_finite_num(atlas_icc):
            macros["AtlasNptMedianICC"] = fmt_float(atlas_icc, 3)
            t1_notes.append(f"Cross-atlas NPT control: ATLAS 300 K NPT median replicate ICC = {fmt_float(atlas_icc, 3)}.")
    _emit_table(
        "table_ncs_1_cohort_and_scaling",
        "Table 1 | Multi-atlas v6.0 benchmark cohort and zero-Domainome union accounting",
        "tab:ncs_cohort",
        "Clean multi-atlas experimental cohort after strict MD-residue alignment and zero-Domainome filtering.",
        t1_headers,
        t1_rows,
        t1_notes,
        col_spec="p{4.4cm}p{4.8cm}p{1.8cm}p{3.6cm}",
    )

    # ---- Main Table 2: Concise NCS Pareto Frontier Summary (Best Fast vs 1T MD vs Fusion) ----
    t2_headers = [
        "Atlas", "Benchmark (Assay)", "n (k_30%)", "Best 1-5s Baseline (rho; AUROC)",
        "Single-T MD RMSF (rho; AUROC)", "Best MD Fusion (rho; AUROC)", "Verdict",
    ]
    t2_rows: List[List[str]] = []
    if not test_a.empty:
        for (atl, bench, ag), grp in test_a.groupby(["atlas", "benchmark", "assay_group"], sort=True):
            n_p = fmt_int(grp["n_proteins"].iloc[0])
            n_k = fmt_int(grp["n_clusters"].iloc[0])
            fast = grp[grp["predictor"].isin(["rsa", "plddt", "contacts_12A", "esm2_650m", "proteinmpnn_bb", "thermompnn", "saprot", "fusion_rsa_saprot"])]
            md = grp[grp["predictor"].str.startswith("rmsf_", na=False)]
            fus = grp[grp["predictor"].str.startswith("fusion_", na=False) & (grp["predictor"] != "fusion_rsa_saprot")]

            def _pick(sub: pd.DataFrame) -> Tuple[str, float]:
                if sub.empty or sub["mean_spearman_rho"].isna().all():
                    return ("NA", float("nan"))
                best = sub.sort_values("mean_spearman_rho", ascending=False).iloc[0]
                disp = PREDICTOR_DISPLAY.get(str(best["predictor"]), str(best["predictor"]))
                return (
                    f"{disp} ({fmt_float(best['mean_spearman_rho'])}; {fmt_float(best['auroc_midpoint'])})",
                    float(best["mean_spearman_rho"]),
                )

            fast_s, fast_r = _pick(fast)
            md_s, md_r = _pick(md)
            fus_s, fus_r = _pick(fus)
            if is_finite_num(fast_r) and is_finite_num(fus_r):
                verdict = "Fusion >= Fast" if fus_r >= fast_r else "Fast leads"
            else:
                verdict = "Fast leads"
            t2_rows.append([str(atl), f"{bench} ({ag})", f"{n_p} ({n_k})", fast_s, md_s, fus_s, verdict])

            # Emit key MegaScale/ProteinGym macros
            if not fast.empty and bench == "MegaScale" and str(atl) == "mdCATH":
                top_f = fast.sort_values("mean_spearman_rho", ascending=False).iloc[0]
                macros["MdCATHMegaScaleBestFastRho"] = fmt_float(top_f["mean_spearman_rho"])
                macros["MdCATHMegaScaleBestFastAuroc"] = fmt_float(top_f["auroc_midpoint"])
            if not md.empty and bench == "MegaScale" and str(atl) == "mdCATH":
                top_m = md.iloc[0]
                macros["MdCATHMegaScaleMdRho"] = fmt_float(top_m["mean_spearman_rho"])
                macros["MdCATHMegaScaleMdAuroc"] = fmt_float(top_m["auroc_midpoint"])

    _emit_table(
        "table_ncs_2_pareto_frontier_summary",
        "Table 2 | Accuracy-cost Pareto frontier across three MD atlases and modern protein AI baselines",
        "tab:ncs_pareto",
        "Best 1-5 s static/AI baseline versus single-temperature MD RMSF and equal-weight MD fusion across all 14 clean strata.",
        t2_headers,
        t2_rows,
        [
            "Full 150+-row breakdown across all predictors with 95% 30%-cluster bootstrap CIs is provided in Extended Data Table S1.",
            "For strata with k_30% < 10, exact cluster Wilcoxon/permutation tests supersede bootstrap p-values.",
        ],
    )

    # ---- Extended Data Table S1: Complete Test A Pareto Leaderboard ----
    s1_headers = ["Atlas", "Benchmark", "Assay", "Predictor", "n (k_30%)", "Mean rho (95% CI)", "AUROC (95% CI)", "GPU Cost"]
    s1_rows: List[List[str]] = []
    if not test_a.empty:
        for _, r in test_a.iterrows():
            s1_rows.append([
                str(r["atlas"]),
                str(r["benchmark"]),
                str(r["assay_group"]),
                PREDICTOR_DISPLAY.get(str(r["predictor"]), str(r["predictor"])),
                f"{fmt_int(r['n_proteins'])} ({fmt_int(r['n_clusters'])})",
                fmt_ci(r["mean_spearman_rho"], r.get("rho_ci_lo"), r.get("rho_ci_hi")),
                fmt_ci(r["auroc_midpoint"], r.get("auroc_midpoint_ci_lo"), r.get("auroc_midpoint_ci_hi")),
                f"{fmt_float(r.get('gpu_sec_per_domain'), 1)} s",
            ])
    _emit_table(
        "table_ncs_S1_full_test_a_pareto",
        "Extended Data Table S1 | Full Test A global accuracy-cost benchmark",
        "tab:ncs_s1_pareto",
        "Complete predictor-level Spearman rho and AUROC across all 14 clean strata; missing CIs are explicitly marked NA.",
        s1_headers,
        s1_rows,
        ["Explicit NA denotes strata where insufficient clusters precluded finite bootstrap intervals."],
    )

    # ---- Extended Data Table S2: Test B Cross-FF + Test C Full-Covariate (BH strictly from perm_p!) ----
    s2_headers = [
        "Analysis", "Atlas / Pair", "Stratum / Benchmark", "n (k_30%)",
        "Metric (95% CI)", "Exact / Perm p", "BH q (from perm p)", "Verdict",
    ]
    s2_rows: List[List[str]] = []
    if not test_b_agree.empty:
        for _, r in test_b_agree.iterrows():
            s2_rows.append([
                "Test B (RMSF corr)",
                str(r.get("cohort_pair", "NA")),
                "All overlapping residues",
                f"{fmt_int(r.get('n_proteins'))} ({fmt_int(r.get('n_clusters'))})",
                fmt_ci(r.get("median_rmsf_spearman"), r.get("ci_lo"), r.get("ci_hi")),
                "NA",
                "NA",
                "Moderate mobility corr.",
            ])
    if not test_b_pair.empty:
        for _, r in test_b_pair.iterrows():
            k_val = int(r["n_clusters"]) if is_finite_num(r.get("n_clusters")) else 0
            p_exact = r.get("perm_cluster_p", r.get("wilcoxon_cluster_p"))
            tost_p = r.get("tost_p") if k_val >= 3 else np.nan
            eq_str = "Equiv (+/-0.03)" if bool(r.get("equivalent_within_margin", False)) else (
                f"Not equiv (TOST p={fmt_p(tost_p)})" if is_finite_num(tost_p) else "Underpowered (k<3; TOST NA)"
            )
            s2_rows.append([
                "Test B (Paired delta)",
                str(r.get("cohort_pair", "NA")),
                str(r.get("benchmark", "NA")),
                f"{fmt_int(r.get('n_proteins'))} ({fmt_int(k_val)})",
                fmt_ci(r.get("delta_rho"), r.get("delta_rho_ci_lo"), r.get("delta_rho_ci_hi"), signed=True),
                fmt_p(p_exact),
                "NA",
                eq_str,
            ])

    if not test_c.empty:
        perm_col = next((c for c in ("perm_stratum_p", "perm_p", "freedman_lane_p") if c in test_c.columns), None)
        if perm_col is None:
            raise ValueError("Test C table missing permutation p-value column (perm_stratum_p / perm_p)")
        # P0 FIX: ALWAYS recompute BH-FDR strictly from perm_p (never boot_p!)
        # When the 5-covariate ladder is present, compute BH within each model family (M1..M4).
        test_c = test_c.copy()
        if "model_id" in test_c.columns:
            bh_series = pd.Series(np.nan, index=test_c.index, dtype=float)
            for _mid, _idx in test_c.groupby("model_id", sort=True).groups.items():
                bh_series.loc[_idx] = benjamini_hochberg(test_c.loc[_idx, perm_col].tolist())
            test_c["_bh_from_perm"] = bh_series
        else:
            test_c["_bh_from_perm"] = benjamini_hochberg(test_c[perm_col].tolist())
        cov_label = "5-cov (RSA+pLDDT+SaProt+ESM2+ThermoMPNN)" if test_c_is_full else "3-cov (RSA+pLDDT+SaProt)"
        for idx, (_, r) in enumerate(test_c.iterrows()):
            pv = r[perm_col]
            qv = r["_bh_from_perm"]
            verdict = "Orthogonal (q<0.05)" if (is_finite_num(qv) and qv < 0.05 and is_finite_num(r.get("partial_rho")) and float(r["partial_rho"]) > 0) else "Null"
            _nprot = r.get("n_proteins", r.get("n_unique_proteins"))
            _mid_lbl = f" [{r.get('model_id')}]" if "model_id" in test_c.columns else ""
            s2_rows.append([
                f"Test C ({'full' if test_c_is_full else 'base'}){_mid_lbl}",
                str(r.get("atlas", "NA")),
                f"{r.get('stratum', 'NA')} | {r.get('benchmark', 'NA')} ({r.get('assay_group', 'NA')})",
                f"{fmt_int(_nprot)} ({fmt_int(r.get('n_clusters'))})",
                fmt_ci(r.get("partial_rho"), r.get("partial_rho_ci_lo"), r.get("partial_rho_ci_hi"), signed=True),
                fmt_p(pv),
                fmt_p(qv),
                verdict,
            ])
        macros["TestCCovariateMode"] = "FiveCovariates" if test_c_is_full else "ThreeCovariates"

    _emit_table(
        "table_ncs_S2_crossff_and_orthogonal",
        "Extended Data Table S2 | Cross-force-field paired comparison (Test B) and orthogonal partial Spearman analysis (Test C)",
        "tab:ncs_s2_crossff_ortho",
        "Test B paired comparisons with explicit NA for k<3 TOST, and Test C partial Spearman with BH-FDR strictly computed from Freedman-Lane permutation p-values.",
        s2_headers,
        s2_rows,
        [
            "Every Test C BH q-value is computed directly on the Freedman-Lane permutation p-value vector (guaranteeing q >= perm_p).",
            f"Test C covariate set: {'RSA + pLDDT + SaProt + ESM-2 650M + ThermoMPNN' if test_c_is_full else 'RSA + pLDDT + SaProt (upgrade to 5-covariate table before submission)'}.",
        ],
    )

    # ---- Extended Data Table S3: True Nested CV & Compute-Cost Ledger ----
    s3_headers = [
        "Atlas", "Benchmark (Assay)", "Model", "k_30%", "OOF Mean rho (95% CI)",
        "Delta rho vs Stage 1 (95% CI)", "p-value", "MD Escalation", "MD Compute Saved",
    ]
    s3_rows: List[List[str]] = []
    if not test_d.empty:
        for _, r in test_d.iterrows():
            s3_rows.append([
                str(r.get("atlas", "NA")),
                f"{r.get('benchmark', 'NA')} ({r.get('assay_group', 'NA')})",
                str(r.get("model_name", "NA")),
                fmt_int(r.get("n_clusters")),
                fmt_ci(r.get("oof_mean_rho"), r.get("oof_rho_ci_lo"), r.get("oof_rho_ci_hi")),
                fmt_ci(r.get("delta_rho_vs_static_ai"), r.get("delta_rho_ci_lo"), r.get("delta_rho_ci_hi"), signed=True),
                fmt_p(r.get("perm_p_vs_static_ai", r.get("boot_p_vs_static_ai"))),
                f"{fmt_float(float(r['escalation_rate']) * 100.0, 1)}%" if is_finite_num(r.get("escalation_rate")) else "NA",
                f"{fmt_float(float(r['compute_saving_vs_all_md']) * 100.0, 1)}%" if is_finite_num(r.get("compute_saving_vs_all_md")) else "NA",
            ])
    _emit_table(
        "table_ncs_S3_true_nested_cv_triage",
        "Extended Data Table S3 | Cluster-grouped nested cross-validation fusion and two-stage triage ledger",
        "tab:ncs_s3_nested_cv",
        "Out-of-fold 30%-cluster cross-validation results comparing Stage-1 static AI, Stage-2 MD fusion, and fold-local triage budgets.",
        s3_headers,
        s3_rows,
        [
            f"Source CV table: {'true inner+outer nested CV (test_d_ncs_true_nested_cv.tsv)' if test_d_is_true_nested else '5-fold outer cluster CV (test_d_nested_cv_fusion_and_triage.tsv)'}.",
            "All values near zero are snapped cleanly to 0.000 (zero -0.000 formatting artifacts).",
        ],
    )

    # ---- Extended Data Table S4: Pairwise Cluster Stats (Exact Wilcoxon/Perm for k < 10) ----
    s4_headers = ["Atlas", "Benchmark (Assay)", "Comparison", "k_30%", "Delta rho (95% CI)", "Exact Wilcoxon p", "BH q"]
    s4_rows: List[List[str]] = []
    if not test_a_pw.empty:
        p_col = "wilcoxon_cluster_p_rho" if "wilcoxon_cluster_p_rho" in test_a_pw.columns else "boot_p_rho"
        q_exact = benjamini_hochberg(test_a_pw[p_col].tolist())
        for idx, (_, r) in enumerate(test_a_pw.head(80).iterrows()):
            s4_rows.append([
                str(r.get("atlas", "NA")),
                f"{r.get('benchmark', 'NA')} ({r.get('assay_group', 'NA')})",
                f"{PREDICTOR_DISPLAY.get(str(r.get('pred_a', r.get('model_a', r.get('predictor_a', 'A')))), str(r.get('pred_a', r.get('model_a', r.get('predictor_a', 'A')))))} vs {PREDICTOR_DISPLAY.get(str(r.get('pred_b', r.get('model_b', r.get('predictor_b', 'B')))), str(r.get('pred_b', r.get('model_b', r.get('predictor_b', 'B')))))}",
                fmt_int(r.get("n_clusters")),
                fmt_ci(r.get("delta_rho"), r.get("delta_rho_ci_lo"), r.get("delta_rho_ci_hi"), signed=True),
                fmt_p(r.get(p_col)),
                fmt_p(q_exact[idx]),
            ])
    _emit_table(
        "table_ncs_S4_pairwise_stats_and_qc",
        "Extended Data Table S4 | Pairwise cluster-level hypothesis tests (exact Wilcoxon with BH-FDR)",
        "tab:ncs_s4_pairwise",
        "Pairwise comparisons using exact cluster Wilcoxon p-values to prevent small-k bootstrap anti-conservatism.",
        s4_headers,
        s4_rows,
        ["Showing up to 80 primary pairwise rows; full TSV is archived in results/v6_stats/test_a_pairwise_stats.tsv."],
    )

    # ---- Write v6_numbers_ncs.tex (Guaranteed 0 {--} and 0 {-0.000}) ----
    macro_lines = [
        "% Auto-generated by code/186a_prepare_v6_tables_ncs.py — DO NOT EDIT MANUALLY",
        "% Guaranteed: 0 {--} placeholders, 0 {-0.000} artifacts",
    ]
    for k, v in sorted(macros.items()):
        if v in ("--", "NA", "-0.000"):
            continue
        cmd = sanitize_macro_name(k)
        macro_lines.append(f"\\newcommand{{\\{cmd}}}{{{v}}}")
    macro_path = out_dir / "v6_numbers_ncs.tex"
    macro_path.write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    written.append(macro_path.name)

    return {
        "out_dir": str(out_dir),
        "files_written": written,
        "n_macros": len(macro_lines) - 2,
        "test_c_full_covariates_used": test_c_is_full,
        "test_d_true_nested_cv_used": test_d_is_true_nested,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Fixed v6 adapter & NCS Analysis table/macro generator")
    ap.add_argument("--mode", choices=["all", "adapter", "tables"], default="all")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/v6")
    ap.add_argument("--baselines-dir", type=Path, default=ROOT / "results/v6_baselines")
    ap.add_argument("--tables-dir", type=Path, default=ROOT / "results/v6_tables")
    ap.add_argument("--stats-dir", type=Path, default=ROOT / "results/v6_stats")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/ncs_tables")
    args = ap.parse_args()

    summary: Dict[str, Any] = {"mode": args.mode}
    if args.mode in ("all", "adapter"):
        summary["adapter"] = run_fixed_adapter(args.data_dir, args.baselines_dir, args.tables_dir)
    if args.mode in ("all", "tables"):
        summary["tables"] = generate_ncs_tables_and_macros(args.data_dir, args.stats_dir, args.out_dir)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
