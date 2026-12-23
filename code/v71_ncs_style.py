#!/usr/bin/env python3
"""Unified Nature Computational Science (NCS) v7.1 style engine & resilient data loader.

Backwards-compatible Art-Department upgrade of `v70_ncs_style.py` for MeltSlope-Dyn v7.1
(12-Figure NCS Analysis submission, 180 mm double-column / 88 mm single-column).
Zero extra pip dependencies: uses only Python standard library (`argparse`, `csv`, `json`,
`pathlib`, `subprocess`, `tempfile`, `typing`, `warnings`), `numpy`, `pandas`, `matplotlib`,
and `scipy` (optional KDE acceleration with pure-NumPy fallback).

Primary Exports:
  - Constants: NCS_DOUBLE_COL, NCS_SINGLE_COL, NCS_ONE_HALF_COL, NCS_MAX_HEIGHT_MAIN,
               NCS_MAX_HEIGHT_ED, NCS_PALETTE, V505_CROP_PRESETS, V505_PDF_CANDIDATES,
               VERIFIED_TIMING_TAGS, VERIFIED_BREAKEVEN, VERIFIED_FALLBACK_CONSTANTS
  - Style:     apply_ncs_style(), style_panel(), save_ncs_pdf()
  - Loader:    load_ncs_data(), resolve_input(), resolve_v505_pdf(), read_tsv(), to_float()
  - Core Primitives (v7.0):
               render_v505_crop(), draw_cleveland_lollipop(), draw_half_violin(),
               draw_sop_card(), add_halo_text(), pretty_stratum()
  - Refined Editorial Primitives (v7.1):
               add_editorial_badge(), add_direction_cue(), add_clean_leader()
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
import numpy as np
import pandas as pd

try:
    from scipy.stats import gaussian_kde as _scipy_gaussian_kde
except Exception:  # pragma: no cover - graceful fallback if scipy unavailable
    _scipy_gaussian_kde = None


# ---------------------------------------------------------------------------
# Official Nature Computational Science (NCS) physical dimensions (inches)
# ---------------------------------------------------------------------------
NCS_SINGLE_COL: float = 3.46       # 88 mm
NCS_ONE_HALF_COL: float = 4.72     # 120 mm
NCS_DOUBLE_COL: float = 7.09       # 180 mm
NCS_MAX_HEIGHT_MAIN: float = 8.86  # 225 mm
NCS_MAX_HEIGHT_ED: float = 9.25    # 235 mm


# ---------------------------------------------------------------------------
# Unified cross-figure semantic color map (v7.0 + v7.1 refined neutrals)
# ---------------------------------------------------------------------------
NCS_PALETTE: Dict[str, str] = {
    # Canonical semantic entities
    "atlas": "#009E73",         # teal-green (ATLAS CHARMM36m, 300 K NPT)
    "mdcath": "#D55E00",        # vermilion-orange (mdCATH 320 K NVT single-T)
    "slope3t": "#6B2D5C",       # deep plum (mdCATH 3T melt slope 320-379 K)
    "misato": "#E69F00",        # amber-gold (MISATO 300 K holo, AMBER ff14SB)
    "static": "#5C6B7A",        # cool slate gray (RSA, pLDDT)
    "ai": "#0072B2",            # Okabe-Ito deep blue (ThermoMPNN, ESM-2, SaProt)
    "fusion": "#CC79A7",        # muted magenta (RSA+SaProt, RegSimplex, AI+MD edge)
    "alert": "#B22222",         # firebrick crimson (degradation / unreg. EqWt)
    # Bands, grid, typography (v7.1 refined delicate grid + soft badge fill)
    "tost_band": "#E6F2F5",     # light cyan TOST equivalence band
    "neutral_band": "#F4F6F9",  # subtle alternating row / card fill
    "badge_bg": "#F7FAFC",      # v7.1 soft pastel Swiss-editorial callout pill fill
    "grid": "#EDF1F5",          # v7.1 delicate ultra-light gridlines (0.45 pt)
    "ink": "#1A202C",           # primary dark ink
    "muted": "#5A6577",         # secondary / muted label ink
    # Structural helpers
    "spine": "#2D3748",         # crisp slate-charcoal axis spines (0.68 pt)
    "ref_dashed": "#B0BAC4",
    "card_border": "#D1D5DB",
    "white": "#FFFFFF",
    # Convenient soft tints (alpha-safe equivalents)
    "band_static": "#F4F6F9",
    "band_ai": "#EBF3F9",
    "band_mdcath": "#FCF1EA",
    "band_slope3t": "#F3EDF1",
    "band_atlas": "#E8F5F1",
    "band_misato": "#FDF5E6",
    "band_fusion": "#F8EFF4",
    "band_alert": "#FBEAEA",
}

# Verified single-source-of-truth timing & break-even constants (v7.0/v7.1 blueprint)
VERIFIED_TIMING_TAGS: Dict[str, str] = {
    "RSA": "~1.0 s",
    "pLDDT": "~1.0 s",
    "ProteinMPNN-bb": "1.5 s",
    "ThermoMPNN": "2.0 s",
    "ESM-2 650M": "3.5 s",
    "SaProt 650M": "4.5 s",
    "RSA+SaProt": "5.5 s",
    "Stage-1 Ensemble": "12.5 s",
}

VERIFIED_BREAKEVEN: Dict[str, float] = {
    "stage1_pretrain_gpu_h": 27076.0,   # ThermoMPNN 76 + ESM-2 18,000 + SaProt 9,000
    "thermompnn_pretrain_gpu_h": 76.0,
    "esm2_pretrain_gpu_h": 18000.0,
    "saprot_pretrain_gpu_h": 9000.0,
    "md_3t_gpu_h_per_prot": 1200.0,
    "md_320k_gpu_h_per_prot": 384.0,
    "breakeven_vs_3t_prot": 22.6,       # 27,076 / 1,200 = 22.56
    "breakeven_vs_320k_prot": 70.5,     # 27,076 / 384 = 70.51
}

# Verified fallback summary constants used ONLY if an optional summary JSON/TSV is missing
VERIFIED_FALLBACK_CONSTANTS: Dict[str, Any] = {
    "cohort_summary": {
        "n_atlas_chains": 81,
        "n_mdcath_domains": 5398,
        "n_cross_ff_unique_proteins": 19,
        "n_excluded_pfam_imputed_proteins": 184,
        "n_excluded_pfam_imputed_sites": 17280,
        "n_excluded_tsuboyama_overlap_assays": 23,
    },
    "plddt_fill_audit": {
        "mdcath_coverage_pct": 93.75,
        "crystal_bfactor_pct": 0.00,
    },
}

# Verified v5.0.5 PDF panel crop boxes & zero-Domainome whiteout masks.
# Fractional coordinates (x0, y0, x1, y1) from top-left origin of the PDF page.
V505_CROP_PRESETS: Dict[str, Dict[str, Any]] = {
    "fig1a_2lfeA00": {
        "candidates": ["v505_fig1_concept.pdf", "fig1_concept.pdf"],
        "frac_box": (0.005, 0.060, 0.505, 0.965),
        "whiteout_boxes": [
            (0.232, 0.148, 0.435, 0.197),  # legacy "~1 s · AUROC 0.863"
            (0.028, 0.365, 0.395, 0.405),  # legacy "320-379 K · ~50 GPU-d · AUROC 0.644"
        ],
    },
    "fig2a_phase_diagram": {
        "candidates": ["v505_fig2_phase_diagram.pdf", "fig2_phase_diagram.pdf"],
        "frac_box": (0.005, 0.095, 0.335, 0.985),
        "whiteout_boxes": None,
    },
    "fig2b_unfolding_cath": {
        "candidates": ["v505_fig2_phase_diagram.pdf", "fig2_phase_diagram.pdf"],
        "frac_box": (0.335, 0.095, 0.675, 0.985),
        "whiteout_boxes": None,
    },
    "fig3b_slope_rmsf_corr": {
        "candidates": ["v505_fig3_encoding.pdf", "fig3_encoding.pdf"],
        "frac_box": (0.405, 0.075, 0.648, 0.985),
        "whiteout_boxes": None,
    },
    "fig3c_kappa_validation": {
        "candidates": ["v505_fig3_encoding.pdf", "fig3_encoding.pdf"],
        "frac_box": (0.648, 0.075, 0.995, 0.985),
        "whiteout_boxes": None,
    },
    "fig5a_hexbin_law3": {
        "candidates": ["v505_fig5_heteroscedasticity.pdf", "fig5_heteroscedasticity_scalings.pdf"],
        "frac_box": (0.005, 0.105, 0.368, 0.985),
        "whiteout_boxes": [
            (0.068, 0.182, 0.305, 0.232),  # legacy Domainome AUROC line
        ],
    },
    "fig6a_endpoint_dominance": {
        "candidates": ["v505_fig06_07_sampling_limits.pdf", "fig06_07_sampling_limits_rebuild.pdf"],
        "frac_box": (0.015, 0.055, 0.515, 0.495),
        "whiteout_boxes": None,
    },
    "fig9a_metal_apo_pocket": {
        "candidates": ["v505_fig9_physical_boundaries.pdf", "fig9_physical_boundaries.pdf"],
        "frac_box": (0.005, 0.080, 0.315, 0.985),
        "whiteout_boxes": None,
    },
}

# Candidate filenames for v5.0.5 source PDFs (supporting both v505_fig*.pdf and fig*.pdf)
V505_PDF_CANDIDATES: Dict[str, List[str]] = {
    "fig1_concept": ["v505_fig1_concept.pdf", "fig1_concept.pdf"],
    "fig2_phase_diagram": ["v505_fig2_phase_diagram.pdf", "fig2_phase_diagram.pdf"],
    "fig2_structure_slope": ["v505_fig2_structure_slope.pdf", "fig2_structure_slope.pdf"],
    "fig3_encoding": ["v505_fig3_encoding.pdf", "fig3_encoding.pdf"],
    "fig5_heteroscedasticity": [
        "v505_fig5_heteroscedasticity.pdf",
        "fig5_heteroscedasticity_scalings.pdf",
        "fig5_heteroscedasticity.pdf",
    ],
    "fig06_07_sampling_limits": [
        "v505_fig06_07_sampling_limits.pdf",
        "fig06_07_sampling_limits_rebuild.pdf",
        "fig06_07_sampling_limits.pdf",
    ],
    "fig9_physical_boundaries": [
        "v505_fig9_physical_boundaries.pdf",
        "fig9_physical_boundaries.pdf",
    ],
    "fig10_pareto_sop": ["v505_fig10_pareto_sop.pdf", "fig10_pareto_sop.pdf"],
}


# ---------------------------------------------------------------------------
# Color utility for delicate v7.1 tinted borders & pastel fills
# ---------------------------------------------------------------------------
def _blend_with_white(color: str, weight_color: float = 0.42) -> str:
    """Blend a hex/named color with white for hair-thin pastel borders."""
    rgb = np.asarray(mcolors.to_rgb(color), dtype=float)
    w = float(np.clip(weight_color, 0.0, 1.0))
    blended = rgb * w + (1.0 - w) * 1.0
    return mcolors.to_hex(np.clip(blended, 0.0, 1.0))


# ---------------------------------------------------------------------------
# NCS v7.1 Swiss-editorial Matplotlib styling
# ---------------------------------------------------------------------------
def apply_ncs_style() -> None:
    """Apply crisp Swiss-editorial NCS v7.1 typography, axes & breathing room."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 6.8,
        "text.color": NCS_PALETTE["ink"],
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": NCS_PALETTE["ink"],
        "axes.titlepad": 5.5,
        "axes.labelsize": 7.0,
        "axes.labelcolor": NCS_PALETTE["ink"],
        "axes.labelpad": 3.5,
        "axes.edgecolor": "#2D3748",
        "axes.linewidth": 0.68,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "xtick.color": NCS_PALETTE["ink"],
        "ytick.color": NCS_PALETTE["ink"],
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.major.width": 0.68,
        "ytick.major.width": 0.68,
        "xtick.minor.width": 0.42,
        "ytick.minor.width": 0.42,
        "xtick.major.pad": 2.8,
        "ytick.major.pad": 2.8,
        "grid.color": "#EDF1F5",
        "grid.linewidth": 0.45,
        "grid.linestyle": "-",
        "legend.fontsize": 6.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": NCS_PALETTE["card_border"],
        "legend.framealpha": 0.94,
        "legend.borderpad": 0.45,
        "legend.labelspacing": 0.32,
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# Basic I/O & formatting helpers
# ---------------------------------------------------------------------------
def read_tsv(path: Union[str, Path]) -> List[Dict[str, str]]:
    """Read a tab-separated file into a list of row dicts."""
    p = Path(path)
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def to_float(val: Any, default: float = float("nan")) -> float:
    """Safely convert a scalar value to float, returning `default` on blank/invalid."""
    try:
        if val is None or val == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def pretty_stratum(atlas: str, benchmark: str, assay_group: str) -> str:
    """Format an (atlas, benchmark, assay_group) tuple into a concise NCS label."""
    bm_map = {
        "MegaScale": "MegaScale Stab.",
        "FireProtDB_ddG": r"FireProtDB $\Delta\Delta G$",
        "FireProtDB_dTm": r"FireProtDB $\Delta T_m$",
        "ProteinGym": "PGym",
    }
    ag_map = {
        "Abundance": "Abund.",
        "Activity_Binding": "Act./Bind.",
        "Stability": "",
    }
    bm = bm_map.get(benchmark, benchmark)
    ag = ag_map.get(assay_group, assay_group)
    return f"{atlas} · {bm} {ag}".strip()


def resolve_input(
    search_dirs: Union[str, Path, Iterable[Optional[Union[str, Path]]]],
    candidates: Iterable[str],
    required: bool = True,
) -> Optional[Path]:
    """Resolve the first existing file matching `candidates` across `search_dirs`."""
    if isinstance(search_dirs, (str, Path)):
        dirs: List[Optional[Union[str, Path]]] = [search_dirs]
    else:
        dirs = list(search_dirs)

    cand_list = list(candidates)
    for d in dirs:
        if d is None:
            continue
        base = Path(d)
        for rel in cand_list:
            p = base / rel
            if p.is_file():
                return p
    if required:
        tried_dirs = ", ".join(str(d) for d in dirs if d is not None)
        tried_cands = ", ".join(cand_list)
        raise FileNotFoundError(
            f"Could not find any of [{tried_cands}] under [{tried_dirs}]"
        )
    return None


def resolve_v505_pdf(
    key_or_name: str,
    search_dirs: Union[str, Path, Iterable[Optional[Union[str, Path]]]],
    *,
    required: bool = False,
) -> Optional[Path]:
    """Resolve a v5.0.5 source PDF by canonical key, preset key, or filename.

    Checks both `v505_fig*.pdf` and `fig*.pdf` variants across `search_dirs` and
    standard MeltSlope-Dyn subdirectories.
    """
    candidates: List[str] = []
    if key_or_name in V505_PDF_CANDIDATES:
        candidates.extend(V505_PDF_CANDIDATES[key_or_name])
    elif key_or_name in V505_CROP_PRESETS:
        candidates.extend(V505_CROP_PRESETS[key_or_name]["candidates"])
    else:
        candidates.append(key_or_name)
        if not key_or_name.endswith(".pdf"):
            candidates.append(f"{key_or_name}.pdf")
        expanded: List[str] = []
        for c in candidates:
            expanded.append(c)
            if c.startswith("v505_"):
                expanded.append(c[len("v505_"):])
            else:
                expanded.append(f"v505_{c}")
        candidates = expanded

    if isinstance(search_dirs, (str, Path)):
        base_dirs: List[Optional[Union[str, Path]]] = [search_dirs]
    else:
        base_dirs = list(search_dirs)

    expanded_dirs: List[Optional[Union[str, Path]]] = []
    for d in base_dirs:
        if d is None:
            continue
        dp = Path(d)
        expanded_dirs.extend([dp, dp / "05_FIGURES/previous_NC", dp / "03_DATA"])

    return resolve_input(expanded_dirs, candidates, required=required)


def _assert_zero_domainome(name: str, df: pd.DataFrame) -> None:
    """Enforce the zero-Domainome quarantine assertion on primary benchmark tables."""
    if "benchmark" in df.columns:
        dom_n = int(df["benchmark"].astype(str).str.contains("domainome", case=False, na=False).sum())
        if dom_n > 0:
            raise ValueError(f"Quarantine violation: {dom_n} Domainome rows found in {name}")


# ---------------------------------------------------------------------------
# Resilient multi-prefix data loader (v62_* / v61_* / p2_*)
# ---------------------------------------------------------------------------
def load_ncs_data(
    handoff_dir: Union[str, Path],
    extra_dirs: Optional[Iterable[Optional[Union[str, Path]]]] = None,
    *,
    strict_optional: bool = False,
) -> Dict[str, Any]:
    """Load all MeltSlope-Dyn v7.0/v7.1 NCS summary tables, JSONs, and v5.0.5 source PDFs.

    Seamlessly accepts both `v62_*` and `v61_*` (plus `p2_*` fallbacks). Optional tables
    emit a clear warning and fall back to verified constants when absent so figures
    never silently render blank panels.
    """
    hdir = Path(handoff_dir)
    search_dirs: List[Optional[Union[str, Path]]] = [
        hdir,
        hdir / "03_DATA/v6_stats",
        hdir / "03_DATA/v6_1_tables",
        hdir / "05_FIGURES/previous_NC",
    ]
    if extra_dirs:
        search_dirs.extend(extra_dirs)

    # Required / core TSV specifications: (key, candidate_names, required)
    tsv_specs: List[Tuple[str, List[str], bool]] = [
        (
            "test_a",
            [
                "test_a_global_pareto.tsv",
                "v62_test_a_global_pareto.tsv",
                "v61_test_a_global_pareto.tsv",
                "p2_test_a_global_pareto.tsv",
            ],
            True,
        ),
        (
            "test_a_pairwise",
            [
                "test_a_pairwise_stats.tsv",
                "v62_test_a_pairwise_stats.tsv",
                "p2_test_a_pairwise_stats.tsv",
            ],
            False,
        ),
        (
            "compute_ledger",
            [
                "ncs_compute_cost_ledger.tsv",
                "v62_ncs_compute_cost_ledger.tsv",
                "v61_ncs_compute_ledger.tsv",
            ],
            True,
        ),
        (
            "test_b_summary",
            [
                "test_b_ncs_dedup_summary.tsv",
                "v62_test_b_ncs_dedup_summary.tsv",
                "v61_test_b_ncs_dedup_summary.tsv",
            ],
            True,
        ),
        (
            "test_b_per_protein",
            [
                "test_b_cross_forcefield_per_protein.tsv",
                "v62_test_b_cross_forcefield_per_protein.tsv",
                "v61_test_b_per_protein.tsv",
                "p2_test_b_cross_forcefield_per_protein.tsv",
            ],
            False,
        ),
        (
            "test_c",
            [
                "test_c_ncs_full_covariates.tsv",
                "v62_test_c_ncs_full_covariates.tsv",
                "v61_test_c_ncs_full_covariates.tsv",
            ],
            True,
        ),
        (
            "test_c_holo",
            [
                "test_c_holo_and_core_orthogonal.tsv",
                "v62_test_c_holo_and_core_orthogonal.tsv",
                "p2_test_c_holo_and_core_orthogonal.tsv",
            ],
            False,
        ),
        (
            "test_d",
            [
                "test_d_ncs_true_nested_cv.tsv",
                "v62_test_d_ncs_true_nested_cv.tsv",
                "v61_test_d_ncs_true_nested_cv.tsv",
            ],
            True,
        ),
        (
            "fold_audit",
            [
                "test_d_ncs_fold_audit.tsv",
                "v62_test_d_ncs_fold_audit.tsv",
                "v61_test_d_ncs_fold_audit.tsv",
            ],
            True,
        ),
        (
            "test_d_triage",
            [
                "test_d_nested_cv_fusion_and_triage.tsv",
                "v62_test_d_nested_cv_fusion_and_triage.tsv",
                "p2_test_d_nested_cv_fusion_and_triage.tsv",
            ],
            False,
        ),
        (
            "atlas_domain_icc",
            ["atlas_domain_icc.tsv", "03_DATA/atlas_domain_icc.tsv"],
            False,
        ),
        (
            "scaling_tsv",
            ["ncs_cross_atlas_scaling_generalization.tsv", "v62_ncs_cross_atlas_scaling_generalization.tsv"],
            False,
        ),
        (
            "full_library_summary",
            ["full_library_summary.tsv", "v61_full_library_summary.tsv"],
            False,
        ),
    ]

    # JSON specifications: (key, candidate_names, required)
    json_specs: List[Tuple[str, List[str], bool]] = [
        (
            "scaling",
            [
                "ncs_cross_atlas_scaling_generalization.json",
                "v62_ncs_cross_atlas_scaling_generalization.json",
                "v61_ncs_scaling.json",
            ],
            True,
        ),
        ("cohort_summary", ["v6_cohort_summary.json"], False),
        ("dedup_audit", ["v6_dedup_audit.json"], False),
        ("exp_labels_summary", ["exp_labels_summary_v6.json"], False),
        (
            "plddt_fill_audit",
            ["plddt_fill_audit.json", "v62_plddt_fill_audit.json", "p2_plddt_fill_audit.json"],
            False,
        ),
        (
            "master_metrics",
            ["v6_master_metrics.json", "v62_v6_master_metrics.json", "p2_v6_master_metrics.json"],
            False,
        ),
    ]

    out: Dict[str, Any] = {}
    paths: Dict[str, Optional[Path]] = {}
    missing_optional: List[str] = []

    for key, cands, is_req in tsv_specs:
        req = is_req or strict_optional
        p = resolve_input(search_dirs, cands, required=req)
        paths[key] = p
        if p is not None:
            df = pd.read_csv(p, sep="\t")
            _assert_zero_domainome(key, df)
            out[key] = df
        else:
            out[key] = None
            missing_optional.append(f"{key} ({'|'.join(cands)})")
            warnings.warn(
                f"[v71_ncs_style] Optional TSV '{key}' not found in {hdir}; tried {cands}",
                RuntimeWarning,
                stacklevel=2,
            )

    for key, cands, is_req in json_specs:
        req = is_req or strict_optional
        p = resolve_input(search_dirs, cands, required=req)
        paths[key] = p
        if p is not None:
            with p.open("r", encoding="utf-8") as fh:
                out[key] = json.load(fh)
        else:
            fallback = VERIFIED_FALLBACK_CONSTANTS.get(key)
            out[key] = fallback.copy() if isinstance(fallback, dict) else None
            missing_optional.append(f"{key} ({'|'.join(cands)})")
            msg = f"[v71_ncs_style] Optional JSON '{key}' not found in {hdir}; tried {cands}."
            if fallback is not None:
                msg += " Using verified fallback summary constants."
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    # Resolve v5.0.5 source PDFs (supports both v505_fig*.pdf and fig*.pdf)
    v505_pdfs: Dict[str, Optional[Path]] = {}
    for key in V505_PDF_CANDIDATES:
        v505_pdfs[key] = resolve_v505_pdf(key, search_dirs, required=False)

    out["v505_pdfs"] = v505_pdfs
    out["paths"] = paths
    out["missing_optional"] = missing_optional
    out["fallback_constants"] = VERIFIED_FALLBACK_CONSTANTS
    return out


# ---------------------------------------------------------------------------
# High-craft NCS plotting primitives (v7.0 preserved + v7.1 elevated)
# ---------------------------------------------------------------------------
def style_panel(
    ax: plt.Axes,
    letter: str,
    title: str,
    pad: float = 5.5,
    letter_fontsize: float = 8.2,
    title_fontsize: float = 7.4,
    letter_x: float = 0.0,
    title_x: Optional[float] = None,
    y_offset: Optional[float] = None,
) -> None:
    """Render an NCS bold lowercase upright panel label (`a`, `b`, `c`) + takeaway title."""
    clean_letter = letter.strip().lower()
    if title_x is None:
        title_x = letter_x + 0.055 if len(clean_letter) == 1 else letter_x + 0.085
    if y_offset is None:
        fig = ax.get_figure()
        pos = ax.get_position()
        ax_h_pts = max(pos.height * fig.get_figheight() * 72.0, 24.0) if fig is not None else 160.0
        y_offset = 1.0 + (pad / ax_h_pts)

    ax.set_title("", loc="left", pad=pad)
    ax.text(
        letter_x,
        y_offset,
        clean_letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=letter_fontsize,
        fontweight="bold",
        color=NCS_PALETTE["ink"],
        clip_on=False,
    )
    if title:
        ax.text(
            title_x,
            y_offset,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=title_fontsize,
            fontweight="semibold",
            color=NCS_PALETTE["ink"],
            clip_on=False,
        )


def add_halo_text(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    fontsize: float = 6.0,
    color: Optional[str] = None,
    ha: str = "left",
    va: str = "center",
    fontweight: str = "normal",
    halo_alpha: float = 0.88,
    halo_pad: float = 0.9,
    halo_color: str = "white",
    stroke_lw: float = 2.0,
    use_bbox: bool = True,
    zorder: float = 6.0,
    **kwargs: Any,
) -> matplotlib.text.Text:
    """Place annotation text with a clean white halo to eliminate line-through-text collisions."""
    txt_color = color if color is not None else NCS_PALETTE["ink"]
    if use_bbox and "bbox" not in kwargs:
        kwargs["bbox"] = dict(
            facecolor=halo_color,
            edgecolor="none",
            alpha=halo_alpha,
            pad=halo_pad,
            boxstyle="round,pad=0.18",
        )
    txt = ax.text(
        x,
        y,
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=txt_color,
        fontweight=fontweight,
        zorder=zorder,
        **kwargs,
    )
    if not use_bbox and stroke_lw > 0:
        txt.set_path_effects([
            pe.withStroke(linewidth=stroke_lw, foreground=halo_color, alpha=halo_alpha),
            pe.Normal(),
        ])
    return txt


def add_editorial_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    accent_color: str,
    bg_color: Optional[str] = None,
    *,
    fontsize: float = 5.6,
    text_color: Optional[str] = None,
    fontweight: str = "semibold",
    ha: str = "left",
    va: str = "center",
    border_lw: float = 0.55,
    border_color: Optional[str] = None,
    accent_bar: bool = True,
    bar_width_pt: float = 2.2,
    pad: float = 0.28,
    alpha: float = 0.96,
    transform: Optional[Any] = None,
    zorder: float = 6.0,
    clip_on: bool = False,
) -> AnnotationBbox:
    """Draw an ultra-clean Swiss-editorial callout pill (NCS v7.1).

    Replaces heavy dark boxes with a soft pastel fill (`#F7FAFC` by default),
    a hair-thin `0.55 pt` tinted edge, and an optional crisp left accent bar.
    Coordinates `(x, y)` default to `ax.transAxes`.
    """
    fill = bg_color if bg_color is not None else NCS_PALETTE["badge_bg"]
    edge = border_color if border_color is not None else _blend_with_white(accent_color, 0.45)
    t_col = text_color if text_color is not None else NCS_PALETTE["ink"]
    xycoords = transform if transform is not None else ax.transAxes

    align_x = {"left": 0.0, "center": 0.5, "right": 1.0}.get(ha, 0.0)
    align_y = {"bottom": 0.0, "center": 0.5, "top": 1.0}.get(va, 0.5)

    text_props = dict(
        fontsize=fontsize,
        color=t_col,
        fontweight=fontweight,
        linespacing=1.22,
    )
    txt_box = TextArea(text, textprops=text_props)

    if accent_bar:
        n_lines = max(text.count("\n") + 1, 1)
        bar_h_pt = max(fontsize * 1.26 * n_lines + 0.5, fontsize + 1.5)
        bar_area = DrawingArea(bar_width_pt, bar_h_pt, 0.0, 0.0)
        bar_patch = mpatches.Rectangle(
            (0.0, 0.0),
            bar_width_pt,
            bar_h_pt,
            facecolor=accent_color,
            edgecolor="none",
        )
        bar_area.add_artist(bar_patch)
        content: Any = HPacker(children=[bar_area, txt_box], align="center", pad=0.0, sep=3.4)
    else:
        content = txt_box

    ab = AnnotationBbox(
        content,
        (x, y),
        xycoords=xycoords,
        box_alignment=(align_x, align_y),
        frameon=True,
        pad=pad,
        bboxprops=dict(
            boxstyle="round,pad=0.22,rounding_size=0.12",
            facecolor=fill,
            edgecolor=edge,
            linewidth=border_lw,
            alpha=alpha,
        ),
        zorder=zorder,
        clip_on=clip_on,
    )
    ax.add_artist(ab)
    return ab


def add_direction_cue(
    ax: plt.Axes,
    text: str,
    loc: str = "top_right",
    color: Optional[str] = None,
    *,
    fontsize: float = 5.4,
    pad_x: float = 0.02,
    pad_y: float = 0.025,
    fontstyle: str = "italic",
    fontweight: str = "normal",
    alpha: float = 0.90,
    halo: bool = False,
    zorder: float = 5.5,
) -> matplotlib.text.Text:
    """Add a subtle muted italic direction cue (e.g. 'Higher ρ → better').

    Supported `loc` values:
      - Inside axes: `'top_right'`, `'top_left'`, `'bottom_right'`, `'bottom_left'`
      - Margin anchors: `'above_right'`, `'above_left'`, `'below_right'`, `'below_left'`
    """
    loc_map: Dict[str, Tuple[float, float, str, str]] = {
        "top_right": (1.0 - pad_x, 1.0 - pad_y, "right", "top"),
        "top_left": (pad_x, 1.0 - pad_y, "left", "top"),
        "bottom_right": (1.0 - pad_x, pad_y, "right", "bottom"),
        "bottom_left": (pad_x, pad_y, "left", "bottom"),
        "above_right": (1.0, 1.0 + pad_y, "right", "bottom"),
        "above_left": (0.0, 1.0 + pad_y, "left", "bottom"),
        "below_right": (1.0, -pad_y, "right", "top"),
        "below_left": (0.0, -pad_y, "left", "top"),
    }
    if loc not in loc_map:
        raise ValueError(f"Unsupported direction cue loc={loc!r}; choose from {sorted(loc_map)}")

    x, y, ha, va = loc_map[loc]
    c = color if color is not None else NCS_PALETTE["muted"]
    if halo:
        return add_halo_text(
            ax,
            x,
            y,
            text,
            fontsize=fontsize,
            color=c,
            ha=ha,
            va=va,
            fontweight=fontweight,
            fontstyle=fontstyle,
            alpha=alpha,
            halo_alpha=0.82,
            halo_pad=0.35,
            transform=ax.transAxes,
            zorder=zorder,
        )
    return ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontstyle=fontstyle,
        fontweight=fontweight,
        color=c,
        alpha=alpha,
        clip_on=False,
        zorder=zorder,
    )


def add_clean_leader(
    ax: plt.Axes,
    xy: Tuple[float, float],
    xytext: Tuple[float, float],
    text: str,
    color: Optional[str] = None,
    rad: float = 0.14,
    *,
    fontsize: float = 5.6,
    fontweight: str = "normal",
    text_color: Optional[str] = None,
    ha: str = "left",
    va: str = "center",
    lw: float = 0.65,
    arrowstyle: str = "-",
    shrinkA: float = 2.0,
    shrinkB: float = 2.2,
    halo_color: str = "white",
    halo_alpha: float = 0.92,
    halo_lw: float = 2.2,
    use_bbox: bool = False,
    alpha: float = 0.88,
    zorder: float = 6.0,
    xycoords: str = "data",
    textcoords: str = "data",
) -> matplotlib.text.Annotation:
    """Draw a smooth 0.65 pt spline leader with crisp white halo text (NCS v7.1)."""
    line_col = color if color is not None else NCS_PALETTE["muted"]
    t_col = text_color if text_color is not None else NCS_PALETTE["ink"]

    ann_kwargs: Dict[str, Any] = {}
    if use_bbox:
        ann_kwargs["bbox"] = dict(
            facecolor=halo_color,
            edgecolor="none",
            alpha=halo_alpha,
            boxstyle="round,pad=0.16",
        )

    ann = ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        xycoords=xycoords,
        textcoords=textcoords,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight=fontweight,
        color=t_col,
        arrowprops=dict(
            arrowstyle=arrowstyle,
            color=line_col,
            lw=lw,
            alpha=alpha,
            shrinkA=shrinkA,
            shrinkB=shrinkB,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=zorder,
        **ann_kwargs,
    )
    if not use_bbox and halo_lw > 0:
        ann.set_path_effects([
            pe.withStroke(linewidth=halo_lw, foreground=halo_color, alpha=halo_alpha),
            pe.Normal(),
        ])
    return ann


def draw_cleveland_lollipop(
    ax: plt.Axes,
    labels: Sequence[str],
    values: Sequence[float],
    colors: Union[str, Sequence[str]],
    *,
    ci_lo: Optional[Sequence[Optional[float]]] = None,
    ci_hi: Optional[Sequence[Optional[float]]] = None,
    value_fmt: str = "{:.3f}",
    notes: Optional[Sequence[str]] = None,
    ref_line: Optional[float] = None,
    ref_label: Optional[str] = None,
    ref_color: Optional[str] = None,
    baseline: float = 0.0,
    marker_size: float = 28.0,
    stem_lw: float = 1.4,
    ci_lw: float = 1.15,
    text_fontsize: float = 5.9,
    tick_fontsize: float = 6.2,
    text_pad: Optional[float] = None,
    xlim: Optional[Tuple[float, float]] = None,
    bold_values: bool = False,
    show_grid: bool = True,
    halo_values: bool = True,
) -> np.ndarray:
    """Draw a publication-grade horizontal Cleveland lollipop chart with optional CIs & halos."""
    n = len(labels)
    vals = np.asarray(values, dtype=float)
    y_pos = np.arange(n, dtype=float)

    col_list = [colors] * n if isinstance(colors, str) else list(colors)
    r_color = ref_color if ref_color is not None else NCS_PALETTE["ref_dashed"]

    if show_grid:
        ax.grid(axis="x", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)

    if ref_line is not None:
        ax.axvline(ref_line, color=r_color, ls="--", lw=0.75, zorder=1)
        if ref_label:
            add_halo_text(
                ax,
                ref_line,
                n - 0.32,
                ref_label,
                ha="center",
                va="bottom",
                fontsize=max(text_fontsize - 0.3, 5.2),
                color=NCS_PALETTE["muted"],
                halo_alpha=0.85,
                halo_pad=0.5,
                zorder=4,
            )

    lo_arr = (
        np.asarray([np.nan if v is None else float(v) for v in ci_lo], dtype=float)
        if ci_lo is not None
        else None
    )
    hi_arr = (
        np.asarray([np.nan if v is None else float(v) for v in ci_hi], dtype=float)
        if ci_hi is not None
        else None
    )

    val_span = float(np.nanmax(vals) - np.nanmin(vals)) if n > 1 else max(abs(float(np.nanmax(vals))), 1.0)
    pad = text_pad if text_pad is not None else max(0.025 * (val_span if val_span > 0 else 1.0), 0.015)

    for i in range(n):
        v = vals[i]
        c = col_list[i]
        if np.isfinite(v):
            ax.plot(
                [baseline, v], [y_pos[i], y_pos[i]],
                color=c, lw=stem_lw, alpha=0.85, solid_capstyle="round", zorder=2,
            )
        if lo_arr is not None and hi_arr is not None and np.isfinite(lo_arr[i]) and np.isfinite(hi_arr[i]):
            ax.plot(
                [lo_arr[i], hi_arr[i]], [y_pos[i], y_pos[i]],
                color=NCS_PALETTE["ink"], lw=ci_lw, solid_capstyle="round", zorder=3,
            )
        if np.isfinite(v):
            ax.scatter(
                [v], [y_pos[i]],
                color=c, edgecolors="white", linewidths=0.55, s=marker_size, zorder=4,
            )
            anchor = max(v, hi_arr[i]) if (hi_arr is not None and np.isfinite(hi_arr[i])) else v
            txt = value_fmt.format(v)
            if notes is not None and notes[i]:
                txt = f"{txt} ({notes[i]})"
            weight = "bold" if bold_values else "normal"
            if halo_values:
                add_halo_text(
                    ax,
                    anchor + pad,
                    y_pos[i],
                    txt,
                    ha="left",
                    va="center",
                    fontsize=text_fontsize,
                    color=NCS_PALETTE["ink"],
                    fontweight=weight,
                    halo_alpha=0.86,
                    halo_pad=0.6,
                    zorder=5,
                )
            else:
                ax.text(
                    anchor + pad,
                    y_pos[i],
                    txt,
                    va="center",
                    ha="left",
                    fontsize=text_fontsize,
                    color=NCS_PALETTE["ink"],
                    fontweight=weight,
                    zorder=5,
                )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(labels), fontsize=tick_fontsize)
    ax.set_ylim(-0.6, n - 0.30)
    if xlim is not None:
        ax.set_xlim(*xlim)
    return y_pos


def _kde_density(arr: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Compute smooth Gaussian KDE density with scipy or pure-NumPy Silverman fallback."""
    if _scipy_gaussian_kde is not None and len(arr) >= 3 and np.nanstd(arr) > 1e-12:
        try:
            kde = _scipy_gaussian_kde(arr)
            return kde(grid)
        except Exception:
            pass
    std = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.05
    bw = max(1.06 * std * (len(arr) ** (-0.2)), 1e-3)
    diffs = (grid[:, None] - arr[None, :]) / bw
    return np.mean(np.exp(-0.5 * diffs * diffs) / (bw * np.sqrt(2.0 * np.pi)), axis=1)


def draw_half_violin(
    ax: plt.Axes,
    data: Sequence[float],
    y_pos: float,
    color: str,
    *,
    width: float = 0.36,
    alpha: float = 0.36,
    orientation: str = "horizontal",
    side: str = "upper",
    n_grid: int = 160,
    iqr_lw: float = 2.4,
    median_size: float = 24.0,
    clip_range: Optional[Tuple[float, float]] = None,
    edge_lw: float = 0.80,
    show_points: bool = False,
    point_size: float = 6.0,
    point_alpha: float = 0.28,
    seed: int = 42,
) -> Dict[str, float]:
    """Draw a smooth Gaussian KDE half-violin with embedded IQR bar and median marker."""
    arr = np.asarray(data, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"median": float("nan"), "q25": float("nan"), "q75": float("nan"), "n": 0}

    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    sign = 1.0 if side in ("upper", "right") else -1.0

    if arr.size >= 3 and float(np.std(arr)) > 1e-12:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        span = max(hi - lo, 1e-3)
        g_lo = lo - 0.12 * span
        g_hi = hi + 0.12 * span
        if clip_range is not None:
            g_lo = max(g_lo, clip_range[0])
            g_hi = min(g_hi, clip_range[1])
        grid = np.linspace(g_lo, g_hi, n_grid)
        dens = _kde_density(arr, grid)
        dmax = float(np.max(dens))
        scaled = (dens / dmax) * width if dmax > 0 else np.zeros_like(dens)

        if orientation == "horizontal":
            ax.fill_between(
                grid, y_pos, y_pos + sign * scaled,
                color=color, alpha=alpha, linewidth=0.0, zorder=2,
            )
            ax.plot(
                grid, y_pos + sign * scaled,
                color=color, lw=edge_lw, alpha=0.88, zorder=2.5,
            )
        else:
            ax.fill_betweenx(
                grid, y_pos, y_pos + sign * scaled,
                color=color, alpha=alpha, linewidth=0.0, zorder=2,
            )
            ax.plot(
                y_pos + sign * scaled, grid,
                color=color, lw=edge_lw, alpha=0.88, zorder=2.5,
            )

    if show_points:
        rng = np.random.default_rng(seed + int(abs(y_pos) * 100))
        jitter = -sign * rng.uniform(0.04, min(width * 0.55, 0.16), size=arr.size)
        if orientation == "horizontal":
            ax.scatter(arr, y_pos + jitter, s=point_size, color=color, alpha=point_alpha,
                       edgecolors="none", zorder=2.2)
        else:
            ax.scatter(y_pos + jitter, arr, s=point_size, color=color, alpha=point_alpha,
                       edgecolors="none", zorder=2.2)

    if orientation == "horizontal":
        ax.plot([q25, q75], [y_pos, y_pos], color=NCS_PALETTE["ink"], lw=iqr_lw,
                solid_capstyle="round", zorder=3.5)
        ax.scatter([med], [y_pos], color="white", edgecolors=NCS_PALETTE["ink"],
                   linewidths=1.1, s=median_size, zorder=4.0)
    else:
        ax.plot([y_pos, y_pos], [q25, q75], color=NCS_PALETTE["ink"], lw=iqr_lw,
                solid_capstyle="round", zorder=3.5)
        ax.scatter([y_pos], [med], color="white", edgecolors=NCS_PALETTE["ink"],
                   linewidths=1.1, s=median_size, zorder=4.0)

    return {"median": float(med), "q25": float(q25), "q75": float(q75), "n": int(arr.size)}


def draw_sop_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: Sequence[str],
    accent_color: str,
    *,
    subtitle: Optional[str] = None,
    badge: Optional[str] = None,
    title_fontsize: float = 6.7,
    subtitle_fontsize: float = 5.6,
    body_fontsize: float = 5.8,
    badge_fontsize: float = 5.6,
    accent_height_frac: float = 0.045,
    facecolor: str = "white",
    border_color: Optional[str] = None,
    border_lw: float = 0.65,
    line_spacing: float = 0.115,
    pad_x: float = 0.045,
    pad_top: float = 0.145,
    transform: Optional[Any] = None,
    zorder: float = 2.0,
) -> None:
    """Draw a crisp Swiss-editorial NCS decision / SOP card with top accent bar.

    Uses flat hairline borders, uniform padding, and zero SaaS drop shadows.
    Coordinates `(x, y, w, h)` are in `transform` (defaults to `ax.transAxes`).
    """
    tr = transform if transform is not None else ax.transAxes
    b_col = border_color if border_color is not None else NCS_PALETTE["card_border"]
    accent_h = h * accent_height_frac

    # Main white card body
    rect = mpatches.Rectangle(
        (x, y), w, h,
        facecolor=facecolor,
        edgecolor=b_col,
        linewidth=border_lw,
        transform=tr,
        zorder=zorder,
        clip_on=False,
    )
    ax.add_patch(rect)

    # Top semantic accent bar (2-2.5 pt visual weight)
    bar = mpatches.Rectangle(
        (x, y + h - accent_h), w, accent_h,
        facecolor=accent_color,
        edgecolor="none",
        transform=tr,
        zorder=zorder + 0.5,
        clip_on=False,
    )
    ax.add_patch(bar)

    # Title & optional subtitle
    tx = x + w * pad_x
    ty = y + h - accent_h - h * 0.065
    ax.text(
        tx, ty, title,
        transform=tr, ha="left", va="top",
        fontsize=title_fontsize, fontweight="bold",
        color=NCS_PALETTE["ink"], zorder=zorder + 1.0,
    )

    body_start_y = y + h - h * pad_top
    if subtitle:
        sy = ty - h * 0.088
        ax.text(
            tx, sy, subtitle,
            transform=tr, ha="left", va="top",
            fontsize=subtitle_fontsize, fontweight="semibold",
            color=accent_color, zorder=zorder + 1.0,
        )
        body_start_y = sy - h * 0.075

    # Hairline divider under header
    div_y = body_start_y + h * 0.025
    ax.plot(
        [tx, x + w * (1.0 - pad_x)], [div_y, div_y],
        color=NCS_PALETTE["grid"], lw=0.60, transform=tr, zorder=zorder + 0.8,
    )

    # Body bullet / imperative lines
    cy = body_start_y - h * 0.02
    for line in body_lines:
        ax.text(
            tx, cy, line,
            transform=tr, ha="left", va="top",
            fontsize=body_fontsize, color=NCS_PALETTE["ink"],
            zorder=zorder + 1.0,
        )
        cy -= h * line_spacing

    # Optional footer badge strip (v7.1 soft pastel pill fill)
    if badge:
        bh = h * 0.125
        by = y + h * 0.04
        bx = tx
        bw = w * (1.0 - 2.0 * pad_x)
        pill = mpatches.Rectangle(
            (bx, by), bw, bh,
            facecolor=NCS_PALETTE["badge_bg"],
            edgecolor=_blend_with_white(accent_color, 0.55),
            linewidth=0.55,
            transform=tr,
            zorder=zorder + 0.6,
        )
        ax.add_patch(pill)
        ax.text(
            bx + bw * 0.5, by + bh * 0.5, badge,
            transform=tr, ha="center", va="center",
            fontsize=badge_fontsize, fontweight="bold",
            color=NCS_PALETTE["ink"], zorder=zorder + 1.2,
        )


def render_v505_crop(
    ax: plt.Axes,
    pdf_path: Optional[Union[str, Path]],
    frac_box: Tuple[float, float, float, float],
    dpi: int = 600,
    whiteout_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    *,
    panel_letter: Optional[str] = None,
    title: Optional[str] = None,
    fallback_note: Optional[str] = None,
    return_image: bool = False,
) -> Optional[np.ndarray]:
    """Rasterize a v5.0.5 PDF at `dpi`, apply whiteout masks, and crop into `ax`.

    Automatically resolves `fig*.pdf` fallback names when `v505_fig*.pdf` is absent.
    Coordinates for `frac_box` and `whiteout_boxes` are fractional `(x0, y0, x1, y1)`
    measured from the top-left of the full PDF page.
    """
    p: Optional[Path] = Path(pdf_path) if pdf_path is not None else None
    if p is not None and not p.is_file():
        # Try v505_fig*.pdf <-> fig*.pdf fallback in same directory
        alt_names = [p.name.replace("v505_", "")] if p.name.startswith("v505_") else [f"v505_{p.name}"]
        for alt in alt_names:
            cand = p.parent / alt
            if cand.is_file():
                p = cand
                break

    if p is not None and p.is_file():
        with tempfile.TemporaryDirectory() as tmp:
            out_prefix = Path(tmp) / "v505_page"
            try:
                subprocess.run(
                    ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(p), str(out_prefix)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                img = plt.imread(f"{out_prefix}.png").copy()
                h, w = img.shape[:2]
                white = 1.0 if img.dtype.kind == "f" else 255
                if whiteout_boxes:
                    for wx0, wy0, wx1, wy1 in whiteout_boxes:
                        img[int(wy0 * h):int(wy1 * h), int(wx0 * w):int(wx1 * w)] = white
                x0, y0, x1, y1 = frac_box
                crop = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
                ax.imshow(crop, interpolation="lanczos", aspect="equal")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if panel_letter is not None:
                    style_panel(ax, panel_letter, title or "")
                elif title:
                    ax.set_title(title, loc="left", pad=5.5)
                return crop if return_image else None
            except Exception as exc:
                warnings.warn(
                    f"[v71_ncs_style] Failed cropping {p} at {dpi} DPI: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    ax.set_facecolor(NCS_PALETTE["neutral_band"])
    ax.set_xticks([])
    ax.set_yticks([])
    note = fallback_note or f"v5.0.5 crop unavailable:\n{p.name if p else 'None'}"
    ax.text(0.5, 0.5, note, ha="center", va="center", fontsize=6.0, color=NCS_PALETTE["muted"])
    if panel_letter is not None:
        style_panel(ax, panel_letter, title or "")
    elif title:
        ax.set_title(title, loc="left", pad=5.5)
    return None


def save_ncs_pdf(
    fig: plt.Figure,
    out_path: Union[str, Path],
    *,
    png_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
    pad_inches: float = 0.04,
    check_domainome: bool = True,
) -> Path:
    """Save figure as editable vector PDF (`pdf.fonttype=42`) with optional PNG & firewall check."""
    pdf_p = Path(out_path)
    pdf_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_p, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)

    if png_path is not None:
        png_p = Path(png_path)
        png_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_p, format="png", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)

    if check_domainome:
        try:
            proc = subprocess.run(
                ["pdftotext", str(pdf_p), "-"],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                hits = proc.stdout.lower().count("domainome")
                if hits > 0:
                    raise ValueError(
                        f"Zero-Domainome firewall violation in {pdf_p}: found {hits} occurrences"
                    )
        except FileNotFoundError:
            pass

    return pdf_p


# Backwards-compatible aliases for smooth migration from v6.6 / v7.0 scripts
style_panel_title = style_panel
draw_half_violin_or_kde = draw_half_violin


# ---------------------------------------------------------------------------
# Self-test harness
# ---------------------------------------------------------------------------
def _run_self_test(handoff_dir: Path, out_pdf: Optional[Path] = None) -> None:
    apply_ncs_style()
    data = load_ncs_data(handoff_dir)

    print("=== v71_ncs_style self-test ===")
    print(f"handoff_dir          : {handoff_dir}")
    print(f"NCS_DOUBLE_COL       : {NCS_DOUBLE_COL} in (180 mm)")
    print(f"NCS_SINGLE_COL       : {NCS_SINGLE_COL} in (88 mm)")
    print(f"Palette keys         : {len(NCS_PALETTE)}")

    tsv_keys = [
        "test_a", "test_a_pairwise", "compute_ledger", "test_b_summary",
        "test_b_per_protein", "test_c", "test_c_holo", "test_d",
        "fold_audit", "test_d_triage", "atlas_domain_icc", "scaling_tsv",
        "full_library_summary",
    ]
    print("TSV tables:")
    for k in tsv_keys:
        df = data.get(k)
        p = data["paths"].get(k)
        if df is not None:
            print(f"  {k:22s}: {len(df):4d} rows  <- {p.name if p else '?'}")
        else:
            print(f"  {k:22s}: MISSING")

    json_keys = [
        "scaling", "cohort_summary", "dedup_audit",
        "exp_labels_summary", "plddt_fill_audit", "master_metrics",
    ]
    print("JSON payloads:")
    for k in json_keys:
        obj = data.get(k)
        p = data["paths"].get(k)
        status = f"{len(obj)} keys" if isinstance(obj, dict) else ("PRESENT" if obj is not None else "MISSING")
        print(f"  {k:22s}: {status:10s} <- {p.name if p else 'FALLBACK/NONE'}")

    print("v5.0.5 source PDFs:")
    for k, vp in data["v505_pdfs"].items():
        print(f"  {k:26s}: {vp.name if vp else 'MISSING'}")

    # Verify resolve_v505_pdf helper directly
    r1 = resolve_v505_pdf("fig1_concept", handoff_dir)
    r2 = resolve_v505_pdf("fig1a_2lfeA00", handoff_dir)
    assert r1 is not None and r1.is_file(), "resolve_v505_pdf('fig1_concept') failed"
    assert r2 is not None and r2.is_file(), "resolve_v505_pdf('fig1a_2lfeA00') failed"

    # Hard assertions on core datasets & v7.1 style contract
    assert NCS_DOUBLE_COL == 7.09 and NCS_SINGLE_COL == 3.46
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42
    assert plt.rcParams["mathtext.default"] == "regular"
    assert plt.rcParams["axes.edgecolor"] == "#2D3748"
    assert plt.rcParams["axes.linewidth"] == 0.68
    assert plt.rcParams["xtick.direction"] == "out"
    assert plt.rcParams["xtick.major.size"] == 2.8
    assert plt.rcParams["grid.color"] == "#EDF1F5"
    assert plt.rcParams["grid.linewidth"] == 0.45

    for req_key in ["test_a", "compute_ledger", "test_b_summary", "test_c", "test_d", "fold_audit"]:
        assert data[req_key] is not None and len(data[req_key]) > 0, f"{req_key} missing or empty"
    assert len(data["test_b_summary"]) == 8, f"Expected 8 test_b_summary rows, got {len(data['test_b_summary'])}"
    assert len(data["fold_audit"]) == 61, f"Expected 61 fold_audit rows, got {len(data['fold_audit'])}"
    assert data["atlas_domain_icc"] is not None and len(data["atlas_domain_icc"]) == 81
    assert data["v505_pdfs"]["fig1_concept"] is not None
    assert data["v505_pdfs"]["fig2_phase_diagram"] is not None
    assert data["v505_pdfs"]["fig5_heteroscedasticity"] is not None
    assert data["v505_pdfs"]["fig9_physical_boundaries"] is not None

    # Smoke-test PDF exercising every v7.0 + v7.1 primitive at 180 mm double-column width
    fig, axes = plt.subplots(1, 3, figsize=(NCS_DOUBLE_COL, 2.65), gridspec_kw={"wspace": 0.36})

    preset = V505_CROP_PRESETS["fig1a_2lfeA00"]
    crop = render_v505_crop(
        axes[0],
        r1,
        preset["frac_box"],
        dpi=600,
        whiteout_boxes=preset["whiteout_boxes"],
        panel_letter="a",
        title="2lfeA00 600-DPI crop",
        return_image=True,
    )
    assert crop is not None and crop.size > 0, "600-DPI crop returned empty image"
    add_editorial_badge(axes[0], 0.04, 0.05, "v7.1 Swiss pill", NCS_PALETTE["atlas"], ha="left", va="bottom")
    print(f"  crop shape (fig1a)   : {crop.shape}")

    icc_df = data["atlas_domain_icc"]
    s1 = draw_half_violin(axes[1], icc_df["icc_1_1"].values, 0.0, NCS_PALETTE["ai"])
    s3 = draw_half_violin(axes[1], icc_df["icc_1_3"].values, 1.0, NCS_PALETTE["atlas"])
    sc = draw_half_violin(axes[1], icc_df["icc_c_3"].values, 2.0, NCS_PALETTE["slope3t"])
    axes[1].grid(axis="x")
    axes[1].axvline(0.80, color=NCS_PALETTE["ref_dashed"], ls="--", lw=0.75)
    add_halo_text(axes[1], 0.80, 2.38, "0.80", ha="center", va="bottom", fontsize=5.5, color=NCS_PALETTE["muted"])
    add_direction_cue(axes[1], "Higher ICC → better", loc="top_left")
    add_clean_leader(
        axes[1],
        xy=(sc["median"], 2.0),
        xytext=(sc["median"] - 0.36, 2.24),
        text=f"med {sc['median']:.2f}",
        color=NCS_PALETTE["slope3t"],
        rad=0.14,
        ha="right",
    )
    axes[1].set_yticks([0.0, 1.0, 2.0])
    axes[1].set_yticklabels(["ICC(1,1)", "ICC(1,3)", "ICC(C,3)"])
    axes[1].set_xlim(0.2, 1.06)
    axes[1].set_ylim(-0.4, 2.60)
    axes[1].set_xlabel("Chain-level ICC (n = 81)")
    style_panel(axes[1], "b", "ATLAS half-violins")
    assert s1["n"] == 81 and s3["n"] == 81 and sc["n"] == 81

    axes[2].set_axis_off()
    draw_sop_card(
        axes[2], 0.02, 0.04, 0.96, 0.92,
        title="Stage-1 Fast Triage",
        subtitle="1.0-5.5 s / protein",
        body_lines=[
            "RSA ~1.0 s · TMPNN 2.0 s",
            "ESM-2 3.5 s · SaProt 4.5 s",
            "RSA+SaProt 5.5 s",
        ],
        accent_color=NCS_PALETTE["ai"],
        badge="Break-even: 70.5 prot. vs 320 K MD",
    )
    style_panel(axes[2], "c", "SOP card primitive")

    if out_pdf is None:
        out_pdf = Path(__file__).resolve().parent.parent / "figures" / "v71_ncs_style_selftest.pdf"
    saved = save_ncs_pdf(fig, out_pdf, check_domainome=True)
    plt.close(fig)
    print(f"  smoke-test PDF       : {saved} ({saved.stat().st_size:,} bytes)")
    print("ALL v71_ncs_style SELF-TESTS PASSED.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-test v71_ncs_style module.")
    parser.add_argument(
        "--handoff-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "ncs_v7",
        help="Path to MeltSlope-Dyn downloads/handoff directory.",
    )
    parser.add_argument(
        "--out-pdf",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "figures" / "v71_ncs_style_selftest.pdf",
        help="Path for smoke-test output PDF.",
    )
    args = parser.parse_args()
    _run_self_test(args.handoff_dir, args.out_pdf)
