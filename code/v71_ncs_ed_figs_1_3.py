#!/usr/bin/env python3
"""Generate MeltSlope-Dyn v7.1 Extended Data Figures 1-3 (NCS Analysis, 180 mm width).

Art-Director v7.1 surgical upgrades over v7.0:
  - ed_fig_ncs_1.pdf (a, b, c; 7.09 x 4.92 in) — Clean 3-atlas cohort matrix with
    boosted primary count contrast & "No overlap" cue inside hatched cell;
    deduplication & quarantine funnel with pale-rose left-accent callout strip
    (zero 4-sided crimson border) and strictly left-aligned bullets; soft #E2E8F0
    context cards with left-accent tinted KPI footer strips.
  - ed_fig_ncs_2.pdf (a, b;    7.09 x 4.52 in) — Complete 14-stratum global Pareto
    dual heatmap with bold inter-atlas dividers separating mdCATH, MISATO, and ATLAS;
    minimal muted top column-group brackets ("Stage 1 Static/AI (≤ 5.5 s)" vs.
    "MD / Fusion"); true WCAG linearized luminance text contrast (fixing mid-teal
    0.71/0.72/0.76 readability); crisp 1.8 pt orange best-in-row cell borders.
  - ed_fig_ncs_3.pdf (a, b;    7.09 x 3.80 in) — Analytical kappa parity (600-DPI
    crop from v505_fig3_encoding.pdf) with whiteout + borderless translucent stats
    pill and subtle directional corner cues ("Observed > pred." / "Observed < pred.");
    tightened Panel b (top) x-axis dead space; unified above-bar ratio placement
    (0.870× in #0369A1 above the 1.0 dashed line) + delicate "1.0× (equal)" tag.

CLI:
  python3 v71_ncs_ed_figs_1_3.py \
      --handoff-dir results/ncs_v7 \
      --v505-fig-dir results/ncs_v7 \
      --out-dir figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v71_ncs_style import (  # noqa: E402
    NCS_DOUBLE_COL,
    NCS_PALETTE,
    apply_ncs_style,
    draw_sop_card,
    load_ncs_data,
    render_v505_crop,
    resolve_input,
    save_ncs_pdf,
    style_panel,
)


# ---------------------------------------------------------------------------
# Color & label helpers
# ---------------------------------------------------------------------------
def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _relative_luminance(rgb: Sequence[float]) -> float:
    """Compute true WCAG 2.1 relative luminance from sRGB tuple in [0, 1]."""
    return (
        0.2126 * _srgb_to_linear(float(rgb[0]))
        + 0.7152 * _srgb_to_linear(float(rgb[1]))
        + 0.0722 * _srgb_to_linear(float(rgb[2]))
    )


def _contrast_text_color(rgba: Tuple[float, ...], dark_hex: Optional[str] = None) -> str:
    """Select white or dark ink by maximizing true WCAG 2.1 contrast ratio."""
    dark_col = dark_hex if dark_hex is not None else NCS_PALETTE["ink"]
    bg_lum = _relative_luminance(rgba[:3])
    dark_lum = _relative_luminance(mcolors.to_rgb(dark_col))
    contrast_white = 1.05 / (bg_lum + 0.05)
    contrast_dark = (max(bg_lum, dark_lum) + 0.05) / (min(bg_lum, dark_lum) + 0.05)
    return "white" if contrast_white > contrast_dark else dark_col


def _blend_with_white(color: str, weight_color: float = 0.09) -> str:
    """Blend a color with white for ultra-soft editorial tinted strips."""
    rgb = np.asarray(mcolors.to_rgb(color), dtype=float)
    w = float(np.clip(weight_color, 0.0, 1.0))
    return mcolors.to_hex(np.clip(rgb * w + (1.0 - w) * 1.0, 0.0, 1.0))


def _format_stratum_label(atlas: str, benchmark: str, assay_group: str, n: int, k: int) -> str:
    """Concise NCS row label matching the 14-stratum global Pareto table."""
    bm_map = {
        "MegaScale": r"MegaScale $\Delta\Delta G$",
        "FireProtDB_ddG": r"FP-$\Delta\Delta G$",
        "FireProtDB_dTm": r"FP-$\Delta T_m$",
        "ProteinGym": "PGym",
    }
    ag_map = {
        "Abundance": "Abund",
        "Activity_Binding": "Act/Bind",
        "Stability": "",
    }
    bm = bm_map.get(benchmark, benchmark)
    ag = ag_map.get(assay_group, assay_group)
    tag = f"{bm} {ag}".strip()
    return f"{atlas} · {tag} (n={n}, k={k})"


def _draw_left_accent_strip(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    accent_color: str,
    bg_color: str,
    *,
    bar_width_pt: float = 2.5,
    transform: Optional[Any] = None,
    zorder: float = 3.0,
) -> Tuple[float, float]:
    """Draw a borderless soft tinted strip with a crisp left accent bar (no 4-sided outline).

    Returns (text_x_start, y_center) in `transform` coordinates.
    """
    tr = transform if transform is not None else ax.transAxes
    fig = ax.get_figure()
    # Convert exact point width of the left accent bar to data/axes width
    if tr is ax.transAxes:
        ax_w_pt = max(ax.get_position().width * fig.get_figwidth() * 72.0, 10.0)
        bar_w = bar_width_pt / ax_w_pt
    else:
        xlim = ax.get_xlim()
        ax_w_pt = max(ax.get_position().width * fig.get_figwidth() * 72.0, 10.0)
        bar_w = (bar_width_pt / ax_w_pt) * (xlim[1] - xlim[0])

    rect = mpatches.Rectangle(
        (x, y), w, h,
        facecolor=bg_color, edgecolor="none",
        transform=tr, zorder=zorder, clip_on=False,
    )
    ax.add_patch(rect)

    bar = mpatches.Rectangle(
        (x, y), bar_w, h,
        facecolor=accent_color, edgecolor="none",
        transform=tr, zorder=zorder + 0.5, clip_on=False,
    )
    ax.add_patch(bar)
    return x + bar_w, y + 0.5 * h


# ---------------------------------------------------------------------------
# Extended Data Figure 1 — Cohort attrition, quarantine, & 3-atlas cards
# ---------------------------------------------------------------------------
def build_ed_fig_1(data: Dict[str, Any], out_dir: Path) -> Path:
    """Build ed_fig_ncs_1.pdf (a, b, c; 7.09 x 4.92 in)."""
    apply_ncs_style()

    ta: pd.DataFrame = data["test_a"]
    cohort: Dict[str, Any] = data.get("cohort_summary") or {}
    master: Dict[str, Any] = data.get("master_metrics") or {}
    labels_sum: Dict[str, Any] = data.get("exp_labels_summary") or {}
    tb_sum: Optional[pd.DataFrame] = data.get("test_b_summary")

    master_cs = master.get("cohort_summary", {}) if isinstance(master, dict) else {}
    master_bs = master.get("benchmark_summary", {}) if isinstance(master, dict) else {}
    master_ls = master.get("labels_summary", {}) if isinstance(master, dict) else {}

    # Strict quarantine counts (never print the quarantined cohort's brand name!)
    fp_cohorts = (
        master_ls.get("FireProtDB", {}).get("cohorts", {})
        or labels_sum.get("FireProtDB", {}).get("cohorts", {})
    )
    pfam_excl_prot = 184
    pfam_excl_sites = 17280
    for k_name, v_dict in fp_cohorts.items():
        if "pfam" in k_name.lower() or "dom" in k_name.lower():
            pfam_excl_prot = int(v_dict.get("passed_proteins", pfam_excl_prot))
            pfam_excl_sites = int(v_dict.get("total_valid_sites", pfam_excl_sites))

    tsub_excl = int(
        master_ls.get("ProteinGym", {}).get(
            "tsuboyama_overlap_passed_excluded_from_union",
            labels_sum.get("ProteinGym", {}).get(
                "tsuboyama_overlap_passed_excluded_from_union", 23
            ),
        )
    )

    n_manifest_unique = int(cohort.get("unique_prot_keys_total", master_cs.get("unique_prot_keys_total", 726)))
    n_canonical_pairs = int(cohort.get("canonical_pairs_total", master_cs.get("canonical_pairs_total", 883)))
    n_clean_entries = int(master_bs.get("n_unique_proteins", 161))
    n_clean_uniprot = 144
    n_clean_clusters = int(master_bs.get("n_unique_clusters_30pct", 124))
    n_clean_sites = int(master_bs.get("n_total_rows", 25488))
    n_union_pairs = int(
        master_ls.get("union_zero_double_count", {}).get("unique_cohort_entry_pairs", 173)
    )
    n_cross_ff_manifest = int(master_cs.get("cross_ff_unique_prot_keys", cohort.get("cross_ff_unique_prot_keys", 128)))
    if tb_sum is not None and "benchmark" in tb_sum.columns:
        pooled_tb = tb_sum[tb_sum["benchmark"] == "ALL_POOLED"]
        n_cross_ff_paired = int(pooled_tb["n_unique_proteins"].sum()) if len(pooled_tb) else 19
    else:
        n_cross_ff_paired = 19

    # Panel a matrix (3 atlases x 4 benchmarks) from test_a RSA rows
    rsa_df = ta[ta["predictor"] == "rsa"].copy()
    atlas_order = ["ATLAS", "MISATO", "mdCATH"]
    atlas_labels = [
        "ATLAS\n(300 K NPT)",
        "MISATO\n(300 K Holo)",
        "mdCATH\n(320 K NVT)",
    ]
    bm_order = ["MegaScale", "ProteinGym", "FireProtDB_ddG", "FireProtDB_dTm"]
    bm_labels = [
        "MegaScale\n" + r"($\Delta\Delta G$)",
        "ProteinGym\n(DMS)",
        "FireProtDB\n" + r"($\Delta\Delta G$)",
        "FireProtDB\n" + r"($\Delta T_m$)",
    ]

    mat_n = np.full((len(atlas_order), len(bm_order)), np.nan, dtype=float)
    mat_cl = np.full((len(atlas_order), len(bm_order)), np.nan, dtype=float)
    for i, a in enumerate(atlas_order):
        for j, b in enumerate(bm_order):
            sub = rsa_df[(rsa_df["atlas"] == a) & (rsa_df["benchmark"] == b)]
            if len(sub) > 0:
                mat_n[i, j] = float(sub["n_proteins"].sum())
                mat_cl[i, j] = float(sub["n_clusters"].sum())

    # Exact 180 mm (7.09 in) double-column canvas
    fig = plt.figure(figsize=(NCS_DOUBLE_COL, 4.92))

    ax_a = fig.add_axes([0.115, 0.495, 0.345, 0.390])
    ax_cbar = fig.add_axes([0.115, 0.405, 0.345, 0.022])
    ax_b = fig.add_axes([0.625, 0.465, 0.355, 0.420])
    ax_c = fig.add_axes([0.020, 0.028, 0.960, 0.242])

    # --- Panel a: 3x4 clean cohort heatmap ---
    cmap = plt.get_cmap("Blues")
    norm = mcolors.PowerNorm(gamma=0.62, vmin=0.0, vmax=50.0)

    n_rows, n_cols = mat_n.shape
    for i in range(n_rows):
        for j in range(n_cols):
            val = mat_n[i, j]
            cl = mat_cl[i, j]
            if np.isfinite(val):
                rgba = cmap(norm(val))
                rect = mpatches.Rectangle(
                    (j, i), 1.0, 1.0,
                    facecolor=rgba, edgecolor="white", linewidth=1.25, zorder=2,
                )
                ax_a.add_patch(rect)
                txt_col = _contrast_text_color(rgba)
                # v7.1: boost primary count weight/size vs muted (cl.) secondary cue
                ax_a.text(
                    j + 0.5, i + 0.40, f"{int(val)}",
                    ha="center", va="center", fontsize=7.8, fontweight="bold",
                    color=txt_col, zorder=3,
                )
                ax_a.text(
                    j + 0.5, i + 0.68, f"({int(cl)} cl.)",
                    ha="center", va="center", fontsize=5.15, fontweight="normal",
                    color=txt_col, alpha=0.82, zorder=3,
                )
            else:
                rect = mpatches.Rectangle(
                    (j, i), 1.0, 1.0,
                    facecolor="#ECEFF3", edgecolor="white", linewidth=1.25,
                    hatch="///", zorder=2,
                )
                ax_a.add_patch(rect)
                ax_a.text(
                    j + 0.5, i + 0.42, "—",
                    ha="center", va="center", fontsize=7.2, fontweight="bold",
                    color="#64748B", zorder=3,
                )
                ax_a.text(
                    j + 0.5, i + 0.68, "No overlap",
                    ha="center", va="center", fontsize=4.8, style="italic",
                    color="#64748B", zorder=3,
                )

    ax_a.set_xlim(0, n_cols)
    ax_a.set_ylim(n_rows, 0)
    ax_a.set_xticks(np.arange(n_cols) + 0.5)
    ax_a.set_xticklabels(bm_labels, fontsize=5.85)
    ax_a.set_yticks(np.arange(n_rows) + 0.5)
    ax_a.set_yticklabels(atlas_labels, fontsize=6.05)
    ax_a.tick_params(axis="both", length=2.2, pad=2.5)
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax_cbar, orientation="horizontal")
    cb.set_ticks([0, 5, 15, 30, 50])
    cb.ax.tick_params(labelsize=5.7, length=2.0, pad=1.8)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor(NCS_PALETTE["spine"])
    cb.set_label("Assay entries (n)", fontsize=6.2, labelpad=3.0)
    fig.text(
        0.115, 0.338,
        "Panel a cell sums: 174 entries / 152 clusters (assays reused across atlases);\nunique totals: 161 entries / 124 clusters.",
        ha="left", va="top", fontsize=5.0, linespacing=1.25, color=NCS_PALETTE["muted"],
    )

    style_panel(
        ax_a, "a",
        f"Clean cohort ({n_clean_entries} entries; {n_clean_uniprot} prot.; {n_clean_clusters} cl.)",
        pad=7.0, letter_x=-0.275, title_x=-0.215,
    )

    # --- Panel b: Strict deduplication & quarantine funnel ---
    funnel_labels = [
        "Cross-FF paired",
        "Cross-FF manifest",
        "30%-id clusters",
        "Clean UniProt",
        "Clean entries",
        "Manifest unique",
    ]
    funnel_vals = [
        n_cross_ff_paired,
        n_cross_ff_manifest,
        n_clean_clusters,
        n_clean_uniprot,
        n_clean_entries,
        n_manifest_unique,
    ]
    funnel_colors = [
        NCS_PALETTE["atlas"],
        NCS_PALETTE["misato"],
        "#56B4E9",
        "#0F3047",
        NCS_PALETTE["ai"],
        "#808A95",
    ]
    # Slightly more breathing room around the primary/cross-FF dashed divider (y = 1.60)
    y_positions = np.array([0.0, 0.90, 2.32, 3.20, 4.08, 4.96])

    ax_b.grid(axis="x", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)
    ax_b.barh(
        y_positions, funnel_vals, height=0.56,
        color=funnel_colors, edgecolor="none", zorder=2,
    )
    for yp, val in zip(y_positions, funnel_vals):
        ax_b.text(
            val + 14.0, yp, f"{val}",
            ha="left", va="center", fontsize=6.05, fontweight="bold",
            color=NCS_PALETTE["ink"], zorder=3,
        )

    # Divider between primary cohort and cross-FF track with crisp vertical whitespace
    ax_b.axhline(1.60, color="#94A3B8", ls="--", lw=0.70, zorder=1)
    ax_b.text(
        895, 1.77, "Primary cohort", ha="right", va="bottom",
        fontsize=5.35, style="italic", color=NCS_PALETTE["muted"],
    )
    ax_b.text(
        895, 1.43, "Cross-FF track", ha="right", va="top",
        fontsize=5.35, style="italic", color=NCS_PALETTE["muted"],
    )

    # v7.1: Pale-rose tint (#FEF2F2) + 2.5 pt #B91C1C left accent bar, NO 4-sided border,
    # strictly LEFT-ALIGNED bullet lines with generous internal padding!
    q_x, q_y, q_w, q_h = 268.0, 2.18, 638.0, 2.12
    tx_start, _ = _draw_left_accent_strip(
        ax_b, q_x, q_y, q_w, q_h,
        accent_color="#B91C1C",
        bg_color="#FEF2F2",
        bar_width_pt=2.5,
        transform=ax_b.transData,
        zorder=3.5,
    )
    pad_txt_x = 16.0
    q_lines = [
        ("Quarantined (excluded):", "bold", "#991B1B"),
        (f"• Pfam-imputed excl. ({pfam_excl_prot} prot.; {pfam_excl_sites:,} sites)", "normal", NCS_PALETTE["ink"]),
        (f"• Tsuboyama-overlap excl. ({tsub_excl} assays)", "normal", NCS_PALETTE["ink"]),
        (f"Clean: {n_clean_sites:,} sites · {n_union_pairs} pairs", "semibold", "#334155"),
        (f"{n_canonical_pairs} canonical pairs", "semibold", "#334155"),
    ]
    line_ys = [3.98, 3.55, 3.13, 2.71, 2.38]
    for (line_txt, fw, col), ly in zip(q_lines, line_ys):
        ax_b.text(
            tx_start + pad_txt_x, ly, line_txt,
            ha="left", va="center", fontsize=5.10, fontweight=fw,
            color=col, zorder=4.5,
        )

    ax_b.set_yticks(y_positions)
    ax_b.set_yticklabels(funnel_labels, fontsize=6.0)
    ax_b.set_xlim(0, 915)
    ax_b.set_ylim(-0.55, 5.55)
    ax_b.set_xticks([0, 200, 400, 600, 800])
    ax_b.set_xlabel("Count (proteins / entries / clusters)", fontsize=6.3)
    ax_b.tick_params(axis="x", labelsize=5.9)
    style_panel(
        ax_b, "b",
        "Strict deduplication & quarantine funnel",
        pad=7.0, letter_x=-0.30, title_x=-0.24,
    )

    # --- Panel c: Full-width symmetric 3-atlas context cards (v7.1 soft editorial) ---
    ax_c.set_axis_off()
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)

    ax_c.text(
        0.0, 1.07, "c",
        transform=ax_c.transAxes, ha="left", va="bottom",
        fontsize=8.2, fontweight="bold", color=NCS_PALETTE["ink"], clip_on=False,
    )
    ax_c.text(
        0.022, 1.075, "Matched three-atlas MD ensemble context",
        transform=ax_c.transAxes, ha="left", va="bottom",
        fontsize=7.3, fontweight="semibold", color=NCS_PALETTE["ink"], clip_on=False,
    )
    ax_c.text(
        1.0, 1.075,
        "Evaluated strictly per atlas on matched protein sets (never pooled across incompatible MD ensembles)",
        transform=ax_c.transAxes, ha="right", va="bottom",
        fontsize=5.55, style="italic", color=NCS_PALETTE["muted"], clip_on=False,
    )

    gap = 0.018
    card_w_base = (1.0 - 2.0 * gap) / 3.0
    card_w3 = card_w_base * 1.15
    card_w12 = (1.0 - 2.0 * gap - card_w3) / 2.0
    cards = [
        {
            "x": 0.0,
            "w": card_w12,
            "title": "ATLAS · full-length apo (300 K NPT)",
            "subtitle": "CHARMM36m · 3 × 100 ns explicit solvent",
            "accent": NCS_PALETTE["atlas"],
            "bg": "#EDF8F4",
            "lines": [
                "Scaling cohort: 81 chains (14,963 res.)",
                "Wet-lab entries: 18 (16 unique cl. sums)",
                "Strata: MegaScale 7 · PGym 6 · FP-ddG 5",
                "Compute: 1.73 × 10⁵ s (~48 GPU-h / prot.)",
            ],
            "kpi": "Single-T ICC(1,3) = 0.931 (IQR 0.87–0.97)",
        },
        {
            "x": card_w12 + gap,
            "w": card_w12,
            "title": "MISATO · holo complexes (300 K)",
            "subtitle": "AMBER ff14SB + GAFF2 · 10 ns holo MD",
            "accent": NCS_PALETTE["misato"],
            "bg": "#FEF7E8",
            "lines": [
                "Scaling cohort: 350 cx. (124,849 res.)",
                "Explicit ligands (pocket ≤6 Å; 5,909 res.)",
                "Strata: PGym 47 · ddG 17 · dTm 13 · MS 9",
                "Compute: 1.30 × 10⁴ s (~3.6 GPU-h / prot.)",
            ],
            "kpi": "Pocket/Distal RMSF = 0.870× (holo restraint)",
        },
        {
            "x": 2.0 * card_w12 + 2.0 * gap,
            "w": card_w3,
            "title": "mdCATH · isolated domains (320 K)",
            "subtitle": "CHARMM22* · 5 × up to 500 ns (mean 464 ± 76 ns)",
            "accent": NCS_PALETTE["mdcath"],
            "bg": "#FDF2EC",
            "lines": [
                "Scaling cohort: 5,398 domains (4 folds)",
                "Wet-lab entries: 70 (37 MS · 14 ddG)",
                "Strata: MS 37 · ddG 14 · PGym 12 · dTm 7",
                "Compute: 1.38 × 10⁶ s vs 4.32 × 10⁶ s (3T)",
            ],
            "kpi": "320 K ICC(1,5) = 0.948 vs 3T slope 0.494",
        },
    ]

    for c in cards:
        # Soft outer border (#E2E8F0, 0.6 pt) matching Fig. 6b; badge=None so we draw left-accent strip
        cw = c["w"]
        draw_sop_card(
            ax_c, c["x"], 0.02, cw, 0.95,
            title=c["title"],
            subtitle=c["subtitle"],
            body_lines=c["lines"],
            accent_color=c["accent"],
            badge=None,
            border_color="#E2E8F0",
            border_lw=0.60,
            title_fontsize=6.25,
            subtitle_fontsize=5.45,
            body_fontsize=5.35,
            accent_height_frac=0.052,
            line_spacing=0.125,
            pad_x=0.042,
            pad_top=0.165,
            transform=ax_c.transAxes,
        )
        # v7.1: soft tinted strip + 2.5 pt left accent bar replacing 4-sided KPI outline
        pad_x = 0.042
        kx = c["x"] + cw * pad_x
        kw = cw * (1.0 - 2.0 * pad_x)
        ky = 0.02 + 0.95 * 0.055
        kh = 0.95 * 0.132
        tx_kpi, ty_kpi = _draw_left_accent_strip(
            ax_c, kx, ky, kw, kh,
            accent_color=c["accent"],
            bg_color=c["bg"],
            bar_width_pt=2.5,
            transform=ax_c.transAxes,
            zorder=3.2,
        )
        ax_c.text(
            tx_kpi + 0.011, ty_kpi, c["kpi"],
            transform=ax_c.transAxes, ha="left", va="center",
            fontsize=5.20, fontweight="bold", color=NCS_PALETTE["ink"],
            zorder=4.0,
        )

    out_pdf = out_dir / "ed_fig_ncs_1.pdf"
    save_ncs_pdf(fig, out_pdf, pad_inches=0.05, check_domainome=True)
    plt.close(fig)
    return out_pdf


# ---------------------------------------------------------------------------
# Extended Data Figure 2 — Complete 14-stratum global Pareto dual heatmap
# ---------------------------------------------------------------------------
def build_ed_fig_2(data: Dict[str, Any], out_dir: Path) -> Path:
    """Build ed_fig_ncs_2.pdf (a, b; 7.09 x 4.54 in)."""
    apply_ncs_style()

    ta: pd.DataFrame = data["test_a"]

    stratum_order: List[Tuple[str, str, str]] = [
        ("mdCATH", "MegaScale", "Stability"),
        ("mdCATH", "FireProtDB_ddG", "Stability"),
        ("mdCATH", "FireProtDB_dTm", "Stability"),
        ("mdCATH", "ProteinGym", "Abundance"),
        ("mdCATH", "ProteinGym", "Activity_Binding"),
        ("MISATO", "MegaScale", "Stability"),
        ("MISATO", "FireProtDB_ddG", "Stability"),
        ("MISATO", "FireProtDB_dTm", "Stability"),
        ("MISATO", "ProteinGym", "Abundance"),
        ("MISATO", "ProteinGym", "Activity_Binding"),
        ("ATLAS", "MegaScale", "Stability"),
        ("ATLAS", "FireProtDB_ddG", "Stability"),
        ("ATLAS", "ProteinGym", "Abundance"),
        ("ATLAS", "ProteinGym", "Activity_Binding"),
    ]

    col_specs: List[Tuple[str, str, Dict[str, str]]] = [
        ("RSA\n~1.0 s", "static", {"ATLAS": "rsa", "MISATO": "rsa", "mdCATH": "rsa"}),
        ("AFDB v6 pLDDT\n~1.0 s", "static", {"ATLAS": "plddt", "MISATO": "plddt", "mdCATH": "plddt"}),
        ("12 Å Cont.\n~1.0 s", "static", {"ATLAS": "contacts_12A", "MISATO": "contacts_12A", "mdCATH": "contacts_12A"}),
        ("ESM-2 650M\n3.5 s", "ai", {"ATLAS": "esm2_650m", "MISATO": "esm2_650m", "mdCATH": "esm2_650m"}),
        ("SaProt 650M\n4.5 s", "ai", {"ATLAS": "saprot", "MISATO": "saprot", "mdCATH": "saprot"}),
        ("PMPNN-bb\n1.5 s", "ai", {"ATLAS": "proteinmpnn_bb", "MISATO": "proteinmpnn_bb", "mdCATH": "proteinmpnn_bb"}),
        ("TMPNN\u2020\n2.0 s", "ai", {"ATLAS": "thermompnn", "MISATO": "thermompnn", "mdCATH": "thermompnn"}),
        ("RSA+SaProt\n5.5 s", "ai", {"ATLAS": "fusion_rsa_saprot", "MISATO": "fusion_rsa_saprot", "mdCATH": "fusion_rsa_saprot"}),
        ("Single-T MD\n3.6–384 h", "md", {
            "ATLAS": "rmsf_atlas_300k_npt",
            "MISATO": "rmsf_misato_amber_holo",
            "mdCATH": "rmsf_mdcath_320k_nvt",
        }),
        ("3T Slope\n1,200 h", "md", {"mdCATH": "slope_mdcath_320_379"}),
        ("AI+MD\nFusion", "fusion", {
            "ATLAS": "fusion_saprot_atlas",
            "MISATO": "fusion_saprot_misato",
            "mdCATH": "fusion_esm2_650m_mdcath",
        }),
    ]

    n_rows = len(stratum_order)
    n_cols = len(col_specs)
    mat_rho = np.full((n_rows, n_cols), np.nan, dtype=float)
    mat_auc = np.full((n_rows, n_cols), np.nan, dtype=float)
    row_labels: List[str] = []

    for i, (atlas, bm, ag) in enumerate(stratum_order):
        sub = ta[(ta["atlas"] == atlas) & (ta["benchmark"] == bm) & (ta["assay_group"] == ag)]
        if len(sub) == 0:
            row_labels.append(f"{atlas} · {bm} {ag}")
            continue
        r0 = sub.iloc[0]
        row_labels.append(_format_stratum_label(atlas, bm, ag, int(r0["n_proteins"]), int(r0["n_clusters"])))
        for j, (_, _, pred_map) in enumerate(col_specs):
            pred = pred_map.get(atlas)
            if pred is None:
                continue
            m = sub[sub["predictor"] == pred]
            if len(m) > 0:
                mat_rho[i, j] = float(m["mean_spearman_rho"].iloc[0])
                mat_auc[i, j] = float(m["auroc_tieaware"].iloc[0])

    # Exact 7.09 x 4.54 in canvas — extra top room for minimal column-group brackets
    fig = plt.figure(figsize=(NCS_DOUBLE_COL, 4.54))
    ax_a = fig.add_axes([0.230, 0.210, 0.352, 0.660])
    ax_b = fig.add_axes([0.625, 0.210, 0.352, 0.660])
    cax_a = fig.add_axes([0.230, 0.056, 0.352, 0.022])
    cax_b = fig.add_axes([0.625, 0.056, 0.352, 0.022])

    col_labels = [c[0] for c in col_specs]
    panels = [
        (ax_a, cax_a, mat_rho, 0.0, 0.86, [0.0, 0.2, 0.4, 0.6, 0.8], "a",
         r"Mean per-protein Spearman $\rho$ (14 strata)", True),
        (ax_b, cax_b, mat_auc, 0.45, 0.95, [0.5, 0.6, 0.7, 0.8, 0.9], "b",
         "Tie-aware AUROC (14 strata)", False),
    ]

    cmap = plt.get_cmap("YlGnBu")

    for ax, cax, mat, vmin, vmax, cticks, letter, title, show_ylabels in panels:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        for i in range(n_rows):
            row_vals = mat[i, :]
            rmax = np.nanmax(row_vals) if np.any(np.isfinite(row_vals)) else np.nan
            for j in range(n_cols):
                v = mat[i, j]
                if np.isfinite(v):
                    rgba = cmap(norm(v))
                    rect = mpatches.Rectangle(
                        (j, i), 1.0, 1.0,
                        facecolor=rgba, edgecolor="white", linewidth=0.45, zorder=1,
                    )
                    ax.add_patch(rect)
                    is_max = np.isfinite(rmax) and abs(v - rmax) < 1e-4
                    # v7.1: true WCAG 2.1 linearized luminance contrast (fixes mid-teal 0.71/0.72/0.76)
                    txt_col = _contrast_text_color(rgba)
                    ax.text(
                        j + 0.5, i + 0.5, f"{v:.2f}",
                        ha="center", va="center",
                        fontsize=4.95 if is_max else 4.80,
                        fontweight="bold" if is_max else "normal",
                        color=txt_col, zorder=3,
                    )
                    if is_max:
                        hl = mpatches.Rectangle(
                            (j + 0.045, i + 0.045), 0.91, 0.91,
                            facecolor="none", edgecolor=NCS_PALETTE["mdcath"],
                            linewidth=1.75, zorder=4,
                        )
                        ax.add_patch(hl)
                else:
                    rect = mpatches.Rectangle(
                        (j, i), 1.0, 1.0,
                        facecolor="#EEF1F4", edgecolor="white", linewidth=0.45, zorder=1,
                    )
                    ax.add_patch(rect)
                    ax.text(
                        j + 0.5, i + 0.5, "—",
                        ha="center", va="center", fontsize=5.2,
                        color=NCS_PALETTE["muted"], zorder=2,
                    )

        # v7.1: Bold inter-atlas horizontal separators (white hairline gap + 1.8 pt #334155)
        for y_div in [5.0, 10.0]:
            ax.axhline(y_div, color="white", lw=2.8, zorder=2.5)
            ax.axhline(y_div, color="#334155", lw=1.8, zorder=2.6)

        # Dashed vertical divider separating 8 fast Static/AI columns from 3 MD/Fusion columns
        ax.axvline(8.0, color="#334155", ls="--", lw=0.85, zorder=5)

        # v7.1: Subtle top column-group brackets ("Stage 1 Static/AI (≤ 5.5 s)" vs "MD / Fusion")
        brk_y = -0.30
        brk_tick = 0.16
        # Left bracket: cols 0.08 .. 7.92
        ax.plot([0.08, 0.08, 7.92, 7.92], [brk_y + brk_tick, brk_y, brk_y, brk_y + brk_tick],
                color="#64748B", lw=0.65, clip_on=False, zorder=5)
        ax.text(4.0, brk_y - 0.16, "Stage 1 Static/AI (≤ 5.5 s)",
                ha="center", va="bottom", fontsize=5.1, fontweight="semibold",
                color="#334155", clip_on=False)
        # Right bracket: cols 8.08 .. 10.92
        ax.plot([8.08, 8.08, 10.92, 10.92], [brk_y + brk_tick, brk_y, brk_y, brk_y + brk_tick],
                color="#64748B", lw=0.65, clip_on=False, zorder=5)
        ax.text(9.5, brk_y - 0.16, "MD / Fusion",
                ha="center", va="bottom", fontsize=5.1, fontweight="semibold",
                color="#334155", clip_on=False)

        ax.set_xlim(0, n_cols)
        ax.set_ylim(n_rows, 0)
        ax.set_xticks(np.arange(n_cols) + 0.5)
        ax.set_xticklabels(col_labels, rotation=42, ha="right", rotation_mode="anchor", fontsize=5.15, linespacing=1.05)
        ax.tick_params(axis="x", length=2.0, pad=1.8)

        if show_ylabels:
            ax.set_yticks(np.arange(n_rows) + 0.5)
            ax.set_yticklabels(row_labels, fontsize=5.35)
            ax.tick_params(axis="y", length=2.0, pad=2.5)
        else:
            ax.set_yticks([])

        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.55)
            sp.set_edgecolor(NCS_PALETTE["spine"])

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_ticks(cticks)
        cb.ax.tick_params(labelsize=5.5, length=2.0, pad=1.5)
        cb.outline.set_linewidth(0.50)
        cb.outline.set_edgecolor(NCS_PALETTE["spine"])

        style_panel(
            ax, letter, title,
            pad=18.5,
            letter_x=-0.56 if show_ylabels else 0.0,
            title_x=-0.49 if show_ylabels else 0.070,
        )

    fig.text(
        0.5, 0.008,
        "\u2020ThermoMPNN is trained on MegaScale \u0394\u0394G; MegaScale rows reflect in-corpus evaluation.",
        ha="center", va="bottom", fontsize=5.0, color=NCS_PALETTE["muted"],
    )
    out_pdf = out_dir / "ed_fig_ncs_2.pdf"
    save_ncs_pdf(fig, out_pdf, pad_inches=0.05, check_domainome=True)
    plt.close(fig)
    return out_pdf


# ---------------------------------------------------------------------------
# Extended Data Figure 3 — Analytical kappa parity & cross-atlas burial scaling
# ---------------------------------------------------------------------------
def build_ed_fig_3(data: Dict[str, Any], v505_fig_dir: Path, out_dir: Path) -> Path:
    """Build ed_fig_ncs_3.pdf (a, b; 7.09 x 3.80 in).

    Panel b reads ONLY from `v62_ncs_cross_atlas_scaling_generalization.json` (with
    no dependence on large raw residue TSVs) so it never fails or renders blank.
    """
    apply_ncs_style()

    scaling: Dict[str, Any] = data["scaling"]
    dist = scaling["cross_atlas_consistency"]["distributions"]
    atlas_d = dist["ATLAS_CHARMM36m_300K_NPT"]
    misato_d = dist["MISATO_AMBER_ff14SB_300K_Holo"]

    atlas_rho = atlas_d["within_chain_rho_rmsf_rsa"]
    misato_rho = misato_d["within_complex_rho_rmsf_rsa"]

    atlas_n_ch = int(atlas_d["n_chains"])
    atlas_n_res = int(atlas_d["n_residues"])
    misato_n_cx = int(misato_d["n_complexes"])
    misato_n_res = int(misato_d["n_residues"])

    atlas_exp_core = float(atlas_d["exposed_to_core_median_ratio"])
    misato_exp_core = float(misato_d["exposed_to_core_median_ratio"])
    misato_pock_dist = float(misato_d["pocket_to_nonpocket_median_ratio"])

    fig = plt.figure(figsize=(NCS_DOUBLE_COL, 3.80))

    # Left: Panel a — crisp 600-DPI crop of analytical kappa out-of-sample parity
    ax_a = fig.add_axes([0.025, 0.085, 0.385, 0.810])

    # Right top: Panel b (horizontal burial-flexibility rho bars)
    ax_bt = fig.add_axes([0.555, 0.560, 0.420, 0.305])
    # Right bottom: Panel b (vertical median RMSF ratio bars)
    ax_bb = fig.add_axes([0.555, 0.130, 0.420, 0.285])

    # Resolve v505_fig3_encoding.pdf explicitly from v505_fig_dir first
    fig3_pdf = resolve_input(
        [v505_fig_dir, data["paths"]["scaling"].parent if data["paths"].get("scaling") else None],
        ["v505_fig3_encoding.pdf", "fig3_encoding.pdf"],
        required=False,
    )
    # Whiteout the outlined legacy stats box in the bottom-right corner of the scatter
    # so we can replace it with a crisp v7.1 borderless translucent pill.
    # Full-page fractional coords in v505_fig3_encoding.pdf (crop is 0.648..0.995 x 0.135..0.975)
    stats_whiteout = [(0.848, 0.720, 0.985, 0.830)]
    render_v505_crop(
        ax_a,
        fig3_pdf,
        frac_box=(0.648, 0.135, 0.995, 0.975),
        dpi=600,
        whiteout_boxes=stats_whiteout,
        panel_letter=None,
        title=None,
        fallback_note="Analytical κ parity\n(r = 0.834, n = 185)\nv505_fig3_encoding.pdf missing",
    )
    # v7.1: Borderless translucent stats pill replacing outlined gray box
    ax_a.text(
        0.945, 0.205,
        "r = 0.834 (n = 185)\ndashed: y = x",
        transform=ax_a.transAxes,
        ha="right", va="bottom",
        fontsize=5.35, fontweight="semibold", color=NCS_PALETTE["ink"],
        linespacing=1.25,
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="#F1F5F9",
            edgecolor="none",
            alpha=0.90,
        ),
        zorder=6,
    )
    # C10: explicit kappa prediction formula as a panel-a subtitle annotation
    ax_a.text(
        0.065, 1.002,
        r"$\kappa = \mathrm{sd}(\mathrm{RMSF}_{320}) / \mathrm{sd}(\mathrm{RMSF}_{450})$ (predicted from reps 1–3)",
        transform=ax_a.transAxes,
        ha="left", va="bottom",
        fontsize=4.25, color=NCS_PALETTE["muted"],
        zorder=6,
    )
    # v7.1: Whisper-light muted directional corner cues for instant parity interpretation
    ax_a.text(
        0.245, 0.735, "Observed > pred.",
        transform=ax_a.transAxes, ha="left", va="top",
        fontsize=4.95, style="italic", color="#64748B", alpha=0.88,
        zorder=5,
    )
    ax_a.text(
        0.940, 0.340, "Observed < pred.",
        transform=ax_a.transAxes, ha="right", va="bottom",
        fontsize=4.95, style="italic", color="#64748B", alpha=0.88,
        zorder=5,
    )

    ax_a.text(
        -0.02, 1.035, "a",
        transform=ax_a.transAxes, ha="left", va="bottom",
        fontsize=8.2, fontweight="bold", color=NCS_PALETTE["ink"], clip_on=False,
    )
    ax_a.text(
        0.065, 1.040, r"Analytical $\kappa$ parity ($r = 0.834$, $n = 185$)",
        transform=ax_a.transAxes, ha="left", va="bottom",
        fontsize=7.1, fontweight="semibold", color=NCS_PALETTE["ink"], clip_on=False,
    )

    # --- Panel b (top): Within-protein Spearman rho(RMSF, RSA) ---
    y_pos = np.array([1.0, 0.0])
    medians = [float(atlas_rho["median"]), float(misato_rho["median"])]
    q25s = [float(atlas_rho["q25"]), float(misato_rho["q25"])]
    q75s = [float(atlas_rho["q75"]), float(misato_rho["q75"])]
    bar_cols = [NCS_PALETTE["atlas"], NCS_PALETTE["misato"]]
    y_labels = [
        f"ATLAS ({atlas_n_ch} ch.,\n{atlas_n_res:,} res.)",
        f"MISATO ({misato_n_cx} cx.,\n{misato_n_res:,} res.)",
    ]

    ax_bt.grid(axis="x", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)
    ax_bt.barh(y_pos, medians, height=0.52, color=bar_cols, edgecolor="none", zorder=2)

    xerr_lo = [m - lo for m, lo in zip(medians, q25s)]
    xerr_hi = [hi - m for m, hi in zip(medians, q75s)]
    ax_bt.errorbar(
        medians, y_pos,
        xerr=[xerr_lo, xerr_hi],
        fmt="none", ecolor=NCS_PALETTE["ink"], elinewidth=1.05, capsize=2.8, capthick=1.05,
        zorder=4,
    )

    for yp, m, lo, hi in zip(y_pos, medians, q25s, q75s):
        ax_bt.text(
            hi + 0.020, yp,
            f"{m:.3f} (IQR {lo:.2f}–{hi:.2f})",
            ha="left", va="center", fontsize=5.65, fontweight="bold",
            color=NCS_PALETTE["ink"], zorder=5,
        )

    ax_bt.set_yticks(y_pos)
    ax_bt.set_yticklabels(y_labels, fontsize=6.0)
    # v7.1: tightened xlim from 1.15 to 1.00 (zero dead whitespace, full IQR label clearance)
    ax_bt.set_xlim(0.0, 1.02)
    ax_bt.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_bt.set_ylim(-0.55, 1.55)
    ax_bt.set_xlabel(r"Within-protein Spearman $\rho$(RMSF, RSA)", fontsize=6.4, labelpad=2.5)
    ax_bt.text(
        -0.30, 1.19, "b",
        transform=ax_bt.transAxes, ha="left", va="bottom",
        fontsize=8.2, fontweight="bold", color=NCS_PALETTE["ink"], clip_on=False,
    )
    ax_bt.text(
        -0.22, 1.195, "Cross-atlas burial–flexibility scaling",
        transform=ax_bt.transAxes, ha="left", va="bottom",
        fontsize=7.1, fontweight="semibold", color=NCS_PALETTE["ink"], clip_on=False,
    )

    # --- Panel b (bottom): Median RMSF ratios ---
    x_pos = np.array([0.0, 1.0, 2.0])
    ratio_vals = [atlas_exp_core, misato_exp_core, misato_pock_dist]
    ratio_cols = [NCS_PALETTE["atlas"], NCS_PALETTE["misato"], NCS_PALETTE["ai"]]
    ratio_labels = [
        "ATLAS\nExposed / Core",
        "MISATO\nExposed / Core",
        "MISATO\n" + r"Pocket $\leq 6$ Å / Distal" + "\n(unadjusted)",
    ]

    ax_bb.grid(axis="y", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)
    ax_bb.axhline(1.0, color="#64748B", ls="--", lw=0.78, zorder=1.5)
    ax_bb.bar(x_pos, ratio_vals, width=0.52, color=ratio_cols, edgecolor="none", zorder=2)

    # v7.1: Unify ALL three value placements above the bar cleanly
    for xp, rv in zip(x_pos, ratio_vals):
        if rv >= 1.0:
            ax_bb.text(
                xp, rv + 0.06, f"{rv:.3f}×",
                ha="center", va="bottom", fontsize=6.05, fontweight="bold",
                color=NCS_PALETTE["ink"], zorder=4,
            )
        else:
            # Place 0.870× neatly above the 1.0 dashed line in #0369A1 (zero collision)
            ax_bb.text(
                xp, 1.06, f"{rv:.3f}×",
                ha="center", va="bottom", fontsize=6.05, fontweight="bold",
                color="#0369A1", zorder=4,
            )

    # Delicate muted "1.0× (equal)" tag sitting cleanly above the 1.0 dashed reference line
    ax_bb.text(
        2.32, 1.07, "1.0×\n(equal)",
        ha="left", va="bottom", fontsize=4.85, style="italic",
        color="#64748B", linespacing=1.10, zorder=4,
        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
    )

    ax_bb.set_xticks(x_pos)
    ax_bb.set_xticklabels(ratio_labels, fontsize=5.85)
    ax_bb.set_xlim(-0.48, 2.74)
    ax_bb.set_ylim(0.0, 2.25)
    ax_bb.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_bb.set_ylabel("Median RMSF ratio", fontsize=6.4, labelpad=3.0)
    ax_bb.tick_params(axis="x", length=2.0, pad=2.5)

    out_pdf = out_dir / "ed_fig_ncs_6.pdf"
    save_ncs_pdf(fig, out_pdf, pad_inches=0.05, check_domainome=True)
    plt.close(fig)
    return out_pdf


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build MeltSlope-Dyn v7.1 NCS Extended Data Figures 1-3."
    )
    parser.add_argument(
        "--handoff-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "ncs_v7",
        help="Directory containing the derived NCS summary JSON and TSV files.",
    )
    parser.add_argument(
        "--v505-fig-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "figures" / "legacy_sources",
        help="Directory containing legacy source vector PDFs used for crop panels.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "figures",
        help="Output directory for Extended Data figure PDFs.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_ncs_data(args.handoff_dir, extra_dirs=[args.v505_fig_dir])

    p1 = build_ed_fig_1(data, args.out_dir)
    p2 = build_ed_fig_2(data, args.out_dir)
    p3 = build_ed_fig_3(data, args.v505_fig_dir, args.out_dir)

    for p in (p1, p2, p3):
        print(f"[OK] Wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
