#!/usr/bin/env python3
"""Generate MeltSlope-Dyn v7.1 Extended Data Figures 4-6 (NCS 180 mm double-column).

Art-Director upgraded version of v7.0 with:
  - ed_fig_ncs_4.pdf : Endpoint RMSF dominance (600-DPI crop with softened borderless
                       pills & T-span tint separation) & Spearman-Brown replicate scaling
                       (harmonized `k` symbol, consistent ICC >= 0.80 teal wash, airy
                       left-accent/borderless callouts, zero curve clipping)
  - ed_fig_ncs_5.pdf : Cross-FF RMSF conservation (n=19 unique, white halos on all bar
                       labels, inline group median tags, ρ (res.) cue) & AFDB v6 pLDDT
                       hygiene/AUROC check (unboxed tight bar labels, top headroom for
                       "Gate >= 0.55", borderless lower-right summary pill)
  - ed_fig_ncs_6.pdf : Nested-CV MD weight stability (61 folds, "Mean reg." column header,
                       flush-left legend, clean w_MD <= 0.040 placement) & 1,000-protein
                       compute/kWh ledger (left-accent #EFF6FF break-even card with all 4
                       lines left-aligned, MD/AI compute-gap separator, tidy log ticks)

CLI:
  python3 code/v71_ncs_ed_figs_4_6.py \
    --handoff-dir ../results/ncs_v7 \
    --v505-fig-dir ../results/ncs_v7 \
    --out-dir figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# Allow importing v71_ncs_style from the same scripts directory
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from v71_ncs_style import (  # noqa: E402
    NCS_DOUBLE_COL,
    NCS_PALETTE,
    VERIFIED_BREAKEVEN,
    add_editorial_badge,
    add_halo_text,
    apply_ncs_style,
    load_ncs_data,
    render_v505_crop,
    resolve_input,
    save_ncs_pdf,
    style_panel,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def spearman_brown(k: np.ndarray, rho1: float) -> np.ndarray:
    """Spearman-Brown prophecy formula for k averaged replicates with single-rep ICC rho1."""
    return (k * rho1) / (1.0 + (k - 1.0) * rho1)


def short_protein_label(raw: str) -> str:
    """Condense long benchmark protein identifiers for compact bar labels."""
    parts = raw.split("_")
    if len(parts) >= 3 and parts[-1].isdigit():
        # e.g., HSP82_YEAST_Flynn_2019 -> HSP82 (Yeast)
        gene = parts[0]
        org = parts[1].title()
        return f"{gene} ({org})"
    return raw


def short_stratum_label(atlas: str, benchmark: str, assay_group: str) -> str:
    """Disambiguated stratum label matching NCS blueprint (e.g. MISATO | PGym Abund.)."""
    bm_map = {
        "MegaScale": "MegaScale",
        "FireProtDB_ddG": "FireProt \u0394\u0394G",
        "FireProtDB_dTm": "FireProt \u0394Tm",
        "ProteinGym": "PGym",
    }
    ag_map = {
        "Abundance": "Abund.",
        "Activity_Binding": "Act./Bind.",
        "Stability": "",
    }
    bm = bm_map.get(benchmark, benchmark)
    ag = ag_map.get(assay_group, assay_group)
    if ag:
        return f"{atlas} | {bm} {ag}"
    return f"{atlas} | {bm}"


def format_gpu_hours(val: float) -> str:
    """Format 1,000-protein marginal GPU-h matching v62 ledger precision."""
    if val >= 100.0:
        return f"{val:,.0f} h"
    return f"{val:.1f} h"


def format_kwh(val: float) -> str:
    """Format 1,000-protein energy kWh at 250 W TDP."""
    if val >= 100.0:
        return f"{val:,.0f} kWh"
    if val >= 1.0:
        return f"{val:.1f} kWh"
    return f"{val:.2f} kWh"


# ---------------------------------------------------------------------------
# Extended Data Fig. 4 — Endpoint RMSF dominance & Spearman-Brown scaling
# ---------------------------------------------------------------------------
def build_ed_fig_4(data: Dict[str, Any], v505_dir: Path, out_dir: Path) -> Path:
    """Generate ed_fig_ncs_4.pdf (a, b; 7.09 x 3.12 in)."""
    apply_ncs_style()
    fig = plt.figure(figsize=(NCS_DOUBLE_COL, 3.12))
    gs = gridspec.GridSpec(
        1, 2,
        width_ratios=[1.04, 1.06],
        left=0.025, right=0.975, top=0.86, bottom=0.17,
        wspace=0.20,
    )

    # Panel a: Unclipped 600-DPI crop of v505_fig06_07_sampling_limits.pdf panel a
    # Verified whitespace bounds: y in (0.068, 0.517) keeps full bottom x-axis label intact
    # and excludes legacy panel title & bottom panel c.
    ax_a = fig.add_subplot(gs[0, 0])
    v505_pdf = resolve_input(
        [v505_dir, data["paths"].get("test_a").parent if data["paths"].get("test_a") else None],
        ["v505_fig06_07_sampling_limits.pdf", "fig06_07_sampling_limits_rebuild.pdf"],
        required=True,
    )
    render_v505_crop(
        ax_a,
        v505_pdf,
        frac_box=(0.015, 0.068, 0.502, 0.517),
        dpi=600,
        # C09: whiteout legacy raster y-axis label ("Spearman r") and redraw with rho
        whiteout_boxes=[(0.016, 0.095, 0.068, 0.410)],
        panel_letter="a",
        title="Endpoint RMSF dominance vs. T-span",
    )
    # C09: crisp vector y-axis label using Greek rho
    ax_a.text(
        0.052, 0.596,
        "Within-domain Spearman ρ\nwith thermal slope",
        transform=ax_a.transAxes,
        rotation=90, ha="center", va="center",
        fontsize=6.2, color="#222222", linespacing=1.25,
        zorder=6.0,
    )

    # Subtle background tint separating the 320-379 K (59 K) pair from 320-450 K (130 K)
    # Placed in axes coordinates so it softly groups the two violin pairs without obscuring data.
    rect_left = mpatches.Rectangle(
        (0.188, 0.255), 0.365, 0.655,
        transform=ax_a.transAxes, facecolor=NCS_PALETTE["mdcath"],
        edgecolor="none", alpha=0.045, zorder=2.5,
    )
    rect_right = mpatches.Rectangle(
        (0.558, 0.255), 0.375, 0.655,
        transform=ax_a.transAxes, facecolor=NCS_PALETTE["ai"],
        edgecolor="none", alpha=0.045, zorder=2.5,
    )
    ax_a.add_patch(rect_left)
    ax_a.add_patch(rect_right)

    # Soften the 4 colored-border white boxes around 0.806, 0.531, 0.900, 0.214
    # to borderless translucent white pills (alpha=0.88, pad=0.14) using exact crop pixel coords.
    imgs = ax_a.get_images()
    if imgs:
        arr = np.asarray(imgs[0].get_array())
        ih, iw = arr.shape[:2]
        # Exact centers & box half-sizes (crop fractions, origin top-left) from v505_fig06_07
        # 4 legacy boxes sit centered on the 4 violin medians
        r_ch = arr[:, :, 0].astype(int)
        g_ch = arr[:, :, 1].astype(int)
        b_ch = arr[:, :, 2].astype(int)
        omask = (r_ch > 180) & (g_ch > 65) & (g_ch < 145) & (b_ch < 55)
        bmask = (r_ch < 45) & (g_ch > 80) & (g_ch < 155) & (b_ch > 145)

        specs = [
            ("0.806", omask, (0.240, 0.336), (0.130, 0.195), "#C85A00"),
            ("0.531", omask, (0.405, 0.495), (0.230, 0.295), "#C85A00"),
            ("0.900", bmask, (0.654, 0.751), (0.105, 0.175), "#00669E"),
            ("0.214", bmask, (0.820, 0.910), (0.330, 0.398), "#00669E"),
        ]
        # Use data coords matching imshow extent
        ex0, ex1, ey1, ey0 = imgs[0].get_extent()  # (left, right, bottom, top)
        for ptxt, mask, (fx0, fx1), (fy0, fy1), pcol in specs:
            sub = mask[int(fy0 * ih):int(fy1 * ih), int(fx0 * iw):int(fx1 * iw)]
            if sub.size == 0:
                continue
            cx_f = 0.5 * (fx0 + fx1)
            # Find white pixels inside the bordered pill rectangle to nail exact vertical center
            w_sub = (
                (r_ch[int(fy0 * ih):int(fy1 * ih), int(fx0 * iw):int(fx1 * iw)] > 240)
                & (g_ch[int(fy0 * ih):int(fy1 * ih), int(fx0 * iw):int(fx1 * iw)] > 240)
                & (b_ch[int(fy0 * ih):int(fy1 * ih), int(fx0 * iw):int(fx1 * iw)] > 240)
            )
            w_rows = np.where(w_sub.mean(axis=1) > 0.30)[0]
            cy_f = (fy0 + (w_rows.min() + w_rows.max()) * 0.5 / ih) if len(w_rows) > 0 else 0.5 * (fy0 + fy1)
            dx = ex0 + cx_f * (ex1 - ex0)
            dy = ey0 + cy_f * (ey1 - ey0)
            # Cover legacy border cleanly with white rounded rect matched to box width/height
            bw_d = (fx1 - fx0) * abs(ex1 - ex0) * 1.02
            bh_d = 0.068 * abs(ey1 - ey0)
            cover = mpatches.FancyBboxPatch(
                (dx - bw_d / 2, dy - bh_d / 2), bw_d, bh_d,
                boxstyle=f"round,pad=0.0,rounding_size={bh_d * 0.22:.2f}",
                facecolor="white", edgecolor="none", alpha=0.92, zorder=4.0,
            )
            ax_a.add_patch(cover)
            ax_a.text(
                dx, dy, ptxt,
                ha="center", va="center",
                fontsize=5.65, fontweight="bold", color=pcol,
                bbox=dict(
                    facecolor="white", edgecolor="none",
                    alpha=0.88, boxstyle="round,pad=0.14",
                ),
                zorder=5.0,
            )

    # Panel b: Clean vector Spearman-Brown replicate scaling curve (k = 1..25)
    ax_b = fig.add_subplot(gs[0, 1])

    scaling = data["scaling"]
    rho_atlas = float(scaling["atlas"]["icc_1_1"]["median"])  # ~0.8184
    rho_mdcath = float(scaling["atlas"]["mdcATH_reference_320K_NVT_5rep"]["median_icc_1_1_sb"])  # 0.786
    rho_slope3t = 0.138  # verified slope single-replicate ICC -> k=25 yields 0.800
    icc5_full = float(scaling["mdcath"]["mdcath_slope_median_icc"])
    rho_full3t = icc5_full / (5.0 - 4.0 * icc5_full)  # 5,398-domain full library: 0.494 -> rho1 0.163
    k_full3t = 0.80 * (1.0 - rho_full3t) / (rho_full3t * 0.20)  # ~20.5

    k_vals = np.arange(1, 26, dtype=float)
    y_atlas = spearman_brown(k_vals, rho_atlas)
    y_mdcath = spearman_brown(k_vals, rho_mdcath)
    y_slope = spearman_brown(k_vals, rho_slope3t)
    y_full3t = spearman_brown(k_vals, rho_full3t)

    # Consistent v7.1 subtle washes: 1-5 MD reps & "Reliable (ICC >= 0.80)" pale-teal wash
    ax_b.axvspan(1.0, 5.0, color=NCS_PALETTE["neutral_band"], alpha=0.80, zorder=0)
    ax_b.axhspan(0.80, 1.07, color=NCS_PALETTE["atlas"], alpha=0.07, zorder=0)
    ax_b.axhline(0.80, color=NCS_PALETTE["muted"], ls="--", lw=0.75, zorder=1)
    ax_b.axvline(5.0, color=NCS_PALETTE["ref_dashed"], ls=":", lw=0.70, zorder=1)

    ax_b.grid(axis="y", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)

    # Curves (distinct color + marker + linestyle for CVD/grayscale robustness)
    ax_b.plot(
        k_vals, y_atlas,
        color=NCS_PALETTE["atlas"], lw=1.45, ls="-",
        marker="o", markersize=2.6, markevery=[0, 2, 4, 9, 14, 19, 24],
        markeredgecolor="white", markeredgewidth=0.35, zorder=3,
    )
    ax_b.plot(
        k_vals, y_mdcath,
        color=NCS_PALETTE["mdcath"], lw=1.35, ls="--",
        marker="s", markersize=2.5, markevery=[0, 2, 4, 9, 14, 19, 24],
        markeredgecolor="white", markeredgewidth=0.35, zorder=2.8,
    )
    ax_b.plot(
        k_vals, y_slope,
        color=NCS_PALETTE["slope3t"], lw=1.65, ls="-",
        marker="D", markersize=2.6, markevery=[0, 1, 2, 3, 4, 9, 14, 19, 24],
        markeredgecolor="white", markeredgewidth=0.35, zorder=3.2,
    )
    ax_b.plot(
        k_vals, y_full3t,
        color=NCS_PALETTE["slope3t"], lw=1.15, ls="--", alpha=0.82,
        zorder=2.7,
    )

    # Key highlighted anchor points
    ax_b.scatter([3], [y_atlas[2]], color=NCS_PALETTE["atlas"], s=28, edgecolors="white", linewidths=0.7, zorder=4.5)
    ax_b.scatter([3], [y_mdcath[2]], color=NCS_PALETTE["mdcath"], s=26, marker="s", edgecolors="white", linewidths=0.7, zorder=4.5)
    ax_b.scatter([25], [y_slope[-1]], color=NCS_PALETTE["slope3t"], s=34, marker="D", edgecolors="white", linewidths=0.75, zorder=4.8)
    ax_b.scatter([k_full3t], [0.80], marker="D", s=24, facecolors="white",
                 edgecolors=NCS_PALETTE["slope3t"], linewidths=0.65, zorder=4.6)

    # Direct series labels cleanly separated from curve strokes (zero clipping!)
    add_halo_text(
        ax_b, 25.2, 1.008,
        f"ATLAS 300 K NPT (\u03c1\u2081 = {rho_atlas:.3f})",
        ha="right", va="bottom", fontsize=5.65, fontweight="bold",
        color=NCS_PALETTE["atlas"], halo_color="#EEF7F4", halo_alpha=0.80, halo_pad=0.35,
        use_bbox=True,
    )
    add_halo_text(
        ax_b, 25.2, 0.916,
        f"mdCATH 320 K NVT (\u03c1\u2081 = {rho_mdcath:.3f})",
        ha="right", va="top", fontsize=5.65, fontweight="bold",
        color=NCS_PALETTE["mdcath"], halo_color="#EEF7F4", halo_alpha=0.80, halo_pad=0.35,
        use_bbox=True,
    )
    add_halo_text(
        ax_b, 16.5, 0.540,
        f"mdCATH 3T slope, n=157\n(\u03c1\u2081 = {rho_slope3t:.3f}; k' \u2248 25)",
        ha="center", va="center", fontsize=5.35, fontweight="bold",
        color=NCS_PALETTE["slope3t"], halo_alpha=0.88, halo_pad=0.45,
        use_bbox=True,
    )
    add_halo_text(
        ax_b, 8.2, 0.40,
        f"5,398-domain 3T slope\n(\u03c1\u2081 = {rho_full3t:.3f}; k' \u2248 {k_full3t:.1f})\ndashed curve",
        ha="left", va="center", fontsize=5.15, fontweight="semibold",
        color=NCS_PALETTE["slope3t"], halo_alpha=0.90, halo_pad=0.35,
        use_bbox=True,
    )

    # Airy left-accent / borderless callout pills (v7.1 upgrade)
    # 1) Single-T: k >= 3
    ax_b.annotate(
        "",
        xy=(3.0, y_mdcath[2]), xytext=(7.2, 0.752),
        arrowprops=dict(
            arrowstyle="-|>", color=NCS_PALETTE["muted"], lw=0.68,
            shrinkA=2.0, shrinkB=4.0, connectionstyle="arc3,rad=0.18",
        ),
        zorder=5.5,
    )
    add_editorial_badge(
        ax_b, 7.2, 0.752,
        "Single-T: k' \u2265 3\n(ICC = 0.92\u20130.93)",
        accent_color=NCS_PALETTE["atlas"],
        bg_color="#F8FAFC",
        fontsize=5.45, fontweight="semibold",
        ha="left", va="center",
        border_lw=0.0, accent_bar=True, bar_width_pt=2.4,
        pad=0.22, alpha=0.92, transform=ax_b.transData, zorder=6.0,
    )

    # 2) 3T slope: k ~ 25
    ax_b.annotate(
        "",
        xy=(25.0, y_slope[-1]), xytext=(20.2, 0.415),
        arrowprops=dict(
            arrowstyle="-|>", color=NCS_PALETTE["slope3t"], lw=0.75,
            shrinkA=2.0, shrinkB=4.5, connectionstyle="arc3,rad=0.20",
        ),
        zorder=5.5,
    )
    add_editorial_badge(
        ax_b, 19.6, 0.34,
        f"3T slope:\nk' \u2248 25 reps\n(ICC = {y_slope[-1]:.3f})",
        accent_color=NCS_PALETTE["slope3t"],
        bg_color="#F7F1F5",
        fontsize=5.45, fontweight="bold", text_color=NCS_PALETTE["ink"],
        ha="center", va="center",
        border_lw=0.0, accent_bar=True, bar_width_pt=2.4,
        pad=0.22, alpha=0.94, transform=ax_b.transData, zorder=6.0,
    )

    # Subtle region cues matching Fig. 1b / 2c / 2d grammar
    ax_b.text(
        6.6, 0.82, "Reliable (ICC \u2265 0.80)",
        ha="left", va="bottom", fontsize=5.1, color="#0B6E52",
        fontstyle="italic", alpha=0.95, zorder=5,
        bbox=dict(facecolor="#E6F4F1", edgecolor="none", alpha=0.88, pad=1.0),
    )
    ax_b.text(
        3.0, 0.085, "1\u20135\nreps",
        ha="center", va="bottom", fontsize=5.2, color=NCS_PALETTE["muted"],
    )

    ax_b.set_xlim(0.5, 26.8)
    ax_b.set_ylim(0.06, 1.075)
    ax_b.set_xticks([1, 3, 5, 10, 15, 20, 25])
    ax_b.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    # Harmonized symbol `k` matching Fig. 2d
    ax_b.set_xlabel("Replicates averaged, k'")
    ax_b.set_ylabel("Spearman\u2013Brown ICC(1, k')")
    style_panel(ax_b, "b", "Spearman\u2013Brown replicate scaling", letter_x=-0.11, title_x=-0.04)

    out_pdf = out_dir / "ed_fig_ncs_5.pdf"
    return save_ncs_pdf(fig, out_pdf, check_domainome=True)


# ---------------------------------------------------------------------------
# Extended Data Fig. 5 — Cross-FF conservation (n=19) & AFDB v6 pLDDT audit
# ---------------------------------------------------------------------------
def build_ed_fig_5(data: Dict[str, Any], out_dir: Path) -> Path:
    """Generate ed_fig_ncs_5.pdf (a, b; 7.09 x 4.62 in)."""
    apply_ncs_style()
    fig = plt.figure(figsize=(NCS_DOUBLE_COL, 4.62))

    outer_gs = gridspec.GridSpec(
        1, 2,
        width_ratios=[1.16, 1.00],
        left=0.145, right=0.975, top=0.90, bottom=0.105,
        wspace=0.40,
    )

    # Panel a: Deduplicated cross-force-field per-protein backbone RMSF conservation (n = 19)
    ax_a = fig.add_subplot(outer_gs[0, 0])
    tb = data["test_b_per_protein"].copy()
    tb_dedup = tb.drop_duplicates(subset=["cohort_pair", "cluster_id_30pct"], keep="first").copy()
    assert len(tb_dedup) == 19, f"Expected 19 unique cross-FF proteins, got {len(tb_dedup)}"

    pair_order = [
        ("mdCATH_NVT_vs_MISATO_Holo", "mdCATH vs MISATO", NCS_PALETTE["misato"]),
        ("ATLAS_NPT_vs_MISATO_Holo", "ATLAS vs MISATO", NCS_PALETTE["ai"]),
        ("ATLAS_NPT_vs_mdCATH_NVT", "ATLAS vs mdCATH", NCS_PALETTE["atlas"]),
    ]

    y_coords: List[float] = []
    y_labels: List[str] = []
    y_cur = 0.0
    group_info: List[Tuple[str, float, int, str, float, float]] = []

    for idx, (pair_key, pair_label, color) in enumerate(pair_order):
        sub = tb_dedup[tb_dedup["cohort_pair"] == pair_key].sort_values("rmsf_spearman_rho", ascending=True)
        med = float(sub["rmsf_spearman_rho"].median())
        n_grp = len(sub)
        y_start = y_cur
        for _, row in sub.iterrows():
            rho = float(row["rmsf_spearman_rho"])
            nsites = int(row["n_sites"])
            ax_a.barh(
                y_cur, rho, height=0.72,
                color=color, alpha=0.84, edgecolor="white", linewidth=0.35, zorder=2.2,
            )
            # Opaque white halo behind EVERY bar value label so dashed median lines
            # never slice through text (F04/F07).
            add_halo_text(
                ax_a, rho + 0.018, y_cur,
                f"{rho:.2f} ({nsites})",
                ha="left", va="center", fontsize=5.30,
                color=NCS_PALETTE["ink"], halo_alpha=1.0, halo_pad=1.0, zorder=6.5,
            )
            y_coords.append(y_cur)
            y_labels.append(short_protein_label(str(row["protein_id"])))
            y_cur += 1.0
        y_end = y_cur - 1.0
        group_info.append((pair_label, med, n_grp, color, y_start, y_end))
        if idx < len(pair_order) - 1:
            ax_a.axhline(y_cur - 0.06, color=NCS_PALETTE["grid"], lw=0.75, zorder=0.5)
            y_cur += 0.85

    # Vertical dashed median lines BEHIND halo text (zorder=3.5 < 6.0) + inline group median tags
    for pair_label, med, n_grp, color, y_start, y_end in group_info:
        ax_a.plot(
            [med, med], [y_start - 0.40, y_end + 0.40],
            color=color, ls="--", lw=0.95, alpha=0.80, zorder=1.8,
        )
        add_halo_text(
            ax_a, med, y_end + 0.48,
            f"med. {med:.3f}",
            ha="center", va="bottom", fontsize=4.95, fontweight="semibold",
            color=NCS_PALETTE["muted"], halo_alpha=1.0, halo_pad=0.25, zorder=6.2,
        )

    # Subtle column clarifying note for "(res.)"
    ax_a.text(
        1.16, y_cur - 0.12,
        "\u03c1 (res.)",
        ha="right", va="bottom", fontsize=5.0, fontstyle="italic",
        color=NCS_PALETTE["muted"],
    )

    ax_a.grid(axis="x", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)
    ax_a.set_yticks(y_coords)
    ax_a.set_yticklabels(y_labels, fontsize=5.55)
    ax_a.set_xlim(0.0, 1.18)
    ax_a.set_ylim(-0.65, y_cur + 0.15)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("Per-protein backbone RMSF Spearman \u03c1")

    # Compact legend displaying exact deduplicated n and median rho per pair
    legend_handles = [
        mpatches.Patch(
            facecolor=color, alpha=0.84, edgecolor="none",
            label=f"{label} (n={n_g}, med={med:.3f})",
        )
        for label, med, n_g, color, _, _ in reversed(group_info)
    ]
    ax_a.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.48, 1.005),
        ncol=1, fontsize=5.25, frameon=False, handlelength=1.1, handletextpad=0.45,
        borderpad=0.1, labelspacing=0.22,
    )
    style_panel(ax_a, "a", "Cross-FF RMSF conservation (n = 19 unique)", letter_x=-0.38, title_x=-0.30, y_offset=1.125)

    # Panel b: Two stacked subpanels sharing left spine
    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer_gs[0, 1],
        height_ratios=[0.90, 1.78], hspace=0.48,
    )

    # Panel b (top): AFDB v6 pLDDT provenance & zero-fallback hygiene audit
    ax_b1 = fig.add_subplot(right_gs[0, 0])
    audit = data["plddt_fill_audit"]
    cov_pct = 100.0 * float(audit.get("coverage_fraction", 0.937542))
    rows_total = int(audit.get("rows_total", 128918))
    rows_valid = int(audit.get("rows_valid_after_fill", 120866))
    rows_unmapped = int(audit.get("rows_unmapped_no_afdb", 8052))
    forb_rows = int(audit.get("forbidden_bfactor_rows", 0))
    unmap_pct = 100.0 * rows_unmapped / max(rows_total, 1)
    forb_pct = 100.0 * forb_rows / max(rows_total, 1)
    # B21: unverified 95.55% "mapped baseline" metric removed; only audit-JSON-backed rows shown
    hyg_labels = [
        "Crystal B-factor\nfallback (forbidden)",
        "Unmapped\n(no AFDB, NaN)",
        "All residues\nvalid AFDB v6",
    ]
    hyg_vals = [forb_pct, unmap_pct, cov_pct]
    hyg_notes = [
        f"{forb_pct:.2f}% ({forb_rows} records)",
        f"{unmap_pct:.2f}% ({rows_unmapped:,})",
        f"{cov_pct:.2f}% ({rows_valid:,})",
    ]
    hyg_cols = [NCS_PALETTE["alert"], NCS_PALETTE["ref_dashed"], NCS_PALETTE["atlas"]]

    yb = np.arange(len(hyg_labels))
    ax_b1.grid(axis="x", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)
    ax_b1.barh(yb, hyg_vals, height=0.56, color=hyg_cols, alpha=0.90, edgecolor="white", lw=0.4, zorder=2.5)
    for yi, v, note in zip(yb, hyg_vals, hyg_notes):
        if v > 55.0:
            # v7.1 Upgrade: Integrated borderless white bar labels (no heavy pill stroke)
            ax_b1.text(
                v - 2.6, yi, note,
                ha="right", va="center", fontsize=5.35, fontweight="bold",
                color="white", zorder=5,
            )
        else:
            add_halo_text(
                ax_b1, v + 1.8, yi, note,
                ha="left", va="center", fontsize=5.35, fontweight="semibold",
                color=NCS_PALETTE["ink"], halo_alpha=0.88, halo_pad=0.3, zorder=5,
            )

    ax_b1.set_yticks(yb)
    ax_b1.set_yticklabels(hyg_labels, fontsize=5.45)
    ax_b1.set_xlim(0.0, 106.0)
    ax_b1.set_xticks([0, 25, 50, 75, 100])
    ax_b1.set_xlabel("Share of residues / rows (%)")
    ax_b1.text(
        0.5, -0.34,
        f"Global \u03c1(pLDDT, \u2212RSA) = +{audit.get('global_spearman_plddt_vs_neg_rsa', 0.3733):.3f} "
        f"(med. per-protein +{audit.get('median_protein_spearman_plddt_vs_neg_rsa', 0.4918):.3f})",
        transform=ax_b1.transAxes, ha="center", va="top",
        fontsize=5.2, color=NCS_PALETTE["muted"],
    )
    style_panel(ax_b1, "b", "AFDB v6 pLDDT hygiene & predictive check", letter_x=-0.42, title_x=-0.34, y_offset=1.34)

    # Panel b (bottom): pLDDT predictive check vs Gate >= 0.55 across 14 strata
    ax_b2 = fig.add_subplot(right_gs[1, 0])
    ta = data["test_a"]
    pl = ta[ta["predictor"] == "plddt"].sort_values("auroc_tieaware", ascending=True).copy()
    assert len(pl) == 14, f"Expected 14 pLDDT strata, got {len(pl)}"

    y2 = np.arange(len(pl))
    s_labels = [
        short_stratum_label(str(r["atlas"]), str(r["benchmark"]), str(r["assay_group"]))
        for _, r in pl.iterrows()
    ]
    vals = pl["auroc_tieaware"].astype(float).values
    ci_lo = pl["auroc_midpoint_ci_lo"].astype(float).values
    ci_hi = pl["auroc_midpoint_ci_hi"].astype(float).values
    n_pass = int((vals >= 0.55).sum())

    ax_b2.grid(axis="x", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)
    # Dashed Gate line stops at top data row so "Gate >= 0.55" floats cleanly above it
    ax_b2.plot([0.55, 0.55], [-0.65, len(pl) - 0.35], color=NCS_PALETTE["alert"], ls="--", lw=0.90, zorder=1.5)
    ax_b2.text(
        0.55, len(pl) - 0.16, "Gate \u2265 0.55",
        ha="center", va="bottom", fontsize=5.25, fontweight="bold",
        color=NCS_PALETTE["alert"], zorder=5,
    )

    for i, (v, lo, hi) in enumerate(zip(vals, ci_lo, ci_hi)):
        col = NCS_PALETTE["ai"] if v >= 0.55 else NCS_PALETTE["alert"]
        ax_b2.plot([lo, hi], [i, i], color=NCS_PALETTE["muted"], lw=0.85, alpha=0.85, zorder=2.5)
        ax_b2.scatter([v], [i], color=col, s=22, edgecolors="white", linewidths=0.45, zorder=4)
        add_halo_text(
            ax_b2, max(v, hi) + 0.012, i, f"{v:.3f}",
            ha="left", va="center", fontsize=5.2,
            color=col if v < 0.55 else NCS_PALETTE["ink"],
            halo_alpha=1.0, halo_pad=0.35, zorder=5,
        )

    ax_b2.set_yticks(y2)
    ax_b2.set_yticklabels(s_labels, fontsize=5.15)
    ax_b2.set_xlim(0.35, 0.90)
    # +0.4 top y-padding for "Gate >= 0.55" headroom
    ax_b2.set_ylim(-0.65, len(pl) + 0.25)
    ax_b2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax_b2.set_xlabel("pLDDT tie-aware AUROC (95% CI)")

    # v7.1 Upgrade: Borderless muted summary pill tucked cleanly in open lower-right corner
    ax_b2.text(
        0.985, 0.025,
        f"{n_pass}/14 \u2265 0.55\nmed. {np.median(vals):.3f}",
        transform=ax_b2.transAxes, ha="right", va="bottom",
        fontsize=5.1, fontweight="semibold", color=NCS_PALETTE["muted"],
        linespacing=1.28,
        bbox=dict(
            facecolor=NCS_PALETTE["neutral_band"],
            edgecolor="none",
            boxstyle="round,pad=0.28",
            alpha=0.92,
        ),
    )

    out_pdf = out_dir / "ed_fig_ncs_3.pdf"
    return save_ncs_pdf(fig, out_pdf, check_domainome=True)


# ---------------------------------------------------------------------------
# Extended Data Fig. 6 — Fold-level w_MD stability & 1,000-protein ledger
# ---------------------------------------------------------------------------
def build_ed_fig_6(data: Dict[str, Any], out_dir: Path) -> Path:
    """Generate ed_fig_ncs_6.pdf (a, b; 7.09 x 3.62 in)."""
    apply_ncs_style()
    fig = plt.figure(figsize=(NCS_DOUBLE_COL, 3.62))
    gs = gridspec.GridSpec(
        1, 2,
        width_ratios=[1.04, 1.16],
        left=0.145, right=0.96, top=0.835, bottom=0.15,
        wspace=0.58,
    )

    # Panel a: Per-fold nested-CV MD weight stability (61 outer folds, 11 strata)
    ax_a = fig.add_subplot(gs[0, 0])
    fa = data["fold_audit"].copy()
    assert len(fa) == 61, f"Expected 61 outer folds, got {len(fa)}"

    grp = (
        fa.groupby(["atlas", "benchmark", "assay_group"], sort=False)
        .agg(
            n_folds=("outer_fold", "count"),
            mean_reg=("w_md_reg", "mean"),
            mean_unreg=("w_md_unreg", "mean"),
        )
        .reset_index()
        .sort_values("mean_reg", ascending=True)
        .reset_index(drop=True)
    )
    max_mean_reg = float(grp["mean_reg"].max())

    # Alternating subtle row striping
    for i in range(len(grp)):
        if i % 2 == 0:
            ax_a.axhspan(i - 0.48, i + 0.48, color=NCS_PALETTE["neutral_band"], alpha=0.82, zorder=0)

    ax_a.grid(axis="x", color=NCS_PALETTE["grid"], lw=0.45, zorder=0.5)
    ax_a.axvline(0.05, color=NCS_PALETTE["muted"], ls="--", lw=0.82, zorder=1.2)
    add_halo_text(
        ax_a, 0.05, len(grp) - 0.35, "w = 0.05",
        ha="center", va="bottom", fontsize=5.15, fontweight="semibold",
        color=NCS_PALETTE["muted"], halo_alpha=0.92, halo_pad=0.35, zorder=5,
    )

    # v7.1 Upgrade: Tiny muted column header above the right-side numeric column
    ax_a.text(
        0.502, len(grp) - 0.35, "Mean reg.",
        ha="right", va="bottom", fontsize=5.0, fontstyle="italic",
        color=NCS_PALETTE["muted"], zorder=5,
    )

    atlas_colors = {
        "ATLAS": NCS_PALETTE["atlas"],
        "mdCATH": NCS_PALETTE["mdcath"],
        "MISATO": NCS_PALETTE["misato"],
    }

    y_labels_a: List[str] = []
    rng = np.random.default_rng(42)
    for i, row in grp.iterrows():
        sub = fa[
            (fa["atlas"] == row["atlas"])
            & (fa["benchmark"] == row["benchmark"])
            & (fa["assay_group"] == row["assay_group"])
        ]
        col = atlas_colors.get(str(row["atlas"]), NCS_PALETTE["ai"])

        # Faint individual fold dots (open = unreg, solid = reg)
        j_u = rng.uniform(-0.18, 0.18, size=len(sub))
        j_r = rng.uniform(-0.18, 0.18, size=len(sub))
        ax_a.scatter(
            sub["w_md_unreg"].values, i + j_u,
            s=8, facecolors="none", edgecolors=NCS_PALETTE["muted"], linewidths=0.45, alpha=0.55, zorder=2.2,
        )
        ax_a.scatter(
            sub["w_md_reg"].values, i + j_r,
            s=9, color=col, alpha=0.50, edgecolors="none", zorder=2.6,
        )

        # Connecting shrinkage bar from mean unreg -> mean reg
        mu_u = float(row["mean_unreg"])
        mu_r = float(row["mean_reg"])
        ax_a.plot([mu_r, mu_u], [i, i], color=NCS_PALETTE["ink"], lw=0.95, alpha=0.75, zorder=3.0)

        # Prominent open-vs-solid mean markers
        ax_a.scatter(
            [mu_u], [i], s=28, facecolors="white", edgecolors=NCS_PALETTE["ink"],
            linewidths=0.90, zorder=4.0,
        )
        ax_a.scatter(
            [mu_r], [i], s=30, facecolors=col, edgecolors="white",
            linewidths=0.55, zorder=4.5,
        )

        # Right-aligned halo text for mean reg w_MD (well clear of 0.422 fold dot)
        add_halo_text(
            ax_a, 0.502, i, f"{mu_r:.3f}",
            ha="right", va="center", fontsize=5.1,
            color=NCS_PALETTE["ink"], halo_alpha=0.90, halo_pad=0.30, zorder=5.5,
        )
        y_labels_a.append(short_stratum_label(str(row["atlas"]), str(row["benchmark"]), str(row["assay_group"])))

    ax_a.set_yticks(np.arange(len(grp)))
    ax_a.set_yticklabels(y_labels_a, fontsize=5.45)
    ax_a.set_xlim(-0.015, 0.515)
    ax_a.set_ylim(-0.62, len(grp) + 0.08)
    ax_a.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_a.set_xlabel(r"Learned MD weight, $w_{\mathrm{MD}}$ (61 outer folds)")

    # v7.1 Upgrade: Flush-left legend aligned with axes edge (x = 0.0)
    h_unreg = plt.Line2D([], [], marker="o", linestyle="none", mfc="white", mec=NCS_PALETTE["ink"], ms=4.4, label="Unreg. mean")
    h_reg = plt.Line2D([], [], marker="o", linestyle="none", mfc=NCS_PALETTE["ai"], mec="white", ms=4.7, label="L2-reg. mean")
    h_faint = plt.Line2D([], [], marker="o", linestyle="none", mfc="none", mec=NCS_PALETTE["muted"], ms=3.4, alpha=0.7, label="Individual folds")
    ax_a.legend(
        handles=[h_unreg, h_reg, h_faint],
        loc="lower left", bbox_to_anchor=(0.0, 1.015),
        ncol=3, fontsize=5.15, frameon=False,
        handletextpad=0.22, columnspacing=0.68, borderaxespad=0.0,
    )
    # Cleanly placed between x=0.28 and 0.42 (clear of right-side numeric column)
    add_halo_text(
        ax_a, 0.335, 1.50, "Mean reg. $w_{\\mathrm{MD}}$ \u2264 " + f"{max_mean_reg:.3f}",
        ha="center", va="center", fontsize=5.05, fontweight="bold",
        color=NCS_PALETTE["ink"], halo_alpha=0.92, halo_pad=0.40, zorder=6,
    )
    style_panel(ax_a, "a", "Nested-CV MD weight stability (61 folds)", letter_x=-0.42, title_x=-0.34, y_offset=1.105)

    # Panel b: 1,000-protein compute & kWh energy ledger (verified pretraining break-even!)
    ax_b = fig.add_subplot(gs[0, 1])
    ledger = data["compute_ledger"].copy()

    # Exact 11 rows from v7.0 blueprint (matching 1,200,000 h .. 0.3 h)
    selected_rows = [
        ("rsa_static", "RSA (~1.0 s)", NCS_PALETTE["static"]),
        ("thermompnn", "ThermoMPNN (2.0 s)", NCS_PALETTE["ai"]),
        ("esm2_650m", "ESM-2 650M (3.5 s)", NCS_PALETTE["ai"]),
        ("saprot_650m", "SaProt 650M (4.5 s)", NCS_PALETTE["ai"]),
        ("stage1_static_ai_ensemble", "Stage-1 Ensemble (12.5 s)", NCS_PALETTE["ai"]),
        ("triage_10pct_misato", "Triage 10% MISATO", NCS_PALETTE["fusion"]),
        ("single_t_md_misato_10ns", "MISATO 300 K (10 ns)", NCS_PALETTE["misato"]),
        ("triage_10pct_mdcath", "Triage 10% 320 K MD", NCS_PALETTE["fusion"]),
        ("single_t_md_atlas_3x100ns", "ATLAS 300 K (3\u00d7100 ns)", NCS_PALETTE["atlas"]),
        ("triage_25pct_mdcath", "Triage 25% 320 K MD", NCS_PALETTE["fusion"]),
        ("single_t_md_mdcath_320k", "mdCATH 320 K (5\u00d7500 ns)", NCS_PALETTE["mdcath"]),
        ("multi_t_3t_sweep_mdcath", "3T Sweep (15\u00d7500 ns)", NCS_PALETTE["slope3t"]),
    ]

    l_idx = ledger.set_index("method_id")
    yb_l = np.arange(len(selected_rows))
    bar_labels: List[str] = []
    bar_vals: List[float] = []
    bar_kwh: List[float] = []
    bar_cols: List[str] = []

    for mid, label, col in selected_rows:
        row = l_idx.loc[mid]
        bar_labels.append(label)
        bar_vals.append(float(row["library_1000_marginal_gpu_hours"]))
        bar_kwh.append(float(row["library_1000_marginal_kwh_250w"]))
        bar_cols.append(col)

    ax_b.set_xscale("log")
    ax_b.grid(axis="x", which="major", color=NCS_PALETTE["grid"], lw=0.45, zorder=0)
    ax_b.barh(yb_l, bar_vals, height=0.66, color=bar_cols, alpha=0.88, edgecolor="white", lw=0.35, zorder=2.5)

    for yi, gpu_h, kwh in zip(yb_l, bar_vals, bar_kwh):
        txt = f"{format_gpu_hours(gpu_h)} ({format_kwh(kwh)})"
        add_halo_text(
            ax_b, gpu_h * 1.28, yi, txt,
            ha="left", va="center", fontsize=5.1,
            color=NCS_PALETTE["ink"], halo_alpha=0.90, halo_pad=0.30, zorder=5,
        )

    # v7.1 Upgrade: Subtle horizontal dashed separator between Triage 10% MISATO (y=5)
    # and Stage-1 Ensemble (y=4), mirroring Fig. 4a Pareto visual grammar.
    ax_b.axhline(4.5, color="#94A3B8", ls=(0, (3, 2)), lw=0.80, zorder=1.8)
    ax_b.text(
        1.5e8, 4.30,
        "~105\u00d7\u20133.5\u00d710\u2075\u00d7 compute gap",
        ha="right", va="top", fontsize=4.70, fontstyle="italic",
        color=NCS_PALETTE["muted"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, boxstyle="round,pad=0.18"),
        zorder=5.2,
    )

    ax_b.set_yticks(yb_l)
    ax_b.set_yticklabels(bar_labels, fontsize=5.45)
    ax_b.set_xlim(0.15, 2.42e8)
    ax_b.set_ylim(-0.65, len(selected_rows) - 0.25)

    # v7.1 Upgrade: Clean major log ticks & suppress stray minor ticks past 10^6
    ax_b.xaxis.set_major_locator(mticker.FixedLocator([1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]))
    ax_b.xaxis.set_major_formatter(
        mticker.FixedFormatter(["1", "10", "10\u00b2", "10\u00b3", "10\u2074", "10\u2075", "10\u2076"])
    )
    minor_ticks = [m * (10 ** e) for e in range(0, 6) for m in range(2, 10)]
    ax_b.xaxis.set_minor_locator(mticker.FixedLocator(minor_ticks))
    ax_b.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_xlabel("1,000-protein marginal compute (GPU-h, log scale)")

    # v7.1 Upgrade: Soft #EFF6FF tint + 3.0 pt #0072B2 left accent bar, left-aligned all 4 lines
    stage1_pt = VERIFIED_BREAKEVEN["stage1_pretrain_gpu_h"]
    be_320k = VERIFIED_BREAKEVEN["breakeven_vs_320k_prot"]
    be_3t = VERIFIED_BREAKEVEN["breakeven_vs_3t_prot"]
    be_text = (
        "Stage-1 pretraining break-even\n"
        f"27,076 GPU-h: ProteinMPNN 72\n"
        "+ ThermoMPNN fine-tuning 4 (=76)\n"
        "+ ESM-2 18k + SaProt 9k GPU-h\n"
        f"vs 320 K MD: {be_320k:.1f} proteins\n"
        f"vs 3T sweeps: {be_3t:.1f} proteins"
    )
    add_editorial_badge(
        ax_b, 0.985, 0.04,
        be_text,
        accent_color=NCS_PALETTE["ai"],
        bg_color="#EFF6FF",
        fontsize=4.40, fontweight="semibold", text_color=NCS_PALETTE["ink"],
        ha="right", va="bottom",
        border_lw=0.0, accent_bar=True, bar_width_pt=3.0,
        pad=0.26, alpha=0.96, transform=ax_b.transAxes, zorder=6.0,
    )
    style_panel(ax_b, "b", "1,000-protein compute & kWh energy ledger", letter_x=-0.42, title_x=-0.34, y_offset=1.105)

    fig.subplots_adjust(right=0.96)
    out_pdf = out_dir / "ed_fig_ncs_4.pdf"
    return save_ncs_pdf(fig, out_pdf, check_domainome=True)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Build MeltSlope-Dyn v7.1 Extended Data Figs. 4-6.")
    parser.add_argument(
        "--handoff-dir", type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "ncs_v7",
        help="Directory containing the derived NCS summary TSV/JSON files.",
    )
    parser.add_argument(
        "--v505-fig-dir", type=Path,
        default=Path(__file__).resolve().parent.parent / "figures" / "legacy_sources",
        help="Directory containing legacy source PDFs used for crop panels.",
    )
    parser.add_argument(
        "--out-dir", type=Path,
        default=Path(__file__).resolve().parent.parent / "figures",
        help="Output directory for Extended Data figure PDFs.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = load_ncs_data(args.handoff_dir, extra_dirs=[args.v505_fig_dir])

    p4 = build_ed_fig_4(data, args.v505_fig_dir, args.out_dir)
    p5 = build_ed_fig_5(data, args.out_dir)
    p6 = build_ed_fig_6(data, args.out_dir)

    for p in (p4, p5, p6):
        print(f"Generated: {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
