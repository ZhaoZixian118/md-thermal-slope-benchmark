#!/usr/bin/env python3
"""
Main Figure 5 — Law 1: Single-temperature replicate reliability vs
3-temperature melt-slope reliability across mdCATH and ATLAS.

Design features:
  - Panel a: Tightened lower-right colorbar card (0.63, 0.125, 0.31, 0.044); translucent
    white halo (alpha=0.72) behind correlation stats text; subtle "Rigid core" <->
    "Flexible loops" biophysical flexibility cue with faint arrow in ax_a_top headroom.
  - Panels b1 + b2: Translucent white pill (alpha=0.74) behind "22.9% rescued
    (1,236/5,398)"; white path_effects stroke halo on purple dashed ConnectionPatch
    arrow (never on text); expanded b2_frame left to x=0.774 (width=0.215) and shifted
    ax_b2 to [0.870, 0.582, 0.106, 0.292] so "Class 3 (α/β)" has clean interior padding;
    added "n = 1,236 rescued" subtitle under "CATH class" and thin white bar edges (lw=0.35).
  - Panel c: Richer live real-data mdCATH 3-T slope half-violin (alpha=0.30, y_min=-0.45);
    card-matched translucent halo (alpha=0.84) behind "0.494 (24.1%<0)" lifted to y=0.855;
    "mdCATH (n = 5,398)" tag at top-left of gray band.
  - Panel d: Fixed legend/inset collision by shifting legend to bbox_to_anchor=(0.090, 0.025)
    (fontsize=4.75, handlelength=1.35, handletextpad=0.35) and nudging ax_in right to
    [0.638, 0.145, 0.342, 0.365]; added subtle pale teal ICC >= 0.80 target reliability
    zone (alpha=0.22) in both ax_d and ax_in; crisper white-haloed markers.

Outputs:
    <MELTSLOPE_OUT_DIR>/fig_ncs_5.pdf
    <MELTSLOPE_OUT_DIR>/fig_ncs_5.png

Size: 183 x 136 mm (Nature Portfolio double-column width).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Rectangle
from scipy.stats import gaussian_kde

# Import shared NCS visual design system (v2)
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fig_style_ncs import (
    FONT_AXIS_LABEL,
    FONT_TICK,
    FONT_TITLE,
    PALETTE,
    add_panel_label,
    apply_nature_style,
    check_canvas_clipping,
    despine_clean,
    draw_rounded_card,
    make_figure,
    save_figure,
)

DATA_DIR = Path(os.environ.get("MELTSLOPE_DATA_DIR", str(SCRIPT_DIR.parent / "results" / "ncs_v7")))
OUT_DIR = Path(os.environ.get("MELTSLOPE_OUT_DIR", str(SCRIPT_DIR.parent / "figures")))
FIG_STEM = "fig_ncs_5"

# Locked manuscript summary stats (used for prototype fallback + annotation checks)
LOCKED_MDCATH = {
    "n_domains": 5398,
    "rho_rmsf": -0.419,
    "rho_length": 0.392,
    "r2_panel_a": 0.112,
    "shift_n": 1236,
    "shift_pct": 22.9,
    "cath_bars": [
        ("Class 1 (α)", 31.1),
        ("Class 3 (α/β)", 21.8),
        ("Unmapped", 18.6),
        ("Class 2 (β)", 18.5),
    ],
    "slope_3t_median_icc": 0.494,
    "slope_3t_q25": 0.03,
    "slope_3t_q75": 0.72,
    "slope_3t_frac_lt0": 0.241,
    "mdcath_320k_median_icc": 0.948,
    "rho1_atlas_300k": 0.818,
    "rho1_mdcath_320k": 0.785,
    "rho1_slope_5398": 0.163,
    "rho1_slope_157": 0.138,
    "kp_slope_5398": 20.5,
    "kp_slope_157": 25.0,
}


def load_real_atlas_and_json() -> tuple[pd.DataFrame, dict]:
    """Load verified live ATLAS 81-chain ICC table and scaling generalization JSON."""
    atlas_path = DATA_DIR / "atlas_domain_icc.tsv"
    json_path = DATA_DIR / "ncs_cross_atlas_scaling_generalization.json"
    atlas_df = pd.read_csv(atlas_path, sep="\t")
    with open(json_path, "r", encoding="utf-8") as fh:
        scaling_json = json.load(fh)
    return atlas_df, scaling_json


# OFFLINE_AGENT_DATA_HOOK
def load_mdcath_5398_icc_table() -> tuple[pd.DataFrame, bool]:
    """
    Load the real 5,398-domain mdCATH ICC summary table if present locally:
        expected path: <DATA_DIR>/mdcath_5398_icc_summary.tsv
        expected cols: mean_rmsf_320k, icc_3t_slope, icc_5t_slope, length (optional), cath_class (optional)

    When running without the raw 5,398-domain table, falls back to a deterministic
    summary-matched parametric prototype (marked is_fallback=True).
    """
    candidate = DATA_DIR / "mdcath_5398_icc_summary.tsv"
    if candidate.exists():
        df = pd.read_csv(candidate, sep="\t")
        req = {"mean_rmsf_320k", "icc_3t_slope", "icc_5t_slope"}
        if req.issubset(df.columns):
            return df, False

    # PROTOTYPE FALLBACK — deterministic summary-matched 5,398-point prototype
    rng = np.random.default_rng(20261222)
    n = LOCKED_MDCATH["n_domains"]

    log_rmsf = rng.normal(loc=np.log(1.32), scale=0.38, size=n)
    log_rmsf = np.clip(log_rmsf, np.log(0.42), np.log(4.8))
    rmsf = np.exp(log_rmsf)

    z_rmsf = (log_rmsf - log_rmsf.mean()) / log_rmsf.std()
    latent = -0.44 * z_rmsf + np.sqrt(1 - 0.44**2) * rng.normal(0, 1, n)
    icc_3t = 0.50 + 0.34 * np.tanh(latent * 0.92) - 0.22 * np.maximum(0.0, -latent) ** 1.18
    icc_3t = np.clip(icc_3t + 0.035, -0.42, 0.97)
    med_shift = LOCKED_MDCATH["slope_3t_median_icc"] - float(np.median(icc_3t))
    icc_3t = np.clip(icc_3t + med_shift, -0.44, 0.97)

    low3 = icc_3t < 0.50
    target_n = LOCKED_MDCATH["shift_n"]
    rescue_prop = np.clip((0.50 - icc_3t) * 0.55 + rng.normal(0.0, 0.25, n), 0.0, 1.0)
    icc_5t = 0.50 + 0.44 * np.clip(icc_3t, -0.35, 0.95) + 0.36 * rescue_prop + rng.normal(0.0, 0.145, n)
    icc_5t = np.clip(icc_5t, -0.10, 0.985)

    low3_idx = np.where(low3)[0]
    sorted_low3 = low3_idx[np.argsort(icc_5t[low3_idx])[::-1]]
    cutoff_val = float(icc_5t[sorted_low3[target_n - 1]])
    delta = 0.8005 - cutoff_val
    icc_5t[low3_idx] = np.clip(icc_5t[low3_idx] + delta * 0.999, -0.10, 0.985)
    in_box = low3 & (icc_5t >= 0.80)
    cur_n = int(in_box.sum())
    if cur_n != target_n:
        order = low3_idx[np.argsort(icc_5t[low3_idx])[::-1]]
        if cur_n < target_n:
            icc_5t[order[cur_n:target_n]] = 0.802
        else:
            icc_5t[order[target_n:cur_n]] = 0.798

    df = pd.DataFrame(
        {
            "mean_rmsf_320k": rmsf,
            "icc_3t_slope": icc_3t,
            "icc_5t_slope": icc_5t,
        }
    )
    return df, True


def spearman_brown(rho1: float, k: np.ndarray) -> np.ndarray:
    """Spearman-Brown prophecy formula for k replicates given single-replicate rho1."""
    return (k * rho1) / (1.0 + (k - 1.0) * rho1)


def _draw_half_violin(
    ax: plt.Axes,
    values: np.ndarray,
    pos: float,
    color: str,
    side: str = "right",
    width: float = 0.28,
    alpha: float = 0.42,
    y_min: float = 0.0,
    y_max: float = 1.0,
    zorder: int = 2,
) -> None:
    """Draw a clean half-violin density lobe for a raincloud plot."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 5:
        return
    grid = np.linspace(max(y_min, vals.min() - 0.04), min(y_max, vals.max() + 0.02), 200)
    kde = gaussian_kde(vals, bw_method="scott")
    dens = kde(grid)
    if dens.max() > 0:
        dens = (dens / dens.max()) * width
    if side == "right":
        ax.fill_betweenx(grid, pos, pos + dens, color=color, alpha=alpha, linewidth=0, zorder=zorder)
        ax.plot(pos + dens, grid, color=color, linewidth=0.80, alpha=0.88, zorder=zorder + 1)
    else:
        ax.fill_betweenx(grid, pos - dens, pos, color=color, alpha=alpha, linewidth=0, zorder=zorder)
        ax.plot(pos - dens, grid, color=color, linewidth=0.80, alpha=0.88, zorder=zorder + 1)


def build_figure() -> tuple[plt.Figure, list[dict[str, object]], list[dict[str, object]]]:
    atlas_df, scaling_json = load_real_atlas_and_json()
    mdcath_df, is_fallback = load_mdcath_5398_icc_table()

    # Exact ATLAS metrics from live JSON/TSV
    law1 = scaling_json["law1_single_temp_reliability"]
    icc_1_1_vals = atlas_df["icc_1_1"].to_numpy(dtype=float)
    icc_1_3_vals = atlas_df["icc_1_3"].to_numpy(dtype=float)
    icc_c_3_vals = atlas_df["icc_c_3"].to_numpy(dtype=float)
    icc_1_5_sb_vals = spearman_brown(icc_1_1_vals, 5.0)

    med_1_1 = float(law1["icc_1_1"]["median"])
    med_1_3 = float(law1["icc_1_3"]["median"])
    med_c_3 = float(law1["icc_c_3"]["median"])
    med_1_5 = float(law1["icc_1_5_spearman_brown_projected"]["median"])

    fig = make_figure(width_mm=183.0, height_mm=136.0, dpi=300)
    apply_nature_style(dpi=300, base_linewidth=0.6)

    # Explicit normalized coordinates for precision layout (zero crowding)
    ax_a = fig.add_axes([0.072, 0.560, 0.340, 0.312])
    ax_a_top = fig.add_axes([0.072, 0.878, 0.340, 0.044])
    ax_a_right = fig.add_axes([0.417, 0.560, 0.036, 0.312])

    ax_b1 = fig.add_axes([0.525, 0.560, 0.236, 0.352])
    ax_b2 = fig.add_axes([0.870, 0.582, 0.106, 0.292])

    ax_c = fig.add_axes([0.072, 0.095, 0.415, 0.345])
    ax_d = fig.add_axes([0.565, 0.095, 0.415, 0.345])

    # =========================================================================
    # PANEL a: mdCATH 5,398-domain 3-T slope ICC vs Mean 320 K RMSF + marginals
    # =========================================================================
    x_a = mdcath_df["mean_rmsf_320k"].to_numpy(dtype=float)
    y_a = mdcath_df["icc_3t_slope"].to_numpy(dtype=float)

    hb_a = ax_a.hexbin(
        x_a,
        y_a,
        gridsize=36,
        extent=(0.35, 3.8, -0.45, 1.02),
        cmap="Blues",
        norm=LogNorm(vmin=1, vmax=95),
        mincnt=1,
        linewidths=0.12,
        edgecolors="none",
        alpha=0.86,
        zorder=2,
    )

    # Smooth KDE density contours overlaid lightly
    mask_a = (x_a >= 0.35) & (x_a <= 3.8) & (y_a >= -0.45) & (y_a <= 1.02)
    kde_a = gaussian_kde(np.vstack([x_a[mask_a], y_a[mask_a]]), bw_method=0.28)
    xg = np.linspace(0.40, 3.70, 90)
    yg = np.linspace(-0.42, 0.98, 90)
    XX, YY = np.meshgrid(xg, yg)
    ZZ = kde_a(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    levels = np.quantile(ZZ[ZZ > ZZ.max() * 0.08], [0.25, 0.55, 0.80, 0.93])
    ax_a.contour(
        XX,
        YY,
        ZZ,
        levels=levels,
        colors=[PALETTE["navy_dark"]],
        linewidths=0.65,
        alpha=0.62,
        zorder=3,
    )

    # Reference threshold lines
    ax_a.axhline(0.0, color=PALETTE["crimson"], linestyle=":", linewidth=0.75, alpha=0.8, zorder=1)
    ax_a.axhline(0.80, color=PALETTE["teal"], linestyle="--", linewidth=0.7, alpha=0.65, zorder=1)

    # Flush top marginal KDE density ribbon (Mean 320 K RMSF)
    gx_m = np.linspace(0.35, 3.8, 220)
    dx_m = gaussian_kde(x_a[mask_a], bw_method="scott")(gx_m)
    dx_max = float(dx_m.max())
    ax_a_top.fill_between(gx_m, 0.0, dx_m, color=PALETTE["slate_blue"], alpha=0.26, linewidth=0, zorder=2)
    ax_a_top.plot(gx_m, dx_m, color=PALETTE["navy_dark"], linewidth=0.70, alpha=0.82, zorder=3)
    # Biophysical flexibility cue in open tail headroom (clear of peak)
    ax_a_top.text(
        0.38,
        dx_max * 0.90,
        "Rigid core",
        fontsize=4.55,
        style="italic",
        color=PALETTE["slate"],
        ha="left",
        va="center",
        zorder=4,
    )
    ax_a_top.text(
        3.74,
        dx_max * 0.62,
        "Flexible loops",
        fontsize=4.55,
        style="italic",
        color=PALETTE["slate"],
        ha="right",
        va="center",
        zorder=4,
    )
    ax_a_top.annotate(
        "",
        xy=(2.95, dx_max * 0.62),
        xytext=(2.18, dx_max * 0.62),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["muted"], lw=0.55, alpha=0.70, shrinkA=0, shrinkB=0),
        zorder=4,
    )
    ax_a_top.set_xlim(0.35, 3.8)
    ax_a_top.set_ylim(0.0, dx_max * 1.15)
    ax_a_top.axis("off")

    # Flush right marginal KDE density ribbon (3-T melt-slope ICC)
    gy_m = np.linspace(-0.46, 1.04, 220)
    dy_m = gaussian_kde(y_a[mask_a], bw_method="scott")(gy_m)
    ax_a_right.fill_betweenx(gy_m, 0.0, dy_m, color=PALETTE["slate_blue"], alpha=0.26, linewidth=0, zorder=2)
    ax_a_right.plot(dy_m, gy_m, color=PALETTE["navy_dark"], linewidth=0.70, alpha=0.82, zorder=3)
    ax_a_right.axhline(0.0, color=PALETTE["crimson"], linestyle=":", linewidth=0.65, alpha=0.70, zorder=1)
    ax_a_right.axhline(0.80, color=PALETTE["teal"], linestyle="--", linewidth=0.65, alpha=0.60, zorder=1)
    ax_a_right.set_ylim(-0.46, 1.04)
    ax_a_right.set_xlim(0.0, float(dy_m.max()) * 1.18)
    ax_a_right.axis("off")

    # Compact colorbar cleanly in empty lower-right corner with soft white backdrop
    cb_bounds = (0.63, 0.125, 0.31, 0.044)
    draw_rounded_card(
        ax_a,
        cb_bounds[0] - 0.025,
        cb_bounds[1] - 0.095,
        cb_bounds[2] + 0.050,
        cb_bounds[3] + 0.130,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["grid"],
        linewidth=0.35,
        rounding=0.02,
        alpha=0.88,
        zorder=5,
    )
    cax_a = ax_a.inset_axes(list(cb_bounds), zorder=6)
    cb_a = fig.colorbar(hb_a, cax=cax_a, orientation="horizontal")
    cb_a.outline.set_linewidth(0.45)
    cb_a.outline.set_edgecolor(PALETTE["slate"])
    cb_a.ax.tick_params(labelsize=4.9, pad=1.0, length=1.6, width=0.45)
    cb_a.set_ticks([1, 10, 50])
    cb_a.set_ticklabels(["1", "10", "50"])
    cb_a.set_label("Domains / hex", fontsize=5.0, labelpad=1.3, color=PALETTE["slate"])

    # Stats text with soft translucent white halo for legibility over real hexes
    ax_a.text(
        0.97,
        0.78,
        "ρ = −0.419 (RMSF)\nρ = +0.392 (length)\nR² = 0.112  (n = 5,398)",
        transform=ax_a.transAxes,
        fontsize=5.65,
        ha="right",
        va="top",
        color=PALETTE["ink"],
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["white"], edgecolor="none", alpha=0.72),
        zorder=6,
    )

    ax_a.text(
        0.02,
        0.315,
        "ICC = 0",
        transform=ax_a.transAxes,
        fontsize=5.1,
        color=PALETTE["crimson"],
        ha="left",
        va="bottom",
    )
    ax_a.set_xlim(0.35, 3.8)
    ax_a.set_ylim(-0.46, 1.04)
    ax_a.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ax_a.set_yticks([-0.4, 0.0, 0.4, 0.8])
    ax_a.set_xlabel("Mean 320 K RMSF (Å)", fontsize=FONT_AXIS_LABEL)
    ax_a.set_ylabel("3-T melt-slope ICC(1,5)", fontsize=FONT_AXIS_LABEL)
    tag_fb = " *" if is_fallback else ""
    ax_a_top.set_title(f"Flexibility erodes 3-T slope reliability{tag_fb}", fontsize=FONT_TITLE, fontweight="bold", pad=3.5)
    despine_clean(ax_a)
    add_panel_label(ax_a_top, "a", x=-0.16, y=1.08)

    # =========================================================================
    # PANEL b1: mdCATH 3-T vs 5-T slope ICC hexbin (YlGnBu, zero wall clipping)
    # =========================================================================
    x_b = mdcath_df["icc_3t_slope"].to_numpy(dtype=float)
    y_b = mdcath_df["icc_5t_slope"].to_numpy(dtype=float)

    hb_b = ax_b1.hexbin(
        x_b,
        y_b,
        gridsize=30,
        extent=(-0.45, 1.02, -0.14, 1.04),
        cmap="YlGnBu",
        norm=LogNorm(vmin=1, vmax=120),
        mincnt=1,
        linewidths=0.12,
        edgecolors="none",
        zorder=2,
    )

    diag = np.linspace(-0.14, 1.0, 50)
    ax_b1.plot(diag, diag, color=PALETTE["muted"], linestyle=":", linewidth=0.8, zorder=3)

    # White-halo dashed highlight box for rescue quadrant (3T < 0.50 & 5T >= 0.80)
    rect_halo = Rectangle(
        (-0.42, 0.80),
        0.92,
        0.22,
        fill=False,
        edgecolor=PALETTE["white"],
        linewidth=2.3,
        linestyle="-",
        zorder=4,
    )
    rect_dash = Rectangle(
        (-0.42, 0.80),
        0.92,
        0.22,
        fill=False,
        edgecolor=PALETTE["plum"],
        linewidth=1.15,
        linestyle=(0, (3, 2)),
        zorder=5,
    )
    ax_b1.add_patch(rect_halo)
    ax_b1.add_patch(rect_dash)

    n_shift = int(((x_b < 0.50) & (y_b >= 0.80)).sum())
    pct_shift = 100.0 * n_shift / len(x_b)
    ax_b1.text(
        -0.40,
        0.91,
        f"{pct_shift:.1f}% rescued\n({n_shift:,}/{len(x_b):,})",
        fontsize=5.25,
        fontweight="bold",
        color=PALETTE["plum"],
        ha="left",
        va="center",
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PALETTE["white"], edgecolor="none", alpha=0.74),
        zorder=6,
    )

    # Compact colorbar inside empty lower-right triangle
    cax_b = ax_b1.inset_axes([0.52, 0.14, 0.42, 0.055])
    cb_b = fig.colorbar(hb_b, cax=cax_b, orientation="horizontal")
    cb_b.outline.set_linewidth(0.45)
    cb_b.ax.tick_params(labelsize=4.9, pad=1.2, length=1.8, width=0.45)
    cb_b.set_ticks([1, 10, 100])
    cb_b.set_ticklabels(["1", "10", "100"])
    cb_b.set_label("Domains / hex", fontsize=5.1, labelpad=1.4, color=PALETTE["slate"])

    ax_b1.set_xlim(-0.46, 1.04)
    ax_b1.set_ylim(-0.16, 1.06)
    ax_b1.set_xticks([-0.4, 0.0, 0.5, 1.0])
    ax_b1.set_yticks([0.0, 0.4, 0.8, 1.0])
    ax_b1.set_xlabel("3-T slope ICC(1,5)", fontsize=FONT_AXIS_LABEL)
    ax_b1.set_ylabel("5-T slope ICC(1,5)", fontsize=FONT_AXIS_LABEL)
    ax_b1.set_title("5-T sampling rescues 3-T slope", fontsize=FONT_TITLE - 0.15, fontweight="bold", pad=5.5)
    despine_clean(ax_b1)
    add_panel_label(ax_b1, r"$\mathbf{b_1}$", x=-0.20, y=1.04)

    # =========================================================================
    # PANEL b2: Detached right-strip CATH horizontal bar chart + dashed frame
    # =========================================================================
    cath_labels = [c[0] for c in LOCKED_MDCATH["cath_bars"]][::-1]
    cath_vals = [c[1] for c in LOCKED_MDCATH["cath_bars"]][::-1]
    cath_colors = [PALETTE["slate_blue"], PALETTE["muted"], PALETTE["teal"], PALETTE["plum"]]

    # Subtle matching dashed plum frame uniting b2 (y-labels + bars + title)
    b2_frame = FancyBboxPatch(
        (0.774, 0.520),
        0.215,
        0.398,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=PALETTE["plum_tint"],
        edgecolor=PALETTE["plum"],
        linewidth=0.80,
        linestyle=(0, (3, 2)),
        alpha=0.52,
        transform=fig.transFigure,
        zorder=0.5,
        clip_on=False,
    )
    fig.add_artist(b2_frame)

    y_pos = np.arange(len(cath_labels))
    bars = ax_b2.barh(
        y_pos,
        cath_vals,
        height=0.58,
        color=cath_colors,
        edgecolor=PALETTE["white"],
        linewidth=0.35,
        alpha=0.92,
        zorder=3,
    )
    for rect, val in zip(bars, cath_vals):
        ax_b2.text(
            val + 1.2,
            rect.get_y() + rect.get_height() / 2.0,
            f"{val:.1f}%",
            fontsize=5.35,
            fontweight="bold",
            color=PALETTE["ink"],
            ha="left",
            va="center",
        )

    ax_b2.set_facecolor("none")
    ax_b2.set_yticks(y_pos)
    ax_b2.set_yticklabels(cath_labels, fontsize=5.25, color=PALETTE["ink"])
    ax_b2.tick_params(axis="y", pad=2.0)
    ax_b2.set_xlim(0, 47.0)
    ax_b2.set_xticks([0, 15, 30])
    ax_b2.set_xticklabels(["0%", "15%", "30%"], fontsize=FONT_TICK)
    ax_b2.set_xlabel("Share of rescued", fontsize=FONT_AXIS_LABEL - 0.35, labelpad=2.2)
    ax_b2.set_title("CATH class", fontsize=FONT_TITLE - 0.4, fontweight="bold", pad=8.5, color=PALETTE["plum"])
    ax_b2.text(
        0.5,
        1.012,
        f"n = {n_shift:,} rescued",
        transform=ax_b2.transAxes,
        fontsize=4.55,
        color=PALETTE["slate"],
        ha="center",
        va="bottom",
    )
    despine_clean(ax_b2, top=True, right=True)
    add_panel_label(ax_b2, r"$\mathbf{b_2}$", x=-0.70, y=1.16)

    # Figure-level plum dashed ConnectionPatch arrow linking b1 rescue box -> b2 frame
    conn = ConnectionPatch(
        xyA=(0.50, 0.91),
        coordsA=ax_b1.transData,
        xyB=(0.774, 0.870),
        coordsB=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=7.5,
        color=PALETTE["plum"],
        linewidth=0.95,
        linestyle=(0, (2.5, 1.8)),
        alpha=0.90,
        connectionstyle="arc3,rad=-0.10",
        zorder=15,
    )
    conn.set_path_effects([pe.withStroke(linewidth=2.0, foreground=PALETTE["white"], alpha=0.82)])
    fig.add_artist(conn)

    # =========================================================================
    # PANEL c: Real ATLAS 300 K NPT raincloud + mdCATH reference band
    # =========================================================================
    rng_j = np.random.default_rng(7)
    categories = [
        ("ICC(1,1)\n1 rep", icc_1_1_vals, med_1_1, PALETTE["slate_blue"]),
        ("ICC(1,3)\n3 rep", icc_1_3_vals, med_1_3, PALETTE["teal"]),
        ("ICC(C,3)\nconsist.", icc_c_3_vals, med_c_3, PALETTE["emerald"]),
        ("ICC(1,5)\nSB proj.", icc_1_5_sb_vals, med_1_5, PALETTE["navy"]),
    ]

    ax_c.axvspan(3.60, 5.26, color=PALETTE["bg_card"], zorder=0)
    ax_c.axvline(3.60, color=PALETTE["grid"], linestyle="-", linewidth=0.75, zorder=1)
    ax_c.axhline(0.80, color=PALETTE["teal"], linestyle="--", linewidth=0.7, alpha=0.65, zorder=1)
    ax_c.axhline(0.0, color=PALETTE["crimson"], linestyle=":", linewidth=0.7, alpha=0.7, zorder=1)
    ax_c.text(
        3.67,
        1.215,
        "mdCATH (n = 5,398)",
        fontsize=4.6,
        color=PALETTE["slate"],
        ha="left",
        va="top",
        zorder=3,
    )

    for i, (lbl, vals, med, col) in enumerate(categories):
        _draw_half_violin(ax_c, vals, i + 0.04, col, side="right", width=0.28, alpha=0.38, zorder=2)
        jitter = rng_j.uniform(-0.22, -0.05, size=len(vals))
        ax_c.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=6.5,
            color=col,
            alpha=0.58,
            linewidths=0,
            zorder=3,
        )
        q25, q75 = np.percentile(vals, [25, 75])
        ax_c.plot([i + 0.04, i + 0.04], [q25, q75], color=PALETTE["ink"], linewidth=1.6, zorder=4)
        ax_c.scatter([i + 0.04], [med], s=18, color=PALETTE["white"], edgecolor=PALETTE["ink"], linewidth=0.95, zorder=5)

    # mdCATH 320 K reference marker (median = 0.948)
    x_md_320 = 4.04
    ax_c.scatter([x_md_320], [LOCKED_MDCATH["mdcath_320k_median_icc"]], s=36, marker="D",
                 color=PALETTE["amber"], edgecolor=PALETTE["ink"], linewidth=0.6, zorder=5)
    ax_c.text(x_md_320, LOCKED_MDCATH["mdcath_320k_median_icc"] - 0.085, "0.948",
              fontsize=5.55, fontweight="bold", color=PALETTE["amber"], ha="center", va="top")

    # mdCATH 3-T slope reference bar (median = 0.494, IQR 0.03-0.72, 24.1% < 0)
    x_md_3t = 4.74
    if not is_fallback:
        _draw_half_violin(
            ax_c,
            mdcath_df["icc_3t_slope"].to_numpy(dtype=float),
            x_md_3t,
            PALETTE["plum"],
            side="right",
            width=0.22,
            alpha=0.30,
            y_min=-0.45,
            y_max=1.0,
            zorder=2,
        )

    ax_c.plot([x_md_3t, x_md_3t], [0.03, 0.72], color=PALETTE["plum"], linewidth=2.2, solid_capstyle="round", zorder=4)
    # Crisp horizontal IQR whisker end-caps
    ax_c.plot([x_md_3t - 0.055, x_md_3t + 0.055], [0.03, 0.03], color=PALETTE["plum"], linewidth=1.1, zorder=4)
    ax_c.plot([x_md_3t - 0.055, x_md_3t + 0.055], [0.72, 0.72], color=PALETTE["plum"], linewidth=1.1, zorder=4)
    # Dashed downward extension representing 24.1% < 0
    ax_c.plot([x_md_3t, x_md_3t], [-0.09, 0.03], color=PALETTE["plum"], linewidth=1.0, linestyle=":", zorder=3)
    ax_c.scatter([x_md_3t], [0.494], s=36, marker="D",
                 color=PALETTE["plum"], edgecolor=PALETTE["ink"], linewidth=0.6, zorder=5)
    ax_c.text(
        x_md_3t,
        1.015,
        "0.494\n(24.1%<0)",
        fontsize=5.05,
        fontweight="bold",
        color=PALETTE["plum"],
        ha="center",
        va="bottom",
        linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.14", facecolor=PALETTE["bg_card"], edgecolor="none", alpha=0.84),
        zorder=6,
    )

    ax_c.text(
        0.0,
        1.015,
        "ATLAS med: 0.818 / 0.931 / 0.956 / 0.958  (n = 81 chains)",
        transform=ax_c.transAxes,
        fontsize=5.55,
        color=PALETTE["slate"],
        ha="left",
        va="bottom",
    )

    ax_c.set_xticks([0, 1, 2, 3, x_md_320, x_md_3t])
    ax_c.set_xticklabels(
        [c[0] for c in categories] + ["mdCATH\n320 K", "mdCATH\n3-T slope"],
        fontsize=5.6,
    )
    ax_c.set_xlim(-0.42, 5.26)
    ax_c.set_ylim(-0.13, 1.23)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("Intraclass correlation (ICC)", fontsize=FONT_AXIS_LABEL)
    ax_c.set_title("Single-T MD is highly reliable across atlases", fontsize=FONT_TITLE, fontweight="bold", pad=12.0)
    despine_clean(ax_c)
    add_panel_label(ax_c, "c", x=-0.14, y=1.08)

    # =========================================================================
    # PANEL d: Spearman-Brown replicate scaling curves + inset zoom (k'=1–6)
    # =========================================================================
    k_grid = np.linspace(1.0, 29.0, 300)
    sb_curves = [
        (r"ATLAS 300 K ($\rho_1$=0.818)", LOCKED_MDCATH["rho1_atlas_300k"], PALETTE["teal"], "-", 1.55),
        (r"mdCATH 320 K ($\rho_1$=0.785)", LOCKED_MDCATH["rho1_mdcath_320k"], PALETTE["amber"], "--", 1.4),
        (r"5,398-dom slope ($\rho_1$=0.163)", LOCKED_MDCATH["rho1_slope_5398"], PALETTE["plum"], "-", 1.55),
        (r"n=157 slope ($\rho_1$=0.138)", LOCKED_MDCATH["rho1_slope_157"], PALETTE["crimson"], "-.", 1.35),
    ]

    ax_d.axhspan(0.80, 1.03, color=PALETTE["teal_soft"], alpha=0.22, zorder=0)
    ax_d.axhline(0.80, color=PALETTE["ink"], linestyle=":", linewidth=0.75, alpha=0.65, zorder=1)
    ax_d.text(3.2, 0.818, "Target ICC = 0.80", fontsize=5.3, color=PALETTE["slate"], ha="left", va="bottom")

    for label, rho1, col, ls, lw in sb_curves:
        ax_d.plot(k_grid, spearman_brown(rho1, k_grid), label=label, color=col, linestyle=ls, linewidth=lw, zorder=3)

    for kp, col, txt, dx, dy in [
        (LOCKED_MDCATH["kp_slope_5398"], PALETTE["plum"], "k'≈20.5", -0.8, 0.042),
        (LOCKED_MDCATH["kp_slope_157"], PALETTE["crimson"], "k'≈25.0", 0.3, -0.068),
    ]:
        ax_d.plot([kp, kp], [0.0, 0.80], color=col, linestyle=":", linewidth=0.7, alpha=0.65, zorder=2)
        ax_d.scatter([kp], [0.80], s=26, color=col, edgecolor=PALETTE["white"], linewidth=0.80, zorder=5)
        ax_d.text(kp + dx, 0.80 + dy, txt, fontsize=5.4, fontweight="bold", color=col, ha="center", va="center")

    ax_d.set_xlim(1.0, 29.0)
    ax_d.set_ylim(0.08, 1.03)
    ax_d.set_xticks([1, 5, 10, 15, 20, 25])
    ax_d.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel("Replicates per condition (k')", fontsize=FONT_AXIS_LABEL)
    ax_d.set_ylabel("Projected reliability ICC(1,k')", fontsize=FONT_AXIS_LABEL)
    ax_d.set_title("Spearman–Brown replicate scaling", fontsize=FONT_TITLE, fontweight="bold", pad=5.0)
    # Shifted left & tightened to clear inset y-tick "0.75" cleanly under DejaVu Sans
    ax_d.legend(
        loc="lower left",
        bbox_to_anchor=(0.090, 0.025),
        fontsize=4.75,
        frameon=False,
        handlelength=1.35,
        handletextpad=0.35,
        labelspacing=0.28,
    )
    despine_clean(ax_d)
    add_panel_label(ax_d, "d", x=-0.14, y=1.03)

    # Crisp inset zoom (k'=1–6, y=0.75–1.00) with generous gutter from legend
    ax_in = ax_d.inset_axes([0.638, 0.145, 0.342, 0.365])
    k_zoom = np.linspace(1.0, 6.0, 100)
    ax_in.axhspan(0.80, 1.00, color=PALETTE["teal_soft"], alpha=0.22, zorder=0)
    ax_in.axhline(0.80, color=PALETTE["ink"], linestyle=":", linewidth=0.6, alpha=0.6, zorder=1)
    ax_in.plot(k_zoom, spearman_brown(LOCKED_MDCATH["rho1_atlas_300k"], k_zoom), color=PALETTE["teal"], lw=1.4, zorder=3)
    ax_in.plot(k_zoom, spearman_brown(LOCKED_MDCATH["rho1_mdcath_320k"], k_zoom), color=PALETTE["amber"], lw=1.3, ls="--", zorder=3)
    ax_in.scatter([3, 5], [spearman_brown(0.818, 3), spearman_brown(0.818, 5)],
                  s=18, color=PALETTE["teal"], edgecolor=PALETTE["white"], lw=0.60, zorder=5)
    ax_in.scatter([5], [spearman_brown(0.785, 5)],
                  s=18, color=PALETTE["amber"], edgecolor=PALETTE["white"], lw=0.60, zorder=5)
    ax_in.set_xlim(1.0, 6.0)
    ax_in.set_ylim(0.75, 1.00)
    ax_in.set_xticks([1, 2, 3, 4, 5, 6])
    ax_in.set_yticks([0.75, 0.85, 0.95, 1.00])
    ax_in.tick_params(labelsize=4.9, pad=1.2, length=1.8, width=0.45)
    ax_in.set_title("Zoom: k' = 1–6", fontsize=5.3, fontweight="bold", pad=2.0, loc="left", color=PALETTE["slate"])
    ax_in.set_facecolor(PALETTE["white"])
    for spine in ax_in.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color(PALETTE["slate"])

    if is_fallback:
        fig.text(
            0.985,
            0.012,
            "*Panels a, b use summary-matched prototype fallback (run locally with mdcath_5398_icc_summary.tsv for live mdCATH points).",
            fontsize=4.6,
            color=PALETTE["muted"],
            ha="right",
            va="bottom",
            style="italic",
        )

    clipped = check_canvas_clipping(fig)
    pdf_path, png_path, overlaps = save_figure(fig, OUT_DIR, FIG_STEM, dpi=300, check_overlaps=True)
    plt.close(fig)
    print(f"[Fig5] Saved: {pdf_path}")
    print(f"[Fig5] Saved: {png_path}")
    print(f"[Fig5] is_fallback={is_fallback}, overlaps={len(overlaps)}, clipped={len(clipped)}")
    for ov in overlaps:
        print(f"   OVERLAP: {ov}")
    for cl in clipped:
        print(f"   CLIPPED: {cl}")
    assert len(overlaps) == 0, f"Fig5 text overlaps detected: {overlaps}"
    assert len(clipped) == 0, f"Fig5 canvas clipping detected: {clipped}"
    return fig, overlaps, clipped


if __name__ == "__main__":
    build_figure()
