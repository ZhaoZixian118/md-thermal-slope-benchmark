#!/usr/bin/env python3
"""
Main Figure 6 — Law 3: Multiplicative heteroscedasticity and
empirical-Bayes (EB) variance moderation recovery.

Implements the Fig. 6 v3 Flagship Art Spec:
  - Flush-top 183.0 x 92.0 mm 3-panel geometry (y_top = 0.794 across a, b, c)
  - Panel a: warm YlOrBr hexbin + #5C2400 KDE contours + flush top & right warm
    amber-ochre marginal KDE density ribbons + constant-CV (beta = 1) reference line
    + compact lower-right inset colorbar inside subtle white backdrop card
  - Panel b: diverging gradient-weighted lollipop forest anchored at beta = 1.0 with
    biology-intuitive 2-line zone headers and DejaVu-Sans-safe 95% CI / IQR / split tags
  - Panel c: hero EB sign-inversion recovery (-0.063 -> +0.409) with luminous
    Observed ref. (~0.62) ribbon, enhanced 3-layer glowing curved crimson -> navy
    Bezier arrow, crisp pill badge, and 1-line micro-legend above ax_c

Preserves 100% compatibility with live mdcath_5398_eb_scaling.tsv (is_fallback=False)
and ZERO stroked outlines on text artists so all PDF text stays crisp and searchable.

Outputs:
    <MELTSLOPE_OUT_DIR>/fig_ncs_6.pdf
    <MELTSLOPE_OUT_DIR>/fig_ncs_6.png

Size: 183 x 92 mm (Nature Portfolio double-column width).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import gaussian_kde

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
    draw_pill_badge,
    make_figure,
    save_figure,
)

DATA_DIR = Path(os.environ.get("MELTSLOPE_DATA_DIR", str(SCRIPT_DIR.parent / "results" / "ncs_v7")))
OUT_DIR = Path(os.environ.get("MELTSLOPE_OUT_DIR", str(SCRIPT_DIR.parent / "figures")))
FIG_STEM = "fig_ncs_6"

LOCKED_MDCATH_EB = {
    "n_residues": 18287,
    "beta": 0.74,
    "r2": 0.60,
    "split_3vs2_med": 0.50,
    "split_3vs2_lo": 0.45,
    "split_3vs2_hi": 0.61,
    "within_domain_q25": 0.42,
    "within_domain_q75": 0.97,
}


def load_real_scaling_tables() -> tuple[pd.DataFrame, dict]:
    """Load verified live cross-atlas scaling generalization TSV and JSON."""
    tsv_path = DATA_DIR / "ncs_cross_atlas_scaling_generalization.tsv"
    json_path = DATA_DIR / "ncs_cross_atlas_scaling_generalization.json"
    tsv_df = pd.read_csv(tsv_path, sep="\t")
    with open(json_path, "r", encoding="utf-8") as fh:
        js = json.load(fh)
    return tsv_df, js


# OFFLINE_AGENT_DATA_HOOK
def load_mdcath_eb_scaling_table() -> tuple[pd.DataFrame, bool]:
    """
    Load the real 18,287-residue mdCATH heteroscedasticity table if present locally:
        expected path: <DATA_DIR>/mdcath_5398_eb_scaling.tsv
        expected cols: abs_slope, replicate_sd

    Falls back to a deterministic summary-matched prototype (SD ∝ |slope|^0.74, R^2 = 0.60).
    """
    candidate = DATA_DIR / "mdcath_5398_eb_scaling.tsv"
    if candidate.exists():
        df = pd.read_csv(candidate, sep="\t")
        if {"abs_slope", "replicate_sd"}.issubset(df.columns):
            return df, False

    # PROTOTYPE FALLBACK — deterministic summary-matched 18,287-residue prototype
    rng = np.random.default_rng(20261223)
    n = LOCKED_MDCATH_EB["n_residues"]
    beta = LOCKED_MDCATH_EB["beta"]
    target_r2 = LOCKED_MDCATH_EB["r2"]

    log10_x = rng.normal(loc=-2.15, scale=0.48, size=n)
    log10_x = np.clip(log10_x, -3.55, -0.75)

    var_signal = (beta ** 2) * float(np.var(log10_x))
    sigma_e = np.sqrt(var_signal * (1.0 - target_r2) / target_r2)
    intercept = -0.36
    log10_y = intercept + beta * log10_x + rng.normal(0.0, sigma_e, size=n)
    log10_y = np.clip(log10_y, -3.35, -0.55)

    df = pd.DataFrame(
        {
            "abs_slope": 10.0 ** log10_x,
            "replicate_sd": 10.0 ** log10_y,
        }
    )
    return df, True


def _quad_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evaluate quadratic Bezier curve at parameter array t in [0, 1]."""
    u = 1.0 - t
    return (u[:, None] ** 2) * p0 + 2.0 * (u * t)[:, None] * p1 + (t[:, None] ** 2) * p2


def build_figure() -> tuple[plt.Figure, list[dict[str, object]], list[dict[str, object]]]:
    tsv_df, js = load_real_scaling_tables()
    eb_df, is_fallback = load_mdcath_eb_scaling_table()

    # Extract exact live Law 3 & contrast-recovery metrics from JSON
    law3 = js["law3_multiplicative_heteroscedasticity"]
    atlas_pooled = law3["atlas_pooled_loglog"]
    atlas_chain = law3["atlas_within_chain_loglog"]["beta"]
    atlas_split = law3["atlas_split_replicate_2vs1"]
    amp = law3["atlas_amplitude_cancellation_check"]
    misato_rho = float(js["misato"]["within_complex_rho_rmsf_rsa"]["median"])

    fig = make_figure(width_mm=183.0, height_mm=92.0, dpi=300)
    apply_nature_style(dpi=300, base_linewidth=0.6)

    # Flush-top 183 x 92 mm geometry (y_top = 0.794 across ax_a_top, ax_b, ax_c)
    ax_a = fig.add_axes([0.072, 0.165, 0.222, 0.560])
    ax_a_top = fig.add_axes([0.072, 0.728, 0.222, 0.066], sharex=ax_a)
    ax_a_right = fig.add_axes([0.297, 0.165, 0.032, 0.560], sharey=ax_a)
    cax_a = fig.add_axes([0.194, 0.208, 0.088, 0.024])

    ax_b = fig.add_axes([0.416, 0.165, 0.205, 0.629])
    ax_c = fig.add_axes([0.730, 0.165, 0.240, 0.629])

    # =========================================================================
    # PANEL a: Warm YlOrBr hexbin + KDE contours + flush marginal KDE ribbons
    # =========================================================================
    x_raw_a = eb_df["abs_slope"].to_numpy(dtype=float)
    y_raw_a = eb_df["replicate_sd"].to_numpy(dtype=float)
    valid_a = np.isfinite(x_raw_a) & np.isfinite(y_raw_a) & (x_raw_a > 0) & (y_raw_a > 0)
    lx = np.log10(x_raw_a[valid_a])
    ly = np.log10(y_raw_a[valid_a])

    ext_a = (-3.55, -0.75, -3.35, -0.55)
    hb_a = ax_a.hexbin(
        lx,
        ly,
        gridsize=36,
        extent=ext_a,
        cmap='YlOrBr',
        norm=LogNorm(vmin=1, vmax=180),
        mincnt=1,
        linewidths=0.10,
        edgecolors="none",
        alpha=0.88,
        zorder=2,
    )

    mask_in = (lx >= ext_a[0]) & (lx <= ext_a[1]) & (ly >= ext_a[2]) & (ly <= ext_a[3])
    lx_in, ly_in = lx[mask_in], ly[mask_in]
    if len(lx_in) >= 50:
        if len(lx_in) > 12000:
            rng_k = np.random.default_rng(42)
            idx_k = rng_k.choice(len(lx_in), size=12000, replace=False)
            kde_x_pts = lx_in[idx_k]
            kde_y_pts = ly_in[idx_k]
        else:
            kde_x_pts = lx_in
            kde_y_pts = ly_in
        try:
            kde_a = gaussian_kde(np.vstack([kde_x_pts, kde_y_pts]), bw_method=0.28)
            xg = np.linspace(ext_a[0] + 0.05, ext_a[1] - 0.05, 90)
            yg = np.linspace(ext_a[2] + 0.05, ext_a[3] - 0.05, 90)
            XX, YY = np.meshgrid(xg, yg)
            ZZ = kde_a(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
            pos_z = ZZ[ZZ > ZZ.max() * 0.08]
            if len(pos_z) >= 10:
                levels = np.quantile(pos_z, [0.25, 0.55, 0.80, 0.93])
                ax_a.contour(
                    XX,
                    YY,
                    ZZ,
                    levels=levels,
                    colors=["#5C2400"],
                    linewidths=0.68,
                    alpha=0.62,
                    zorder=3,
                )
        except Exception:
            pass

        # Flush top marginal KDE density ribbon (warm amber-ochre matching Fig. 5a DNA)
        try:
            kde_x = gaussian_kde(kde_x_pts, bw_method=0.25)
            xg_m = np.linspace(ext_a[0], ext_a[1], 220)
            dx_m = kde_x(xg_m)
            ax_a_top.fill_between(xg_m, 0.0, dx_m, color="#D97706", alpha=0.28, linewidth=0)
            ax_a_top.plot(xg_m, dx_m, color="#78350F", linewidth=0.80, alpha=0.85)
            ax_a_top.set_xlim(ext_a[0], ext_a[1])
            ax_a_top.set_ylim(0.0, float(dx_m.max()) * 1.15)
        except Exception:
            pass

        # Flush right marginal KDE density ribbon
        try:
            kde_y = gaussian_kde(kde_y_pts, bw_method=0.25)
            yg_m = np.linspace(ext_a[2], ext_a[3], 220)
            dy_m = kde_y(yg_m)
            ax_a_right.fill_betweenx(yg_m, 0.0, dy_m, color="#D97706", alpha=0.28, linewidth=0)
            ax_a_right.plot(dy_m, yg_m, color="#78350F", linewidth=0.80, alpha=0.85)
            ax_a_right.set_ylim(ext_a[2], ext_a[3])
            ax_a_right.set_xlim(0.0, float(dy_m.max()) * 1.15)
        except Exception:
            pass

    ax_a_top.axis("off")
    ax_a_right.axis("off")

    # Subtle white rounded backdrop card behind lower-right inset colorbar
    cb_card = FancyBboxPatch(
        (0.184, 0.174),
        0.106,
        0.092,
        boxstyle="round,pad=0,rounding_size=0.008",
        facecolor=PALETTE["white"],
        edgecolor="#D1D5DB",
        linewidth=0.45,
        alpha=0.92,
        transform=fig.transFigure,
        zorder=7,
    )
    fig.add_artist(cb_card)
    cax_a.set_zorder(8)

    cb_a = fig.colorbar(hb_a, cax=cax_a, orientation="horizontal")
    cb_a.outline.set_linewidth(0.45)
    cb_a.outline.set_edgecolor(PALETTE["slate"])
    cb_a.ax.tick_params(labelsize=4.5, pad=0.8, length=1.5, width=0.42, color=PALETTE["ink"])
    cb_a.set_ticks([1, 10, 100])
    cb_a.set_ticklabels(["1", "10", "100"])
    cax_a.text(
        0.5,
        1.28,
        "n / hex",
        transform=cax_a.transAxes,
        fontsize=4.6,
        color=PALETTE["slate"],
        ha="center",
        va="bottom",
    )

    slope_fit, intercept_fit = np.polyfit(lx, ly, 1)
    y_hat = intercept_fit + slope_fit * lx
    ss_res = float(np.sum((ly - y_hat) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2_fit = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    beta_disp = LOCKED_MDCATH_EB["beta"] if is_fallback else slope_fit
    r2_disp = LOCKED_MDCATH_EB["r2"] if is_fallback else r2_fit

    # Dashed constant-CV (beta = 1.0) visual reference anchored at median centroid
    cx_med, cy_med = float(np.median(lx)), float(np.median(ly))
    x_ref = np.linspace(ext_a[0] + 0.14, ext_a[1] - 0.14, 100)
    y_ref = cy_med + 1.0 * (x_ref - cx_med)
    m_ref = (y_ref >= ext_a[2] + 0.06) & (y_ref <= ext_a[3] - 0.06)
    ax_a.plot(
        x_ref[m_ref],
        y_ref[m_ref],
        color=PALETTE["slate"],
        linestyle="--",
        linewidth=0.70,
        alpha=0.75,
        zorder=3.2,
    )
    ax_a.text(
        -1.32,
        -0.78,
        "β = 1",
        fontsize=4.5,
        color=PALETTE["slate"],
        ha="left",
        va="bottom",
        rotation=42,
        zorder=6,
    )

    # White-haloed power-law regression line
    x_line = np.linspace(
        max(ext_a[0] + 0.10, float(np.quantile(lx, 0.002))),
        min(ext_a[1] - 0.07, float(np.quantile(lx, 0.998))),
        100,
    )
    y_line = intercept_fit + slope_fit * x_line
    ax_a.plot(x_line, y_line, color=PALETTE["white"], linewidth=2.5, alpha=0.90,
              solid_capstyle="round", zorder=4)
    ax_a.plot(x_line, y_line, color=PALETTE["ink"], linewidth=1.22,
              solid_capstyle="round", zorder=5)

    # Double-ringed decile medians
    edges = np.quantile(lx, np.linspace(0.0, 1.0, 11))
    med_x, med_y = [], []
    for i in range(10):
        m = (lx >= edges[i]) & (lx <= edges[i + 1]) if i == 9 else (lx >= edges[i]) & (lx < edges[i + 1])
        if m.sum() > 20:
            med_x.append(float(np.median(lx[m])))
            med_y.append(float(np.median(ly[m])))
    ax_a.scatter(
        med_x,
        med_y,
        s=18,
        facecolor=PALETTE["white"],
        edgecolor=PALETTE["ink"],
        linewidth=0.88,
        zorder=6,
    )
    ax_a.scatter(
        med_x,
        med_y,
        s=3.2,
        facecolor="#9A3412",
        edgecolor="none",
        zorder=7,
    )

    # Crisp searchable PDF equation label (ZERO stroked outlines)
    ax_a.text(
        0.04,
        0.95,
        f"$\\mathrm{{SD}} \\propto |\\mathrm{{slope}}|^{{{beta_disp:.2f}}}$\n$R^2 = {r2_disp:.2f}$  (n = {len(lx):,})",
        transform=ax_a.transAxes,
        fontsize=5.55,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="top",
        linespacing=1.32,
        bbox=dict(
            boxstyle="round,pad=0.22,rounding_size=0.25",
            facecolor=PALETTE["white"],
            edgecolor="#E5E7EB",
            linewidth=0.4,
            alpha=0.90,
        ),
        zorder=8,
    )

    ax_a.set_xlim(ext_a[0], ext_a[1])
    ax_a.set_ylim(ext_a[2], ext_a[3])
    ax_a.set_xticks([-3.0, -2.0, -1.0])
    ax_a.set_xticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"], fontsize=FONT_TICK)
    ax_a.set_yticks([-3.0, -2.0, -1.0])
    ax_a.set_yticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"], fontsize=FONT_TICK)
    ax_a.set_xlabel(r"|3-T melt slope| ($\AA\ \mathrm{K}^{-1}$)", fontsize=FONT_AXIS_LABEL)
    ax_a.set_ylabel(r"Replicate SD ($\AA\ \mathrm{K}^{-1}$)", fontsize=FONT_AXIS_LABEL)
    tag_fb = " *" if is_fallback else ""
    despine_clean(ax_a)
    fig.text(
        0.072,
        0.855,
        f"Multiplicative noise scaling{tag_fb}",
        fontsize=FONT_TITLE,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )
    add_panel_label(ax_a, "a", x=-0.255, y=1.225)

    # =========================================================================
    # PANEL b: Gradient-weighted tapered lollipop forest anchored at beta = 1.0
    # =========================================================================
    rows = [
        ("mdCATH 3-vs-2", LOCKED_MDCATH_EB["split_3vs2_med"],
         LOCKED_MDCATH_EB["split_3vs2_lo"], LOCKED_MDCATH_EB["split_3vs2_hi"], "split", PALETTE["plum"]),
        ("mdCATH slope", 0.74,
         LOCKED_MDCATH_EB["within_domain_q25"], LOCKED_MDCATH_EB["within_domain_q75"], "IQR", PALETTE["plum"]),
        ("ATLAS 2-vs-1", float(atlas_split["mean_pooled_beta"]),
         float(atlas_split["range_pooled_beta"][0]), float(atlas_split["range_pooled_beta"][1]), "split", PALETTE["teal"]),
        ("ATLAS chains", float(atlas_chain["median"]),
         float(atlas_chain["q25"]), float(atlas_chain["q75"]), "IQR", PALETTE["teal"]),
        ("ATLAS pooled", float(atlas_pooled["beta"]),
         float(atlas_pooled["beta_ci_lo"]), float(atlas_pooled["beta_ci_hi"]), "95% CI", PALETTE["teal"]),
    ]

    ax_b.axvspan(0.28, 1.0, color=PALETTE["plum_tint"], alpha=0.60, zorder=0)
    ax_b.axvspan(1.0, 1.86, color=PALETTE["teal_tint"], alpha=0.60, zorder=0)

    for r_i in range(len(rows)):
        ax_b.axhline(r_i, color=PALETTE["grid"], linewidth=0.40, alpha=0.65, zorder=1)

    ax_b.axvline(1.0, color=PALETTE["ink"], linestyle="--", linewidth=0.88, zorder=2)

    n_seg = 22
    y_idx = np.arange(len(rows))
    tag_texts = []
    for i, (label, est, lo, hi, tag, col) in enumerate(rows):
        xs = np.linspace(1.0, est, n_seg + 1)
        for s_i in range(n_seg):
            frac = (s_i + 0.5) / n_seg
            lw_s = 0.9 + 1.8 * frac
            al_s = 0.16 + 0.44 * frac
            ax_b.plot([xs[s_i], xs[s_i + 1]], [i, i], color=col,
                      linewidth=lw_s, alpha=al_s, solid_capstyle="butt", zorder=2)

        ax_b.plot([lo, hi], [i, i], color=col, linewidth=1.15, solid_capstyle="round", zorder=3)
        ax_b.plot([lo, lo], [i - 0.115, i + 0.115], color=col, linewidth=0.9, zorder=3)
        ax_b.plot([hi, hi], [i - 0.115, i + 0.115], color=col, linewidth=0.9, zorder=3)

        ax_b.scatter([est], [i], s=48, color=col, alpha=0.20, edgecolor="none", zorder=4)
        ax_b.scatter([est], [i], s=26, color=col, edgecolor=PALETTE["white"], linewidth=0.75, zorder=5)

        ax_b.text(
            est,
            i + 0.24,
            f"{est:.3f}" if "ATLAS" in label else f"{est:.2f}",
            fontsize=5.2,
            fontweight="bold",
            color=col,
            ha="center",
            va="bottom",
            zorder=6,
        )

        tt = ax_b.text(
            1.018,
            i,
            tag,
            transform=ax_b.get_yaxis_transform(),
            fontsize=4.65,
            color=PALETTE["slate"],
            ha="left",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.16,rounding_size=0.25",
                facecolor=PALETTE["bg_card"],
                edgecolor=PALETTE["grid"],
                linewidth=0.4,
            ),
            clip_on=False,
        )
        tag_texts.append(tt)

    # Biology-intuitive 2-line zone headers
    ax_b.text(
        0.64,
        5.04,
        "Sublinear (β < 1)",
        fontsize=4.65,
        color=PALETTE["plum"],
        ha="center",
        va="center",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.19,rounding_size=0.30",
            facecolor=PALETTE["white"],
            edgecolor=PALETTE["plum"],
            linewidth=0.45,
            alpha=0.92,
        ),
        zorder=7,
    )
    ax_b.text(
        0.64,
        4.64,
        "Noise grows slower\nthan signal",
        fontsize=4.20,
        color=PALETTE["plum"],
        ha="center",
        va="center",
        linespacing=1.12,
        alpha=0.92,
        zorder=7,
    )
    ax_b.text(
        1.43,
        5.04,
        "Superlinear (β > 1)",
        fontsize=4.65,
        color=PALETTE["teal"],
        ha="center",
        va="center",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.19,rounding_size=0.30",
            facecolor=PALETTE["white"],
            edgecolor=PALETTE["teal"],
            linewidth=0.45,
            alpha=0.92,
        ),
        zorder=7,
    )
    ax_b.text(
        1.43,
        4.64,
        "Noise outpaces\nsignal",
        fontsize=4.20,
        color=PALETTE["teal"],
        ha="center",
        va="center",
        linespacing=1.12,
        alpha=0.92,
        zorder=7,
    )

    ax_b.set_yticks(y_idx)
    ax_b.set_yticklabels([r[0] for r in rows], fontsize=5.75, color=PALETTE["ink"])
    ax_b.set_xlim(0.28, 1.86)
    ax_b.set_ylim(-0.55, 5.45)
    ax_b.set_xticks([0.4, 0.7, 1.0, 1.3, 1.6])
    ax_b.set_xlabel("Scaling exponent β  (CV = const. at 1.0)", fontsize=FONT_AXIS_LABEL)
    despine_clean(ax_b)
    title_b = fig.text(
        0.416,
        0.855,
        "Cross-atlas scaling exponent",
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )
    label_b = add_panel_label(ax_b, "b", x=-0.345, y=1.095)

    # =========================================================================
    # PANEL c: Dramatic EB sign-inversion recovery trajectory (-0.063 -> +0.409)
    # =========================================================================
    raw_rho = float(amp["median_within_chain_rho_rmsf_vs_rsa"])        # +0.627
    unmod_t = float(amp["median_within_chain_rho_unmod_t_vs_rsa"])     # -0.063
    eb_t = float(amp["median_within_chain_rho_eb_mod_t_vs_rsa"])       # +0.409
    eb_gain = eb_t - unmod_t                                           # +0.472

    ax_c.axhspan(-0.22, 0.0, color=PALETTE["crimson_tint"], alpha=0.92, zorder=0)
    ax_c.axhspan(0.0, 0.82, color="#F3F8FC", alpha=0.68, zorder=0)

    for gy in (0.2, 0.4, 0.6):
        ax_c.axhline(gy, color=PALETTE["grid"], linewidth=0.42, alpha=0.65, zorder=0)

    ax_c.text(
        -0.38,
        -0.175,
        "Sign-inversion zone (ρ < 0)",
        fontsize=4.5,
        color=PALETTE["crimson"],
        alpha=0.88,
        style="italic",
        ha="left",
        va="bottom",
        zorder=2,
    )
    ax_c.axhline(0.0, color=PALETTE["crimson"], linestyle=":", linewidth=0.90, alpha=0.90, zorder=1)

    band_lo = min(raw_rho, misato_rho) - 0.024
    band_hi = max(raw_rho, misato_rho) + 0.024
    band_mid = 0.5 * (raw_rho + misato_rho)
    ax_c.axhspan(band_lo, band_hi, color=PALETTE["teal_tint"], alpha=0.88, zorder=1)
    ax_c.axhline(band_lo, color=PALETTE["teal"], linewidth=0.35, alpha=0.35, zorder=1.2)
    ax_c.axhline(band_hi, color=PALETTE["teal"], linewidth=0.35, alpha=0.35, zorder=1.2)
    ax_c.axhline(band_mid, color=PALETTE["slate"], linestyle="--", linewidth=0.78, alpha=0.82, zorder=2)
    ax_c.text(
        1.0,
        band_hi + 0.022,
        "Observed ref. (~0.62)",
        fontsize=4.85,
        color=PALETTE["slate"],
        ha="center",
        va="bottom",
        zorder=4,
    )

    x_raw, x_hero, x_mis = 0.0, 1.0, 2.0
    ax_c.plot([x_raw, x_raw], [0.0, raw_rho], color=PALETTE["teal"],
              linestyle="-", linewidth=1.1, alpha=0.28, zorder=2)
    ax_c.plot([x_mis, x_mis], [0.0, misato_rho], color=PALETTE["ochre"],
              linestyle="-", linewidth=1.1, alpha=0.28, zorder=2)

    ax_c.scatter([x_raw], [raw_rho], s=86, marker="o", color=PALETTE["teal"], alpha=0.18, edgecolor="none", zorder=4)
    ax_c.scatter([x_raw], [raw_rho], s=42, marker="o", color=PALETTE["teal"],
                 edgecolor=PALETTE["white"], linewidth=0.75, zorder=5)
    ax_c.text(x_raw, raw_rho + 0.056, f"+{raw_rho:.3f}", fontsize=5.7, fontweight="bold",
              color=PALETTE["teal"], ha="center", va="bottom", zorder=6)

    ax_c.scatter([x_mis], [misato_rho], s=88, marker="s", color=PALETTE["ochre"], alpha=0.18, edgecolor="none", zorder=4)
    ax_c.scatter([x_mis], [misato_rho], s=42, marker="s", color=PALETTE["ochre"],
                 edgecolor=PALETTE["white"], linewidth=0.75, zorder=5)
    ax_c.text(x_mis, misato_rho + 0.056, f"+{misato_rho:.3f}", fontsize=5.7, fontweight="bold",
              color=PALETTE["ochre"], ha="center", va="bottom", zorder=6)

    # 3-layer glowing curved crimson -> navy Bezier recovery arrow
    p0 = np.array([x_hero - 0.02, unmod_t + 0.032])
    p1 = np.array([x_hero - 0.29, 0.175])
    p2 = np.array([x_hero - 0.02, eb_t - 0.036])

    t_vals = np.linspace(0.0, 1.0, 60)
    pts = _quad_bezier(p0, p1, p2, t_vals)

    ax_c.plot(pts[:, 0], pts[:, 1], color=PALETTE["navy"], linewidth=8.0, alpha=0.07,
              solid_capstyle="round", zorder=2.8)
    ax_c.plot(pts[:, 0], pts[:, 1], color=PALETTE["navy"], linewidth=5.0, alpha=0.14,
              solid_capstyle="round", zorder=3)
    ax_c.plot(pts[:, 0], pts[:, 1], color=PALETTE["white"], linewidth=3.6, alpha=0.92,
              solid_capstyle="round", zorder=4)

    traj_cmap = LinearSegmentedColormap.from_list(
        "eb_recovery", [PALETTE["crimson"], "#6B4E9B", PALETTE["navy"]]
    )
    for k in range(len(t_vals) - 1):
        frac = (k + 0.5) / (len(t_vals) - 1)
        ax_c.plot(
            pts[k : k + 2, 0],
            pts[k : k + 2, 1],
            color=traj_cmap(frac),
            linewidth=1.40 + 1.25 * frac,
            solid_capstyle="round",
            zorder=5,
        )

    head_arrow = FancyArrowPatch(
        (float(pts[-4, 0]), float(pts[-4, 1])),
        (float(x_hero - 0.01), float(eb_t - 0.026)),
        arrowstyle="-|>,head_length=5.8,head_width=3.8",
        color=PALETTE["navy"],
        linewidth=1.8,
        zorder=6,
    )
    ax_c.add_patch(head_arrow)

    ax_c.plot([x_hero, x_hero], [unmod_t, eb_t], color=PALETTE["muted"],
              linestyle=":", linewidth=0.70, alpha=0.65, zorder=2)

    ax_c.scatter([x_hero], [unmod_t], s=92, marker="o", color=PALETTE["crimson"], alpha=0.18, edgecolor="none", zorder=6)
    ax_c.scatter([x_hero], [unmod_t], s=44, marker="o", color=PALETTE["crimson"],
                 edgecolor=PALETTE["white"], linewidth=0.8, zorder=7)
    ax_c.scatter([x_hero], [eb_t], s=100, marker="^", color=PALETTE["navy"], alpha=0.18, edgecolor="none", zorder=6)
    ax_c.scatter([x_hero], [eb_t], s=50, marker="^", color=PALETTE["navy"],
                 edgecolor=PALETTE["white"], linewidth=0.8, zorder=7)

    ax_c.text(x_hero, unmod_t - 0.042, f"−{abs(unmod_t):.3f}", fontsize=5.6, fontweight="bold",
              color=PALETTE["crimson"], ha="center", va="top", zorder=8)
    ax_c.text(x_hero, eb_t + 0.048, f"+{eb_t:.3f}", fontsize=5.8, fontweight="bold",
              color=PALETTE["navy"], ha="center", va="bottom", zorder=8)

    draw_pill_badge(
        ax_c,
        x_hero + 0.11,
        0.195,
        f"+{eb_gain:.3f} gain\nUnmod.: inverted\nEB-mod. t fix",
        facecolor=PALETTE["navy_tint"],
        edgecolor=PALETTE["navy"],
        textcolor=PALETTE["navy_dark"],
        fontsize=4.60,
        fontweight="bold",
        pad=0.26,
        ha="left",
        va="center",
        transform=ax_c.transData,
        zorder=8,
    )

    ax_c.set_xticks([x_raw, x_hero, x_mis])
    ax_c.set_xticklabels(["ATLAS\nRaw", "Unmod. →\nEB-mod. t", "MISATO\nHolo"], fontsize=5.7)
    ax_c.set_xlim(-0.44, 2.46)
    ax_c.set_ylim(-0.21, 0.82)
    ax_c.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax_c.set_ylabel("Within-chain ρ (vs RSA)", fontsize=FONT_AXIS_LABEL, labelpad=0.8)
    despine_clean(ax_c)

    # 1-line figure-level micro-legend directly above ax_c
    fig.text(
        0.850,
        0.808,
        f"● Unmod. ratio: inverted sign   ▲ EB-mod. t: +{eb_gain:.3f} gain",
        fontsize=4.35,
        color=PALETTE["slate"],
        ha="center",
        va="bottom",
    )

    title_c = fig.text(
        0.730,
        0.855,
        "EB recovers structural contrast",
        fontsize=6.5,
        fontweight="bold",
        color=PALETTE["ink"],
        ha="left",
        va="bottom",
    )
    label_c = add_panel_label(ax_c, "c", x=-0.235, y=1.095)

    if is_fallback:
        fig.text(
            0.985,
            0.014,
            "*Panel a uses summary-matched prototype fallback (run locally with mdcath_5398_eb_scaling.tsv for live 18,287-residue hexbin).",
            fontsize=4.3,
            color=PALETTE["muted"],
            ha="right",
            va="bottom",
            style="italic",
        )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb_c = title_c.get_window_extent(renderer=renderer)
    fig_w_px = fig.bbox.width
    right_margin_pct = 100.0 * (fig_w_px - bb_c.x1) / fig_w_px

    bb_tb = title_b.get_window_extent(renderer=renderer)
    bb_lc = label_c.get_window_extent(renderer=renderer)
    gap_tb_lc_px = bb_lc.x0 - bb_tb.x1

    bb_ylc = ax_c.yaxis.label.get_window_extent(renderer=renderer)
    max_tag_x1 = max(t.get_window_extent(renderer=renderer).x1 for t in tag_texts)
    gap_tags_ylc_px = bb_ylc.x0 - max_tag_x1

    print(f"[Fig6] Panel c title right margin: {right_margin_pct:.2f}% ({(fig_w_px - bb_c.x1):.1f} px)")
    print(f"[Fig6] Gap Panel b title -> Panel c label: {gap_tb_lc_px:.1f} px")
    print(f"[Fig6] Gap Panel b tags -> Panel c y-label: {gap_tags_ylc_px:.1f} px")

    clipped = check_canvas_clipping(fig)
    pdf_path, png_path, overlaps = save_figure(fig, OUT_DIR, FIG_STEM, dpi=300, check_overlaps=True)
    plt.close(fig)
    print(f"[Fig6] Saved: {pdf_path}")
    print(f"[Fig6] Saved: {png_path}")
    print(f"[Fig6] is_fallback={is_fallback}, overlaps={len(overlaps)}, clipped={len(clipped)}")
    for ov in overlaps:
        print(f"   OVERLAP: {ov}")
    for cl in clipped:
        print(f"   CLIPPED: {cl}")
    assert len(overlaps) == 0, f"Fig6 text overlaps detected: {overlaps}"
    assert len(clipped) == 0, f"Fig6 canvas clipping detected: {clipped}"
    assert right_margin_pct >= 4.5, f"Fig6 title right margin < 4.5%: {right_margin_pct:.2f}%"
    assert gap_tags_ylc_px >= 15.0, f"Fig6 tags -> Panel c y-label gap < 15 px: {gap_tags_ylc_px:.1f} px"
    return fig, overlaps, clipped


if __name__ == "__main__":
    build_figure()
