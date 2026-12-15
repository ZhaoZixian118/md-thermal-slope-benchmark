#!/usr/bin/env python3
"""
Production-ready the target journal v4.0 Figure 6 script (fig06_07_sampling_limits_rebuild).

Canvas: 180.0 mm x 124.0 mm (double-column, 2 x 2 GridSpec), Liberation Sans,
pdf.fonttype = 42, all text >= 7.0 pt, subscripts >= 5.04 pt
(mathtext.SHRINK_FACTOR = 0.72), Okabe-Ito colorblind-safe palette.

v4.0 Human-Readability Upgrades:
  - 4 plain-English 1-line panel titles:
      a  Wider T-span drives high-T RMSF dominance
      b  Higher ICC paradoxically lowers AUROC
      c  Reaching ICC = 0.8 needs ~25 replicates
      d  Even infinite replicates stay below 320 K RMSF
  - Panel a: Full 5,398-domain violin distributions from fig0607_span_spearman.csv
    with crisp white-boxed median pills (0.806, 0.531, 0.900, 0.214).
  - Panel b: Replaces "Attenuation prediction" with "Expected if noise-limited";
    labels actual drop "Actual: unfolding erodes signal".
  - Panel d: Lowers baseline fill_between/axhspan alpha to 0.06 (eliminating muddy
    overlap) and adds clean vertical bracket "Gap persists at m -> inf" between
    A_inf = 0.670 and 320 K RMSF (0.761).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import font_manager as _fm

for _f in (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
):
    try:
        _fm.fontManager.addfont(_f)
    except Exception:
        pass

import matplotlib._mathtext
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from scipy.stats import norm

# Ensure subscripts/superscripts meet >= 5.04 pt the target journal QC
matplotlib._mathtext.SHRINK_FACTOR = 0.72

# ==================== PATHS & DATA BLOCK ====================
_SCRIPT_DIR = Path(__file__).resolve().parent
_NC_V4_DIR = _SCRIPT_DIR.parent
_WS_ROOT = _NC_V4_DIR.parent

COST_CSV = _NC_V4_DIR / "results" / "fig10_accuracy_cost_source.csv"
SPAN_SPEARMAN_CSV = _NC_V4_DIR / "results" / "fig0607_span_spearman.csv"

SPAN_SPEARMAN_MEDIANS = {
    "320–379 K": {
        "span_label": "320–379 K (59 K)",
        "high_temp": "379 K",
        "low_temp": "320 K",
        "high_median": 0.806,
        "low_median": 0.531,
    },
    "320–450 K": {
        "span_label": "320–450 K (130 K)",
        "high_temp": "450 K",
        "low_temp": "320 K",
        "high_median": 0.900,
        "low_median": 0.214,
    },
}

# Panel b: Span trade-off points (median slope ICC vs Domainome oriented pooled AUROC, 659 sites)
SPAN_TRADEOFF_POINTS = [
    {"label": "320–379 K", "icc": 0.444, "auroc": 0.645, "ci": (0.564, 0.728)},
    {"label": "320–413 K", "icc": 0.675, "auroc": 0.626, "ci": None},
    {"label": "320–450 K", "icc": 0.783, "auroc": 0.528, "ci": None},
]
ATTEN_D = 1.003
ATTEN_ICC_B = 0.948

# Panel c: Replicate-axis Spearman-Brown ICC extrapolation
REPLICATE_ICC_RHO = 0.138
REPLICATE_ICC_MAX_M = 30
REPLICATE_ICC_OBS_MAX = 5
REPLICATE_ICC_TARGET = 0.80

# Panel d: Replicate-axis AUROC (enumerated m-subset means, 18 proteins, 659 sites)
REPLICATE_AUROC_POINTS = {
    1: 0.602,
    2: 0.620,
    3: 0.634,
    4: 0.641,
    5: 0.644,
}
BINORMAL_D_INF = 0.621
BINORMAL_C = 1.974
BINORMAL_A_INF = 0.670
BINORMAL_A_INF_CI = (0.576, 0.773)

PANEL_D_REF_SPECS = [
    {"csv_feature": "RSA",           "label": "RSA",        "display_val": 0.863, "color": "#009E73"},
    {"csv_feature": "ESM2 entropy",  "label": "ESM-2 35M",  "display_val": 0.802, "color": "#CC79A7"},
    {"csv_feature": "RMSF at 320 K", "label": "320 K RMSF", "display_val": 0.761, "color": "#0072B2"},
]

OUT_STEM = "fig06_07_sampling_limits_rebuild"
OUT_PDF_1 = _NC_V4_DIR / "figures" / f"{OUT_STEM}.pdf"
OUT_PDF_2 = OUT_PDF_1
OUT_PNG = _NC_V4_DIR / "figures" / f"{OUT_STEM}.png"

# Okabe-Ito colorblind-safe palette
OI_VERMILION = "#D55E00"
OI_BLUE = "#0072B2"
OI_PURPLE = "#CC79A7"
OI_GREEN = "#009E73"
TEXT_DARK = "#1F1F1F"
TEXT_MUTED = "#555555"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "font.size": 7.5,
            "axes.labelsize": 7.8,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "text.color": TEXT_DARK,
            "axes.labelcolor": TEXT_DARK,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "axes.edgecolor": "#333333",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def style_axes(ax: mpl.axes.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")


def add_panel_header(ax: mpl.axes.Axes, letter: str, title: str, x_letter: float = -0.18, y: float = 1.075) -> None:
    """Place bold lowercase panel letter + concise 1-line plain-English title."""
    ax.text(
        x_letter,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="black",
    )
    ax.text(
        x_letter + 0.055,
        y + 0.006,
        title,
        transform=ax.transAxes,
        fontsize=7.6,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=TEXT_DARK,
    )


def spearman_brown(m, rho=REPLICATE_ICC_RHO):
    m = np.asarray(m, dtype=float)
    return (m * rho) / (1.0 + (m - 1.0) * rho)


def binormal_auroc(m, d_inf=BINORMAL_D_INF, c=BINORMAL_C):
    m = np.asarray(m, dtype=float)
    return norm.cdf(d_inf / np.sqrt(2.0 * (1.0 + c / m)))


def attenuation_auroc(icc_s, d=ATTEN_D, icc_b=ATTEN_ICC_B):
    icc_s = np.asarray(icc_s, dtype=float)
    return norm.cdf(d * np.sqrt(icc_s / icc_b) / np.sqrt(2.0))


def load_reference_baselines(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path)
    refs = []
    for spec in PANEL_D_REF_SPECS:
        row = df.loc[df["feature"] == spec["csv_feature"]]
        if row.empty:
            raise ValueError(f"Feature '{spec['csv_feature']}' not found in {csv_path}")
        r = row.iloc[0]
        refs.append(
            {
                "label": spec["label"],
                "auroc": float(r["auroc_oriented"]),
                "display_val": spec["display_val"],
                "ci_lo": float(r["ci_lo"]),
                "ci_hi": float(r["ci_hi"]),
                "color": spec["color"],
            }
        )
    return refs


def draw_group_bracket(ax, x0, x1, y, h, text, color):
    ax.plot(
        [x0, x0, x1, x1],
        [y - h, y, y, y - h],
        color=color,
        lw=1.0,
        clip_on=False,
    )
    ax.text(
        0.5 * (x0 + x1),
        y + 0.035,
        text,
        ha="center",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color=color,
    )


def plot_panel_a(ax: mpl.axes.Axes) -> None:
    """Panel a: Full 5,398-domain violin distributions of slope-RMSF Spearman r."""
    style_axes(ax)
    add_panel_header(ax, "a", "Wider T-span drives high-T RMSF dominance")

    positions = [0.0, 0.82, 2.10, 2.92]
    colors = [OI_VERMILION, OI_VERMILION, OI_BLUE, OI_BLUE]
    alphas = [0.82, 0.34, 0.82, 0.34]

    m_narrow = SPAN_SPEARMAN_MEDIANS["320–379 K"]
    m_wide = SPAN_SPEARMAN_MEDIANS["320–450 K"]
    tick_labels = [
        f"High-T\n({m_narrow['high_temp']})",
        f"Low-T\n({m_narrow['low_temp']})",
        f"High-T\n({m_wide['high_temp']})",
        f"Low-T\n({m_wide['low_temp']})",
    ]

    ax.axhline(0.0, color="#999999", lw=0.7, ls="-", zorder=0)

    df_sp = pd.read_csv(SPAN_SPEARMAN_CSV)
    groups = [
        ("320-379 K", "High-T"),
        ("320-379 K", "Low-T"),
        ("320-450 K", "High-T"),
        ("320-450 K", "Low-T"),
    ]
    data_list = [
        df_sp.loc[
            (df_sp["span"] == sp) & (df_sp["endpoint_role"] == role),
            "spearman_r",
        ]
        .dropna()
        .values
        for sp, role in groups
    ]

    vp = ax.violinplot(
        data_list,
        positions=positions,
        widths=0.60,
        showmeans=False,
        showextrema=False,
        showmedians=False,
    )
    for body, col, alp in zip(vp["bodies"], colors, alphas):
        body.set_facecolor(col)
        body.set_edgecolor("none")
        body.set_alpha(alp)

    for x, vals, col in zip(positions, data_list, colors):
        med = float(np.median(vals))
        ax.plot([x - 0.19, x + 0.19], [med, med], color=col, lw=1.6, zorder=4)
        ax.text(
            x,
            med + 0.04,
            f"{med:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color=col,
            bbox=dict(
                boxstyle="round,pad=0.14",
                facecolor="white",
                edgecolor=col,
                linewidth=0.6,
                alpha=0.92,
            ),
            zorder=5,
        )

    ax.set_ylim(-1.02, 1.35)
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticklabels(["−1.0", "−0.5", "0.0", "0.5", "1.0"])
    bracket_y = 1.18

    draw_group_bracket(ax, -0.22, 1.04, bracket_y, 0.04, m_narrow["span_label"], OI_VERMILION)
    draw_group_bracket(ax, 1.88, 3.14, bracket_y, 0.04, m_wide["span_label"], OI_BLUE)

    ax.axvline(1.46, color="#E0E0E0", lw=0.8, ls=":", zorder=0)

    ax.set_xlim(-0.52, 3.44)
    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels)
    ax.set_ylabel("Within-domain Spearman r\nwith thermal slope")
    ax.set_xlabel("Endpoint RMSF temperature")


def plot_panel_b(ax: mpl.axes.Axes) -> None:
    """Panel b: ICC-AUROC span trade-off plane with plain-English noise vs unfolding labels."""
    style_axes(ax)
    add_panel_header(ax, "b", "Folded-state window preserves AUROC over unfolding")

    # Chance reference
    ax.axhline(0.50, color="#BBBBBB", lw=0.75, ls=":", zorder=0)
    ax.text(0.32, 0.505, "chance", fontsize=7.0, color="#888888", ha="left", va="bottom")

    # Analytic attenuation curve
    icc_grid = np.linspace(0.32, 0.96, 200)
    auroc_atten = attenuation_auroc(icc_grid)
    ax.plot(icc_grid, auroc_atten, color="#555555", lw=1.35, ls="--", zorder=2)
    ax.text(
        0.54,
        0.722,
        "Expected if noise-limited",
        fontsize=7.1,
        color="#444444",
        ha="center",
        va="bottom",
        rotation=11,
    )

    # Plot 3 span points + directional arrows
    pt_colors = [OI_VERMILION, OI_PURPLE, OI_BLUE]
    for i in range(len(SPAN_TRADEOFF_POINTS) - 1):
        p0 = SPAN_TRADEOFF_POINTS[i]
        p1 = SPAN_TRADEOFF_POINTS[i + 1]
        arr = FancyArrowPatch(
            (p0["icc"], p0["auroc"]),
            (p1["icc"], p1["auroc"]),
            arrowstyle="-|>",
            mutation_scale=9.5,
            lw=1.2,
            color="#444444",
            shrinkA=6.0,
            shrinkB=6.5,
            zorder=3,
        )
        ax.add_patch(arr)

    for pt, col in zip(SPAN_TRADEOFF_POINTS, pt_colors):
        if pt["ci"] is not None:
            lo, hi = pt["ci"]
            ax.errorbar(
                pt["icc"],
                pt["auroc"],
                yerr=[[pt["auroc"] - lo], [hi - pt["auroc"]]],
                fmt="none",
                ecolor=col,
                elinewidth=1.25,
                capsize=2.8,
                capthick=1.1,
                zorder=4,
            )
        ax.scatter(
            [pt["icc"]],
            [pt["auroc"]],
            s=42,
            color=col,
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
        )

    # Clean non-overlapping point labels
    ax.text(
        0.464,
        0.625,
        "320–379 K\n(0.444, 0.645)",
        fontsize=7.0,
        fontweight="bold",
        color=OI_VERMILION,
        ha="left",
        va="top",
        linespacing=1.08,
    )
    ax.text(
        0.692,
        0.635,
        "320–413 K\n(0.675, 0.626)",
        fontsize=7.0,
        fontweight="bold",
        color=OI_PURPLE,
        ha="left",
        va="bottom",
        linespacing=1.08,
    )
    ax.text(
        0.805,
        0.530,
        "320–450 K\n(0.783, 0.528)",
        fontsize=7.0,
        fontweight="bold",
        color=OI_BLUE,
        ha="left",
        va="center",
        linespacing=1.08,
    )

    # Plain-English callout labeling the actual drop (zero overlap with 320–379 K label)
    ax.annotate(
        "Actual: unfolding shifts\naway from folded signal",
        xy=(0.732, 0.574),
        xytext=(0.570, 0.508),
        fontsize=7.0,
        fontweight="bold",
        color=OI_VERMILION,
        ha="center",
        va="bottom",
        linespacing=1.08,
        arrowprops=dict(
            arrowstyle="-|>",
            color=OI_VERMILION,
            lw=0.95,
            shrinkA=2,
            shrinkB=4,
            mutation_scale=8.5,
            connectionstyle="arc3,rad=0.14",
        ),
        bbox=dict(
            boxstyle="round,pad=0.18",
            facecolor="#FFF7F2",
            edgecolor="#F2C6AE",
            linewidth=0.6,
        ),
        zorder=6,
    )

    # Directional summary badge in upper right
    ax.text(
        0.97,
        0.97,
        "320 → 450 K:\nICC ↑, AUROC ↓",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color=TEXT_DARK,
        bbox=dict(
            boxstyle="round,pad=0.20",
            facecolor="#F7F7F7",
            edgecolor="#CCCCCC",
            linewidth=0.6,
        ),
        zorder=6,
    )

    ax.set_xlim(0.30, 1.05)
    ax.set_ylim(0.48, 0.84)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("Median slope ICC")
    ax.set_ylabel("Oriented pooled AUROC\n(Domainome)")


def plot_panel_c(ax: mpl.axes.Axes) -> None:
    """Panel c: Replicate-axis ICC (log x-axis 1..30, mdCATH shaded band, ICC=0.8 at k~25)."""
    style_axes(ax)
    add_panel_header(ax, "c", "Reaching ICC = 0.8 needs ~25 replicates")

    ax.set_xscale("log")

    # Shaded mdCATH available replicate range (1..5)
    ax.axvspan(0.85, REPLICATE_ICC_OBS_MAX, color="#EFF3F8", alpha=0.85, zorder=0)
    ax.axvline(REPLICATE_ICC_OBS_MAX, color="#8A99AD", lw=0.9, ls=":", zorder=1)
    ax.text(
        1.03,
        0.965,
        "mdCATH (5 reps)",
        fontsize=7.0,
        fontweight="bold",
        color="#4B5D73",
        ha="left",
        va="top",
    )

    # Target ICC = 0.8 line
    ax.axhline(REPLICATE_ICC_TARGET, color="#666666", lw=0.85, ls=":", zorder=1)
    ax.text(
        1.03,
        0.818,
        "ICC = 0.8",
        fontsize=7.0,
        color="#444444",
        ha="left",
        va="bottom",
    )

    # Analytic curve
    m_obs = np.arange(1, REPLICATE_ICC_OBS_MAX + 1)
    m_ext_curve = np.linspace(REPLICATE_ICC_OBS_MAX, REPLICATE_ICC_MAX_M, 120)
    m_ext_pts = np.array([6, 8, 10, 12, 15, 20, 25, 30])

    ax.plot(m_obs, spearman_brown(m_obs), color=OI_VERMILION, lw=1.6, zorder=3)
    ax.plot(m_ext_curve, spearman_brown(m_ext_curve), color=OI_VERMILION, lw=1.4, ls="--", zorder=3)

    ax.scatter(
        m_obs,
        spearman_brown(m_obs),
        s=28,
        color=OI_VERMILION,
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
    )
    ax.scatter(
        m_ext_pts,
        spearman_brown(m_ext_pts),
        s=26,
        facecolor="white",
        edgecolor=OI_VERMILION,
        linewidth=1.15,
        zorder=4,
    )

    # Highlight ICC = 0.8 at k ~ 25
    k_target = (REPLICATE_ICC_TARGET * (1.0 - REPLICATE_ICC_RHO)) / (
        REPLICATE_ICC_RHO * (1.0 - REPLICATE_ICC_TARGET)
    )
    ax.scatter(
        [k_target],
        [REPLICATE_ICC_TARGET],
        s=52,
        facecolor=OI_BLUE,
        edgecolor="white",
        linewidth=0.9,
        zorder=6,
    )
    ax.annotate(
        "ICC = 0.8 at k ≈ 25",
        xy=(k_target, REPLICATE_ICC_TARGET - 0.018),
        xytext=(14.0, 0.43),
        fontsize=7.2,
        fontweight="bold",
        color=OI_BLUE,
        ha="center",
        va="center",
        arrowprops=dict(
            arrowstyle="-|>",
            color=OI_BLUE,
            lw=1.1,
            shrinkA=2,
            shrinkB=4,
            connectionstyle="arc3,rad=-0.12",
        ),
        zorder=6,
    )

    handles = [
        Line2D(
            [0], [0], color=OI_VERMILION, lw=1.5, ls="-", marker="o", markersize=4.4,
            markerfacecolor=OI_VERMILION, markeredgecolor=OI_VERMILION, markeredgewidth=0.5,
            label="Within 5 replicates (m = 1–5)",
        ),
        Line2D(
            [0], [0], color=OI_VERMILION, lw=1.3, ls="--", marker="o", markersize=4.4,
            markerfacecolor="white", markeredgecolor=OI_VERMILION, markeredgewidth=1.1,
            label=f"Spearman–Brown (ρ = {REPLICATE_ICC_RHO:.3f})",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        framealpha=0.95,
        borderpad=0.32,
        handlelength=1.9,
        fontsize=7.0,
    )

    ax.set_xlim(0.85, 36.0)
    ax.set_ylim(0.0, 1.02)
    major_ticks = [1, 2, 3, 5, 10, 20, 30]
    ax.set_xticks(major_ticks)
    ax.set_xticklabels([str(t) for t in major_ticks])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Replicates averaged, m")
    ax.set_ylabel("Per-residue slope ICC")


def plot_panel_d(ax: mpl.axes.Axes, refs: list[dict]) -> None:
    """Panel d: Replicate-axis AUROC (1..10 + broken axis // to inf) + alpha=0.06 ref bands + gap bracket."""
    style_axes(ax)
    add_panel_header(ax, "d", "Replicate gains saturate ($A_\\infty$ < RSA; CI overlaps RMSF)")

    x_break_lo = 1.05
    x_break_hi = 1.19
    x_inf = 1.32
    x_min, x_max = -0.05, 1.44

    # Draw 3 reference lines + ultra-clean alpha=0.06 95% CI bands (no muddy overlap)
    text_offsets = {
        "RSA":        (0.008, "bottom"),
        "ESM-2 35M":  (0.008, "bottom"),
        "320 K RMSF": (-0.008, "top"),
    }
    rmsf320_auroc = 0.761
    for ref in refs:
        col = ref["color"]
        lbl = ref["label"]
        if lbl == "320 K RMSF":
            rmsf320_auroc = ref["auroc"]
        ax.fill_between(
            [x_min, x_max],
            ref["ci_lo"],
            ref["ci_hi"],
            color=col,
            alpha=0.06,
            linewidth=0,
            zorder=0,
        )
        ax.axhline(
            ref["auroc"],
            color=col,
            lw=1.1,
            ls="--",
            zorder=2,
        )
        dy, va = text_offsets[lbl]
        ax.text(
            -0.015,
            ref["auroc"] + dy,
            f"{lbl} {ref['display_val']:.3f} ({ref['ci_lo']:.2f}–{ref['ci_hi']:.2f})",
            fontsize=7.0,
            fontweight="bold",
            color=col,
            ha="left",
            va=va,
            zorder=5,
        )

    # Observed m = 1..5 enumerated means
    m_obs = np.array(sorted(REPLICATE_AUROC_POINTS.keys()), dtype=float)
    y_obs = np.array([REPLICATE_AUROC_POINTS[int(m)] for m in m_obs], dtype=float)
    x_obs = np.log10(m_obs)

    ax.plot(x_obs, y_obs, color=OI_VERMILION, lw=1.6, zorder=4)
    ax.scatter(
        x_obs,
        y_obs,
        s=30,
        color=OI_VERMILION,
        edgecolor="white",
        linewidth=0.65,
        zorder=5,
    )

    # Binormal fit curve from m = 5..10
    m_fit = np.linspace(5.0, 10.0, 80)
    ax.plot(
        np.log10(m_fit),
        binormal_auroc(m_fit),
        color=OI_VERMILION,
        lw=1.35,
        ls="--",
        zorder=3,
    )

    # Subtle dotted bridge from break end to x_inf
    ax.plot(
        [x_break_hi + 0.02, x_inf],
        [binormal_auroc(10.0), BINORMAL_A_INF],
        color=OI_VERMILION,
        lw=1.0,
        ls=":",
        alpha=0.7,
        zorder=3,
    )

    # Asymptote point A_inf + 95% CI bar at x_inf
    ci_lo, ci_hi = BINORMAL_A_INF_CI
    ax.errorbar(
        x_inf,
        BINORMAL_A_INF,
        yerr=[[BINORMAL_A_INF - ci_lo], [ci_hi - BINORMAL_A_INF]],
        fmt="o",
        color=OI_VERMILION,
        markersize=5.2,
        markeredgecolor="white",
        markeredgewidth=0.7,
        elinewidth=1.35,
        capsize=3.2,
        capthick=1.15,
        zorder=6,
    )

    # Place A_inf label cleanly below the curve/point on the left of x_inf error bar
    ax.text(
        x_inf - 0.06,
        0.642,
        f"$A_\\infty$ = {BINORMAL_A_INF:.3f}\n({ci_lo:.3f}–{ci_hi:.3f})",
        fontsize=7.0,
        fontweight="bold",
        color=OI_VERMILION,
        ha="right",
        va="top",
        zorder=6,
    )

    # Clean vertical bracket "Gap persists at m -> inf" between A_inf = 0.670 and 320 K RMSF (0.761)
    bx = 1.245
    btick = 0.026
    ax.plot(
        [bx - btick, bx, bx, bx - btick],
        [BINORMAL_A_INF, BINORMAL_A_INF, rmsf320_auroc, rmsf320_auroc],
        color=OI_BLUE,
        lw=1.1,
        zorder=6,
    )
    ax.plot(
        [bx, x_inf - 0.02],
        [BINORMAL_A_INF, BINORMAL_A_INF],
        color=OI_BLUE,
        lw=0.7,
        ls=":",
        alpha=0.7,
        zorder=5,
    )
    ax.text(
        bx - 0.042,
        0.5 * (BINORMAL_A_INF + rmsf320_auroc) - 0.008,
        "Point est. −0.091\n(CI spans 0)",
        fontsize=7.0,
        fontweight="bold",
        color=OI_BLUE,
        ha="right",
        va="center",
        linespacing=1.12,
        zorder=6,
    )

    # Bottom footnote inside panel
    ax.text(
        0.02,
        0.028,
        "Mean over m-subsets (18 proteins, 659 sites)",
        transform=ax.transAxes,
        fontsize=7.0,
        color=TEXT_MUTED,
        ha="left",
        va="bottom",
    )

    major_m = [1, 2, 3, 5, 10]
    major_x = [np.log10(m) for m in major_m] + [x_inf]
    major_labels = [str(m) for m in major_m] + ["∞ (fit)"]
    ax.set_xticks(major_x)
    ax.set_xticklabels(major_labels)

    minor_m = [4, 6, 7, 8, 9]
    ax.set_xticks([np.log10(m) for m in minor_m], minor=True)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.55, 0.915)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("Replicates averaged, m")
    ax.set_ylabel("Slope AUROC (Domainome)")

    # Clean white mask + diagonal // axis-break marks on bottom spine
    ax.plot(
        [x_break_lo, x_break_hi],
        [0.0, 0.0],
        transform=ax.get_xaxis_transform(),
        color="white",
        lw=3.0,
        clip_on=False,
        zorder=7,
    )
    dx = 0.018
    dy_ax = 0.024
    for xb in (x_break_lo + 0.025, x_break_hi - 0.025):
        ax.plot(
            [xb - dx, xb + dx],
            [-dy_ax, dy_ax],
            transform=ax.get_xaxis_transform(),
            color="#333333",
            lw=0.95,
            clip_on=False,
            zorder=8,
        )


def main() -> None:
    configure_style()
    refs = load_reference_baselines(COST_CSV)

    # the target journal double-column: 180.0 mm x 124.0 mm
    fig_w = 180.0 / 25.4
    fig_h = 124.0 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.105,
        right=0.985,
        top=0.920,
        bottom=0.088,
        wspace=0.31,
        hspace=0.44,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_panel_a(ax_a)
    plot_panel_b(ax_b)
    plot_panel_c(ax_c)
    plot_panel_d(ax_d, refs)

    for out_pdf in (OUT_PDF_1, OUT_PDF_2):
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, format="pdf", dpi=300)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, format="png", dpi=300)
    plt.close(fig)

    print(f"[OK] Saved PDF 1     : {OUT_PDF_1} ({OUT_PDF_1.stat().st_size:,} bytes)")
    print(f"[OK] Saved PDF 2     : {OUT_PDF_2} ({OUT_PDF_2.stat().st_size:,} bytes)")
    print(f"[OK] Saved 300dpi PNG: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
