#!/usr/bin/env python3
"""
the target journal double-column (180 mm x 76 mm) Figure 5 (Final v2):
Multiplicative noise, alternative physical scalings, and sign-consistency filtering.

All P0, P1, and P2 fixes applied:
  1. P0 (preserved): Panel b removes opaque white bbox on Δ = −0.079* (facecolor='none')
     and places 320 K RMSF callout cleanly to the right of the 95% CI band so the blue
     CI ribbon is 100% smooth and unobstructed.
  2. P1-1: Increased horizontal gap between Panel b's 320 K RMSF callout right edge and
     Panel c's y-axis title from 1.02 mm to >= 2.5 mm by wrapping the callout to 4 lines
     ("320 K\nRMSF\n0.761\n(95% CI)") and tuning ax_b / ax_c horizontal placement.
  3. P1-2: Updated Panel a stats box second line to
     "AUROC: slope 0.644 $\\rightarrow$ t-stat 0.510" for a self-explanatory causal chain,
     with ax_a widened slightly so the box sits cleanly inside Panel a with zero clipping.
  4. P1-3: Added a clean, frameless ax.legend() in Panel a bottom-right whitespace
     distinguishing "Decile medians" and "Power-law fit".
  5. P2 polish: Added subtle white stroke (linewidth=2.4, alpha=0.8) behind the
     dark-blue dashed power-law fit line; italicized "Fisher $p$ = 0.72" in Panel c;
     deepened Panel c orange median text to #B87700 for stronger print contrast.
  6. Strict typography & vector standards: 180.0 x 76.0 mm, pdf.fonttype = 42,
     Liberation Sans (text + custom mathtext), SHRINK_FACTOR = 0.72 (all glyphs >= 5.04 pt),
     0 DejaVu, 0 Type 3, 300 dpi PNG.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import matplotlib as mpl
from matplotlib import font_manager as _fm

for _f in (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
):
    if Path(_f).exists():
        try:
            _fm.fontManager.addfont(_f)
        except Exception:
            pass

mpl.use("Agg")
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.72

import matplotlib.colors as mcolors
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np

# ==================== DATA BLOCK ====================

FALLBACK_DATA_DIR = Path(__file__).resolve().parent.parent / "figures"


def _resolve_data_file(primary: str | Path, filename: str) -> str:
    """Resolve data file preserving local conventions with dual fallback to 03_data/."""
    candidates = [
        Path(primary),
        Path(__file__).resolve().parent.parent / "03_data" / filename,
        FALLBACK_DATA_DIR / filename,
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return str(primary)


COST_CSV: str = _resolve_data_file(
    "figures/fig5_accuracy_cost_ladder_source.csv",
    "fig5_accuracy_cost_ladder_source.csv",
)

VERIFY_DATA_DIR = Path("results")

HEXBIN_CSV: Optional[str] = _resolve_data_file(
    VERIFY_DATA_DIR / "fig05_hexbin.csv",
    "fig05_hexbin.csv",
)
SIGN_FILTER_CSV: Optional[str] = _resolve_data_file(
    VERIFY_DATA_DIR / "fig05_sign_filter.csv",
    "fig05_sign_filter.csv",
)

# Verified Panel a summary statistics
PANEL_A_STATS = {
    "exponent": 0.74,
    "intercept_log10": -0.52,
    "r2": 0.60,
    "n_residues": 18287,
    "auroc_slope": 0.644,
    "auroc_tstat": 0.510,
    "cbar_vmin": 1.0,
    "cbar_vmax": 500.0,
}

# Panel b: All 5 physical scalings with verified 95% protein-level bootstrap CIs
SCALINGS = [
    {
        "label": "Harmonic\n" + r"(RMSF$^2 \propto T$)",
        "auroc": 0.683,
        "ci_lo": 0.6193,
        "ci_hi": 0.7581,
        "group": "improved",
    },
    {
        "label": "Inverse-variance\nweighted LS",
        "auroc": 0.664,
        "ci_lo": 0.6000,
        "ci_hi": 0.7312,
        "group": "improved",
    },
    {
        "label": "Linear OLS\n" + r"(RMSF $\propto T$)",
        "auroc": 0.644,
        "ci_lo": "FROM_COST_CSV",  # 0.5641
        "ci_hi": "FROM_COST_CSV",  # 0.7281
        "group": "linear",
    },
    {
        "label": "Arrhenius\n" + r"(ln RMSF$^2 \propto -1/T$)",
        "auroc": 0.476,
        "ci_lo": 0.4093,
        "ci_hi": 0.6327,
        "group": "degraded",
    },
    {
        "label": "Log-linear\n" + r"(ln RMSF $\propto T$)",
        "auroc": 0.473,
        "ci_lo": 0.4131,
        "ci_hi": 0.6353,
        "group": "degraded",
    },
]

# Verified Harmonic vs RMSF@320 K paired difference
HARMONIC_DELTA_TEXT = r"$\Delta = -0.079$*"  # 95% paired bootstrap CI: -0.154 to -0.009

# Verified Panel c summary annotations
PANEL_C_STATS = {
    "median_retained": 0.444,
    "median_excluded": 0.593,
    "paired_p_text": "domain-level paired\n" + r"$p = 7.8 \times 10^{-16}$",
    "damaging_note": "Damaging rate: 12.2% vs 11.4%\n" + r"(Fisher $p$ = 0.72)",
}

# Output paths (resolves to .../NC_FINAL_PACK_v2_2026-12-09/figures)
OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_PDF = OUT_DIR / "fig5_heteroscedasticity_scalings.pdf"
OUT_PNG = OUT_DIR / "fig5_heteroscedasticity_scalings.png"

# =====================================================

# Okabe-Ito colorblind-safe palette + high-contrast dark navy & print-safe amber text
PALETTE = {
    "blue": "#0072B2",         # RMSF@320 K baseline, Retained class
    "bluish_green": "#009E73", # Harmonic & Inverse-variance weighted LS
    "orange": "#E69F00",       # Linear OLS, Excluded class
    "orange_text": "#B87700",  # Deepened amber for Panel c median text print contrast
    "vermilion": "#D55E00",    # Arrhenius & Log-linear
    "dark_navy": "#1B4F72",    # High-contrast dark blue Panel a dashed power-law fit
    "ink": "#1A252F",          # Primary text & spines
    "muted": "#5D6D7E",        # Secondary labels & gridlines
    "grid": "#E5E8EC",         # Subtle background gridlines
    "ci_fill": "#D6EAF8",      # Soft blue CI shading for RMSF@320 K
}


def load_cost_csv(path: str) -> dict[str, dict[str, float]]:
    """Read real AUROC and 95% CI bounds from fig5_accuracy_cost_ladder_source.csv."""
    records: dict[str, dict[str, float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            feat = row["feature"].strip()
            records[feat] = {
                "auroc": float(row["auroc_oriented"]),
                "ci_lo": float(row["ci_lo"]),
                "ci_hi": float(row["ci_hi"]),
            }
    return records


def configure_style() -> None:
    """Apply the target journal typography and vector-export standards."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "mathtext.sf": "Liberation Sans",
            "mathtext.cal": "Liberation Sans:italic",
            "mathtext.tt": "Liberation Sans",
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.5,
            "axes.edgecolor": PALETTE["ink"],
            "axes.linewidth": 0.75,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "text.color": PALETTE["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2.5)


def plot_panel_a(ax: plt.Axes, cax: plt.Axes) -> tuple[plt.Text, mpl.colorbar.Colorbar]:
    """Panel a: Log-log heteroscedasticity (replicate SD vs |slope|) + log colorbar."""
    style_axes(ax)
    cmap = plt.get_cmap("YlOrBr")

    assert HEXBIN_CSV is not None and Path(HEXBIN_CSV).exists(), f"Missing {HEXBIN_CSV}"
    xs_raw, ys_raw = [], []
    with open(HEXBIN_CSV, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            x = float(row["abs_slope"])
            y = float(row["replicate_sd"])
            if x > 0 and y > 0:
                xs_raw.append(np.log10(x))
                ys_raw.append(np.log10(y))
    lx = np.asarray(xs_raw, dtype=float)
    ly = np.asarray(ys_raw, dtype=float)

    hb = ax.hexbin(
        lx,
        ly,
        gridsize=24,
        cmap=cmap,
        norm=mcolors.LogNorm(vmin=1, vmax=None),
        mincnt=1,
        linewidths=0.15,
        edgecolors="none",
        zorder=1,
    )
    # Decile medians
    edges = np.quantile(lx, np.linspace(0.0, 1.0, 11))
    mx, my = [], []
    for i in range(10):
        mask = (lx >= edges[i]) & (lx <= edges[i + 1] if i == 9 else lx < edges[i + 1])
        if np.any(mask):
            mx.append(np.median(lx[mask]))
            my.append(np.median(ly[mask]))
    ax.plot(
        mx,
        my,
        "-o",
        color=PALETTE["ink"],
        lw=1.15,
        ms=3.0,
        mfc=PALETTE["ink"],
        mec="white",
        mew=0.4,
        zorder=4,
        label="Decile medians",
    )
    # OLS power-law fit in log10 space — dark blue dashed line with subtle white stroke
    slope, intercept = np.polyfit(lx, ly, 1)
    r2 = np.corrcoef(lx, ly)[0, 1] ** 2
    x_fit = np.linspace(np.percentile(lx, 0.5), np.percentile(lx, 99.5), 100)
    y_fit = slope * x_fit + intercept
    ax.plot(
        x_fit,
        y_fit,
        "--",
        color=PALETTE["dark_navy"],
        lw=1.6,
        path_effects=[
            patheffects.withStroke(linewidth=2.4, foreground="white", alpha=0.8),
            patheffects.Normal(),
        ],
        zorder=5,
        label="Power-law fit",
    )

    ax.set_xlim(-3.55, -0.60)
    ax.set_ylim(-3.18, -0.52)
    ax.set_xticks([-3, -2, -1])
    ax.set_yticks([-3, -2, -1])
    ax.set_xlabel(r"$\log_{10}(|\mathrm{slope}|,\ \mathrm{\AA\ K^{-1}})$", labelpad=3)
    ax.set_ylabel(r"$\log_{10}(\mathrm{replicate\ SD})$", labelpad=3)
    ax.set_title("Power-law heteroscedasticity", loc="left", pad=6)

    # Verified 2-line statistics box sitting cleanly inside Panel a (fontsize=7.0 -> sub >= 5.04 pt)
    stat_text = (
        rf"$\mathrm{{SD}} \propto |\mathrm{{slope}}|^{{{slope:.2f}}}$"
        f"  ($R^2$ = {r2:.2f})\n"
        f"AUROC: slope {PANEL_A_STATS['auroc_slope']:.3f} "
        + r"$\rightarrow$"
        + f" t-stat {PANEL_A_STATS['auroc_tstat']:.3f}"
    )
    stat_box = ax.text(
        0.025,
        0.96,
        stat_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        linespacing=1.24,
        bbox=dict(
            boxstyle="round,pad=0.20",
            facecolor="white",
            edgecolor="#BFC9CA",
            linewidth=0.65,
            alpha=0.94,
        ),
        zorder=6,
    )

    # Clean, frameless legend in bottom-right whitespace
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=6.6,
        handlelength=1.45,
        handletextpad=0.38,
        labelspacing=0.26,
        borderaxespad=0.25,
    )

    # Real log-scale colorbar on the right of Panel a
    cbar = plt.colorbar(hb, cax=cax)
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor(PALETTE["ink"])
    cbar.ax.tick_params(labelsize=7.0, width=0.6, length=2.5, pad=2)
    cbar.set_label(r"Residue count ($\log_{10}$)", fontsize=7.0, labelpad=3)
    cbar.ax.yaxis.set_major_formatter(
        mpl.ticker.FuncFormatter(
            lambda v, _: f"{int(round(np.log10(v)))}" if v > 0 else ""
        )
    )
    cbar.set_ticks([1, 10, 100])
    return stat_box, cbar


def plot_panel_b(ax: plt.Axes, cost_data: dict[str, dict[str, float]]) -> plt.Text:
    """Panel b: Alternative physical scalings vs RMSF@320 K baseline."""
    style_axes(ax)

    rmsf = cost_data["RMSF at 320 K"]
    rmsf_auroc = rmsf["auroc"]
    rmsf_lo = rmsf["ci_lo"]
    rmsf_hi = rmsf["ci_hi"]

    lin_csv = cost_data.get("Thermal slope", cost_data.get("thermal slope"))

    color_map = {
        "improved": PALETTE["bluish_green"],
        "linear": PALETTE["orange"],
        "degraded": PALETTE["vermilion"],
    }

    y_pos = np.arange(len(SCALINGS))[::-1]  # Harmonic at top (y=4) down to Log-linear (y=0)

    # Subtle vertical gridlines
    ax.xaxis.grid(True, linestyle="-", linewidth=0.5, color=PALETTE["grid"], zorder=0)
    ax.set_axisbelow(True)

    # Chance reference line (0.50)
    ax.axvline(0.50, color=PALETTE["muted"], linestyle=":", linewidth=0.9, zorder=1)
    ax.text(
        0.509,
        -0.48,
        "chance",
        ha="left",
        va="bottom",
        fontsize=7.0,
        color=PALETTE["muted"],
    )

    # RMSF at 320 K baseline: smooth, unobstructed 95% CI band + blue dashed line
    # Cap cleanly at ymax=0.89 (y=4.63, right at the Δ bracket) with zero text-bbox overlap
    ax.axvspan(
        rmsf_lo,
        rmsf_hi,
        ymin=0.0,
        ymax=0.89,
        color=PALETTE["ci_fill"],
        alpha=0.72,
        linewidth=0.0,
        zorder=1,
    )
    ax.axvline(
        rmsf_auroc,
        ymin=0.0,
        ymax=0.89,
        color=PALETTE["blue"],
        linestyle="--",
        linewidth=1.35,
        zorder=2,
    )

    # Plot each scaling as lollipop from 0.50 + real 95% CI error bar
    for idx, item in enumerate(SCALINGS):
        y = y_pos[idx]
        val = item["auroc"]
        col = color_map[item["group"]]

        ci_lo = lin_csv["ci_lo"] if item["ci_lo"] == "FROM_COST_CSV" else item["ci_lo"]
        ci_hi = lin_csv["ci_hi"] if item["ci_hi"] == "FROM_COST_CSV" else item["ci_hi"]

        # Lollipop stem from chance (0.50)
        ax.hlines(y, 0.50, val, color=col, linewidth=2.4, zorder=3)

        # 95% CI error bar
        if ci_lo is not None and ci_hi is not None:
            ax.errorbar(
                val,
                y,
                xerr=[[max(0.0, val - ci_lo)], [max(0.0, ci_hi - val)]],
                fmt="none",
                ecolor=PALETTE["ink"],
                elinewidth=0.95,
                capsize=2.2,
                capthick=0.9,
                zorder=4,
            )

        # Point marker
        ax.scatter(
            [val],
            [y],
            s=32,
            color=col,
            edgecolors="white",
            linewidths=0.5,
            zorder=5,
        )

        # Value label placed cleanly above the dot with transparent background
        # so it never notches the blue 95% CI band
        ax.text(
            val,
            y + 0.21,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=col,
            bbox=dict(facecolor="none", edgecolor="none", pad=0.0),
            zorder=6,
        )

    # Δ = −0.079* bracket between Harmonic (0.683) and RMSF@320 K (0.761)
    y_brk = 4.62
    harm_val = SCALINGS[0]["auroc"]
    ax.annotate(
        "",
        xy=(rmsf_auroc, y_brk),
        xytext=(harm_val, y_brk),
        arrowprops=dict(
            arrowstyle="<->",
            color=PALETTE["dark_navy"],
            lw=0.95,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=7,
        ),
        zorder=6,
    )
    # Transparent bbox cleanly above the CI ribbon (fixes P0 top-left notch artifact)
    ax.text(
        0.5 * (harm_val + rmsf_auroc),
        y_brk + 0.16,
        HARMONIC_DELTA_TEXT,
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["dark_navy"],
        bbox=dict(facecolor="none", edgecolor="none", pad=0.0),
        zorder=7,
    )

    # RMSF 320 K label wrapped to 4 compact lines outside the right edge of the blue CI band
    rmsf_callout = ax.text(
        rmsf_hi + 0.012,
        0.72,
        f"320 K\nRMSF\n{rmsf_auroc:.3f}\n(95% CI)",
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["blue"],
        linespacing=1.15,
        bbox=dict(facecolor="none", edgecolor="none", pad=0.0),
        zorder=6,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s["label"] for s in SCALINGS], fontsize=7.0, linespacing=1.12)
    ax.set_xlim(0.39, 0.94)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_ylim(-0.62, 5.28)
    ax.set_xlabel("Oriented Domainome AUROC", labelpad=3)
    ax.set_title("Alternative physical scalings", loc="left", pad=6)
    return rmsf_callout


def plot_panel_c(ax: plt.Axes) -> None:
    """Panel c: Sign-consistency filtering (Retained vs Excluded RMSF@320 K rank)."""
    style_axes(ax)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.5, color=PALETTE["grid"], zorder=0)
    ax.set_axisbelow(True)

    c_ret = PALETTE["blue"]
    c_exc = PALETTE["orange"]
    c_exc_txt = PALETTE["orange_text"]

    assert SIGN_FILTER_CSV is not None and Path(SIGN_FILTER_CSV).exists(), f"Missing {SIGN_FILTER_CSV}"
    ret_vals, exc_vals = [], []
    with open(SIGN_FILTER_CSV, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            st = row["status"].strip().lower()
            val = float(row["rmsf320_rank"])
            if st == "retained":
                ret_vals.append(val)
            elif st == "excluded":
                exc_vals.append(val)
    data = [np.asarray(ret_vals, dtype=float), np.asarray(exc_vals, dtype=float)]
    parts = ax.violinplot(
        data,
        positions=[0, 1],
        widths=0.52,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, col in zip(parts["bodies"], [c_ret, c_exc]):
        body.set_facecolor(col)
        body.set_edgecolor(col)
        body.set_alpha(0.28)
        body.set_linewidth(0.8)

    medians = []
    for pos, arr, col in zip([0, 1], data, [c_ret, c_exc]):
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        medians.append(med)
        ax.vlines(pos, q25, q75, color=col, linewidth=3.4, capstyle="round", zorder=4)
        ax.scatter(
            [pos],
            [med],
            s=34,
            facecolor="white",
            edgecolor=col,
            linewidth=1.6,
            zorder=5,
        )
    med_ret, med_exc = medians

    # Verified median annotations (deepened amber #B87700 on Excluded for print contrast)
    ax.text(
        0.0,
        med_ret + 0.075,
        f"{med_ret:.3f}",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=c_ret,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85),
        zorder=6,
    )
    ax.text(
        1.0,
        med_exc + 0.075,
        f"{med_exc:.3f}",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=c_exc_txt,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85),
        zorder=6,
    )

    # Top significance bracket + >= 7.5 pt domain-level paired p-value
    y_b = 1.035
    ax.plot([0, 0, 1, 1], [y_b - 0.03, y_b, y_b, y_b - 0.03], color=PALETTE["ink"], lw=0.85, zorder=5)
    ax.text(
        0.5,
        y_b + 0.025,
        PANEL_C_STATS["paired_p_text"],
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["ink"],
        linespacing=1.15,
        zorder=6,
    )

    ax.set_xlim(-0.52, 1.52)
    ax.set_ylim(-0.04, 1.30)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Retained", "Excluded"], fontsize=7.3)
    ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("RMSF at 320 K rank", labelpad=3)
    ax.set_title("Sign filter", loc="left", pad=6)

    # Unbiased-filter note cleanly positioned below x-axis ticks (>= 7.0 pt)
    ax.text(
        0.46,
        -0.175,
        PANEL_C_STATS["damaging_note"],
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.0,
        color=PALETTE["ink"],
        linespacing=1.14,
    )


def build_figure() -> None:
    configure_style()
    cost_data = load_cost_csv(COST_CSV)

    # Exact the target journal double-column size: 180 mm x 76 mm
    fig_w = 180.0 / 25.4
    fig_h = 76.0 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

    # Explicit normalized axes positions [left, bottom, width, height]
    # Widened ax_a slightly so the 2-line AUROC stats box fits cleanly inside Panel a,
    # while keeping Panel b callout -> Panel c y-axis label gap cleanly >= 2.5 mm.
    bottom = 0.220
    height = 0.660

    ax_a = fig.add_axes([0.066, bottom, 0.232, height])
    cax_a = fig.add_axes([0.305, bottom, 0.013, height])
    ax_b = fig.add_axes([0.494, bottom, 0.224, height])
    ax_c = fig.add_axes([0.814, bottom, 0.171, height])

    stat_box, cbar = plot_panel_a(ax_a, cax_a)
    rmsf_callout = plot_panel_b(ax_b, cost_data)
    plot_panel_c(ax_c)

    # Bold lowercase the target journal panel letters (10.5 pt bold)
    fig.text(0.012, 0.945, "a", fontsize=10.5, fontweight="bold", va="top", ha="left")
    fig.text(0.376, 0.945, "b", fontsize=10.5, fontweight="bold", va="top", ha="left")
    fig.text(0.754, 0.945, "c", fontsize=10.5, fontweight="bold", va="top", ha="left")

    # Measure key inter-element clearances in mm
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_to_mm = 25.4 / fig.dpi

    bb_stat = stat_box.get_bbox_patch().get_window_extent(renderer=renderer)
    bb_cax = cax_a.get_window_extent(renderer=renderer)
    bb_cbar_lbl = cbar.ax.yaxis.label.get_window_extent(renderer=renderer)
    bb_b_ytick = min(
        t.get_window_extent(renderer=renderer).x0 for t in ax_b.get_yticklabels()
    )
    bb_callout = rmsf_callout.get_window_extent(renderer=renderer)
    bb_c_ylabel = ax_c.yaxis.label.get_window_extent(renderer=renderer)

    print(f"QC Panel a statbox right -> colorbar left gap: {(bb_cax.x0 - bb_stat.x1) * px_to_mm:.2f} mm")
    print(f"QC Panel a cbar label -> Panel b y-ticks gap: {(bb_b_ytick - bb_cbar_lbl.x1) * px_to_mm:.2f} mm")
    print(f"QC Panel b callout -> Panel c y-axis label gap: {(bb_c_ylabel.x0 - bb_callout.x1) * px_to_mm:.2f} mm")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved PDF: {OUT_PDF}")
    print(f"Saved PNG: {OUT_PNG}")


if __name__ == "__main__":
    build_figure()
