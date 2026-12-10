#!/usr/bin/env python3
"""
Figure 8 (formerly Figure 9) Production Upgrade (v2) — the target journal Double-Column (180 mm × 136 mm)
Fast controls, ESM-2 scale, 3D inverse folding, and auxiliary-channel fusion.

Upgrades over fig09_plm_fusion_rebuild.py:
  1. Panel a: "320 K RMSF ref." moved to open white space (x=0.748, y=9.5), fontsize=7.0, white bbox.
  2. Panel b: Linear Normalize(vmin=10, vmax=40) + ice-blue colormap + extend="both" colorbar
              + boundary-reflected 2D relative-density contours (bins=40, sigma=2.2, levels=[0.8,1.0,1.2,1.5])
              + crisp foreground markers (Non-damaging s=10 alpha=0.48; Damaging s=24 #D55E00 white edge lw=0.55).
  3. Panels c & d: 180 mm × 136 mm layout, gs_outer hspace=0.58 right=0.905, gs_bot wspace=0.22,
              2-row 6-item shared legend + clean right-margin 3-decimal reference numbers (x=len-0.38, clip_on=False),
              ylim(0.46, 0.95), Panel c dirs=["down","up","up","up","down"], Panel d all "up" -> zero overlap.
  4. Uniform Liberation Sans + mathtext.fontset="custom", pdf.fonttype=42, all text >= 7.0 pt.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.ndimage import gaussian_filter

# ==============================================================================
# ==================== DATA BLOCK (DROP-IN CONFIGURABLE) =======================
# ==============================================================================

_SCRIPT_DIR = Path(__file__).resolve().parent
_REVIEW_DATA_DIR = (
    _SCRIPT_DIR.parent
    / "intermediate"
    / "fig_review_r4"
    / "G30_FIGURE_REVIEW_2026-12-08"
    / "03_data"
)


def _resolve_existing_path(candidates: List[Path]) -> str:
    for p in candidates:
        if p.exists():
            return str(p)
    return str(candidates[0])


# 1. Source CSV with verified 95% protein-level bootstrap CIs for 7 Domainome scores
COST_CSV: str = _resolve_existing_path([
    Path("figures/fig5_accuracy_cost_ladder_source.csv"),
    Path("03_data/fig5_accuracy_cost_ladder_source.csv"),
    _REVIEW_DATA_DIR / "fig5_accuracy_cost_ladder_source.csv",
])

# 2. Per-site CSV for Panel b (ESM-2 35M entropy rank vs 320 K RMSF rank)
ENTROPY_RMSF_CSV: Optional[str] = _resolve_existing_path([
    Path("results/fig09_entropy_rmsf.csv"),
    Path("03_data/fig09_entropy_rmsf.csv"),
    _REVIEW_DATA_DIR / "fig09_entropy_rmsf.csv",
])
PANEL_B_MEDIAN_RHO: float = 0.24
PANEL_B_N_SITES: int = 18285

# 3. Panel a: 12 Domainome scores (18 proteins, 661 sites, 81 positives), tie-aware oriented AUROC
PANEL_A_SCORES: List[Tuple[str, float, Optional[float], Optional[float], str, Optional[str]]] = [
    ("Linear probe*",     0.904, 0.853,  0.945,  "Supervised ceiling",       None),
    ("RSA",               0.863, None,   None,   "Static",                   "RSA"),
    ("ProteinMPNN (bb)",  0.806, 0.7692, 0.8422, "3D inverse folding",       None),
    ("ESM-2 35M",         0.802, 0.7217, 0.8645, "Zero-shot pLM",            None),
    ("320 K RMSF",        0.761, None,   None,   "MD / surrogate",           "RMSF at 320 K"),
    ("ESM-2 PC1",         0.747, 0.6511, 0.8252, "Zero-shot pLM",            None),
    ("Kyte–Doolittle",    0.736, None,   None,   "Static",                   "Kyte–Doolittle"),
    ("ESM-2 650M",        0.689, 0.5964, 0.7623, "Zero-shot pLM",            None),
    ("ESM-2 WT NLL",      0.680, 0.6094, 0.7532, "Zero-shot pLM",            None),
    ("SeqDance",          0.676, None,   None,   "MD / surrogate",           "SeqDance"),
    ("Thermal slope",     0.644, 0.5724, 0.7241, "Thermal slope",            None),
    ("ESMDance",          0.597, None,   None,   "Dynamics-head distillation", "ESMDance"),
]

# 4. Panel c: Auxiliary fusion vs overwriting distillation on Domainome (18p, 661s)
FUSION_DOMAINOME: List[Tuple[str, float, Optional[float], Optional[float], str]] = [
    ("ESMDance",            0.597, 0.5252, 0.6745, "Dynamics-head distillation"),
    ("A1 35M\n+RMSF",       0.844, 0.7973, 0.8849, "35M auxiliary fusion"),
    ("A2 35M\n+SeqDance",   0.793, 0.7177, 0.8514, "35M auxiliary fusion"),
    ("A1 650M\n+RMSF",      0.776, 0.7130, 0.8307, "650M auxiliary fusion"),
    ("A2 650M\n+SeqDance",  0.724, 0.6449, 0.7903, "650M auxiliary fusion"),
]
FUSION_DOMAINOME_REFS: Dict[str, float] = {
    "ESM-2 35M":  0.802,
    "320 K RMSF": 0.761,
    "ESM-2 650M": 0.689,
}

# 5. Panel d: Auxiliary fusion vs overwriting distillation on ProTherm |ΔΔG| >= 1.0 (22p, 374s)
FUSION_PROTHERM: List[Tuple[str, float, Optional[float], Optional[float], str]] = [
    ("ESMDance",            0.644, 0.5666, 0.6917, "Dynamics-head distillation"),
    ("A1 35M\n+RMSF",       0.634, 0.5263, 0.7005, "35M auxiliary fusion"),
    ("A2 35M\n+SeqDance",   0.633, 0.5133, 0.6966, "35M auxiliary fusion"),
    ("A1 650M\n+RMSF",      0.721, 0.6668, 0.7584, "650M auxiliary fusion"),
    ("A2 650M\n+SeqDance",  0.719, 0.6625, 0.7624, "650M auxiliary fusion"),
]
FUSION_PROTHERM_REFS: Dict[str, float] = {
    "320 K RMSF": 0.700,
    "ESM-2 650M": 0.644,
    "ESM-2 35M":  0.500,
}

# 6. Output paths (defaults to script directory so drop-in execution works anywhere)
OUT_DIR = _SCRIPT_DIR
OUT_PDF = OUT_DIR / "fig09_plm_fusion_v2.pdf"
OUT_PNG = OUT_DIR / "fig09_plm_fusion_v2.png"

# ==============================================================================
# ======================= PALETTE & TYPOGRAPHY SETTINGS ========================
# ==============================================================================

# Okabe–Ito colorblind-safe palette
PALETTE_A: Dict[str, str] = {
    "Static":                   "#0072B2",  # Blue
    "3D inverse folding":       "#009E73",  # Bluish green
    "Zero-shot pLM":            "#56B4E9",  # Sky blue
    "MD / surrogate":           "#E69F00",  # Orange
    "Thermal slope":            "#D55E00",  # Vermilion
    "Dynamics-head distillation": "#CC79A7",  # Reddish purple
    "Supervised ceiling":       "#4D4D4D",  # Charcoal (hollow marker)
}

PALETTE_CD: Dict[str, str] = {
    "Dynamics-head distillation": "#CC79A7",  # Reddish purple
    "35M auxiliary fusion":     "#009E73",  # Bluish green
    "650M auxiliary fusion":    "#0072B2",  # Blue
}

REF_LINE_STYLES: Dict[str, Dict[str, object]] = {
    "320 K RMSF": {"color": "#E69F00", "text_color": "#B07500", "ls": "--", "lw": 1.05},
    "ESM-2 35M":  {"color": "#56B4E9", "text_color": "#2682B8", "ls": "-.", "lw": 1.05},
    "ESM-2 650M": {"color": "#0072B2", "text_color": "#005A8D", "ls": ":",  "lw": 1.20},
}


def configure_rcparams() -> None:
    """the target journal publication typography (uniform Liberation Sans, all text >= 7.0 pt)."""
    mpl.rcParams.update({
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
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.edgecolor": "#222222",
        "text.color": "#1A1A1A",
        "axes.labelcolor": "#1A1A1A",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "savefig.dpi": 300,
    })


def load_cost_csv_cis(csv_path: str) -> Dict[str, Tuple[float, float]]:
    """Read real 95% bootstrap CIs (ci_lo, ci_hi) keyed by feature name from COST_CSV."""
    cis: Dict[str, Tuple[float, float]] = {}
    p = Path(csv_path)
    if not p.exists():
        return cis
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            feat = row["feature"].strip()
            lo_str = row.get("ci_lo", "").strip()
            hi_str = row.get("ci_hi", "").strip()
            if lo_str and hi_str:
                cis[feat] = (float(lo_str), float(hi_str))
    return cis


def style_clean_axes(ax: plt.Axes) -> None:
    """Remove top/right spines for clean the target journal styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ==============================================================================
# ============================= PANEL RENDERERS ================================
# ==============================================================================

def draw_panel_a(ax: plt.Axes, csv_cis: Dict[str, Tuple[float, float]]) -> None:
    """Panel a: 12 Domainome scores (tie-aware AUROC) with 95% bootstrap CIs."""
    style_clean_axes(ax)
    n = len(PANEL_A_SCORES)
    y_positions = np.arange(n)[::-1]  # 11 (top) down to 0 (bottom)

    # Reference lines: chance (0.50) and 320 K RMSF (0.761)
    ax.axvline(0.50, color="#CCCCCC", lw=0.75, ls=":", zorder=1)
    ax.axvline(0.761, color=PALETTE_A["MD / surrogate"], lw=0.95, ls="--", alpha=0.85, zorder=1)
    # Placed in open white space between RSA (y=10) and ProteinMPNN (bb) (y=9)
    ax.text(
        0.748, 9.5, "320 K RMSF ref.",
        color="#B07500", fontsize=7.0, ha="right", va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92),
        zorder=3,
    )

    labels = []
    for y, (name, auroc, ci_lo, ci_hi, cat, csv_key) in zip(y_positions, PANEL_A_SCORES):
        labels.append(name)
        if (ci_lo is None or ci_hi is None) and csv_key and csv_key in csv_cis:
            ci_lo, ci_hi = csv_cis[csv_key]

        color = PALETTE_A[cat]
        is_supervised = (cat == "Supervised ceiling")

        if ci_lo is not None and ci_hi is not None:
            if is_supervised:
                ax.plot([ci_lo, ci_hi], [y, y], color=color, lw=1.0, ls="--", zorder=2)
                ax.plot([ci_lo, ci_lo], [y - 0.16, y + 0.16], color=color, lw=0.9, zorder=2)
                ax.plot([ci_hi, ci_hi], [y - 0.16, y + 0.16], color=color, lw=0.9, zorder=2)
            else:
                ax.errorbar(
                    auroc, y,
                    xerr=[[auroc - ci_lo], [ci_hi - auroc]],
                    fmt="none", ecolor=color, elinewidth=1.2, capsize=2.2, capthick=1.0,
                    zorder=2,
                )

        if is_supervised:
            ax.scatter(
                auroc, y, s=26, facecolors="white", edgecolors=color,
                linewidths=1.2, zorder=4,
            )
        else:
            ax.scatter(
                auroc, y, s=25, facecolors=color, edgecolors="white",
                linewidths=0.45, zorder=4,
            )

        x_text = (ci_hi if ci_hi is not None else auroc) + 0.013
        ax.text(
            x_text, y, f"{auroc:.3f}",
            va="center", ha="left", fontsize=7.0,
            color="#333333" if is_supervised else color,
            fontweight="semibold" if name in ("RSA", "ESM-2 35M", "ESMDance") else "normal",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.88),
            zorder=5,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlim(0.48, 1.04)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(-0.75, n - 0.15)
    ax.set_xlabel("Tie-aware oriented AUROC (Domainome, 661 sites)", fontsize=7.6, labelpad=3)
    ax.set_title("Fast controls & pLM scale (Domainome)", fontsize=8.2, pad=7, loc="left")

    ax.text(
        0.99, 0.02, "* supervised, cross-validated",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.0, style="italic", color="#555555",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85),
        zorder=5,
    )


def draw_panel_b(ax: plt.Axes, cax: plt.Axes) -> None:
    """
    Panel b: ESM-2 35M entropy rank vs 320 K RMSF rank.
    Uses linear Normalize(vmin=10, vmax=40) + ice-blue colormap + boundary-reflected
    2D relative-density contours + crisp foreground markers.
    """
    style_clean_axes(ax)

    # Ice-blue sequential colormap for crisp contrast under vermilion damaging overlay
    cmap_ice = LinearSegmentedColormap.from_list(
        "nc_ice_blue", ["#F7FAFC", "#DCE9F5", "#A6C8E4", "#5B9BD5"]
    )
    norm = Normalize(vmin=10, vmax=40)

    if ENTROPY_RMSF_CSV is not None and Path(ENTROPY_RMSF_CSV).exists():
        xs, ys, is_dom, is_dmg = [], [], [], []
        with Path(ENTROPY_RMSF_CSV).open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                xs.append(float(row["esm2_entropy_rank"]))
                ys.append(float(row["rmsf320_rank"]))
                is_dom.append(str(row["is_domainome"]).strip().lower() in ("1", "true", "yes"))
                is_dmg.append(str(row["is_damaging"]).strip().lower() in ("1", "true", "yes"))
        xs_arr = np.asarray(xs, dtype=float)
        ys_arr = np.asarray(ys, dtype=float)
        dom_arr = np.asarray(is_dom, dtype=bool)
        dmg_arr = np.asarray(is_dmg, dtype=bool)

        hb = ax.hexbin(
            xs_arr, ys_arr,
            gridsize=26, extent=(0.0, 1.0, 0.0, 1.0),
            mincnt=1, cmap=cmap_ice, norm=norm,
            linewidths=0.15, edgecolors="white", zorder=1,
        )

        # Boundary-reflected 2D relative-density contours
        H, xedges, yedges = np.histogram2d(
            xs_arr, ys_arr, bins=40, range=[[0.0, 1.0], [0.0, 1.0]]
        )
        H_rel = H / H.mean()
        H_smooth = gaussian_filter(H_rel, sigma=2.2, mode="reflect")
        xc = 0.5 * (xedges[:-1] + xedges[1:])
        yc = 0.5 * (yedges[:-1] + yedges[1:])
        ax.contour(
            xc, yc, H_smooth.T,
            levels=[0.8, 1.0, 1.2, 1.5],
            colors="#2B4C7E", linewidths=0.75, alpha=0.65,
            zorder=2,
        )

        # Non-damaging Domainome sites (subtle open circles)
        mask_nondmg = dom_arr & (~dmg_arr)
        ax.scatter(
            xs_arr[mask_nondmg], ys_arr[mask_nondmg],
            s=10, facecolors="none", edgecolors="#4D4D4D",
            linewidths=0.45, alpha=0.48, zorder=3,
        )
        # Damaging Domainome sites (crisp vermilion filled circles with white halo)
        mask_dmg = dom_arr & dmg_arr
        ax.scatter(
            xs_arr[mask_dmg], ys_arr[mask_dmg],
            s=24, facecolors="#D55E00", edgecolors="white",
            linewidths=0.55, alpha=0.95, zorder=4,
        )
        mappable = hb
    else:
        ax.set_facecolor("#FAFAFA")
        ax.grid(True, color="#E6E6E6", lw=0.6, ls="--", zorder=0)
        box = FancyBboxPatch(
            (0.08, 0.35), 0.84, 0.24,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            facecolor="white", edgecolor="#BDBDBD", linewidth=0.8, linestyle="--",
            transform=ax.transAxes, zorder=2,
        )
        ax.add_patch(box)
        ax.text(
            0.50, 0.47,
            "Per-site hexbin + contours ready\nSet ENTROPY_RMSF_CSV to render\n(18,285 sites + 661 Domainome)",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=7.0, color="#555555", linespacing=1.32, zorder=3,
        )
        mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap_ice)
        mappable.set_array([])

    # Linear colorbar with extend="both" and ticks [10, 20, 30, 40]
    cbar = plt.colorbar(mappable, cax=cax, extend="both")
    cbar.set_ticks([10, 20, 30, 40])
    cbar.set_ticklabels(["10", "20", "30", "40"])
    cbar.set_label("Sites / bin", fontsize=7.2, labelpad=3)
    cbar.ax.tick_params(labelsize=7.0, width=0.6, length=2.5, pad=2)
    cbar.outline.set_linewidth(0.6)

    # Top-left Spearman rho badge
    ax.text(
        0.04, 0.96,
        f"Within-domain\nmedian ρ = +{PANEL_B_MEDIAN_RHO:.2f}\n({PANEL_B_N_SITES:,} sites)",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=7.0, color="#1A1A1A", linespacing=1.22,
        bbox=dict(
            boxstyle="round,pad=0.25", facecolor="white",
            edgecolor="#CCCCCC", linewidth=0.6, alpha=0.92,
        ),
        zorder=5,
    )

    # Explicit legend for Damaging / Non-damaging / Density + contours
    dmg_handle = Line2D(
        [0], [0], marker="o", color="none",
        markerfacecolor="#D55E00", markeredgecolor="white",
        markeredgewidth=0.55, markersize=5.4, label="Damaging",
    )
    nondmg_handle = Line2D(
        [0], [0], marker="o", color="none",
        markerfacecolor="white", markeredgecolor="#4D4D4D",
        markeredgewidth=0.75, markersize=4.2, label="Non-damaging",
    )
    hex_handle = Line2D(
        [0], [0], marker="h", color="none",
        markerfacecolor="#A6C8E4", markeredgecolor="#5B9BD5",
        markersize=5.4, label=f"All {PANEL_B_N_SITES:,} sites",
    )
    contour_handle = Line2D(
        [0], [0], color="#2B4C7E", lw=0.85, alpha=0.75,
        label="Rel. density (0.8–1.5×)",
    )
    ax.legend(
        handles=[dmg_handle, nondmg_handle, hex_handle, contour_handle],
        loc="lower right", frameon=True, facecolor="white",
        edgecolor="#CCCCCC", framealpha=0.94, fontsize=7.0,
        handletextpad=0.32, handlelength=1.2, borderpad=0.30, labelspacing=0.20,
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("ESM-2 35M entropy rank", fontsize=7.6, labelpad=3)
    ax.set_ylabel("320 K RMSF rank", fontsize=7.6, labelpad=3)
    ax.set_title("Entropy vs. RMSF orthogonality", fontsize=8.2, pad=7, loc="left")


def draw_fusion_panel(
    ax: plt.Axes,
    items: List[Tuple[str, float, Optional[float], Optional[float], str]],
    refs: Dict[str, float],
    val_label_dirs: List[str],
    title: str,
    show_ylabel: bool = True,
) -> None:
    """
    Panels c & d: Auxiliary fusion vs overwriting distillation (tie-aware AUROC).
    Reference lines carry only clean 3-decimal numbers in the right margin (clip_on=False);
    line identities are carried in the shared 2-row 6-item legend above Panels c & d.
    """
    style_clean_axes(ax)
    xs = np.arange(len(items), dtype=float)
    x_right_margin = len(items) - 0.38

    # Full-width horizontal reference lines + clean right-margin 3-decimal numbers
    for ref_name, ref_val in refs.items():
        st = REF_LINE_STYLES[ref_name]
        ax.axhline(ref_val, color=st["color"], ls=st["ls"], lw=st["lw"], alpha=0.9, zorder=1)
        ax.text(
            x_right_margin, ref_val, f"{ref_val:.3f}",
            color=st["text_color"], fontsize=7.0, ha="left", va="center",
            clip_on=False, zorder=3,
        )

    # Plot each fusion / distillation point
    x_labels = []
    for x, vdir, (lbl, auroc, ci_lo, ci_hi, grp) in zip(xs, val_label_dirs, items):
        x_labels.append(lbl)
        color = PALETTE_CD[grp]

        if ci_lo is not None and ci_hi is not None:
            ax.errorbar(
                x, auroc,
                yerr=[[auroc - ci_lo], [ci_hi - auroc]],
                fmt="none", ecolor=color, elinewidth=1.25, capsize=2.5, capthick=1.0,
                zorder=2,
            )

        ax.scatter(
            x, auroc, s=36, facecolors=color, edgecolors="white",
            linewidths=0.55, zorder=4,
        )

        if vdir == "up":
            y_text = (ci_hi if ci_hi is not None else auroc) + 0.015
            va = "bottom"
        else:
            y_text = (ci_lo if ci_lo is not None else auroc) - 0.017
            va = "top"

        ax.text(
            x, y_text, f"{auroc:.3f}",
            ha="center", va=va, fontsize=7.1, color=color, fontweight="semibold",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.40, alpha=0.90),
            zorder=5,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=7.0, linespacing=1.15)
    ax.set_xlim(-0.55, len(items) - 0.45)
    ax.set_ylim(0.46, 0.95)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    if show_ylabel:
        ax.set_ylabel("Tie-aware oriented AUROC", fontsize=7.6, labelpad=3)
    else:
        ax.tick_params(axis="y", pad=2.5)
    ax.set_title(title, fontsize=8.2, pad=7, loc="left")


# ==============================================================================
# ============================== MAIN BUILDER ==================================
# ==============================================================================

def build_figure() -> None:
    configure_rcparams()
    csv_cis = load_cost_csv_cis(COST_CSV)

    # the target journal double-column: 180 mm × 136 mm
    fig = plt.figure(figsize=(180.0 / 25.4, 136.0 / 25.4), facecolor="white")

    # Outer 2-row GridSpec with generous inter-row gap for 2-row shared legend
    gs_outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.22, 0.88],
        left=0.152, right=0.905, top=0.905, bottom=0.086,
        hspace=0.58,
    )

    # Top row: Panel a (56%) + Panel b (44%, with slim colorbar sub-column)
    gs_top = GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[0],
        width_ratios=[0.56, 0.44], wspace=0.27,
    )
    ax_a = fig.add_subplot(gs_top[0, 0])

    gs_b = GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_top[0, 1],
        width_ratios=[1.0, 0.058], wspace=0.06,
    )
    ax_b = fig.add_subplot(gs_b[0, 0])
    cax_b = fig.add_subplot(gs_b[0, 1])

    # Bottom row: Panel c (50%) + Panel d (50%) with extra wspace for Panel c right-margin numbers
    gs_bot = GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[1],
        width_ratios=[1.0, 1.0], wspace=0.26,
    )
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_d = fig.add_subplot(gs_bot[0, 1])

    # Render Panels a & b
    draw_panel_a(ax_a, csv_cis)
    draw_panel_b(ax_b, cax_b)

    # Render Panel c (Domainome)
    draw_fusion_panel(
        ax_c, FUSION_DOMAINOME, FUSION_DOMAINOME_REFS,
        val_label_dirs=["down", "up", "up", "up", "down"],
        title="Domainome (18p, 661s; tie-aware)", show_ylabel=True,
    )

    # Render Panel d (ProTherm)
    draw_fusion_panel(
        ax_d, FUSION_PROTHERM, FUSION_PROTHERM_REFS,
        val_label_dirs=["up", "up", "up", "up", "up"],
        title="ProTherm |ΔΔG| ≥ 1.0 (22p, 374s; tie-aware)", show_ylabel=False,
    )

    # Top-row category legend (single horizontal bar across figure top)
    top_legend_cats = [
        "Static",
        "3D inverse folding",
        "Zero-shot pLM",
        "MD / surrogate",
        "Thermal slope",
        "Dynamics-head distillation",
    ]
    top_handles = [
        Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor=PALETTE_A[c], markeredgecolor="white",
            markeredgewidth=0.4, markersize=5.4, label=c,
        )
        for c in top_legend_cats
    ]
    fig.legend(
        handles=top_handles,
        loc="upper center", bbox_to_anchor=(0.51, 0.992),
        ncol=6, frameon=True, facecolor="white", edgecolor="#D9D9D9",
        fontsize=7.0, handletextpad=0.22, columnspacing=0.82, borderpad=0.32,
    )

    # Bottom-row 2-row 6-item shared legend (Row 1: 3 dot groups; Row 2: 3 ref line styles)
    # Interleaved column-major so matplotlib ncol=3 places dots on Row 1 and lines on Row 2.
    dot_groups = (
        "Dynamics-head distillation",
        "35M auxiliary fusion",
        "650M auxiliary fusion",
    )
    ref_order = ("320 K RMSF", "ESM-2 35M", "ESM-2 650M")

    dot_handles = [
        Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor=PALETTE_CD[g], markeredgecolor="white",
            markeredgewidth=0.45, markersize=5.6, label=g,
        )
        for g in dot_groups
    ]
    line_handles = [
        Line2D(
            [0], [0],
            color=REF_LINE_STYLES[r]["color"],
            ls=REF_LINE_STYLES[r]["ls"],
            lw=REF_LINE_STYLES[r]["lw"],
            label=f"{r} ref.",
        )
        for r in ref_order
    ]
    bot_handles = [
        dot_handles[0], line_handles[0],
        dot_handles[1], line_handles[1],
        dot_handles[2], line_handles[2],
    ]

    # Position 2-row shared legend cleanly centered in the inter-row gap
    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()
    pos_c = ax_c.get_position()
    pos_d = ax_d.get_position()

    # Exact vertical midpoint between bottom of top-row xlabel and top of bottom-row title
    y_legend_mid = 0.5 * (pos_a.y0 - 0.055 + pos_c.y1 + 0.032)
    fig.legend(
        handles=bot_handles,
        loc="center", bbox_to_anchor=(0.525, y_legend_mid),
        ncol=3, frameon=True, facecolor="white", edgecolor="#D9D9D9",
        fontsize=7.0, handlelength=1.8, handletextpad=0.40,
        columnspacing=1.40, labelspacing=0.35, borderpad=0.34,
    )

    # Bold lowercase the target journal panel labels (a, b, c, d)
    fig.text(0.015, pos_a.y1 + 0.015, "a", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    fig.text(pos_b.x0 - 0.062, pos_b.y1 + 0.015, "b", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.015, pos_c.y1 + 0.015, "c", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    fig.text(pos_d.x0 - 0.046, pos_d.y1 + 0.015, "d", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_PDF}")
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    build_figure()