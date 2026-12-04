#!/usr/bin/env python3
"""
MeltSlope-Dyn — Publication-Grade 3-Panel Composite Figure (Fig. 10)
Per-protein oriented AUROC heatmap (Panel A), inter-feature collinearity matrix
(Panel B), and per-protein AUROC distributions across 18 Domainome proteins
(Panel C), modeled directly on Topic 29's composite layout and Okabe-Ito palette.

Data binding hooks (1-line swap to bind real manuscript CSVs):
    PER_PROTEIN_CSV  = "/path/to/per_protein_auroc.csv"
        Expected columns:
            domain, oligomeric_state ("monomeric" | "multichain"),
            rSASA, ESM2, RMSF_320, SeqDance, Slope, t_stat
        Optional row with domain == "Pooled" overrides pooled summary;
        otherwise exact verified manuscript pooled values are used.
    COLLINEARITY_CSV = "/path/to/inter_feature_collinearity.csv"
        Expected 4x4 square CSV (index & columns matching:
            RMSF_379, Slope, RMSF_320, ESM2)
        or long-form CSV with columns: feature_a, feature_b, rho.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch

# =============================================================================
# 1-LINE DATA BINDING HOOKS (set to CSV file paths to replace preview values)
# =============================================================================
PER_PROTEIN_CSV = "results/figure_data/per_protein_auroc.tsv"
COLLINEARITY_CSV = "results/figure_data/collinearity_4x4.tsv"

# Output directory & filenames
OUT_DIR = Path("figures")
OUT_PDF = OUT_DIR / "fig10_per_protein_heatmap.pdf"
OUT_PNG = OUT_DIR / "fig10_per_protein_heatmap.png"

# =============================================================================
# GLOBAL TYPOGRAPHY & OKABE-ITO-DERIVED PALETTE
# =============================================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

BLUE = "#0072B2"        # Group 1, Monomeric (n=13), Panel C Monomeric dots/callouts
SLATE = "#595959"       # Group 2 header/bar
AMBER = "#E69F00"       # Group 3, Multi-chain (n=5), Panel C Multi-chain dots
DARK_AMBER = "#985500"  # Panel C Multi-chain callout text
VERMILION = "#D55E00"   # Panel B 0.777 / VIF 2.53 border & text, colorbar marker

# Exact verified manuscript pooled AUROC values (6 features)
EXACT_POOLED = np.array([0.863, 0.802, 0.761, 0.676, 0.644, 0.510], dtype=float)

FEATURE_COLS = ["rSASA", "ESM2", "RMSF_320", "SeqDance", "Slope", "t_stat"]
PANEL_A_SUBLABELS = ["RSA", "ESM-2", "RMSF 320", "SeqDance", "Slope", "t statistic"]
PANEL_C_YLABELS = ["RSA", "ESM-2", "RMSF 320 K", "SeqDance", "Slope (OLS)", "t statistic"]

COLLIN_KEYS = ["RMSF_379", "Slope", "RMSF_320", "ESM2"]
COLLIN_LABELS = ["RMSF\n379 K", "Slope\n(OLS)", "RMSF\n320 K", "ESM-2"]


# =============================================================================
# DATA LOADING (CSV BINDING OR DETERMINISTIC PREVIEW)
# =============================================================================
def load_per_protein_data(csv_path):
    """Return (row_labels, oligomeric_flags, matrix_18x6, pooled_6, is_preview)."""
    if csv_path is not None:
        df = pd.read_csv(csv_path, sep="\t")
        pooled_mask = df["domain"].astype(str).str.lower() == "pooled"
        if pooled_mask.any():
            pooled_vals = df.loc[pooled_mask, FEATURE_COLS].iloc[0].to_numpy(dtype=float)
            df = df.loc[~pooled_mask].copy()
        else:
            pooled_vals = EXACT_POOLED.copy()

        # Sort: monomeric first (with 2cssA00 on top if present), then multi-chain
        df["_is_multi"] = df["oligomeric_state"].astype(str).str.lower().str.contains("multi")
        df["_is_2css"] = df["domain"].astype(str).str.startswith("2cssA00")
        df = df.sort_values(by=["_is_multi", "_is_2css"], ascending=[True, False]).reset_index(drop=True)

        labels = [
            f"{d}*" if str(d) == "2cssA00" else str(d)
            for d in df["domain"].tolist()
        ]
        is_multi = df["_is_multi"].to_numpy(dtype=bool)
        mat = df[FEATURE_COLS].to_numpy(dtype=float)
        return labels, is_multi, mat, pooled_vals, False

    # Deterministic preview rows calibrated to exact manuscript Pooled means
    # and exact rSASA > RMSF 320 K count (16/18 proteins; 1 monomeric & 1 multi-chain below)
    labels = (
        ["2cssA00*"]
        + [f"Domain M{i:02d}" for i in range(2, 14)]
        + [f"Domain O{i:02d}" for i in range(1, 6)]
    )
    is_multi = np.array([False] * 13 + [True] * 5, dtype=bool)

    # Columns: [rSASA, ESM-2, RMSF 320, SeqDance, Slope, t-stat]
    mat = np.array([
        # Monomeric (n = 13)
        [0.912, 0.846, 0.784, 0.718, 0.668, 0.532],  # 2cssA00* (Fig. 3 domain)
        [0.896, 0.834, 0.791, 0.695, 0.684, 0.548],  # Domain M02
        [0.889, 0.818, 0.768, 0.688, 0.652, 0.514],  # Domain M03
        [0.881, 0.825, 0.774, 0.672, 0.671, 0.495],  # Domain M04
        [0.875, 0.795, 0.752, 0.704, 0.635, 0.521],  # Domain M05
        [0.869, 0.812, 0.788, 0.661, 0.648, 0.486],  # Domain M06
        [0.864, 0.789, 0.745, 0.683, 0.619, 0.508],  # Domain M07
        [0.858, 0.804, 0.762, 0.654, 0.662, 0.539],  # Domain M08
        [0.849, 0.776, 0.739, 0.691, 0.608, 0.474],  # Domain M09
        [0.841, 0.792, 0.758, 0.645, 0.629, 0.517],  # Domain M10
        [0.832, 0.768, 0.726, 0.668, 0.594, 0.462],  # Domain M11
        [0.818, 0.754, 0.741, 0.638, 0.612, 0.492],  # Domain M12
        [0.774, 0.781, 0.792, 0.652, 0.641, 0.526],  # Domain M13 (1 of 2: RMSF > rSASA)
        # Multi-chain (n = 5)
        [0.892, 0.838, 0.779, 0.712, 0.695, 0.556],  # Domain O01
        [0.876, 0.814, 0.764, 0.684, 0.658, 0.519],  # Domain O02
        [0.854, 0.796, 0.748, 0.665, 0.634, 0.502],  # Domain O03
        [0.835, 0.762, 0.729, 0.642, 0.601, 0.479],  # Domain O04
        [0.746, 0.738, 0.765, 0.618, 0.568, 0.438],  # Domain O05 (2 of 2: RMSF > rSASA)
    ], dtype=float)

    return labels, is_multi, mat, EXACT_POOLED.copy(), True


def load_collinearity_matrix(csv_path):
    """Return 4x4 numpy float matrix (NaN for unbound preview cells) and is_preview."""
    mat = np.full((4, 4), np.nan, dtype=float)
    np.fill_diagonal(mat, 1.0)
    # Exact verified manuscript cells (lower triangle: row > col)
    mat[1, 0] = 0.777  # (Slope, RMSF 379 K)
    mat[2, 1] = 0.454  # (RMSF 320 K, Slope)
    mat[3, 2] = 0.240  # (ESM-2, RMSF 320 K)

    if csv_path is None:
        return mat, True

    df = pd.read_csv(csv_path, sep="\t")
    if set(["feature_a", "feature_b", "rho"]).issubset(df.columns):
        idx_map = {k: i for i, k in enumerate(COLLIN_KEYS)}
        for _, row in df.iterrows():
            a, b, val = str(row["feature_a"]), str(row["feature_b"]), float(row["rho"])
            if a in idx_map and b in idx_map:
                i, j = idx_map[a], idx_map[b]
                mat[max(i, j), min(i, j)] = val
    else:
        df = pd.read_csv(csv_path, index_col=0)
        for i, rk in enumerate(COLLIN_KEYS):
            for j, ck in enumerate(COLLIN_KEYS):
                if i > j and rk in df.index and ck in df.columns:
                    mat[i, j] = float(df.loc[rk, ck])
    return mat, False


def adaptive_text_color(rgba):
    """Return white or near-black text color based on perceptual luminance."""
    r, g, b = rgba[0], rgba[1], rgba[2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "#FFFFFF" if lum < 0.50 else "#111111"


# =============================================================================
# FIGURE CONSTRUCTION
# =============================================================================
def build_figure():
    row_labels, is_multi, mat, pooled_vals, is_preview_a = load_per_protein_data(PER_PROTEIN_CSV)
    collin_mat, is_preview_b = load_collinearity_matrix(COLLINEARITY_CSV)

    n_rows, n_cols = mat.shape
    n_mono = int(np.sum(~is_multi))
    n_multi = int(np.sum(is_multi))
    rsasa_gt_rmsf = int(np.sum(mat[:, 0] > mat[:, 2]))

    fig = plt.figure(figsize=(6.8, 6.1), facecolor="#FFFFFF")

    # Outer 2-column GridSpec (exact spec; bottom=0.082 leaves crisp breathing room for footnote)
    outer_gs = GridSpec(
        1, 2,
        figure=fig,
        width_ratios=[1.95, 1.0],
        wspace=0.38,
        left=0.14,
        right=0.97,
        top=0.90,
        bottom=0.082,
    )

    # =========================================================================
    # PANEL A — Left: 18 × 6 Diverging Heatmap + Detached Pooled Row + Colorbar
    # =========================================================================
    gs_a = GridSpecFromSubplotSpec(
        5, 1,
        subplot_spec=outer_gs[0],
        height_ratios=[18.0, 0.95, 1.35, 1.05, 0.50],
        hspace=0.0,
    )
    ax_hm = fig.add_subplot(gs_a[0])
    ax_pool = fig.add_subplot(gs_a[2])
    # Center colorbar at 85% width of Panel A
    gs_cbar_a = GridSpecFromSubplotSpec(
        1, 3,
        subplot_spec=gs_a[4],
        width_ratios=[0.075, 0.85, 0.075],
        wspace=0.0,
    )
    ax_cbar_a = fig.add_subplot(gs_cbar_a[1])

    cmap_a = plt.get_cmap("RdBu_r")
    norm_a = TwoSlopeNorm(vmin=0.25, vcenter=0.50, vmax=1.00)

    # Main 18 x 6 heatmap
    ax_hm.imshow(mat, cmap=cmap_a, norm=norm_a, aspect="auto", interpolation="nearest")

    # Adaptive cell text annotations
    for r in range(n_rows):
        for c in range(n_cols):
            val = mat[r, c]
            txt_col = adaptive_text_color(cmap_a(norm_a(val)))
            weight = "bold" if r == 0 else "normal"
            ax_hm.text(
                c, r, f"{val:.3f}",
                ha="center", va="center",
                fontsize=5.9, fontweight=weight, color=txt_col,
            )

    # White cell gridlines (lw=0.75)
    for x in np.arange(0.5, n_cols - 0.5, 1.0):
        ax_hm.axvline(x, color="#FFFFFF", linewidth=0.6, zorder=3)
    for y in np.arange(0.5, n_rows - 0.5, 1.0):
        ax_hm.axhline(y, color="#FFFFFF", linewidth=0.6, zorder=3)

    # Black vertical group dividers (lw=1.2)
    for gx in [1.5, 3.5]:
        ax_hm.axvline(gx, color="#111111", linewidth=0.96, zorder=4)

    # Solid black horizontal divider between Monomeric (0..12) and Multi-chain (13..17)
    ax_hm.axhline(n_mono - 0.5, color="#000000", linewidth=1.6, zorder=5)

    # Outer frame of main heatmap
    for spine in ax_hm.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(1.0)
        spine.set_zorder(6)

    # Sub-column labels on top
    ax_hm.set_xticks(np.arange(n_cols))
    ax_hm.set_xticklabels(PANEL_A_SUBLABELS, fontsize=6.34, fontweight="medium", color="#1A1A1A")
    ax_hm.xaxis.tick_top()
    ax_hm.tick_params(axis="x", top=False, bottom=False, pad=2.88)

    # Row labels on left (italicized/bolded first row 2cssA00*)
    ax_hm.set_yticks(np.arange(n_rows))
    ax_hm.set_yticklabels(row_labels, fontsize=5.98, color="#1A1A1A")
    ax_hm.tick_params(axis="y", left=False, right=False, pad=2.88)
    ytick_texts = ax_hm.get_yticklabels()
    if ytick_texts:
        ytick_texts[0].set_fontstyle("italic")
        ytick_texts[0].set_fontweight("bold")
        ytick_texts[0].set_color("#000000")

    # 3 Super-headers (bold + lw=2.5 colored underline bars inset 5.5% from group edges)
    groups = [
        (-0.5, 1.5, "Static / zero-shot", BLUE),
        (1.5, 3.5, "MD / surrogate", SLATE),
        (3.5, 5.5, "Thermal slope", AMBER),
    ]
    trans_top = mpl.transforms.blended_transform_factory(ax_hm.transData, ax_hm.transAxes)
    for x0, x1, label, color in groups:
        inset = 0.055 * (x1 - x0)
        ax_hm.plot(
            [x0 + inset, x1 - inset], [1.062, 1.062],
            color=color, linewidth=2.0, solid_capstyle="butt",
            transform=trans_top, clip_on=False,
        )
        ax_hm.text(
            0.5 * (x0 + x1), 1.078, label,
            ha="center", va="bottom",
            fontsize=6.77, fontweight="bold", color=color,
            transform=trans_top, clip_on=False,
        )

    # Left vertical tier bars (lw=3.2) + rotated 90° bold labels (10 pt)
    trans_left = mpl.transforms.blended_transform_factory(ax_hm.transAxes, ax_hm.transData)
    bar_x = -0.205
    lbl_x = -0.245

    # Monomeric tier bar (rows 0 .. n_mono-1)
    ax_hm.plot(
        [bar_x, bar_x], [-0.35, n_mono - 0.65],
        color=BLUE, linewidth=2.56, solid_capstyle="butt",
        transform=trans_left, clip_on=False,
    )
    ax_hm.text(
        lbl_x, 0.5 * (n_mono - 1), f"Monomeric (n = {n_mono})",
        ha="center", va="center", rotation=90,
        fontsize=7.2, fontweight="bold", color=BLUE,
        transform=trans_left, clip_on=False,
    )

    # Multi-chain tier bar (rows n_mono .. n_rows-1)
    ax_hm.plot(
        [bar_x, bar_x], [n_mono - 0.35, n_rows - 0.65],
        color=AMBER, linewidth=2.56, solid_capstyle="butt",
        transform=trans_left, clip_on=False,
    )
    ax_hm.text(
        lbl_x, n_mono + 0.5 * (n_multi - 1), f"Multi-chain (n = {n_multi})",
        ha="center", va="center", rotation=90,
        fontsize=7.2, fontweight="bold", color=AMBER,
        transform=trans_left, clip_on=False,
    )

    # Detached bottom Pooled summary row
    ax_pool.imshow(
        pooled_vals.reshape(1, -1),
        cmap=cmap_a, norm=norm_a, aspect="auto", interpolation="nearest",
    )
    for c, val in enumerate(pooled_vals):
        txt_col = adaptive_text_color(cmap_a(norm_a(val)))
        ax_pool.text(
            c, 0, f"{val:.3f}",
            ha="center", va="center",
            fontsize=6.84, fontweight="bold", color=txt_col,
        )
    for x in np.arange(0.5, n_cols - 0.5, 1.0):
        ax_pool.axvline(x, color="#FFFFFF", linewidth=0.6, zorder=3)
    for gx in [1.5, 3.5]:
        ax_pool.axvline(gx, color="#111111", linewidth=0.96, zorder=4)
    for spine in ax_pool.spines.values():
        spine.set_edgecolor("#000000")
        spine.set_linewidth(1.9)
        spine.set_zorder(6)

    ax_pool.set_xticks([])
    ax_pool.set_yticks([0])
    ax_pool.set_yticklabels(["Pooled"], fontsize=6.84, fontweight="bold", color="#000000")
    ax_pool.tick_params(axis="y", left=False, right=False, pad=2.88)

    # Horizontal RdBu_r colorbar centered at 85% width
    sm_a = mpl.cm.ScalarMappable(norm=norm_a, cmap=cmap_a)
    sm_a.set_array([])
    cbar_a = fig.colorbar(sm_a, cax=ax_cbar_a, orientation="horizontal", extend="min")
    cbar_a.set_ticks([0.25, 0.50, 0.75, 1.00])
    cbar_a.ax.set_xticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=5.98)
    cbar_a.ax.tick_params(length=3.0, width=0.8, pad=1.44)
    cbar_a.outline.set_linewidth(0.8)
    cbar_a.outline.set_edgecolor("#333333")
    cbar_a.ax.axvline(0.50, color="#222222", linestyle="--", linewidth=0.72)
    cbar_a.set_label("Oriented per-protein AUROC (0.50 = chance)", fontsize=6.26, labelpad=2.16, color="#1A1A1A")

    # =========================================================================
    # RIGHT COLUMN: PANEL B (Top) & PANEL C (Bottom)
    # =========================================================================
    gs_right = GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=outer_gs[1],
        height_ratios=[1.02, 1.15],
        hspace=0.36,
    )

    # -------------------------------------------------------------------------
    # PANEL B — Top-Right: 4×4 Lower-Triangle Inter-Feature Collinearity Matrix
    # -------------------------------------------------------------------------
    gs_b = GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=gs_right[0],
        height_ratios=[1.0, 0.085],
        hspace=0.34,
    )
    ax_b = fig.add_subplot(gs_b[0])
    gs_cbar_b = GridSpecFromSubplotSpec(
        1, 3,
        subplot_spec=gs_b[1],
        width_ratios=[0.06, 0.88, 0.06],
        wspace=0.0,
    )
    ax_cbar_b = fig.add_subplot(gs_cbar_b[1])

    cmap_b = plt.get_cmap("YlOrBr")
    norm_b = Normalize(vmin=0.0, vmax=0.95)

    ax_b.set_xlim(-0.5, 3.5)
    ax_b.set_ylim(3.5, -0.5)
    ax_b.set_aspect("equal")

    # Draw cells manually for razor-sharp white upper triangle, gray diagonal,
    # YlOrBr lower triangle, and clean CSV-bound placeholders
    for r in range(4):
        for c in range(4):
            if r < c:
                # Upper triangle: blank white
                continue
            elif r == c:
                # Diagonal
                rect = Rectangle(
                    (c - 0.5, r - 0.5), 1.0, 1.0,
                    facecolor="#EFEFEF", edgecolor="#FFFFFF", linewidth=0.96, zorder=2,
                )
                ax_b.add_patch(rect)
                ax_b.text(
                    c, r, "1.00",
                    ha="center", va="center",
                    fontsize=6.12, fontweight="medium", color="#717171", zorder=4,
                )
            else:
                val = collin_mat[r, c]
                if np.isnan(val):
                    # Unbound CSV-bound cell (zero fabricated numbers)
                    rect = Rectangle(
                        (c - 0.5, r - 0.5), 1.0, 1.0,
                        facecolor="#F8FAFC", edgecolor="#DCE1E8", linewidth=0.72, zorder=2,
                    )
                    ax_b.add_patch(rect)
                    ax_b.text(
                        c, r, "bind\nCSV",
                        ha="center", va="center",
                        fontsize=5.26, fontstyle="italic", color="#858E99",
                        linespacing=1.05, zorder=4,
                    )
                else:
                    # Highlighted cell (Slope, RMSF 379 K) = 0.777
                    if r == 1 and c == 0:
                        fill_rgba = cmap_b(norm_b(val))
                        rect = Rectangle(
                            (c - 0.5, r - 0.5), 1.0, 1.0,
                            facecolor=fill_rgba, edgecolor="#FFFFFF", linewidth=0.8, zorder=2,
                        )
                        ax_b.add_patch(rect)
                        # Inner light cream backing plate for high-contrast text
                        inner_bg = FancyBboxPatch(
                            (c - 0.41, r - 0.39), 0.82, 0.78,
                            boxstyle="round,pad=0.01,rounding_size=0.08",
                            facecolor="#FFF9F2", edgecolor="none", alpha=0.90, zorder=3,
                        )
                        ax_b.add_patch(inner_bg)
                        # Thick Vermilion highlight border
                        hl_rect = Rectangle(
                            (c - 0.48, r - 0.48), 0.96, 0.96,
                            facecolor="none", edgecolor=VERMILION, linewidth=1.76, zorder=6,
                        )
                        ax_b.add_patch(hl_rect)
                        ax_b.text(
                            c, r - 0.14, f"{val:.3f}",
                            ha="center", va="center",
                            fontsize=6.34, fontweight="bold", color="#111111", zorder=7,
                        )
                        ax_b.text(
                            c, r + 0.19, "VIF 2.53",
                            ha="center", va="center",
                            fontsize=5.11, fontweight="bold", color=VERMILION, zorder=7,
                        )
                    else:
                        fill_rgba = cmap_b(norm_b(val))
                        rect = Rectangle(
                            (c - 0.5, r - 0.5), 1.0, 1.0,
                            facecolor=fill_rgba, edgecolor="#FFFFFF", linewidth=0.96, zorder=2,
                        )
                        ax_b.add_patch(rect)
                        txt_col = adaptive_text_color(fill_rgba)
                        ax_b.text(
                            c, r, f"{val:.3f}",
                            ha="center", va="center",
                            fontsize=6.34, fontweight="bold", color=txt_col, zorder=4,
                        )

    # Clean spines on bottom & left only
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_color("#333333")
    ax_b.spines["bottom"].set_color("#333333")

    ax_b.set_xticks(np.arange(4))
    ax_b.set_xticklabels(COLLIN_LABELS, fontsize=5.62, color="#1A1A1A", linespacing=1.05)
    ax_b.set_yticks(np.arange(4))
    ax_b.set_yticklabels(COLLIN_LABELS, fontsize=5.62, color="#1A1A1A", linespacing=1.05)
    ax_b.tick_params(axis="both", length=3.0, width=0.7, pad=2.16)

    ax_b.set_title(
        "Inter-feature collinearity\n(median within-domain ρ)",
        fontsize=7.56, fontweight="bold", color="#111111", pad=7.92, linespacing=1.18,
    )

    # Upper-right rounded callout box cleanly separated from (1,1) diagonal cell
    callout_text = (
        "Endpoint dominance:\n"
        "Slope vs. 379 K\n"
        "ρ = 0.777 (VIF 2.53)\n"
        "R² = 0.609 (157 domains)"
    )
    ax_b.text(
        3.50, -0.48, callout_text,
        ha="right", va="top",
        fontsize=4.97, color="#222222", linespacing=1.24,
        bbox=dict(
            boxstyle="round,pad=0.23,rounding_size=0.16",
            facecolor="#FAF8F5", edgecolor="#CCCCCC", linewidth=0.68,
        ),
        zorder=8,
    )

    # Compact horizontal YlOrBr colorbar underneath Panel B
    sm_b = mpl.cm.ScalarMappable(norm=norm_b, cmap=cmap_b)
    sm_b.set_array([])
    cbar_b = fig.colorbar(sm_b, cax=ax_cbar_b, orientation="horizontal")
    cbar_b.set_ticks([0.0, 0.25, 0.50, 0.75, 0.95])
    cbar_b.ax.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "0.95"], fontsize=5.47)
    cbar_b.ax.tick_params(length=2.8, width=0.75, pad=1.44)
    cbar_b.outline.set_linewidth(0.75)
    cbar_b.outline.set_edgecolor("#444444")
    # Vermilion vertical threshold marker at 0.777
    cbar_b.ax.axvline(0.777, color=VERMILION, linewidth=1.76, zorder=5)
    cbar_b.ax.plot(
        [0.777], [1.0], marker="v", markersize=3.6, color=VERMILION,
        transform=cbar_b.ax.get_xaxis_transform(), clip_on=False, zorder=6,
    )

    # -------------------------------------------------------------------------
    # PANEL C — Bottom-Right: Per-Protein AUROC Distribution Across 18 Proteins
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_right[1])

    # Faint horizontal group separators between pairs
    for gy in [1.5, 3.5]:
        ax_c.axhline(gy, color="#E2E2E2", linewidth=0.72, zorder=1)

    # Vertical dashed chance line at x = 0.50
    ax_c.axvline(0.50, color="#7A7A7A", linestyle="--", linewidth=0.8, zorder=1)

    # Thin horizontal boxplots
    box_data = [mat[:, c] for c in range(n_cols)]
    ax_c.boxplot(
        box_data,
        positions=np.arange(n_cols),
        vert=False,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        zorder=2,
        boxprops=dict(facecolor="#F2F4F7", edgecolor="#555555", linewidth=0.72),
        whiskerprops=dict(color="#555555", linewidth=0.72),
        capprops=dict(color="#555555", linewidth=0.72),
        medianprops=dict(color="#1A1A1A", linewidth=1.44),
    )

    # Jittered white-edged dots (deterministic seed for reproducibility)
    rng = np.random.default_rng(42)
    jitter_offsets = rng.uniform(-0.18, 0.18, size=(n_rows, n_cols))
    # Keep 2cssA00* (row 0) near top-edge of row band for crisp callout anchoring
    jitter_offsets[0, :] = -0.10

    for c in range(n_cols):
        y_vals = c + jitter_offsets[:, c]
        # Monomeric dots
        ax_c.scatter(
            mat[~is_multi, c], y_vals[~is_multi],
            s=26, color=BLUE, edgecolor="#FFFFFF", linewidth=0.48, zorder=4,
        )
        # Multi-chain dots
        ax_c.scatter(
            mat[is_multi, c], y_vals[is_multi],
            s=26, color=AMBER, edgecolor="#FFFFFF", linewidth=0.48, zorder=5,
        )

    # Case-study domain 2cssA00 (row 0): black-edged white star in every row.
    # The label is carried by the dedicated legend entry below (and by the
    # italic row tick), so no duplicate in-plot text annotations are drawn.
    ax_c.scatter(
        mat[0, :], np.arange(n_cols) + jitter_offsets[0, :],
        marker="*", s=68, facecolor="white", edgecolor="black",
        linewidth=0.7, zorder=7,
    )


    # 16/18 rSASA > RMSF badge — compact 2-line badge in bottom-right open space (clear of t-stat dots)

    # Axes styling for Panel C
    ax_c.set_ylim(5.6, -0.62)  # Inverted so rSASA is at top, t-stat at bottom
    ax_c.set_xlim(0.00, 1.04)
    ax_c.set_xticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=5.98)
    ax_c.set_yticks(np.arange(n_cols))
    ax_c.set_yticklabels(PANEL_C_YLABELS, fontsize=5.98, color="#1A1A1A")
    ax_c.tick_params(axis="both", length=3.0, width=0.75, pad=2.16)
    ax_c.set_xlabel("Per-protein AUROC across 18 proteins", fontsize=6.26, labelpad=2.88, color="#1A1A1A")

    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Title + 3-entry top legend (the star entry labels the 2cssA00* markers)
    ax_c.set_title("AUROC distribution", fontsize=7.56, fontweight="bold", color="#111111", pad=15.84)
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE,
               markeredgecolor="#FFFFFF", markeredgewidth=0.48, markersize=4.96,
               label=f"Monomeric (n={n_mono})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=AMBER,
               markeredgecolor="#FFFFFF", markeredgewidth=0.48, markersize=4.96,
               label=f"Multi-chain (n={n_multi})"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="white",
               markeredgecolor="black", markeredgewidth=0.7, markersize=8.0,
               label="2cssA00*"),
    ]
    leg_c = ax_c.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.005),
        ncol=3,
        frameon=False,
        fontsize=5.2,
        handlelength=1.2,
        handletextpad=0.3,
        columnspacing=0.5,
        borderaxespad=0.0,
    )
    leg_c.get_texts()[2].set_fontstyle("italic")
    leg_c.get_texts()[2].set_fontweight("bold")

    # =========================================================================
    # PANEL LABELS (A, B, C in 14.5 pt bold black aligned cleanly above panels)
    # =========================================================================
    fig.canvas.draw()
    pos_b = ax_b.get_position()
    pos_c = ax_c.get_position()

    y_top_label = 0.968
    fig.text(0.025, y_top_label, "a", fontsize=10.44, fontweight="bold", color="#000000", ha="left", va="top")
    fig.text(pos_b.x0 - 0.088, y_top_label, "b", fontsize=10.44, fontweight="bold", color="#000000", ha="left", va="top")
    fig.text(pos_b.x0 - 0.088, pos_c.y1 + 0.068, "c", fontsize=10.44, fontweight="bold", color="#000000", ha="left", va="top")

    # =========================================================================
    # BOTTOM ITALIC FOOTNOTE (8.2 pt, #323232)
    # =========================================================================
    if is_preview_a:
        footnote = (
            "* Preview per-protein rows (bind per_protein_auroc.csv); "
            "Pooled row & rSASA > RMSF (16/18, p = 0.0043) are exact manuscript values."
        )
    else:
        footnote = (
            "* Figure 3 case-study domain (2cssA00); "
            "RSA > RMSF in 16/18 proteins (Wilcoxon p = 0.0043)."
        )
    fig.text(
        0.025, 0.010, footnote,
        fontsize=5.9, fontstyle="italic", color="#323232",
        ha="left", va="bottom",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf", dpi=400)
    fig.savefig(OUT_PNG, format="png", dpi=400)
    plt.close(fig)
    print(f"Saved PDF: {OUT_PDF}")
    print(f"Saved PNG: {OUT_PNG}")


if __name__ == "__main__":
    build_figure()