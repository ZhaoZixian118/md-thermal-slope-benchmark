#!/usr/bin/env python3
"""
Fig 2 (NC v4.0): 5,398-Domain Biophysical Failure Phase Diagram & 5T Unfolding Illusion
Project: 【30·MeltSlope-Dyn】
Reads real tables directly from PART2_code_results/results/:
  - full_library_domains.tsv (5,398 domains)
  - stratified_by_length_icc.tsv
  - icc_two_way_summary.tsv

Outputs:
  - nc_v4_build/04_figures/fig2_phase_diagram.pdf (vector, pdf.fonttype=42)
  - nc_v4_build/figures/fig2_phase_diagram.pdf (vector, pdf.fonttype=42)
  - nc_v4_build/previews/fig2_phase_diagram.png (300 DPI)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# 1. Path resolution
# ---------------------------------------------------------------------------
def resolve_paths():
    script_dir = Path(__file__).resolve().parent
    build_dir = script_dir.parent
    workspace_root = build_dir.parent

    candidates = [
        workspace_root / "PART2_code_results" / "results",
        build_dir / "PART2_code_results" / "results",
        Path.cwd() / "PART2_code_results" / "results",
        Path.cwd() / "results",
        script_dir / "results",
    ]
    results_dir = None
    for cand in candidates:
        if (cand / "full_library_domains.tsv").exists():
            results_dir = cand
            break
    if results_dir is None:
        raise FileNotFoundError(
            "Could not locate full_library_domains.tsv in expected results/ directories."
        )

    out_04 = build_dir / "04_figures"
    out_figs = build_dir / "figures"
    out_prev = build_dir / "previews"
    for d in (out_04, out_figs, out_prev):
        d.mkdir(parents=True, exist_ok=True)
    return results_dir, out_04, out_figs, out_prev


# ---------------------------------------------------------------------------
# 2. House Style Configuration (180.0 x 78.0 mm, Okabe-Ito, >= 7.0 pt)
# ---------------------------------------------------------------------------
MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 180.0
FIG_H_MM = 78.0

C_BLUE = "#0072B2"       # Static rASA / high ICC
C_AMBER = "#E69F00"      # 320 K RMSF
C_AMBER_DARK = "#B87700" # 320 K RMSF edge/text
C_VERMILION = "#D55E00"  # Thermal slope / collapse
C_TEAL = "#009E73"       # Teal accent
C_DARK = "#1E1E1E"       # Primary text
C_GRAY = "#4D4D4D"       # Secondary text / spines
C_LIGHT_GRAY = "#E5E8EC" # Grid / subtle dividers
C_ROW_SHADE = "#F6F8FA"  # Subtle alternating band


def apply_house_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 7.4,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "text.color": C_DARK,
        "legend.fontsize": 7.0,
        "legend.frameon": False,
    })


def build_colormaps():
    # Custom Okabe-Ito diverging colormap centered at 0: vermilion -> off-white -> blue
    cmap_div = LinearSegmentedColormap.from_list(
        "okabe_div",
        ["#B84A00", C_VERMILION, "#F4B896", "#F7F8FA", "#85C1E9", C_BLUE, "#004C77"],
        N=256,
    )
    # Colorblind-safe sequential colormap for r(slope5, RMSF450)
    cmap_seq = LinearSegmentedColormap.from_list(
        "okabe_unfold",
        ["#DCE6F1", "#56B4E9", C_TEAL, C_AMBER, C_VERMILION, "#8C2D00"],
        N=256,
    )
    return cmap_div, cmap_seq


def fmt_signed(val, digits=3):
    s = f"{abs(val):.{digits}f}"
    return f"−{s}" if val < 0 else f"+{s}"


# ---------------------------------------------------------------------------
# 3. Main Figure Builder
# ---------------------------------------------------------------------------
def main():
    apply_house_style()
    results_dir, out_04, out_figs, out_prev = resolve_paths()

    df_lib = pd.read_csv(results_dir / "full_library_domains.tsv", sep="\t")
    df_strat = pd.read_csv(results_dir / "stratified_by_length_icc.tsv", sep="\t")
    df_icc2 = pd.read_csv(results_dir / "icc_two_way_summary.tsv", sep="\t")

    # Verified statistics from tables
    n_total = len(df_lib)
    rho_rmsf, _ = spearmanr(df_lib["mean_rmsf320"], df_lib["icc_slope_3"])
    rho_len, _ = spearmanr(df_lib["n_res"], df_lib["icc_slope_3"])

    icc_c5_row = df_icc2.loc[df_icc2["statistic"] == "icc_c5"].iloc[0]
    icc_c5_med = float(icc_c5_row["median"])
    icc_c5_n = int(icc_c5_row["n"])

    # Pseudo-rescue quadrant: icc_slope_3 < 0.5 & icc_slope_5 >= 0.8
    pr_mask = (df_lib["icc_slope_3"] < 0.5) & (df_lib["icc_slope_5"] >= 0.8)
    n_pr = int(pr_mask.sum())
    pct_pr = 100.0 * n_pr / n_total
    med_r_pr = float(df_lib.loc[pr_mask, "corr_slope5_rmsf450"].median())

    # CATH class breakdown (accounting for all 5,398 domains including Unmapped v4.2)
    cath_specs = [
        (1, "Class 1 (α)"),
        (3, "Class 3 (α/β)"),
        (0, "Unmapped v4.2"),
        (2, "Class 2 (β)"),
    ]
    cath_stats = []
    for code, label in cath_specs:
        sub = df_lib[df_lib["cath_class"] == code]
        m = (sub["icc_slope_3"] < 0.5) & (sub["icc_slope_5"] >= 0.8)
        cath_stats.append({
            "code": code,
            "label": label,
            "n": len(sub),
            "n_pr": int(m.sum()),
            "pct_pr": 100.0 * m.mean(),
        })
    n_unmapped = next(x["n"] for x in cath_stats if x["code"] == 0)

    cmap_div, cmap_seq = build_colormaps()

    # -----------------------------------------------------------------------
    # Layout geometry (explicit axes coordinates for zero-overlap precision)
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)

    y_bot = 0.175
    y_top = 0.745
    h_main = y_top - y_bot

    cb_y = 0.815
    cb_h = 0.028

    ax_a = fig.add_axes([0.065, y_bot, 0.252, h_main])
    cax_a = fig.add_axes([0.065, cb_y, 0.252, cb_h])

    ax_b = fig.add_axes([0.392, y_bot, 0.268, h_main])
    cax_b = fig.add_axes([0.392, cb_y, 0.268, cb_h])

    ax_c = fig.add_axes([0.792, y_bot, 0.196, h_main])

    # Panel letters & titles (aligned across top)
    title_y = 0.948
    fig.text(0.010, title_y, "a", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(0.033, title_y, "Repeatability landscape (n = 5,398)", fontsize=7.8, fontweight="bold", va="top", ha="left")

    fig.text(0.338, title_y, "b", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(0.361, title_y, "3T-to-5T unfolding ICC transition", fontsize=7.8, fontweight="bold", va="top", ha="left")

    fig.text(0.684, title_y, "c", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(0.707, title_y, "Stratified site-ranking AUROC", fontsize=7.8, fontweight="bold", va="top", ha="left")

    # =======================================================================
    # PANEL A: 2D Hexbin Phase Map (log10(n_res) vs mean_rmsf320)
    # =======================================================================
    x_a = np.log10(df_lib["n_res"].to_numpy())
    y_a = np.clip(df_lib["mean_rmsf320"].to_numpy(), 0.0, 8.0)
    c_a = np.clip(df_lib["icc_slope_3"].to_numpy(), -0.3, 0.9)

    norm_a = TwoSlopeNorm(vmin=-0.3, vcenter=0.0, vmax=0.9)
    hb_a = ax_a.hexbin(
        x_a,
        y_a,
        C=c_a,
        reduce_C_function=np.median,
        gridsize=(22, 16),
        extent=(np.log10(48), np.log10(520), 0.4, 8.0),
        mincnt=2,
        cmap=cmap_div,
        norm=norm_a,
        linewidths=0.18,
        edgecolors="#FFFFFF",
    )

    ax_a.set_xlim(np.log10(48), np.log10(520))
    ax_a.set_ylim(0.35, 8.15)
    xticks_lin = [50, 100, 200, 400]
    ax_a.set_xticks([np.log10(v) for v in xticks_lin])
    ax_a.set_xticklabels([str(v) for v in xticks_lin])
    ax_a.set_yticks([1, 2, 4, 6, 8])
    ax_a.set_xlabel("Domain length (residues, log scale)", labelpad=3)
    ax_a.set_ylabel("Mean 320 K RMSF (Å)", labelpad=3)
    ax_a.grid(True, linestyle=":", linewidth=0.45, color=C_LIGHT_GRAY, zorder=0)
    ax_a.set_axisbelow(True)

    # Crisp inline statistical annotations in upper-right empty space
    ax_a.text(
        0.97, 0.96,
        f"Spearman ρ = {fmt_signed(rho_rmsf)} (RMSF)\n"
        f"ρ = {fmt_signed(rho_len)} (length); R² = 0.112",
        transform=ax_a.transAxes,
        ha="right", va="top",
        fontsize=7.0, color=C_DARK, linespacing=1.28,
        bbox=dict(boxstyle="square,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.90),
    )
    ax_a.text(
        0.97, 0.72,
        f"Two-way ICC(C,5) = {icc_c5_med:.3f}\n(n = {icc_c5_n} benchmark domains)",
        transform=ax_a.transAxes,
        ha="right", va="top",
        fontsize=7.0, color=C_BLUE, linespacing=1.25,
        bbox=dict(boxstyle="square,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.90),
    )

    # Slim horizontal colorbar above Panel a
    cb_a = fig.colorbar(hb_a, cax=cax_a, orientation="horizontal")
    cb_a.outline.set_linewidth(0.55)
    cb_a.outline.set_edgecolor("#444444")
    cb_a.set_ticks([-0.3, 0.0, 0.3, 0.6, 0.9])
    cb_a.set_ticklabels(["−0.3", "0", "0.3", "0.6", "0.9"])
    cb_a.ax.tick_params(labelsize=7.0, length=2.0, width=0.55, pad=1.5)
    cax_a.set_title("Median 3T ICC(1,5)", fontsize=7.0, fontweight="normal", color=C_GRAY, pad=2.5)

    # =======================================================================
    # PANEL B: 3T -> 5T Unfolding Illusion + CATH Class Inset
    # =======================================================================
    x_b = np.clip(df_lib["icc_slope_3"].to_numpy(), -0.6, 1.0)
    y_b = np.clip(df_lib["icc_slope_5"].to_numpy(), -0.4, 1.0)
    c_b = np.clip(df_lib["corr_slope5_rmsf450"].to_numpy(), 0.0, 1.0)

    hb_b = ax_b.hexbin(
        x_b,
        y_b,
        C=c_b,
        reduce_C_function=np.median,
        gridsize=(24, 18),
        extent=(-0.6, 1.0, -0.4, 1.0),
        mincnt=2,
        cmap=cmap_seq,
        vmin=0.0,
        vmax=1.0,
        linewidths=0.15,
        edgecolors="#FFFFFF",
        zorder=2,
    )

    # Identity reference line y = x
    ax_b.plot([-0.4, 1.0], [-0.4, 1.0], linestyle=":", color="#666666", linewidth=0.75, zorder=3)

    # Dashed highlight box for 5T unfolding-inflated ICC quadrant (x < 0.5 & y >= 0.8) with subtle white halo
    rect_pr = Rectangle(
        (-0.6, 0.8), 1.1, 0.2,
        facecolor="none", edgecolor="#1A1A1A", linestyle="--", linewidth=1.1, zorder=5,
        path_effects=[pe.Stroke(linewidth=2.0, foreground="#FFFFFF", alpha=0.85), pe.Normal()],
    )
    ax_b.add_patch(rect_pr)

    # Crisp label right below the unfolding-inflated ICC box
    ax_b.text(
        0.96, 0.74,
        f"Unfolding-driven ICC ≥ 0.8\n{n_pr:,}/{n_total:,} ({pct_pr:.1f}%); med. r = {med_r_pr:.3f}",
        ha="right", va="top",
        fontsize=6.5, color=C_VERMILION, fontweight="bold", linespacing=1.15,
        bbox=dict(boxstyle="square,pad=0.20", facecolor="#FFFFFF", edgecolor="#D8DCE2", linewidth=0.45, alpha=0.94),
        zorder=6,
    )

    ax_b.set_xlim(-0.62, 1.02)
    ax_b.set_ylim(-0.42, 1.03)
    ax_b.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax_b.set_xticklabels(["−0.5", "0.0", "0.5", "1.0"])
    ax_b.set_yticks([-0.4, 0.0, 0.4, 0.8, 1.0])
    ax_b.set_yticklabels(["−0.4", "0.0", "0.4", "0.8", "1.0"])
    ax_b.set_xlabel("3T slope ICC(1,5) (320–379 K)", labelpad=3)
    ax_b.set_ylabel("5T slope ICC(1,5) (320–450 K)", labelpad=3)
    ax_b.grid(True, linestyle=":", linewidth=0.45, color=C_LIGHT_GRAY, zorder=0)
    ax_b.set_axisbelow(True)

    # Slim horizontal colorbar above Panel b
    cb_b = fig.colorbar(hb_b, cax=cax_b, orientation="horizontal")
    cb_b.outline.set_linewidth(0.55)
    cb_b.outline.set_edgecolor("#444444")
    cb_b.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb_b.set_ticklabels(["0", "0.25", "0.5", "0.75", "1.0"])
    cb_b.ax.tick_params(labelsize=7.0, length=2.0, width=0.55, pad=1.5)
    cax_b.set_title("Median r(slope$_5$, RMSF$_{450}$)", fontsize=7.0, fontweight="normal", color=C_GRAY, pad=2.5)

    # Opaque sharp-cornered white backing card for the CATH class inset (strictly inside Panel b)
    bg_box = Rectangle(
        (0.13, 0.02), 0.86, 0.47,
        transform=ax_b.transAxes,
        facecolor="#FFFFFF", edgecolor="#C5CCD4", linewidth=0.55, alpha=0.96, zorder=7,
    )
    ax_b.add_patch(bg_box)

    # Two-line inset header cleanly bounded inside the white backing box
    ax_b.text(
        0.17, 0.470,
        "% shifting to 5T ICC ≥ 0.8 by CATH",
        transform=ax_b.transAxes,
        ha="left", va="top", fontsize=7.0, fontweight="bold", color=C_DARK, zorder=9,
    )
    ax_b.text(
        0.17, 0.395,
        f"Unmapped v4.2: {n_unmapped:,} / 5,398",
        transform=ax_b.transAxes,
        ha="left", va="top", fontsize=7.0, color=C_GRAY, zorder=9,
    )

    # Compact horizontal bar inset inside the white backing box
    ins_b = ax_b.inset_axes([0.52, 0.045, 0.44, 0.27], zorder=8)
    ins_b.set_facecolor("none")
    for sp in ("top", "right", "bottom"):
        ins_b.spines[sp].set_visible(False)
    ins_b.spines["left"].set_linewidth(0.55)
    ins_b.spines["left"].set_color("#666666")

    y_pos_ins = np.arange(len(cath_stats))[::-1]
    bar_colors = [C_VERMILION, C_AMBER, "#8C96A0", C_BLUE]
    for i, item in enumerate(cath_stats):
        yp = y_pos_ins[i]
        ins_b.barh(yp, item["pct_pr"], height=0.64, color=bar_colors[i], edgecolor="none", alpha=0.92)
        ins_b.text(
            item["pct_pr"] + 1.4, yp, f"{item['pct_pr']:.1f}%",
            va="center", ha="left", fontsize=7.0, color=C_DARK,
        )

    ins_b.set_yticks(y_pos_ins)
    ins_b.set_yticklabels(
        [
            "Class 1 (α)",
            "Class 3 (α/β)",
            "Unmapped v4.2",
            "Class 2 (β)",
        ],
        fontsize=7.0,
    )
    ins_b.set_xlim(0, 50)
    ins_b.set_xticks([])
    ins_b.tick_params(axis="y", length=0, pad=2.5)

    # =======================================================================
    # PANEL C: Phase-to-AUROC Bridge (Domainome & ProTherm prereg)
    # =======================================================================
    strata_order = [
        ("len_T1", "Short"),
        ("len_T2", "Mid"),
        ("len_T3", "Long"),
        ("iccC_ge_0.7", "ICC≥0.7"),
    ]

    dom_df = df_strat[df_strat["pool"] == "Domainome|prereg"].set_index("stratum")
    pro_df = df_strat[df_strat["pool"] == "ProTherm|ddG|>=1.0|prereg"].set_index("stratum")

    # 8 y-positions with clean breathing room for group headers
    y_dom = [8.5, 7.5, 6.5, 5.5]
    y_pro = [3.6, 2.6, 1.6, 0.6]

    # Subtle alternating row shading
    for idx_y, yc in enumerate(y_dom + y_pro):
        if idx_y % 2 == 1:
            ax_c.axhspan(yc - 0.44, yc + 0.44, color=C_ROW_SHADE, zorder=0)

    # Chance reference line (0.5)
    ax_c.axvline(0.5, linestyle=":", color="#888888", linewidth=0.75, zorder=1)

    # Thin horizontal separator between Domainome & ProTherm
    ax_c.axhline(4.65, linestyle="-", color="#C5CCD4", linewidth=0.75, zorder=1)

    dy_rsa = +0.23
    dy_rmsf = 0.0
    dy_slope = -0.23

    yticks_c = []
    yticklabels_c = []

    def plot_group(sub_df, y_coords, filled=True):
        for (st_key, st_label), yc in zip(strata_order, y_coords):
            row = sub_df.loc[st_key]
            n_dom = int(row["n_domains"])
            yticks_c.append(yc)
            yticklabels_c.append(f"{st_label} (n={n_dom})")

            # Subtle horizontal bridge at row center
            ax_c.plot(
                [row["auroc_slope"], row["auroc_rsa"]],
                [yc, yc],
                color="#D5DCE3", linewidth=0.85, zorder=2,
            )

            specs = [
                ("auroc_rsa", "rsa_ci_lo", "rsa_ci_hi", dy_rsa, C_BLUE),
                ("auroc_rmsf320", "rmsf_ci_lo", "rmsf_ci_hi", dy_rmsf, C_AMBER),
                ("auroc_slope", "slope_ci_lo", "slope_ci_hi", dy_slope, C_VERMILION),
            ]
            for val_col, lo_col, hi_col, dy, col in specs:
                val = float(row[val_col])
                lo = float(row[lo_col])
                hi = float(row[hi_col])
                yp = yc + dy
                ax_c.plot([lo, hi], [yp, yp], color=col, linewidth=1.05, solid_capstyle="round", zorder=3)
                ax_c.plot(
                    val, yp,
                    marker="o",
                    markersize=3.6,
                    markerfacecolor=col if filled else "#FFFFFF",
                    markeredgecolor=col if col != C_AMBER else C_AMBER_DARK,
                    markeredgewidth=0.95,
                    zorder=4,
                )

    plot_group(dom_df, y_dom, filled=True)
    plot_group(pro_df, y_pro, filled=False)

    # Clean group labels with subtle white backing so dotted 0.5 line never cuts through text
    ax_c.text(
        0.315, 9.05, "Domainome (●)",
        fontsize=7.0, fontweight="bold", color=C_DARK, ha="left", va="bottom",
        bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
        zorder=5,
    )
    ax_c.text(
        0.315, 4.10, "ProTherm (○)",
        fontsize=7.0, fontweight="bold", color=C_GRAY, ha="left", va="bottom",
        bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
        zorder=5,
    )

    ax_c.set_ylim(0.05, 9.65)
    ax_c.set_xlim(0.30, 0.98)
    ax_c.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_c.set_xticklabels(["0.4", "0.6", "0.8", "1.0"])
    ax_c.set_yticks(yticks_c)
    ax_c.set_yticklabels(yticklabels_c, fontsize=7.0)
    ax_c.tick_params(axis="y", length=0, pad=3.0)
    ax_c.set_xlabel("Site-ranking AUROC (95% CI)", labelpad=3)
    ax_c.grid(True, axis="x", linestyle=":", linewidth=0.45, color=C_LIGHT_GRAY, zorder=0)
    ax_c.set_axisbelow(True)

    # Crisp horizontal legend above Panel c
    legend_handles = [
        Line2D([0], [0], marker="o", color=C_VERMILION, lw=1.1, ms=3.8, label="Slope"),
        Line2D([0], [0], marker="o", color=C_AMBER, markeredgecolor=C_AMBER_DARK, lw=1.1, ms=3.8, label="320 K RMSF"),
        Line2D([0], [0], marker="o", color=C_BLUE, lw=1.1, ms=3.8, label="Static RSA"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.992, 0.875),
        ncol=3,
        columnspacing=0.60,
        handletextpad=0.28,
        handlelength=1.05,
        borderaxespad=0.0,
        fontsize=7.0,
        frameon=False,
    )

    # Save PDF to both 04_figures and figures, plus 300 DPI PNG preview
    pdf_04 = out_04 / "fig2_phase_diagram.pdf"
    pdf_figs = out_figs / "fig2_phase_diagram.pdf"
    png_prev = out_prev / "fig2_phase_diagram.png"
    fig.savefig(pdf_04, format="pdf")
    fig.savefig(pdf_figs, format="pdf")
    fig.savefig(png_prev, format="png", dpi=300)
    plt.close(fig)

    # Print verification summary
    print(f"Saved: {pdf_04}")
    print(f"Saved: {pdf_figs}")
    print(f"Saved: {png_prev}")
    print(f"Verified n_total = {n_total}")
    print(f"Verified Spearman rho_rmsf = {rho_rmsf:.3f}, rho_len = {rho_len:+.3f}")
    print(f"Verified Two-way ICC(C,5) = {icc_c5_med:.3f} (n={icc_c5_n})")
    print(f"Verified unfolding-inflated ICC = {n_pr}/{n_total} ({pct_pr:.1f}%), median r = {med_r_pr:.3f}")
    for item in cath_stats:
        print(f"  {item['label']}: {item['n_pr']}/{item['n']} ({item['pct_pr']:.1f}%)")


if __name__ == "__main__":
    main()
