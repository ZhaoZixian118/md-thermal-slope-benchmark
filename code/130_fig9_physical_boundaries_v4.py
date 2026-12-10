#!/usr/bin/env python3
"""
Fig 9 (NC v4.0): Physical Boundary Map
  a. Functional-Site Orthogonal Signal (Exploratory, UniProt METAL / ACT_SITE / BINDING)
  b. Quaternary Assembly & Crystal-Lattice B-factor Boundaries
  c. Buried-Core Tercile 7-Model Ranking (n = 211, 64+, Tie-Aware AUROC)

Project: 【30·MeltSlope-Dyn】
Canvas: 180.0 mm x 82.0 mm | House Style: Liberation Sans, pdf.fonttype=42, >=7.0 pt,
Okabe-Ito palette, pure white background, top/right spines off, zero SaaS cards.

Outputs:
  - nc_v4_build/04_figures/fig9_physical_boundaries.pdf
  - nc_v4_build/figures/fig9_physical_boundaries.pdf
  - nc_v4_build/previews/fig9_physical_boundaries.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.74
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# ==================== PATHS ====================
SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_DIR = SCRIPT_DIR.parent
WORKSPACE_ROOT = BUILD_DIR.parent
RESULTS_DIR = WORKSPACE_ROOT / "PART2_code_results" / "results"

OUT_04 = BUILD_DIR / "04_figures"
OUT_FIGS = BUILD_DIR / "figures"
OUT_PREV = BUILD_DIR / "previews"
for _d in (OUT_04, OUT_FIGS, OUT_PREV):
    _d.mkdir(parents=True, exist_ok=True)

OUT_PDF_04 = OUT_04 / "fig9_physical_boundaries.pdf"
OUT_PDF_FIGS = OUT_FIGS / "fig9_physical_boundaries.pdf"
OUT_PNG_PREV = OUT_PREV / "fig9_physical_boundaries.png"

# ==================== STYLE ====================
FIG_W_MM = 180.0
FIG_H_MM = 82.0
MM_TO_IN = 1.0 / 25.4

C = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "teal": "#009E73",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "ink": "#1A222A",
    "slate": "#4B5563",
    "gray": "#7A8694",
    "light_gray": "#D1D5DB",
    "warm_tint": "#FDF3EC",
    "white": "#FFFFFF",
}


def configure_rc() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "axes.unicode_minus": False,
        "axes.edgecolor": C["ink"],
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "figure.facecolor": C["white"],
        "axes.facecolor": C["white"],
    })


def mm_rect(x_mm: float, y_mm: float, w_mm: float, h_mm: float) -> list[float]:
    return [x_mm / FIG_W_MM, y_mm / FIG_H_MM, w_mm / FIG_W_MM, h_mm / FIG_H_MM]


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.0, pad=1.8)


def main() -> None:
    configure_rc()

    # -------------------- LOAD REAL DATA --------------------
    fs_df = pd.read_csv(RESULTS_DIR / "functional_sites_split.tsv", sep="\t")
    fs_dom_df = pd.read_csv(RESULTS_DIR / "functional_sites_split_by_domain.tsv", sep="\t")
    asm_df = pd.read_csv(RESULTS_DIR / "assembly_pool_stratification.tsv", sep="\t")
    bf_df = pd.read_csv(RESULTS_DIR / "bfactor_baseline.tsv", sep="\t")
    with open(RESULTS_DIR / "final_checks" / "120_step3_loo_buried.json", "r", encoding="utf-8") as fh:
        buried_json = json.load(fh)

    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)

    # =========================================================================
    # PANEL A: Functional-Site Split (Exploratory)
    # =========================================================================
    fig.text(
        1.5 / FIG_W_MM, 78.8 / FIG_H_MM, "a",
        fontsize=9.5, fontweight="bold", color=C["ink"], va="top", ha="left",
    )
    fig.text(
        5.5 / FIG_W_MM, 78.6 / FIG_H_MM, "Functional-site split (exploratory)",
        fontsize=7.8, fontweight="bold", color=C["ink"], va="top", ha="left",
    )

    # Top horizontal legend for Panel a (zero overlap with data)
    leg_a = [
        Line2D([0], [0], marker="o", color=C["orange"], lw=1.1, ms=3.8, label="RMSF@320K"),
        Line2D([0], [0], marker="s", color=C["gray"], lw=1.1, ms=3.8, label="Slope"),
        Line2D([0], [0], marker="D", color=C["blue"], lw=1.1, ms=3.8, label="Slope resid."),
    ]
    fig.legend(
        handles=leg_a,
        loc="upper left",
        bbox_to_anchor=(11.0 / FIG_W_MM, 74.8 / FIG_H_MM),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.1,
        handletextpad=0.3,
        columnspacing=0.65,
        borderpad=0.0,
    )

    ax_a = fig.add_axes(mm_rect(15.5, 14.2, 41.5, 55.2))
    style_axes(ax_a)

    classes = [
        ("METAL", "METAL\n(16 dom)"),
        ("ACT_SITE", "ACT_SITE\n(16 dom)"),
        ("BINDING", "BINDING\n(28 dom)"),
    ]
    quantities = [
        ("rmsf320", "RMSF@320K", C["orange"], "o", 0.25),
        ("slope", "Slope", C["gray"], "s", 0.0),
        ("resid", "Slope resid.", C["blue"], "D", -0.25),
    ]

    ax_a.axvline(0.0, color="#9CA3AF", lw=0.75, ls="--", zorder=1)

    # Generous vertical gap between METAL and ACT_SITE for crisp callout
    y_centers = [2.42, 1.02, 0.0]
    metal_resid_y = y_centers[0] - 0.25
    ax_a.axhspan(metal_resid_y - 0.14, metal_resid_y + 0.14, color=C["warm_tint"], zorder=0)

    # Faint domain-level strip dots behind METAL resid.
    metal_dom = fs_dom_df[(fs_dom_df["class"] == "METAL") & (fs_dom_df["quantity"] == "resid")]["rank_diff"].to_numpy()
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.075, 0.075, size=len(metal_dom))
    ax_a.scatter(
        metal_dom,
        np.full_like(metal_dom, metal_resid_y) + jitter,
        s=9.0,
        color=C["vermilion"],
        alpha=0.30,
        edgecolors="none",
        zorder=2,
    )
    n_pos_metal = int(np.sum(metal_dom > 0))
    n_tot_metal = int(len(metal_dom))

    for ci, (cls_key, _) in enumerate(classes):
        yc = y_centers[ci]
        if ci == 0:
            ax_a.axhline(1.48, color="#E5E7EB", lw=0.55, zorder=0)
        elif ci == 1:
            ax_a.axhline(0.51, color="#E5E7EB", lw=0.55, zorder=0)

        for q_key, _, q_col, q_mk, dy in quantities:
            row = fs_df[(fs_df["class"] == cls_key) & (fs_df["quantity"] == q_key)].iloc[0]
            val = float(row["median_rank_diff"])
            lo = float(row["boot_ci_lo"])
            hi = float(row["boot_ci_hi"])
            qval = float(row["bh_q_all_9"])
            y = yc + dy

            is_sig = (cls_key == "METAL" and q_key == "resid")
            col = C["vermilion"] if is_sig else q_col
            ms = 5.2 if is_sig else 3.9
            lw = 1.6 if is_sig else 1.1
            mec = C["ink"] if is_sig else C["white"]
            mew = 0.65 if is_sig else 0.45

            ax_a.plot([lo, hi], [y, y], color=col, lw=lw, solid_capstyle="round", zorder=3)
            ax_a.plot(
                val, y, marker=q_mk, markersize=ms, color=col,
                markeredgecolor=mec, markeredgewidth=mew, zorder=4,
            )

            if is_sig:
                ax_a.annotate(
                    f"+{val:.3f} [+{lo:.3f}, +{hi:.3f}]\nq = {qval:.3f} ({n_pos_metal}/{n_tot_metal} > 0)",
                    xy=(val, y - 0.08),
                    xytext=(-0.06, 1.74),
                    fontsize=7.0,
                    fontweight="bold",
                    color=C["vermilion"],
                    ha="left",
                    va="center",
                    linespacing=1.16,
                    arrowprops=dict(
                        arrowstyle="-",
                        color=C["vermilion"],
                        lw=0.7,
                        shrinkA=1,
                        shrinkB=2,
                    ),
                    zorder=5,
                )

    ax_a.set_yticks(y_centers)
    ax_a.set_yticklabels([lbl for _, lbl in classes], fontsize=7.0, fontweight="bold")
    ax_a.set_ylim(-0.48, 2.82)
    ax_a.set_xlim(-0.25, 0.47)
    ax_a.set_xticks([-0.2, 0.0, 0.2, 0.4])
    ax_a.set_xlabel("Within-domain rank diff. (site − rest)", fontsize=7.1, labelpad=2.2)

    fig.text(
        15.5 / FIG_W_MM, 2.2 / FIG_H_MM,
        "Exploratory (post hoc); apo-MD lacks ions",
        fontsize=7.0, style="italic", color=C["slate"], va="bottom", ha="left",
    )

    # =========================================================================
    # PANEL B: Quaternary & Crystal-Lattice Boundaries (2 stacked sub-blocks)
    # =========================================================================
    fig.text(
        61.0 / FIG_W_MM, 78.8 / FIG_H_MM, "b",
        fontsize=9.5, fontweight="bold", color=C["ink"], va="top", ha="left",
    )
    fig.text(
        65.0 / FIG_W_MM, 78.6 / FIG_H_MM, "Quaternary & crystal boundaries",
        fontsize=7.8, fontweight="bold", color=C["ink"], va="top", ha="left",
    )

    leg_b_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C["blue"], markeredgecolor=C["white"], ms=4.4, label="rASA"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C["orange"], markeredgecolor=C["white"], ms=4.4, label="320 K RMSF"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=C["purple"], markeredgecolor=C["white"], ms=4.6, label="B-factor"),
    ]
    fig.legend(
        handles=leg_b_handles,
        loc="upper left",
        bbox_to_anchor=(67.5 / FIG_W_MM, 74.8 / FIG_H_MM),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handletextpad=0.15,
        columnspacing=0.6,
        borderpad=0.0,
    )

    # --- Sub-block b1 (Top): Assembly stratification paired dumbbell ---
    ax_b1 = fig.add_axes(mm_rect(81.0, 41.8, 35.5, 24.5))
    style_axes(ax_b1)
    ax_b1.axvline(0.50, color="#9CA3AF", lw=0.7, ls="--", zorder=1)

    asm_specs = [
        ("Domainome|prereg", "monomer", "Dom. Monomer (13)"),
        ("Domainome|prereg", "multi(any)", "Dom. Multi-ch. (5)"),
        ("ProTherm|ddG|>=1.0|prereg", "monomer", "ProT. Monomer (13)"),
        ("ProTherm|ddG|>=1.0|prereg", "multi(any)", "ProT. Multi-ch. (9)"),
        ("ProTherm|ddG|>=1.0|prereg", "homo-oligomer", "ProT. Homo-ol. (3)"),
    ]
    y_b1 = np.arange(len(asm_specs))[::-1]

    for idx, (pool_k, cls_k, _) in enumerate(asm_specs):
        row = asm_df[(asm_df["pool"] == pool_k) & (asm_df["assembly_class"] == cls_k)].iloc[0]
        r_val = float(row["auroc_rsa"])
        m_val = float(row["auroc_rmsf320"])
        delta = float(row["delta_rsa_minus_rmsf"])
        y = y_b1[idx]

        if idx == 1:
            ax_b1.axhline(y - 0.5, color="#E5E7EB", lw=0.55, zorder=0)

        ax_b1.plot([m_val, r_val], [y, y], color="#94A3B8", lw=1.35, zorder=2)
        ax_b1.plot(m_val, y, marker="o", ms=4.4, color=C["orange"], markeredgecolor=C["white"], markeredgewidth=0.45, zorder=3)
        ax_b1.plot(r_val, y, marker="s", ms=4.3, color=C["blue"], markeredgecolor=C["white"], markeredgewidth=0.45, zorder=4)

        is_mono = (cls_k == "monomer")
        ax_b1.text(
            max(r_val, m_val) + 0.016,
            y,
            f"+{delta:.3f}" if delta >= 0 else f"{delta:.3f}",
            fontsize=7.0,
            fontweight="bold" if is_mono else "normal",
            color=C["ink"] if is_mono else C["slate"],
            va="center",
            ha="left",
        )

    ax_b1.set_yticks(y_b1)
    ax_b1.set_yticklabels([s[2] for s in asm_specs], fontsize=7.0)
    ax_b1.set_ylim(-0.6, len(asm_specs) - 0.4)
    ax_b1.set_xlim(0.40, 1.03)
    ax_b1.set_xticks([0.5, 0.7, 0.9])
    ax_b1.set_xticklabels([])
    ax_b1.text(0.40, len(asm_specs) - 0.25, "Assembly (prereg, Δ = rASA − RMSF)", fontsize=7.0, fontweight="bold", color=C["slate"], va="bottom", ha="left")

    # --- Sub-block b2 (Bottom): X-ray B-factor vs RMSF vs rASA ---
    ax_b2 = fig.add_axes(mm_rect(81.0, 14.2, 35.5, 21.5))
    style_axes(ax_b2)
    ax_b2.axvline(0.50, color="#9CA3AF", lw=0.7, ls="--", zorder=1)

    bf_pools = [
        ("Domainome|prereg", "Domainome\nX-ray (7 dom)"),
        ("ProTherm|ddG|>=1.0|prereg", "ProTherm\nX-ray (18 dom)"),
    ]
    bf_feats = [
        ("rASA", C["blue"], "s", 0.24),
        ("RMSF@320K", C["orange"], "o", 0.0),
        ("crystal_CA_Bfactor", C["purple"], "^", -0.24),
    ]
    y_b2 = [1.0, 0.0]

    for pi, (pk, _) in enumerate(bf_pools):
        yc = y_b2[pi]
        if pi == 0:
            ax_b2.axhline(0.5, color="#E5E7EB", lw=0.55, zorder=0)
        for fk, col, mk, dy in bf_feats:
            row = bf_df[(bf_df["pool"] == pk) & (bf_df["feature"] == fk)].iloc[0]
            val = float(row["auroc"])
            lo = float(row["ci_lo"])
            hi = float(row["ci_hi"])
            y = yc + dy
            ax_b2.plot([lo, hi], [y, y], color=col, lw=1.15, solid_capstyle="round", zorder=2)
            ax_b2.plot(val, y, marker=mk, ms=4.4, color=col, markeredgecolor=C["white"], markeredgewidth=0.45, zorder=3)
            ax_b2.text(
                hi + 0.015, y, f"{val:.3f}",
                fontsize=7.0, color=col if fk == "crystal_CA_Bfactor" else C["ink"],
                fontweight="bold" if fk == "crystal_CA_Bfactor" else "normal",
                va="center", ha="left",
            )

    ax_b2.set_yticks(y_b2)
    ax_b2.set_yticklabels([p[1] for p in bf_pools], fontsize=7.0)
    ax_b2.set_ylim(-0.50, 1.52)
    ax_b2.set_xlim(0.40, 1.03)
    ax_b2.set_xticks([0.5, 0.7, 0.9])
    ax_b2.set_xlabel("Pooled AUROC (95% CI)", fontsize=7.1, labelpad=2.2)
    ax_b2.text(0.40, 1.56, "X-ray B-factor vs MD & burial", fontsize=7.0, fontweight="bold", color=C["slate"], va="bottom", ha="left")

    # =========================================================================
    # PANEL C: Buried-Core Tercile 7-Model Ranking
    # =========================================================================
    fig.text(
        119.5 / FIG_W_MM, 78.8 / FIG_H_MM, "c",
        fontsize=9.5, fontweight="bold", color=C["ink"], va="top", ha="left",
    )
    fig.text(
        123.5 / FIG_W_MM, 78.6 / FIG_H_MM, "MD retains signal when burial compresses",
        fontsize=7.3, fontweight="bold", color=C["ink"], va="top", ha="left",
    )
    fig.text(
        123.5 / FIG_W_MM, 74.5 / FIG_H_MM, "Buried-core tercile (n = 211, 64+)",
        fontsize=7.0, color=C["slate"], va="top", ha="left",
    )

    ax_c = fig.add_axes(mm_rect(137.0, 14.2, 40.5, 54.5))
    style_axes(ax_c)

    bf_map = buried_json["buried_features"]
    perm_map = buried_json["buried_perm"]
    paired_esm_rmsf = buried_json["buried_paired"]["esm35 - rmsf320"]["tie"]

    model_order = [
        ("esm35", "ESM-2 35M", C["teal"]),
        ("rsa", "rASA", C["blue"]),
        ("mpnn_tf", "MPNN-TF", C["sky"]),
        ("rmsf320", "320 K RMSF", C["orange"]),
        ("mpnn", "MPNN-BB", C["sky"]),
        ("esm650", "ESM-2 650M", C["gray"]),
        ("esmdance", "ESMDance", C["vermilion"]),
    ]

    y_c = np.arange(len(model_order))[::-1]
    rmsf_val = float(bf_map["rmsf320"]["auroc_tie"])
    esm35_val = float(bf_map["esm35"]["auroc_tie"])

    ax_c.axvline(0.50, color="#9CA3AF", lw=0.75, ls="--", zorder=1)
    ax_c.axvline(rmsf_val, color=C["orange"], lw=0.85, ls=":", alpha=0.85, zorder=1)
    ax_c.axvspan(0.50, rmsf_val, color=C["orange"], alpha=0.06, zorder=0)

    for idx, (m_key, m_lbl, m_col) in enumerate(model_order):
        val = float(bf_map[m_key]["auroc_tie"])
        y = y_c[idx]
        is_rmsf = (m_key == "rmsf320")
        is_esm35 = (m_key == "esm35")

        ax_c.plot([0.50, val], [y, y], color=m_col, lw=1.7 if (is_rmsf or is_esm35) else 1.3, solid_capstyle="round", zorder=2)
        ax_c.plot(
            val, y, marker="o", ms=5.3 if (is_rmsf or is_esm35) else 4.5,
            color=m_col, markeredgecolor=C["ink"] if (is_rmsf or is_esm35) else C["white"],
            markeredgewidth=0.6 if (is_rmsf or is_esm35) else 0.45,
            zorder=3,
        )

        val_txt = f"{val:.3f}"
        if is_rmsf:
            perm_p = float(perm_map["rmsf320"][1])
            val_txt = f"{val:.3f} (p={perm_p:.3f})"
        ax_c.text(
            val + 0.011, y, val_txt,
            fontsize=7.0,
            fontweight="bold" if (is_rmsf or is_esm35) else "normal",
            color=C["ink"] if (is_rmsf or is_esm35) else C["slate"],
            va="center", ha="left",
        )

    # Crisp inline delta bracket/annotation fully inside Panel c
    y_br = 6.45
    ax_c.plot([rmsf_val, esm35_val], [y_br, y_br], color=C["ink"], lw=0.75, zorder=4)
    ax_c.plot([rmsf_val, rmsf_val], [y_br - 0.14, y_br], color=C["ink"], lw=0.75, zorder=4)
    ax_c.plot([esm35_val, esm35_val], [y_br - 0.14, y_br], color=C["ink"], lw=0.75, zorder=4)
    ax_c.spines["left"].set_bounds(-0.6, 6.2)
    ax_c.text(
        0.850,
        y_br + 0.15,
        f"ESM-2 35M − RMSF = +{paired_esm_rmsf['delta']:.3f} (p = {paired_esm_rmsf['p']:.3f})",
        fontsize=7.0,
        fontweight="bold",
        color=C["teal"],
        ha="right",
        va="bottom",
    )

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([m[1] for m in model_order], fontsize=7.0)
    for tick_lbl, (m_key, _, _) in zip(ax_c.get_yticklabels(), model_order):
        if m_key in ("esm35", "rmsf320"):
            tick_lbl.set_fontweight("bold")

    ax_c.set_ylim(-0.6, 7.18)
    ax_c.set_xlim(0.47, 0.855)
    ax_c.set_xticks([0.50, 0.60, 0.70, 0.80])
    ax_c.set_xlabel("Tie-aware AUROC", fontsize=7.1, labelpad=2.2)

    fig.savefig(OUT_PDF_04, format="pdf")
    fig.savefig(OUT_PDF_FIGS, format="pdf")
    fig.savefig(OUT_PNG_PREV, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_PDF_04}")
    print(f"Saved: {OUT_PDF_FIGS}")
    print(f"Saved: {OUT_PNG_PREV}")


if __name__ == "__main__":
    main()
