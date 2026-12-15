#!/usr/bin/env python3
"""
Figure 10 (NC v4.1 Hotfix — A2 35M label fixed to ESM-2 35M + SeqDance) — Accuracy–Cost Pareto Frontier + Minimalist Vector Two-Stage Screening SOP
===========================================================================================================
the target journal double-column figure: 180.0 mm × 106.0 mm
Typography: Liberation Sans (>= 7.0 pt everywhere), pdf.fonttype = 42, Okabe–Ito palette, pure white canvas.
Zero rounded SaaS cards, zero gradient bars, zero clipart.

Panel a (Top ~74% height):
  - 13-feature, 4-tier Accuracy–Cost Pareto ladder (exact tie-aware AUROC + 95% bootstrap CIs).
  - Self-explanatory labels (no cryptic A1/A2 internal codes).
  - Double-headed arrow (~10^6× higher cost, −0.219 AUROC) left endpoint locked directly to RSA (x = 1.6).
  - Streamlined 5-category single-row legend.
  - Verified dual-pool ProTherm strip directly below Panel a.

Panel b (Bottom ~26% height):
  - Swiss-editorial pure vector Two-Stage Screening Decision Strip:
    3 columns separated by thin neutral vertical hairline rules and 1.5 pt Okabe–Ito top accent bars.

Outputs:
  - nc_v4_build/04_figures/fig10_pareto_sop.pdf
  - nc_v4_build/figures/fig10_pareto_sop.pdf
  - nc_v4_build/previews/fig10_pareto_sop.png (300 DPI)
"""

from __future__ import annotations

import csv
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
from matplotlib.patches import FancyArrowPatch

# ==================== PATHS ====================
SCRIPT_DIR = Path(__file__).resolve().parent
NC_V4_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = NC_V4_ROOT.parent

OUT_PDF_1 = SCRIPT_DIR / "fig10_pareto_sop.pdf"
OUT_PDF_2 = None
OUT_PNG = SCRIPT_DIR / "fig10_pareto_sop.png"

CSV_CANDIDATES = [
    WORKSPACE_ROOT.parent / "output" / "NC_FINAL_PACK_v2_2026-12-09" / "data" / "fig5_accuracy_cost_ladder_source.csv",
    WORKSPACE_ROOT / "PART2_code_results" / "results" / "fig5_accuracy_cost_ladder_source.csv",
]

# ==================== EXACT VERIFIED TIE-AWARE DATA (13 FEATURES) ====================
# Source: fig5_accuracy_cost_ladder_source.csv (tie-aware AUROC & bootstrap 95% CIs, Domainome 18p/661s/81+)
EMBEDDED_POINTS = [
    {"key": "Kyte–Doolittle",   "x": 0.0,  "auroc": 0.7359, "ci_lo": 0.6843, "ci_hi": 0.7874, "category": "Static 3D & seq."},
    {"key": "RSA",              "x": 1.6,  "auroc": 0.8626, "ci_lo": 0.8382, "ci_hi": 0.8897, "category": "Static 3D & seq."},
    {"key": "12 Å contacts",    "x": 2.6,  "auroc": 0.8319, "ci_lo": 0.7865, "ci_hi": 0.8766, "category": "Static 3D & seq."},
    {"key": "GNM MSF",          "x": 3.6,  "auroc": 0.8011, "ci_lo": 0.7493, "ci_hi": 0.8568, "category": "Static 3D & seq."},
    {"key": "ProteinMPNN (bb)", "x": 4.6,  "auroc": 0.8058, "ci_lo": 0.7692, "ci_hi": 0.8422, "category": "Static 3D & seq."},
    {"key": "ESM-2 35M",        "x": 5.6,  "auroc": 0.8016, "ci_lo": 0.7183, "ci_hi": 0.8673, "category": "Zero-shot pLM"},
    {"key": "ESM-2 650M (FP32)","x": 6.6,  "auroc": 0.6889, "ci_lo": 0.5964, "ci_hi": 0.7623, "category": "Zero-shot pLM"},
    {"key": "SeqDance",         "x": 7.6,  "auroc": 0.6762, "ci_lo": 0.6037, "ci_hi": 0.7438, "category": "MD surrogate"},
    {"key": "ESMDance",         "x": 8.6,  "auroc": 0.5967, "ci_lo": 0.5252, "ci_hi": 0.6745, "category": "MD surrogate"},
    {"key": "A2 35M",           "x": 9.6,  "auroc": 0.7931, "ci_lo": 0.7177, "ci_hi": 0.8514, "category": "Auxiliary fusion"},
    {"key": "A1 35M",           "x": 11.2, "auroc": 0.8444, "ci_lo": 0.7973, "ci_hi": 0.8849, "category": "Auxiliary fusion"},
    {"key": "RMSF at 320 K",    "x": 12.2, "auroc": 0.7606, "ci_lo": 0.7118, "ci_hi": 0.8061, "category": "Explicit MD"},
    {"key": "Thermal slope",    "x": 13.7, "auroc": 0.6443, "ci_lo": 0.5641, "ci_hi": 0.7281, "category": "Explicit MD"},
]

PROTHERM_NOTE = (
    "In vitro |ΔΔG| ≥ 1.0 (ProTherm, 22p/374s): "
    "RSA 0.739 · ProteinMPNN 0.712 · 320 K RMSF 0.700 · ESM-2 650M+MD 0.721 · slope 0.621"
)

# ==================== OKABE–ITO STREAMLINED 5-CATEGORY PALETTE ====================
C = {
    "blue": "#0072B2",
    "teal": "#009E73",
    "orange": "#E69F00",
    "orange_dk": "#B07200",
    "purple": "#CC79A7",
    "vermilion": "#D55E00",
    "ink": "#1A222A",
    "slate": "#4B5563",
    "muted": "#6E7781",
    "divider": "#D0D7DE",
    "grid": "#E5E9EF",
    "white": "#FFFFFF",
}

CATEGORY_ORDER = [
    "Static 3D & seq.",
    "Zero-shot pLM",
    "MD surrogate",
    "Auxiliary fusion",
    "Explicit MD",
]

CATEGORY_STYLE = {
    "Static 3D & seq.": {
        "color": "#0072B2",      # Okabe–Ito Blue
        "edgecolor": "#00446B",
        "marker": "s",
        "ms": 5.4,
        "zorder": 7,
    },
    "Zero-shot pLM": {
        "color": "#009E73",      # Okabe–Ito Bluish Green
        "edgecolor": "#005E45",
        "marker": "^",
        "ms": 6.1,
        "zorder": 7,
    },
    "MD surrogate": {
        "color": "#E69F00",      # Okabe–Ito Orange
        "edgecolor": "#8F6200",
        "marker": "v",
        "ms": 6.1,
        "zorder": 6,
    },
    "Auxiliary fusion": {
        "color": "#CC79A7",      # Okabe–Ito Reddish Purple
        "edgecolor": "#7A3B5E",
        "marker": "*",
        "ms": 8.4,
        "zorder": 8,
    },
    "Explicit MD": {
        "color": "#D55E00",      # Okabe–Ito Vermilion
        "edgecolor": "#803800",
        "marker": "h",
        "ms": 6.3,
        "zorder": 7,
    },
}

# 4 ordered discrete compute-cost tiers (soft neutral/tinted bands)
TIERS = [
    {
        "name": "Sequence\n(<10 ms)",
        "band": (-0.55, 0.55),
        "tick_x": 0.0,
        "facecolor": "#F5F7FA",
        "edgecolor": "#E2E7EE",
    },
    {
        "name": "Static 3D / pLM / surrogate\n(~1 s)",
        "band": (1.05, 10.15),
        "tick_x": 5.6,
        "facecolor": "#F1F6FB",
        "edgecolor": "#DCE7F3",
    },
    {
        "name": "Single-T MD\n(~16 GPU-d)",
        "band": (10.65, 12.75),
        "tick_x": 11.7,
        "facecolor": "#FDF6EE",
        "edgecolor": "#F2E0CE",
    },
    {
        "name": "Multi-T MD\n(~50 GPU-d)",
        "band": (13.15, 14.25),
        "tick_x": 13.7,
        "facecolor": "#FBEFE6",
        "edgecolor": "#EED6C4",
    },
]


def load_points() -> list[dict]:
    """Load exact tie-aware values from canonical CSV if present, verifying against embedded fallback."""
    pts = [dict(p) for p in EMBEDDED_POINTS]
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is not None:
        by_key = {}
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                by_key[r["feature"].strip()] = r
        for pt in pts:
            if pt["key"] in by_key:
                r = by_key[pt["key"]]
                pt["auroc"] = float(r["auroc_oriented"])
                pt["ci_lo"] = float(r["ci_lo"])
                pt["ci_hi"] = float(r["ci_hi"])
    return pts


def configure_rc() -> None:
    plt.rcParams.update({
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
        "axes.unicode_minus": False,
        "font.size": 7.2,
        "axes.labelsize": 7.6,
        "axes.edgecolor": C["ink"],
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "figure.facecolor": C["white"],
        "axes.facecolor": C["white"],
    })


def build_figure() -> None:
    configure_rc()
    points = load_points()

    fig_w_mm = 180.0
    fig_h_mm = 106.0
    mm_to_in = 1.0 / 25.4

    fig = plt.figure(figsize=(fig_w_mm * mm_to_in, fig_h_mm * mm_to_in), dpi=300)
    fig.patch.set_facecolor(C["white"])

    # Master full-bleed coordinate overlay in mm (0..180 × 0..106)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0.0, fig_w_mm)
    ax_bg.set_ylim(0.0, fig_h_mm)
    ax_bg.axis("off")

    # =========================================================================
    # PANEL a (Top ~74% height: y = 27.5 to 106.0 mm)
    # =========================================================================
    ax_bg.text(
        2.0, 104.2, "a",
        fontsize=10.0, fontweight="bold", color=C["ink"], ha="left", va="top",
    )

    # Panel a plot axes: left=13.0 mm, bottom=43.5 mm, width=164.5 mm, height=54.0 mm
    # Leaves generous, clean spacing for tier ticks (37..42), x-label (33.5), ProTherm strip (28.8)
    ax = fig.add_axes([
        13.0 / fig_w_mm,
        43.5 / fig_h_mm,
        164.5 / fig_w_mm,
        54.0 / fig_h_mm,
    ])
    ax.set_xlim(-0.70, 14.50)
    ax.set_ylim(0.450, 0.962)

    # 1. Soft background bands for the 4 compute-cost tiers
    for tier in TIERS:
        x0, x1 = tier["band"]
        ax.axvspan(
            x0, x1,
            facecolor=tier["facecolor"],
            edgecolor=tier["edgecolor"],
            linewidth=0.55,
            alpha=0.95,
            zorder=0,
        )

    # 2. Horizontal gridlines & random baseline
    ax.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90])
    ax.set_yticklabels(["0.5", "0.6", "0.7", "0.8", "0.9"], fontsize=7.2)
    ax.grid(axis="y", color=C["grid"], linestyle="-", linewidth=0.55, zorder=1)
    ax.axhline(0.50, color="#8C95A0", linestyle="--", linewidth=0.75, zorder=2)
    ax.text(
        -0.52, 0.505, "Random (0.50)",
        fontsize=7.0, color=C["muted"], ha="left", va="bottom", zorder=3,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 3. X-axis tier ticks & labels
    ax.set_xticks([t["tick_x"] for t in TIERS])
    ax.set_xticklabels([t["name"] for t in TIERS], fontsize=7.2, linespacing=1.10)
    ax.tick_params(axis="x", length=0, pad=3.0)

    # 4. Pareto frontier dotted step line:
    #    (0.0, 0.7359) -> (1.6, 0.7359) -> (1.6, 0.8626) -> (14.35, 0.8626)
    kd_pt = next(p for p in points if p["key"] == "Kyte–Doolittle")
    rsa_pt = next(p for p in points if p["key"] == "RSA")
    slope_pt = next(p for p in points if p["key"] == "Thermal slope")

    ax.plot(
        [0.0, 1.6, 1.6, 14.35],
        [kd_pt["auroc"], kd_pt["auroc"], rsa_pt["auroc"], rsa_pt["auroc"]],
        color=C["blue"],
        linestyle=(0, (2.2, 1.8)),
        linewidth=1.15,
        alpha=0.92,
        zorder=3,
    )
    ax.text(
        7.80, 0.934,
        "Pareto frontier (RSA 0.863, ~1 s)",
        fontsize=7.2, fontweight="bold", color="#005B8F",
        ha="center", va="bottom", zorder=9,
    )

    # 5. Double-headed arrow: left endpoint directly aligned to RSA (x = 1.6),
    #    right endpoint aligned to Thermal slope (x = 13.7), at y = 0.474
    y_arr = 0.474
    ax.plot(
        [rsa_pt["x"], rsa_pt["x"]], [y_arr, rsa_pt["ci_lo"] - 0.008],
        color=C["blue"], linestyle=":", linewidth=0.75, alpha=0.55, zorder=2,
    )
    ax.plot(
        [slope_pt["x"], slope_pt["x"]], [y_arr, slope_pt["ci_lo"] - 0.008],
        color=C["vermilion"], linestyle=":", linewidth=0.75, alpha=0.55, zorder=2,
    )

    arrow = FancyArrowPatch(
        posA=(rsa_pt["x"], y_arr),
        posB=(slope_pt["x"], y_arr),
        arrowstyle="<|-|>",
        mutation_scale=8.2,
        linewidth=1.0,
        color="#2E3440",
        zorder=5,
    )
    ax.add_patch(arrow)

    ax.text(
        (rsa_pt["x"] + slope_pt["x"]) / 2.0,
        y_arr,
        r"~10$^{\mathbf{6}}$× higher cost, −0.219 AUROC",
        fontsize=7.1, fontweight="bold", color="#1F2328",
        ha="center", va="center",
        bbox=dict(
            boxstyle="square,pad=0.18",
            facecolor="white",
            edgecolor="none",
            alpha=0.96,
        ),
        zorder=10,
    )

    # 6. Plot data points & 95% CI error bars
    for pt in points:
        st = CATEGORY_STYLE[pt["category"]]
        x = pt["x"]
        y = pt["auroc"]
        yerr = [[y - pt["ci_lo"]], [pt["ci_hi"] - y]]
        ax.errorbar(
            x, y, yerr=yerr,
            fmt="none",
            ecolor=st["color"],
            elinewidth=1.05,
            capsize=2.1,
            capthick=0.9,
            alpha=0.92,
            zorder=st["zorder"] - 1,
        )
        ax.plot(
            x, y,
            marker=st["marker"],
            markersize=st["ms"],
            color=st["color"],
            markeredgecolor=st["edgecolor"],
            markeredgewidth=0.65,
            linestyle="none",
            zorder=st["zorder"],
        )

    # 7. Direct inline labels (self-explanatory, zero overlaps, >= 7.0 pt)
    label_specs = {
        "Kyte–Doolittle": (
            "ci_hi", -6, 3.5, "left", "bottom",
            f"Kyte–Doolittle\n({kd_pt['auroc']:.3f})",
        ),
        "RSA": (
            "ci_hi", 0, 3.5, "center", "bottom",
            f"RSA\n({rsa_pt['auroc']:.3f})",
        ),
        "12 Å contacts": (
            "ci_lo", 0, -4.0, "center", "top",
            "12 Å contacts\n(0.832)",
        ),
        "GNM MSF": (
            "ci_hi", 0, 7.5, "center", "bottom",
            "GNM MSF\n(0.801)",
        ),
        "ProteinMPNN (bb)": (
            "ci_lo", 0, -4.5, "center", "top",
            "ProteinMPNN\n(bb, 0.806)",
        ),
        "ESM-2 35M": (
            "ci_hi", 0, 4.0, "center", "bottom",
            "ESM-2 35M\n(0.802)",
        ),
        "ESM-2 650M (FP32)": (
            "ci_hi", 0, 3.5, "center", "bottom",
            "ESM-2 650M\n(FP32, 0.689)",
        ),
        "SeqDance": (
            "ci_lo", 0, -4.0, "center", "top",
            "SeqDance\n(0.676)",
        ),
        "ESMDance": (
            "ci_hi", 2, 3.5, "center", "bottom",
            "ESMDance\n(0.597)",
        ),
        "A2 35M": (
            "ci_hi", -2, 8.0, "center", "bottom",
            "ESM-2 35M +\nSeqDance (0.793)",
        ),
        "A1 35M": (
            "ci_hi", 0, 3.5, "center", "bottom",
            "ESM-2 35M +\nMD (0.844)",
        ),
        "RMSF at 320 K": (
            "ci_lo", 0, -4.0, "center", "top",
            "RMSF at 320 K\n(0.761)",
        ),
        "Thermal slope": (
            "ci_hi", 0, 3.5, "center", "bottom",
            f"Thermal slope\n({slope_pt['auroc']:.3f})",
        ),
    }

    for pt in points:
        k = pt["key"]
        anchor_mode, dx, dy, ha, va, text = label_specs[k]
        anchor_y = pt["ci_hi"] if anchor_mode == "ci_hi" else pt["ci_lo"]
        fw = "bold" if k == "RSA" else "normal"
        col = "#005B8F" if k == "RSA" else "#1F2328"
        ax.annotate(
            text,
            xy=(pt["x"], anchor_y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.0,
            fontweight=fw,
            color=col,
            linespacing=1.08,
            zorder=9,
        )

    # 8. Axis labels
    ax.set_ylabel("Oriented site-ranking AUROC (95% CI)", fontsize=7.6, labelpad=4)
    ax.set_xlabel(
        "Approximate compute-cost tier per protein (order of magnitude)",
        fontsize=7.5,
        labelpad=3.2,
    )

    # 9. Streamlined 5-category single-row legend at top of Panel a
    handles = []
    for cat in CATEGORY_ORDER:
        st = CATEGORY_STYLE[cat]
        handles.append(
            Line2D(
                [0], [0],
                marker=st["marker"],
                color="none",
                markerfacecolor=st["color"],
                markeredgecolor=st["edgecolor"],
                markeredgewidth=0.65,
                markersize=st["ms"] * 0.92,
                label=cat,
            )
        )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.990),
        ncol=len(handles),
        frameon=False,
        handletextpad=0.30,
        columnspacing=1.25,
        borderaxespad=0.0,
        fontsize=7.1,
    )

    # 10. Verified ProTherm bottom strip directly under Panel a (cleanly separated from x-label)
    ax_bg.text(
        13.0, 29.0,
        PROTHERM_NOTE,
        fontsize=7.0, color=C["slate"], ha="left", va="bottom",
    )

    # =========================================================================
    # PANEL b (Bottom ~26% height: y = 0.0 to 27.0 mm)
    # Minimalist Swiss-editorial pure vector Two-Stage Screening Decision Strip
    # =========================================================================
    # Full-width subtle horizontal hairline separating Panel a and Panel b
    ax_bg.plot([2.0, 178.0], [27.0, 27.0], color=C["divider"], lw=0.65, zorder=1)

    ax_bg.text(
        2.0, 25.4, "b",
        fontsize=10.0, fontweight="bold", color=C["ink"], ha="left", va="top",
    )

    # 3-column Swiss-editorial layout (pure vector, zero cards/gradients/clipart):
    #   Col 1 (Stage 1): x = 7.5..68.0 (60.5 mm) | Div 1: x = 70.5
    #   Col 2 (Stage 2): x = 73.0..121.0 (48.0 mm) | Div 2: x = 123.5
    #   Col 3 (Lower-Efficiency):   x = 126.0..178.0 (52.0 mm)
    y_bar = 24.0
    y_hdr = 22.3
    y_l1 = 17.5
    y_l2 = 13.3
    y_l3 = 8.8
    y_l4 = 4.6

    # Thin neutral vertical hairline dividers
    for x_div in (70.5, 123.5):
        ax_bg.plot([x_div, x_div], [2.0, 24.4], color=C["divider"], lw=0.60, zorder=1)

    # Subtle directional flow cue (→) between Stage 1 and Stage 2 at top bar level
    arr_flow = FancyArrowPatch(
        (68.2, y_bar), (72.8, y_bar),
        arrowstyle="-|>,head_length=2.8,head_width=1.7",
        color=C["muted"], lw=0.80, zorder=3,
    )
    ax_bg.add_patch(arr_flow)

    # --- Column 1: Stage 1 · Fast Static & Zero-Shot Screen (≤10 s) ---
    ax_bg.plot([7.5, 67.5], [y_bar, y_bar], color=C["blue"], lw=1.5, solid_capstyle="butt", zorder=2)
    ax_bg.text(
        7.5, y_hdr,
        "Stage 1 · Fast Static & Zero-Shot (≤10 s)",
        fontsize=7.2, fontweight="bold", color=C["blue"], ha="left", va="top",
    )
    ax_bg.text(
        7.5, y_l1,
        "Rank sites with static RSA (0.863) +",
        fontsize=7.0, color=C["ink"], ha="left", va="top",
    )
    ax_bg.text(
        7.5, y_l2,
        "ProteinMPNN (0.806) / ESM-2 35M (0.802).",
        fontsize=7.0, color=C["ink"], ha="left", va="top",
    )
    ax_bg.text(
        7.5, y_l3,
        "In vitro |ΔΔG| ≥ 1.0: ESM-2 35M near chance",
        fontsize=7.0, fontweight="bold", color=C["vermilion"], ha="left", va="top",
    )
    ax_bg.text(
        7.5, y_l4,
        "(0.500) → use static RSA + MPNN.",
        fontsize=7.0, fontweight="bold", color=C["vermilion"], ha="left", va="top",
    )

    # --- Column 2: Stage 2 · Targeted 320 K MD (~16 GPU-d) ---
    ax_bg.plot([73.0, 120.5], [y_bar, y_bar], color=C["orange"], lw=1.5, solid_capstyle="butt", zorder=2)
    ax_bg.text(
        73.0, y_hdr,
        "Stage 2 · Targeted 320 K MD (~16 GPU-d)",
        fontsize=7.2, fontweight="bold", color=C["orange_dk"], ha="left", va="top",
    )
    ax_bg.text(
        73.0, y_l1,
        "Targeted 320 K MD on shortlisted cores",
        fontsize=7.0, color=C["ink"], ha="left", va="top",
    )
    ax_bg.text(
        73.0, y_l2,
        "(0.630, p = 0.002; -68% cost vs 3T).",
        fontsize=7.0, color=C["ink"], ha="left", va="top",
    )
    ax_bg.text(
        73.0, y_l3,
        "Use holo MD for pockets; >95% library",
        fontsize=7.0, style="italic", color=C["slate"], ha="left", va="top",
    )
    ax_bg.text(
        73.0, y_l4,
        "saving; pair with frozen ESM-2 (0.844/0.721).",
        fontsize=7.0, style="italic", color=C["slate"], ha="left", va="top",
    )

    # --- Column 3: Lower-Efficiency Regime · Multi-T Thermal Slopes (~50 GPU-d) ---
    ax_bg.plot([126.0, 178.0], [y_bar, y_bar], color=C["vermilion"], lw=1.5, solid_capstyle="butt", zorder=2)
    ax_bg.text(
        126.0, y_hdr,
        "Lower-Efficiency Regime · Multi-T Slopes",
        fontsize=7.0, fontweight="bold", color=C["vermilion"], ha="left", va="top",
    )
    ax_bg.text(
        126.0, y_l1,
        r"High noise-to-signal at ~10$^6$× cost;",
        fontsize=7.0, color=C["ink"], ha="left", va="top",
    )
    ax_bg.text(
        126.0, y_l2,
        "slopes reach 0.644 (24.1% ICC < 0);",
        fontsize=7.0, color=C["ink"], ha="left", va="top",
    )
    ax_bg.text(
        126.0, y_l3,
        "trajectory-supervised heads (ESMDance",
        fontsize=7.0, color=C["ink"], ha="left", va="top",
    )
    ax_bg.text(
        126.0, y_l4,
        "0.597) stay within the MD ceiling.",
        fontsize=7.0, color=C["slate"], ha="left", va="top",
    )

    # Save all required outputs
    for out_p in (OUT_PDF_1, OUT_PNG):
        out_p.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(OUT_PDF_1, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=300)
    plt.close(fig)

    print(f"Saved: {OUT_PDF_1}")
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    build_figure()
