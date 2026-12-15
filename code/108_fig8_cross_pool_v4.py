#!/usr/bin/env python3
"""
Fig 7 (file: fig8_cross_pool_loo) — NC v4.0 Slimmed 3-Panel Horizontal Upgrade
180.0 mm x 78.0 mm | Liberation Sans | pdf.fonttype = 42 | >= 7.0 pt | Okabe-Ito
Panels:
  a. Cross-pool paired dumbbell (Domainome in-cell n=661 vs ProTherm in-vitro |ΔΔG|>=1.0 n=374)
  b. Classic nested LOO Ridge saturation (M1-M5, zoomed ylim, M0=0.50 noted)
  c. Modern MSA-free nested LOO Ridge saturation (M0'-M5', ESM-2 35M solid vs 650M dashed)
"""

import csv
import json
import os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D


def fmt3(x: float) -> str:
    """Standard half-up 3-decimal formatting (matches manuscript reporting)."""
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
OUT_PDF_1 = os.path.join(ROOT, "figures", "fig8_cross_pool_loo.pdf")
OUT_PDF_2 = OUT_PDF_1
OUT_PNG = os.path.join(ROOT, "figures", "fig8_cross_pool_loo.png")

for p in (OUT_PDF_1, OUT_PDF_2, OUT_PNG):
    os.makedirs(os.path.dirname(p), exist_ok=True)

# ------------------------------------------------------------------------------
# Load source data directly from results/
# ------------------------------------------------------------------------------
# 1. Panel a: Domainome (bootstrap_ci.tsv, prereg + rank) & ProTherm (abs_ddg_endpoint.tsv, |ddG|>=1.0 + mean + prereg)
FEAT_SPEC = [
    ("rsa",     "RSA"),
    ("n12",     "12 Å contacts"),
    ("gnm",     "GNM MSF"),
    ("rmsf320", "320 K RMSF"),
    ("kd",      "Kyte–Doolittle"),
    ("slope",   "OLS slope"),
    ("t_rank",  "t-stat"),
]
MD_FEATS = {"rmsf320", "slope", "t_rank"}

dom_map = {}
with open(os.path.join(RES_DIR, "bootstrap_ci.tsv"), newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        if row["sample"] == "prereg" and row["scoring"] == "rank":
            dom_map[row["feature"]] = (
                float(row["auroc"]), float(row["ci_lo"]), float(row["ci_hi"])
            )

pro_map = {}
with open(os.path.join(RES_DIR, "abs_ddg_endpoint.tsv"), newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        if (row["endpoint"] == "|ddG|>=1.0"
                and row["aggregation"] == "mean"
                and row["sample"] == "prereg"):
            pro_map[row["feature"]] = (
                float(row["oriented_auroc"]), float(row["ci_lo"]), float(row["ci_hi"])
            )

feat_keys = [k for k, _ in FEAT_SPEC]
feat_labels = [lbl for _, lbl in FEAT_SPEC]
dom_val = np.array([dom_map[k][0] for k in feat_keys])
dom_lo  = np.array([dom_map[k][1] for k in feat_keys])
dom_hi  = np.array([dom_map[k][2] for k in feat_keys])
pro_val = np.array([pro_map[k][0] for k in feat_keys])
pro_lo  = np.array([pro_map[k][1] for k in feat_keys])
pro_hi  = np.array([pro_map[k][2] for k in feat_keys])

# 2. Panel b: Classic Nested LOO M1-M5 (loo_fixed.tsv, method == 'a')
CLASSIC_MODELS = [
    "M1 + RSA",
    "M2 + conservation",
    "M3 + AA class",
    "M4 + RMSF@320",
    "M5 + slope",
]
CLASSIC_LABELS = ["M1\nRSA", "M2\n+Cons.", "M3\n+AA", "M4\n+RMSF", "M5\n+slope"]

loo_classic = {"Domainome": {}, "ProTherm": {}}
with open(os.path.join(RES_DIR, "loo_fixed.tsv"), newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        if row["method"] != "a":
            continue
        if row["pool"] == "Domainome|prereg":
            loo_classic["Domainome"][row["model"]] = (
                float(row["loo_auroc"]), float(row["ci_lo"]), float(row["ci_hi"])
            )
        elif row["pool"] == "ProTherm|ddG|>=1.0|prereg":
            loo_classic["ProTherm"][row["model"]] = (
                float(row["loo_auroc"]), float(row["ci_lo"]), float(row["ci_hi"])
            )

b_dom    = np.array([loo_classic["Domainome"][m][0] for m in CLASSIC_MODELS])
b_dom_lo = np.array([loo_classic["Domainome"][m][1] for m in CLASSIC_MODELS])
b_dom_hi = np.array([loo_classic["Domainome"][m][2] for m in CLASSIC_MODELS])
b_pro    = np.array([loo_classic["ProTherm"][m][0] for m in CLASSIC_MODELS])
b_pro_lo = np.array([loo_classic["ProTherm"][m][1] for m in CLASSIC_MODELS])
b_pro_hi = np.array([loo_classic["ProTherm"][m][2] for m in CLASSIC_MODELS])

# 3. Panel c: Modern MSA-free LOO M0'-M5' (final_checks/120_step3_loo_buried.json, trackB)
with open(os.path.join(RES_DIR, "final_checks", "120_step3_loo_buried.json")) as f:
    step3 = json.load(f)

trackB = step3["trackB"]
MODERN_LABELS = ["M0'\nnone", "M1'\nRSA", "M2'\n+ESM", "M3'\n+MPNN", "M4'\n+RMSF", "M5'\n+slope"]


def extract_trackB(pool, backbone):
    rows = [r for r in trackB if r["pool"] == pool and r["backbone"] == backbone]
    val = np.array([r["loo_auroc_weighted"] for r in rows])
    lo  = np.array([r["ci_lo"] for r in rows])
    hi  = np.array([r["ci_hi"] for r in rows])
    return val, lo, hi


c_dom35,  c_dom35_lo,  c_dom35_hi  = extract_trackB("Domainome", "esm35")
c_dom650, c_dom650_lo, c_dom650_hi = extract_trackB("Domainome", "esm650")
c_pro35,  c_pro35_lo,  c_pro35_hi  = extract_trackB("ProTherm",  "esm35")
c_pro650, c_pro650_lo, c_pro650_hi = extract_trackB("ProTherm",  "esm650")

# ------------------------------------------------------------------------------
# Style configuration (NC v4.0: Liberation Sans, pdf.fonttype=42, >=7.0 pt, Okabe-Ito)
# ------------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans"],
    "font.size": 7.2,
    "axes.labelsize": 7.6,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.7,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

# Okabe-Ito palette
OI_BLUE = "#0072B2"   # Domainome (in-cell)
OI_VERM = "#D55E00"   # ProTherm (in-vitro)
C_GRID  = "#E2E8F0"
C_SHADE = "#F1F5F9"
C_SLATE = "#64748B"

MM_TO_IN = 1.0 / 25.4
FIG_W_IN = 180.0 * MM_TO_IN  # 7.0866 in
FIG_H_IN = 78.0 * MM_TO_IN   # 3.0709 in

fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=300, facecolor="#FFFFFF")
gs = GridSpec(
    1, 3, figure=fig,
    width_ratios=[0.94, 0.96, 1.38],
    left=0.114, right=0.990, top=0.775, bottom=0.195, wspace=0.36,
)

# ==============================================================================
# PANEL a: Cross-pool paired dumbbell (Domainome vs ProTherm)
# ==============================================================================
ax_a = fig.add_subplot(gs[0, 0])
y_pos = np.arange(len(feat_labels))[::-1]  # Top = RSA, Bottom = t-stat

ax_a.grid(axis="x", color=C_GRID, lw=0.5, zorder=0)
ax_a.axvline(0.50, color="#94A3B8", ls="--", lw=0.75, zorder=1)

# Subtle horizontal shading behind MD dynamic rows so static vs MD pops at a glance
for idx, k in enumerate(feat_keys):
    if k in MD_FEATS:
        ax_a.axhspan(y_pos[idx] - 0.38, y_pos[idx] + 0.38, color="#F8FAFC", zorder=0)

for i in range(len(feat_labels)):
    y = y_pos[i]
    # Faint 95% CI horizontal whiskers (slightly offset vertically by +-0.14 so they never tangle)
    ax_a.plot([dom_lo[i], dom_hi[i]], [y + 0.14, y + 0.14],
              color=OI_BLUE, alpha=0.35, lw=1.1, solid_capstyle="round", zorder=2)
    ax_a.plot([pro_lo[i], pro_hi[i]], [y - 0.14, y - 0.14],
              color=OI_VERM, alpha=0.35, lw=1.1, solid_capstyle="round", zorder=2)
    # Crisp dumbbell connector between ProTherm and Domainome point estimates
    ax_a.plot([pro_val[i], dom_val[i]], [y, y],
              color="#94A3B8", lw=1.25, zorder=3)

# Plot points (Domainome filled blue circle, ProTherm open vermilion circle)
ax_a.scatter(dom_val, y_pos, s=28, facecolor=OI_BLUE, edgecolor=OI_BLUE,
             linewidth=0.8, zorder=5)
ax_a.scatter(pro_val, y_pos, s=28, facecolor="#FFFFFF", edgecolor=OI_VERM,
             linewidth=1.35, zorder=6)

# Place 'Chance' in the wide empty upper-left space along the 0.50 line (zero collision)
ax_a.text(0.515, 5.45, "Chance\n(0.50)", fontsize=7.0, color=C_SLATE,
          ha="left", va="center", style="italic", linespacing=1.1)

ax_a.set_yticks(y_pos)
ax_a.set_yticklabels(feat_labels, fontsize=7.0)
for tick_lbl, k in zip(ax_a.get_yticklabels(), feat_keys):
    if k in ("rsa", "rmsf320", "slope", "t_rank"):
        tick_lbl.set_fontweight("bold")

ax_a.set_xlim(0.37, 0.94)
ax_a.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
ax_a.set_ylim(-0.62, len(feat_labels) - 0.38)
ax_a.set_xlabel("Site-ranking AUROC (95% CI)", labelpad=4)
ax_a.set_title("Cross-pool comparison", fontweight="bold", loc="left", pad=6)
ax_a.text(-0.36, 1.07, "a", transform=ax_a.transAxes,
          fontsize=10.5, fontweight="bold", va="bottom", ha="left")
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# ==============================================================================
# PANEL b: Classic Nested LOO Ridge (M1-M5, zoomed ylim)
# ==============================================================================
ax_b = fig.add_subplot(gs[0, 1])
xb = np.arange(len(CLASSIC_MODELS))

ax_b.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
# Gray-shaded MD saturation plateau (M4-M5)
ax_b.axvspan(2.52, 4.48, color=C_SHADE, zorder=0)
ax_b.axvline(2.52, color="#CBD5E1", ls=":", lw=0.9, zorder=1)

# 95% CI ribbons
ax_b.fill_between(xb, b_dom_lo, b_dom_hi, color=OI_BLUE, alpha=0.16, lw=0, zorder=2)
ax_b.fill_between(xb, b_pro_lo, b_pro_hi, color=OI_VERM, alpha=0.14, lw=0, zorder=2)

# Curves
ax_b.plot(xb, b_dom, "-", color=OI_BLUE, lw=1.6, zorder=4)
ax_b.scatter(xb, b_dom, s=26, facecolor=OI_BLUE, edgecolor=OI_BLUE, lw=0.8, zorder=5)

ax_b.plot(xb, b_pro, "-", color=OI_VERM, lw=1.5, zorder=4)
ax_b.scatter(xb, b_pro, s=26, facecolor="#FFFFFF", edgecolor=OI_VERM, lw=1.35, zorder=5)

# Key value callouts (strictly >= 7.0 pt, zero overlap)
ax_b.text(0.08, b_dom[0] + 0.015, fmt3(b_dom[0]), fontsize=7.0, color=OI_BLUE,
          ha="center", va="bottom", fontweight="bold")
ax_b.text(2.00, b_dom[2] + 0.016, fmt3(b_dom[2]), fontsize=7.0, color=OI_BLUE,
          ha="center", va="bottom", fontweight="bold")
ax_b.text(4.00, b_dom[4] + 0.016, fmt3(b_dom[4]), fontsize=7.0, color=OI_BLUE,
          ha="center", va="bottom", fontweight="bold")

ax_b.text(0.08, b_pro[0] - 0.016, fmt3(b_pro[0]), fontsize=7.0, color=OI_VERM,
          ha="center", va="top", fontweight="bold")
ax_b.text(2.00, b_pro[2] - 0.016, fmt3(b_pro[2]), fontsize=7.0, color=OI_VERM,
          ha="center", va="top")
ax_b.text(4.00, b_pro[4] - 0.016, fmt3(b_pro[4]), fontsize=7.0, color=OI_VERM,
          ha="center", va="top", fontweight="bold")

# Plateau & chance annotations inside generous open bands
ax_b.text(3.50, 0.842, "Global ranking\nsaturates at M3", fontsize=7.0, color="#475569",
          ha="center", va="center", style="italic", linespacing=1.15)
ax_b.text(0.03, 0.04, "M0 (chance) = 0.50", transform=ax_b.transAxes,
          fontsize=7.0, color=C_SLATE, ha="left", va="bottom")

ax_b.set_xticks(xb)
ax_b.set_xticklabels(CLASSIC_LABELS, fontsize=6.0)
ax_b.set_xlim(-0.46, 4.48)
ax_b.set_ylim(0.70, 0.945)
ax_b.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90])
ax_b.set_ylabel("LOO AUROC", labelpad=3)
ax_b.set_title("Alignment nested LOO", fontweight="bold", loc="left", pad=6)
ax_b.text(0.98, 0.10, "ProTherm 21p, 372s", transform=ax_b.transAxes,
          fontsize=6.4, color=C_SLATE, ha="right", va="bottom")
ax_b.text(-0.24, 1.07, "b", transform=ax_b.transAxes,
          fontsize=10.5, fontweight="bold", va="bottom", ha="left")
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

# ==============================================================================
# PANEL c: Modern MSA-free LOO Ridge (M0'-M5', ESM-2 35M vs 650M)
# ==============================================================================
ax_c = fig.add_subplot(gs[0, 2])
xc = np.arange(len(MODERN_LABELS))

ax_c.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
ax_c.axhline(0.50, color="#94A3B8", ls="--", lw=0.75, zorder=1)
ax_c.axvspan(3.52, 5.48, color=C_SHADE, zorder=0)
ax_c.axvline(3.52, color="#CBD5E1", ls=":", lw=0.9, zorder=1)

# Subtle CI ribbons for primary 35M curves (skip M0' point where CI=0)
ax_c.fill_between(xc[1:], c_dom35_lo[1:], c_dom35_hi[1:],
                  color=OI_BLUE, alpha=0.13, lw=0, zorder=2)
ax_c.fill_between(xc[1:], c_pro35_lo[1:], c_pro35_hi[1:],
                  color=OI_VERM, alpha=0.11, lw=0, zorder=2)

# Domainome (top, blue): 35M solid + filled circle, 650M dashed + open triangle
ax_c.plot(xc, c_dom35, "-", color=OI_BLUE, lw=1.55, zorder=4)
ax_c.scatter(xc, c_dom35, s=22, facecolor=OI_BLUE, edgecolor=OI_BLUE, lw=0.7, zorder=5)
ax_c.plot(xc, c_dom650, "--", color=OI_BLUE, lw=1.25, zorder=4)
ax_c.scatter(xc, c_dom650, s=22, marker="^", facecolor="#FFFFFF", edgecolor=OI_BLUE, lw=1.15, zorder=5)

# ProTherm (bottom, vermilion): 35M solid + filled circle, 650M dashed + open triangle
ax_c.plot(xc, c_pro35, "-", color=OI_VERM, lw=1.55, zorder=4)
ax_c.scatter(xc, c_pro35, s=22, facecolor=OI_VERM, edgecolor=OI_VERM, lw=0.7, zorder=5)
ax_c.plot(xc, c_pro650, "--", color=OI_VERM, lw=1.25, zorder=4)
ax_c.scatter(xc, c_pro650, s=22, marker="^", facecolor="#FFFFFF", edgecolor=OI_VERM, lw=1.15, zorder=5)

# Highlight M3' (+MPNN) saturation values (35M / 650M)
ax_c.text(3.0, c_dom35[3] + 0.032, f"{fmt3(c_dom35[3])} / {fmt3(c_dom650[3])}",
          fontsize=7.0, color=OI_BLUE, ha="center", va="bottom", fontweight="bold")
ax_c.text(3.0, c_pro35[3] - 0.038, f"{fmt3(c_pro35[3])} / {fmt3(c_pro650[3])}",
          fontsize=7.0, color=OI_VERM, ha="center", va="top", fontweight="bold")

# MD null-gain callout in shaded zone below ProTherm
ax_c.text(4.50, 0.640, "MD Δ ≈ 0\n(95% CI\nspans 0)", fontsize=7.0, color="#475569",
          ha="center", va="center", style="italic", linespacing=1.15)

# Compact backbone legend inside empty lower-center space (below ProTherm curve)
h_35 = Line2D([], [], color="#334155", ls="-", lw=1.4, marker="o", ms=4.2, mfc="#334155")
h_650 = Line2D([], [], color="#334155", ls="--", lw=1.25, marker="^", ms=4.5, mfc="#FFFFFF", mec="#334155", mew=1.1)
ax_c.legend(
    handles=[h_35, h_650],
    labels=["ESM-2 35M", "ESM-2 650M"],
    loc="lower left",
    bbox_to_anchor=(0.14, 0.07),
    frameon=True,
    facecolor="#FFFFFF",
    edgecolor="#CBD5E1",
    framealpha=0.95,
    fontsize=7.0,
    handlelength=1.8,
    handletextpad=0.45,
    borderpad=0.32,
    labelspacing=0.25,
)

ax_c.set_xticks(xc)
ax_c.set_xticklabels(MODERN_LABELS, fontsize=6.0)
ax_c.tick_params(axis="x", pad=2.0)
ax_c.set_xlim(-0.46, 5.48)
ax_c.set_ylim(0.47, 0.99)
ax_c.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90])
ax_c.set_ylabel("LOO AUROC", labelpad=3)
ax_c.set_title("MSA-free nested LOO", fontweight="bold", loc="left", pad=6)
ax_c.text(-0.20, 1.07, "c", transform=ax_c.transAxes,
          fontsize=10.5, fontweight="bold", va="bottom", ha="left")
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)

# ==============================================================================
# Shared top legend (Pools across all 3 panels)
# ==============================================================================
h_dom = Line2D([], [], color=OI_BLUE, marker="o", linestyle="-", lw=1.5, ms=5.0,
               mfc=OI_BLUE, mec=OI_BLUE)
h_pro = Line2D([], [], color=OI_VERM, marker="o", linestyle="-", lw=1.5, ms=5.0,
               mfc="#FFFFFF", mec=OI_VERM, mew=1.35)
fig.legend(
    handles=[h_dom, h_pro],
    labels=[
        "Domainome in-cell (n = 661 sites, 18 proteins)",
        "ProTherm in-vitro |ΔΔG| ≥ 1.0 (n = 374 sites, 22 proteins)",
    ],
    loc="upper center",
    bbox_to_anchor=(0.54, 0.992),
    ncol=2,
    frameon=True,
    facecolor="#F8FAFC",
    edgecolor="#CBD5E1",
    framealpha=1.0,
    fontsize=7.2,
    columnspacing=1.4,
    handletextpad=0.5,
    borderpad=0.35,
)

# ------------------------------------------------------------------------------
# Save PDF (dual copies) + 300 DPI PNG preview
# ------------------------------------------------------------------------------
fig.savefig(OUT_PDF_1, dpi=300)
fig.savefig(OUT_PDF_2, dpi=300)
fig.savefig(OUT_PNG, dpi=300)
plt.close(fig)

print("SUCCESS:")
print("  PDF1:", OUT_PDF_1)
print("  PDF2:", OUT_PDF_2)
print("  PNG :", OUT_PNG)
