#!/usr/bin/env python3
"""Figure 10 (accuracy-cost ladder): compute regimes and Pareto frontier.

All AUROCs are oriented pooled AUROCs on the identical Domainome pre-registered
pool (18 proteins, 661 sites, 81 positives), scored as within-domain percentile
ranks.  Values and bootstrap intervals for the sequence, static and MD features
are read from results/bootstrap_ci.tsv (sample=prereg, scoring=rank); the two
LM surrogates are read from results/model_comparison.tsv and their intervals
from results/FIX_esm2.md (stored, paper-convention column); ESM-2 entropy and
its interval come from results/esm2_zeroshot.tsv.

Cost convention: MD = 7,500 ns at ~1 ns/day = 7,500 days = 6.48e8 s; LM surrogate
inference ~ 1 s; static features ~ 1 s; sequence ~ 1e-3 s.  RMSF@320 K (5 x 500 ns)
and the thermal slope (15 x 500 ns) are drawn at 1.44e6 s and 4.32e6 s, i.e. the
single mandated MD tier cost scaled by the number of 500-ns replicas.

Design (2026-12-01): teal is reserved for ESM-2; SeqDance and ESMDance use the
purple of Fig. 1c (#8B5E83); static structure features are blue/dark blue and
the two MD features are orange.  Three pale cost-regime bands and a dotted
Pareto step through the best feature at each tier frame the ladder.  Figure
width 6.5 in; PDF + 600 dpi PNG.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# Palette: purple matches Fig. 1c (PURPLE = "#8B5E83"); teal is ESM-2 only.
C_SEQ = "#B8860B"       # hydropathy: sequence tier
C_RSA = "#4E79A7"       # Fig. 1c steel blue
C_STATIC = "#1F3864"    # contacts / GNM: dark blue
C_TEAL = "#0F766E"      # ESM-2 only
C_PURPLE = "#8B5E83"    # SeqDance / ESMDance: Fig. 1c purple
C_ORANGE = "#C8571B"    # RMSF / thermal slope
C_MPNN = "#1E8449"      # 3D inverse folding
C_650 = "#EB984E"       # ESM-2 650M

W = 6.5
H = 3.55

boot = {}
for r in csv.DictReader(open("results/bootstrap_ci.tsv"), delimiter="\t"):
    if r["sample"] == "prereg" and r["scoring"] == "rank" and r["feature"] not in boot:
        boot[r["feature"]] = r


def bv(feat):
    r = boot[feat]
    return float(r["auroc"]), float(r["ci_lo"]), float(r["ci_hi"])


# ESM-2 entropy (zero-shot, frozen) and its stored bootstrap interval.
esm2 = next(r for r in csv.DictReader(open("results/esm2_zeroshot.tsv"), delimiter="\t")
            if r["score"] == "entropy")
esm2_v, esm2_lo, esm2_hi = (float(esm2[k]) for k in ("auroc", "ci_lo", "ci_hi"))
assert abs(esm2_v - 0.8016) < 1e-6

# name, tier, cost (s), display dex offset, auroc, ci_lo, ci_hi, marker, colour, tag
FEATURES = [
    ("Kyte–Doolittle", "sequence", 1e-3, 0.0, *bv("kd"), "s", C_SEQ, "kd"),
    ("RSA", "static", 1.0, -0.34, *bv("rsa"), "o", C_RSA, "rsa"),
    ("12 Å contacts", "static", 1.0, -0.17, *bv("n12"), "o", C_STATIC, "n12"),
    ("GNM MSF", "static", 1.0, 0.0, *bv("gnm"), "D", C_STATIC, "gnm"),
    ("SeqDance", "pLM", 1.0, 0.34, 0.6753, 0.602, 0.746, "^", C_PURPLE, "seqdance"),
    ("ESMDance", "pLM", 1.0, 0.17, 0.5958, 0.523, 0.671, "v", C_PURPLE, "esmdance"),
    ("ESM-2 entropy", "pLM", 1.0, 0.75, esm2_v, esm2_lo, esm2_hi, "P", C_TEAL, "esm2"),
    ("ProteinMPNN (bb)", "pLM", 1.29, 0.0, 0.8058, 0.769, 0.842, "D", C_MPNN, "mpnn"),
    ("ESM-2 650M", "pLM", 3.42, 0.55, 0.6884, 0.596, 0.762, "^", C_650, "esm650"),
    ("RMSF at 320 K", "MD", 1.44e6, 0.0, *bv("rmsf320"), "o", C_ORANGE, "rmsf320"),
    ("thermal slope", "MD", 4.32e6, 0.0, *bv("slope"), "s", C_ORANGE, "slope"),
]

CANON = {"Kyte–Doolittle": 0.736, "RSA": 0.863, "12 Å contacts": 0.832, "GNM MSF": 0.801,
         "RMSF at 320 K": 0.761, "thermal slope": 0.644, "SeqDance": 0.676,
         "ESMDance": 0.596, "ESM-2 entropy": 0.802,
         "ProteinMPNN (bb)": 0.806, "ESM-2 650M": 0.689}
# Hard guard: the nine raw plotted values must round to the manuscript numbers
# (largest raw-to-canonical gap is SeqDance 0.6753 vs 0.676, i.e. 0.0007).
for _name, _tier, _cost, _dex, _auroc, _lo, _hi, _mk, _col, _tag in FEATURES:
    assert abs(_auroc - CANON[_name]) < 0.001, (_name, _auroc, CANON[_name])

fig, ax = plt.subplots(figsize=(W, H))
fig.subplots_adjust(left=0.095, right=0.988, top=0.895, bottom=0.205)

XMIN, XMAX = 2.5e-4, 3.0e7
ax.set_xscale("log")
ax.set_xlim(XMIN, XMAX)
ax.set_ylim(0.47, 0.95)

# ---------------------------------------------------------------- cost regimes
BANDS = [
    (XMIN, 1e-2, "#FFF8E1", "Sequence\n(<10 ms)", 1.4e-3, "#8A6D1F"),
    (1e-1, 1e2, "#EAF2F8", "Static / pLM\n(~1 s)", 3.2, "#2F5D8A"),
    (5e5, XMAX, "#FDF0E6", "Explicit MD\n(GPU-weeks)", 4.0e6, "#9A4A1C"),
]
for x0, x1, face, label, xc, tcol in BANDS:
    ax.axvspan(x0, x1, color=face, lw=0, zorder=0)
    ax.text(xc, 0.940, label, ha="center", va="top", fontsize=6.2, color=tcol,
            linespacing=1.12, zorder=2)

# ---------------------------------------------------------------- Pareto frontier
# Best sequence feature (0.736 at 1 ms) -> best static/pLM feature (RSA 0.863 at
# ~0.46 s).  No MD feature improves on 0.863, so the frontier runs flat through
# the GPU-weeks regime: the dotted step is the accuracy ceiling vs cost.
RSA_X = 1.0 * 10 ** (-0.34)
step_kw = dict(ls=(0, (1.0, 1.4)), color=C_STATIC, lw=1.0, zorder=2, solid_capstyle="butt")
ax.plot([1e-3, RSA_X], [0.7359, 0.7359], **step_kw)
ax.plot([RSA_X, RSA_X], [0.7359, 0.8626], **step_kw)
ax.plot([RSA_X, XMAX], [0.8626, 0.8626], **step_kw)
ax.text(13, 0.869, "Pareto frontier (0.863 at ~1 s)", fontsize=5.8, style="italic",
        color=C_STATIC, ha="left", va="bottom", zorder=5)

# ---------------------------------------------------------------- chance + note
ax.axhline(0.5, ls=(0, (4, 2.5)), lw=0.7, color="0.42", zorder=1)
ax.text(1.4e4, 0.504, "chance (0.5)", fontsize=5.4, color="0.42", va="bottom")
ax.text(3.3e-4, 0.513,
        "identical Domainome positions\n18 proteins · 661 sites · 81 positives\n"
        "whiskers = 95% protein-level bootstrap",
        fontsize=5.3, color="0.36", va="bottom", ha="left", linespacing=1.22)

# ---------------------------------------------------------------- data points
placed = {}
for name, tier, cost, dex, auroc, lo, hi, mk, col, tag in FEATURES:
    x = cost * 10 ** dex
    placed[tag] = (x, auroc)
    ax.errorbar([x], [auroc], yerr=[[auroc - lo], [hi - auroc]], fmt=mk,
                color=col, ms=4.0, mec=col, mfc=col, capsize=1.9,
                elinewidth=0.7, capthick=0.7, zorder=4)

# ---------------------------------------------------------------- labels
def leader(x0, y0, x1, y1):
    ax.plot([x0, x1], [y0, y1], color="0.58", lw=0.45, zorder=3, solid_capstyle="butt")


def note(text, x, y, col, ha="left", va="center", weight="normal", size=6.0):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=col,
            fontweight=weight, zorder=6)


# sequence tier: label to the right of the point, inside/next to the pale band
x, y = placed["kd"]
note("Kyte–Doolittle\n%.3f" % CANON["Kyte–Doolittle"], 1.55e-3, 0.728, C_SEQ,
     ha="left", va="top", weight="bold")

# static tier: labels to the left of the ~1 s cluster
for tag, name in (("rsa", "RSA"), ("n12", "12 Å contacts")):
    x, y = placed[tag]
    note(f"{name} {CANON[name]:.3f}", 0.086, y, C_RSA if tag == "rsa" else C_STATIC,
         ha="right", va="center", weight="bold")
    leader(0.098, y, x - 0.035 / 1.0, y)

# GNM sits below the 12 A lower whisker, with an elbow that rises to the point.
x, y = placed["gnm"]
gy = 0.770
note(f"GNM MSF {CANON['GNM MSF']:.3f}", 0.086, gy, C_STATIC,
     ha="right", va="center", weight="bold")
leader(0.098, gy, 0.93, gy)
leader(0.93, gy, x - 0.03, y)

# pLM tier: ESM-2 label sits right of the cluster; the two surrogate labels are
# pushed to x = 30 so the ESM-2 650M lower whisker cannot cut through their text.
note("ESM-2 35M 0.802", 7.6, 0.8016, C_TEAL, ha="left", va="center", weight="bold")
leader(placed["esm2"][0] + 0.04 * placed["esm2"][0], 0.8016, 7.1, 0.8016)
ax.annotate("SeqDance 0.676", xy=(placed["seqdance"][0], 0.676), xytext=(30, 0.676),
            va="center", ha="left", fontsize=6.0, fontweight="bold", color=C_PURPLE,
            arrowprops=dict(arrowstyle="-", color="0.55", lw=0.7), zorder=6)
ax.annotate("ESMDance 0.596", xy=(placed["esmdance"][0], 0.596), xytext=(30, 0.596),
            va="center", ha="left", fontsize=6.0, fontweight="bold", color=C_PURPLE,
            arrowprops=dict(arrowstyle="-", color="0.55", lw=0.7), zorder=6)

ref_handles = [
    Line2D([0], [0], marker="D", color="w", markerfacecolor=C_MPNN,
           markersize=6, label="ProteinMPNN (bb): 0.806 (1.29 s)"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor=C_650,
           markersize=6, label="ESM-2 650M (FP32): 0.689 (3.42 s)"),
]
ax.legend(handles=ref_handles, title="Extended fast controls", title_fontsize=6.2,
          fontsize=6.0, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2,
          frameon=True, facecolor="white", edgecolor="0.8", framealpha=0.95)

# MD tier: both labels sit left of their points, above the double arrow
x, y = placed["rmsf320"]
note("320 K RMSF\n%.3f" % CANON["RMSF at 320 K"], 2.1e5, 0.786, C_ORANGE,
     ha="right", va="center", weight="bold")
leader(2.3e5, 0.786, x * 0.90, y)

x, y = placed["slope"]
note("thermal slope\n%.3f" % CANON["thermal slope"], 2.1e5, 0.612, C_ORANGE,
     ha="right", va="center", weight="bold")
leader(2.3e5, 0.612, x * 0.90, y)

# ---------------------------------------------------------------- compute arrow
from matplotlib.patches import FancyArrowPatch
arrow = FancyArrowPatch((1.0, 0.5195), (1.44e6, 0.5195), arrowstyle="<|-|>",
                        mutation_scale=5.0, lw=0.8, color="#475569",
                        shrinkA=0, shrinkB=0, zorder=3)
ax.add_patch(arrow)
ax.text(1.2e3, 0.5255, r"~$10^6\times$ compute cost", ha="center", va="bottom",
        fontsize=6.0, color="#475569")

# ---------------------------------------------------------------- axes
ax.set_xticks([1e-2, 1e0, 1e2, 1e4, 1e6])
ax.set_xticklabels(["$10^{-2}$", "$10^{0}$", "$10^{2}$", "$10^{4}$", "$10^{6}$"])
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax.tick_params(which="minor", length=2.0, width=0.5)
ax.set_ylabel("oriented pooled AUROC")
ax.set_xlabel("estimated compute cost (s, log scale)")
fig.text(0.5, 0.012,
         r"MD = 5–15 $\times$ $\leq$500 ns at $\approx$150 ns/day; "
         r"static/pLM inference $\approx$1 s; sequence $\approx$10$^{-3}$ s",
         ha="center", va="bottom", fontsize=5.2, color="0.35")

fig.savefig(os.path.join(OUT, "fig5_accuracy_cost_ladder.pdf"))
fig.savefig(os.path.join(OUT, "fig5_accuracy_cost_ladder.png"), dpi=600)
plt.close(fig)
print("wrote fig5_accuracy_cost_ladder.pdf/.png")
