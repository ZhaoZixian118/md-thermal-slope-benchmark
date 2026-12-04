#!/usr/bin/env python3
"""Candidate replacement for Figure 6 panel b: slope AUROC against the number of
averaged replicates. 144 mm wide, Okabe-Ito, PDF + 300 dpi PNG.

Points m = 1..5 are the means over all C(5,m) replicate subsets, read from
results/replicate_subsampling_exact.tsv (18 proteins, 659 sites).  The infinite-
replicate value is the exact-fit asymptote A_inf with its protein-level
bootstrap 95% CI, plotted at m = 25 and labelled "inf (fit)" as instructed.
Reference lines: RMSF@320 K (0.761) from the same table; static rASA (0.863)
from results/bootstrap_ci.tsv (pre-registered Domainome pool, rank scoring).
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OKABE = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
MM = 1 / 25.4
W = 144.0 * MM
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})
OUT = "figures"


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


Q = {}
for r in csv.DictReader(open("results/replicate_subsampling_exact.tsv"), delimiter="\t"):
    Q[(r["block"], r["quantity"])] = r

ms = [i for i in range(1, 6)]
a = [float(Q[("points", f"m_{i}")]["value"]) for i in ms]
A_inf = float(Q[("fit_exact", "A_inf")]["value"])
ci_lo = float(Q[("bootstrap_exact", "A_inf_mean")]["ci_lo"])
ci_hi = float(Q[("bootstrap_exact", "A_inf_mean")]["ci_hi"])
rmsf = float(Q[("observed", "rmsf320_auroc")]["value"])

rasa = None
for r in csv.DictReader(open("results/bootstrap_ci.tsv"), delimiter="\t"):
    if r["sample"] == "prereg" and r["scoring"] == "rank" and r["feature"] == "rsa":
        rasa = float(r["auroc"])
        break
assert rasa is not None

fig = plt.figure(figsize=(W, 68 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[3.1, 1.0], wspace=0.09)
ax = fig.add_subplot(gs[0])
axr = fig.add_subplot(gs[1], sharey=ax)
fig.subplots_adjust(left=0.115, right=0.975, top=0.965, bottom=0.20)

# data
ax.plot(ms, a, "-", color=OKABE["orange"], lw=0.9, zorder=3)
ax.plot(ms, a, "o", color=OKABE["orange"], ms=3.8, mec=OKABE["orange"], zorder=4)

# asymptote with bootstrap CI at m = 25 (display position for infinity)
axr.errorbar([25], [A_inf], yerr=[[A_inf - ci_lo], [ci_hi - A_inf]], fmt="o",
             color=OKABE["orange"], ms=3.8, capsize=1.8, elinewidth=0.7,
             capthick=0.7, zorder=4)

# reference lines
for a_ in (ax, axr):
    a_.axhline(rmsf, ls=(0, (4, 2.5)), lw=0.7, color=OKABE["blue"], zorder=1)
    a_.axhline(rasa, ls=(0, (4, 2.5)), lw=0.7, color=OKABE["green"], zorder=1)

ax.text(1.08, rmsf + 0.005, "RMSF@320 K 0.761", fontsize=5.3, color=OKABE["blue"], va="bottom")
ax.text(1.08, rasa + 0.005, "relative SASA 0.863", fontsize=5.3, color=OKABE["green"], va="bottom")

ax.text(1.0, a[0] - 0.010, "0.602", fontsize=5.1, color=OKABE["orange"], ha="center", va="top")
ax.text(5.0, a[-1] + 0.010, "0.644", fontsize=5.1, color=OKABE["orange"], ha="center", va="bottom")

axr.text(25.55, A_inf, "$A_\\infty$ = 0.670\n(0.576–0.773)", fontsize=5.0,
         color=OKABE["orange"], ha="left", va="center", linespacing=1.15)

ax.text(2.0, 0.548,
        "points: mean over all C(5,m) subsets (18 proteins, 659 sites)\n"
        "$\\infty$: exact-fit asymptote, plotted at m = 25",
        fontsize=5.0, ha="left", va="bottom", linespacing=1.25)

ax.set_xlim(0.55, 5.65)
ax.set_xticks(ms)
ax.set_ylim(0.54, 0.90)
ax.set_yticks([0.6, 0.7, 0.8, 0.9])
ax.set_ylabel("slope AUROC (Domainome, oriented)")
ax.set_xlabel("replicates averaged, m")

axr.set_xlim(24.0, 28.9)
axr.set_xticks([25])
axr.set_xticklabels(["$\\infty$ (fit)"])
axr.spines["left"].set_visible(False)
axr.tick_params(axis="y", left=False, labelleft=False)
ax.spines["right"].set_visible(False)

# break marks on the bottom spine
d = 0.016
kw = dict(color="k", clip_on=False, lw=0.6)
ax.plot((1 - d, 1 + d), (-d, +d), transform=ax.transAxes, **kw)
axr.plot((-d, +d), (-d, +d), transform=axr.transAxes, **kw)

save(fig, "fig5_auroc_vs_replicates")

# ---------------------------------------------------------------- source CSV
with open("figures/fig5_auroc_vs_replicates_source.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["series", "m_label", "m_plot", "auroc", "ci_lo", "ci_hi",
                "n_proteins", "n_sites", "source_file", "source_key", "note"])
    for i, v in zip(ms, a):
        w.writerow(["slope AUROC", str(i), i, f"{v:.6f}", "", "", 18, 659,
                    "results/replicate_subsampling_exact.tsv", f"points/m_{i}",
                    f"mean over all C(5,{i}) subsets"])
    w.writerow(["slope AUROC (asymptote)", "inf", 25, f"{A_inf:.6f}",
                f"{ci_lo:.6f}", f"{ci_hi:.6f}", 18, 659,
                "results/replicate_subsampling_exact.tsv", "fit_exact/A_inf",
                "exact-fit asymptote; CI from bootstrap_exact/A_inf_mean (protein-level "
                "bootstrap, B=2000); plotted at m=25 as the display position for infinity"])
    w.writerow(["reference RMSF@320 K", "", "", f"{rmsf:.6f}", "", "", 18, 659,
                "results/replicate_subsampling_exact.tsv", "observed/rmsf320_auroc",
                "dashed reference line; same 18 proteins / 659 sites"])
    w.writerow(["reference relative SASA", "", "", f"{rasa:.6f}", "", "", 18, 661,
                "results/bootstrap_ci.tsv", "prereg/rank/rsa",
                "dashed reference line; pre-registered Domainome pool (661 sites)"])
print("wrote fig5_auroc_vs_replicates_source.csv")
