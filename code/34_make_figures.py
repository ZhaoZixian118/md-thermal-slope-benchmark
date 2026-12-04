#!/usr/bin/env python3
"""Main figures for MeltSlope-Dyn. 144 mm wide (manuscript line width), Okabe-Ito palette, PDF + 300 dpi PNG."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
from scipy.stats import norm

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


# ---------------- Fig 1: reliability of slope vs RMSF ----------------
# Panel a-b use the full 5,398-domain library (Results R1); panel c uses the 157
# retained domains that carry labels (the analysis set).
lib = list(csv.DictReader(open("results/full_library_domains.tsv"), delimiter="\t"))
lib_s = np.array([float(r["icc_slope_3"]) for r in lib])
lib_r = np.array([float(r["icc_rmsf320"]) for r in lib])
lib_c = np.array([int(r["cath_class"]) for r in lib])
lib_n = np.array([int(r["n_res"]) for r in lib])

rows = list(csv.DictReader(open("figures/fig1_icc_source.csv"), delimiter="\t"))
icc_s = np.array([float(r["icc_slope"]) for r in rows])
icc_r = np.array([float(r["icc_rmsf320"]) for r in rows])

fig = plt.figure(figsize=(W, 76 * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1.9, 1.0, 1.0], wspace=0.56)

# (a) full-library distributions
ax = fig.add_subplot(gs[0])
parts = ax.violinplot([lib_s, lib_r], showextrema=False, widths=0.8)
for pc, c in zip(parts["bodies"], (OKABE["vermillion"], OKABE["blue"])):
    pc.set_facecolor(c); pc.set_alpha(0.30); pc.set_edgecolor(c)
for i, (v, c) in enumerate(((lib_s, OKABE["vermillion"]), (lib_r, OKABE["blue"]))):
    ax.scatter(np.random.default_rng(0).normal(i + 1, 0.045, len(v)), v, s=0.6, color=c,
               alpha=0.25, linewidths=0)
    ax.hlines(np.median(v), i + 0.72, i + 1.28, color=c, lw=1.6)
ax.axhline(0.8, ls=":", lw=0.8, color=OKABE["grey"])
ax.axhline(0, lw=0.5, color=OKABE["grey"])
ax.set_xticks([1, 2]); ax.set_xticklabels(["thermal slope\n(320–379 K)", "RMSF\n(320 K)"])
ax.set_ylabel("ICC of the 5-replicate mean")
ax.set_ylim(-0.95, 1.08)
ax.set_xlim(0.45, 3.00)
ax.text(2.98, 0.805, "ICC 0.8", ha="right", va="bottom", fontsize=5.2, color=OKABE["grey"])
ax.text(0.02, 0.97, "a", transform=ax.transAxes, fontweight="bold", va="top")

# (b) stratified median ICC at both spans: the length effect reverses
ax = fig.add_subplot(gs[1])
lib_s5 = np.array([float(r["icc_slope_5"]) for r in lib])
groups, labels = [], []
CNAME = {1: "mainly\nalpha", 2: "mainly\nbeta", 3: "alpha/beta"}
for c in (1, 2, 3):
    m = lib_c == c
    if m.sum() >= 20:
        groups.append((lib_s[m], lib_s5[m])); labels.append(CNAME[c])
q = np.percentile(lib_n, [25, 50, 75])
for lo, hi, lab in ((-1, q[0], f"short quartile\n(≤{q[0]:.0f} res)"),
                    (q[2], 1e9, f"long quartile\n(>{q[2]:.0f} res)")):
    m = (lib_n > lo) & (lib_n <= hi)
    groups.append((lib_s[m], lib_s5[m])); labels.append(lab)
ypos = np.arange(len(groups))[::-1]
for y, (v3, v5) in zip(ypos, groups):
    # both markers on the row centre line, so the paired connector is horizontal
    m3, m5 = np.median(v3), np.median(v5)
    ax.plot([m3, m5], [y, y], color=OKABE["grey"], lw=0.7, zorder=1)
    ax.scatter(m3, y, s=16, color=OKABE["vermillion"], zorder=3)
    ax.scatter(m5, y, s=16, facecolor="white", edgecolor=OKABE["blue"],
               linewidths=1.0, zorder=3)
ax.axhline(1.5, color="0.85", lw=0.5, zorder=0)   # fold classes above, length quartiles below
ax.axvline(0, lw=0.5, color=OKABE["grey"])
ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=5.6)
ax.set_xlabel("median slope ICC", fontsize=6.5)
ax.set_xlim(-0.25, 1.05); ax.set_ylim(-0.85, 4.85)
h3 = Line2D([], [], marker="o", ls="none", color=OKABE["vermillion"], ms=4.2)
h5 = Line2D([], [], marker="o", ls="none", mfc="white", mec=OKABE["blue"],
            mew=1.0, ms=4.2)
# legend above the panel, centred, so it is clear of the letter and the x = 0 line
ax.legend([h3, h5], ["320–379 K", "320–450 K"], loc="lower center",
          bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=4.8, frameon=False,
          handletextpad=0.25, labelspacing=0.2, columnspacing=0.8, borderaxespad=0)
ax.text(0.04, 0.97, "b", transform=ax.transAxes, fontweight="bold", va="top")

# (c) paired per-domain ICC, 157 labelled domains
ax = fig.add_subplot(gs[2])
ax.scatter(icc_r, icc_s, s=6, color=OKABE["green"], alpha=0.6, linewidths=0)
lim = (-0.75, 1.02)
ax.plot(lim, lim, ls="--", lw=0.7, color=OKABE["grey"])
ax.set_xlim(*lim); ax.set_ylim(*lim)
ax.set_xticks([0, 0.5, 1.0])
ax.set_yticks([-0.5, 0, 0.5, 1.0])
ax.set_xlabel("ICC, RMSF at 320 K", fontsize=6.5)
ax.set_ylabel("ICC, thermal slope", fontsize=6.5)
ax.text(0.04, 0.97, "c", transform=ax.transAxes, fontweight="bold", va="top")
ax.text(0.98, 0.035, f"n = {len(rows)}", transform=ax.transAxes, ha="right",
        va="bottom", fontsize=5.6)

fig.tight_layout()
fig.subplots_adjust(bottom=0.23)
fig.text(0.01, 0.070, f"ICC < 0: {int((lib_s < 0).sum()):,} of {len(lib):,} domains (thermal slope)",
         fontsize=5.4, color=OKABE["vermillion"], va="bottom")
fig.text(0.01, 0.020, f"ICC < 0: {int((lib_r < 0).sum())} of {len(lib):,} domains (RMSF at 320 K)",
         fontsize=5.4, color=OKABE["blue"], va="bottom")
save(fig, "fig1_reliability")

# ---------------- Fig 2: encoding decides the conclusion ----------------
sv = list(csv.DictReader(open("figures/fig2_slope_vs_rmsf_source.csv")))
oos = list(csv.DictReader(open("results/out_of_sample_formula.tsv"), delimiter="\t"))
enc = list(csv.DictReader(open("results/alternative_encodings.tsv"), delimiter="\t"))

fig = plt.figure(figsize=(W, 70 * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 0.95, 1.05], wspace=0.52)

ax = fig.add_subplot(gs[0])
ORDER = ["rmsf320", "slope_abs", "slope_shrunk", "resid", "slope_log", "t_rank", "t_mod"]
NICE = {"rmsf320": "RMSF at 320 K (baseline)", "slope_abs": "slope (OLS)", "resid": "slope $\\perp$ RMSF",
        "slope_shrunk": "slope (shrunken)", "slope_log": "$\\partial$ln(RMSF)/$\\partial$T",
        "t_rank": "t statistic", "t_mod": "moderated t"}
pre = {r["encoding"]: float(r["pooled_auroc"]) for r in enc if r["sample"] == "pre_registered"}
allr = {r["encoding"]: float(r["pooled_auroc"]) for r in enc if r["sample"] == "all_residues"}
# Bootstrap 95% CI from bootstrap_ci.tsv, pre-registered sample, rank scoring.
# The shrunken encoding drawn here is the heteroscedastic empirical-Bayes variant
# (per-residue variances, code/_features.py), not the domain-constant shrinkage in
# results/alternative_encodings.tsv, which is a monotone affine map of the raw slope
# and therefore ranks identically by construction. Its AUROC and its own bootstrap
# CI come from results/eb_het_auroc.tsv.
boot = list(csv.DictReader(open("results/bootstrap_ci.tsv"), delimiter="\t"))
ci = {r["feature"]: (float(r["ci_lo"]), float(r["ci_hi"]))
      for r in boot if r["sample"] == "prereg" and r["scoring"] == "rank"}
eb = list(csv.DictReader(open("results/eb_het_auroc.tsv"), delimiter="\t"))
CI_MAP = {"rmsf320": "rmsf320", "slope_abs": "slope", "resid": "resid",
          "slope_shrunk": "eb_het", "slope_log": "rel", "t_rank": "t_rank",
          "t_mod": "t_mod"}
for r in eb:
    if r["feature"] != "eb_het":
        continue
    if r["sample"] == "prereg":
        pre["slope_shrunk"] = float(r["pooled_auroc"])
        ci["eb_het"] = (float(r["ci_lo"]), float(r["ci_hi"]))
    else:
        allr["slope_shrunk"] = float(r["pooled_auroc"])
# Empirical-Bayes moderated t (constant prior), from the final check table:
# Domainome|prereg 0.6497 (95% CI 0.5598-0.7392), Domainome|all 0.6209.
mod = list(csv.DictReader(open("results/final_checks/moderated_t.tsv"), delimiter="\t"))
for r in mod:
    if r["score"] != "t_mod_const":
        continue
    if r["pool"] == "Domainome|prereg":
        pre["t_mod"] = float(r["auroc"])
        ci["t_mod"] = (float(r["ci_lo"]), float(r["ci_hi"]))
    elif r["pool"] == "Domainome|all":
        allr["t_mod"] = float(r["auroc"])
# Hard guards: the shrunken bar is 0.646 (pre-registered) / 0.634 (all residues),
# not the 0.761 RMSF baseline.  If a future edit swaps or rescales it, fail loudly.
assert abs(pre["slope_shrunk"] - 0.6456) < 0.002, pre["slope_shrunk"]
assert abs(allr["slope_shrunk"] - 0.6337) < 0.002, allr["slope_shrunk"]
assert abs(pre["t_mod"] - 0.6497) < 0.002, pre["t_mod"]
assert abs(allr["t_mod"] - 0.6209) < 0.002, allr["t_mod"]
assert pre["rmsf320"] > 0.75, pre["rmsf320"]
assert pre["slope_shrunk"] < 0.70, pre["slope_shrunk"]
y = np.arange(len(ORDER))[::-1]
xerr = np.array([[pre[e] - ci[CI_MAP[e]][0], ci[CI_MAP[e]][1] - pre[e]] for e in ORDER]).T
ax.barh(y + 0.19, [pre[e] - 0.5 for e in ORDER], left=0.5, height=0.36,
        color=[OKABE["blue"] if e == "rmsf320" else OKABE["vermillion"] for e in ORDER],
        xerr=xerr,
        error_kw=dict(ecolor="0.15", lw=0.7, capsize=1.5, capthick=0.7))
ax.barh(y - 0.19, [allr[e] - 0.5 for e in ORDER], left=0.5, height=0.36,
        color=[OKABE["blue"] if e == "rmsf320" else OKABE["vermillion"] for e in ORDER], alpha=0.45)
ax.axvline(0.5, color="k", lw=0.7)
ax.set_yticks(y); ax.set_yticklabels([NICE[e] for e in ORDER], fontsize=5.8)
ax.set_xlabel("pooled AUROC (95% CI)\n(direction-oriented; 0.5 = chance)", fontsize=6.8)
ax.set_xlim(0.40, 0.83)
ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
# neutral swatches: the bar colours encode the encoding, not the sample.
# Placed above the panel so the moderated-t CI cap cannot reach it.
ax.legend(handles=[Patch(facecolor="0.35", edgecolor="none", label="pre-specified"),
                   Patch(facecolor="0.75", edgecolor="none", label="all residues")],
          frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01),
          ncol=2, fontsize=5.0, handletextpad=0.3, columnspacing=1.0,
          borderaxespad=0)
ax.text(0.02, 0.98, "a", transform=ax.transAxes, fontweight="bold", va="top")

ax = fig.add_subplot(gs[1])
for span, col, mk in (("320-379", OKABE["vermillion"], "o"), ("320-450", OKABE["green"], "s")):
    d = [r for r in sv if r["slope_span"] == span]
    x = [int(r["temperature"]) for r in d]
    med = [float(r["median_spearman"]) for r in d]
    lo = [float(r["q25"]) for r in d]; hi = [float(r["q75"]) for r in d]
    ax.plot(x, med, marker=mk, ms=3, lw=1.0, color=col,
            label=f"slope {span.replace('-', '–')} K")
    ax.fill_between(x, lo, hi, color=col, alpha=0.15, linewidth=0)
ax.axhline(0, color=OKABE["grey"], lw=0.6, ls=":")
ax.set_xlabel("temperature of the RMSF\ncompared against (K)", fontsize=6.8)
ax.set_ylabel("median within-domain Spearman", fontsize=6.8)
ax.set_ylim(-0.4, 1.0)
ax.legend(frameon=False, loc="lower right", fontsize=5.6)
ax.set_xticks([320, 348, 379, 413, 450])
ax.text(0.02, 0.98, "b", transform=ax.transAxes, fontweight="bold", va="top")

ax = fig.add_subplot(gs[2])
md = [float(r["obs_corr_delta_450_test"]) for r in oos]
pd_ = [float(r["pred_corr_delta_450"]) for r in oos]
ax.scatter(pd_, md, s=6, color=OKABE["purple"], alpha=0.55, linewidths=0)
ax.plot([-0.5, 1], [-0.5, 1], ls="--", lw=0.7, color=OKABE["grey"])
ax.set_xticks([-0.5, 0, 0.5, 1.0])
ax.set_yticks([-0.5, 0, 0.5, 1.0])
ax.set_xlabel("predicted corr($\\Delta$, RMSF 450 K)", fontsize=6.5)
ax.set_ylabel("observed (reps 4–5)", fontsize=6.5)
ax.set_ylim(-0.72, 1.05)
ax.text(0.03, 0.98, "c", transform=ax.transAxes, fontweight="bold", va="top")
# per-domain Pearson r between prediction and observation over the 185 domains
# in results/out_of_sample_formula.tsv (verified: 0.834)
ax.text(0.97, 0.02,
        "out-of-sample\n(reps 1–3 vs 4–5)\nper-domain r = 0.834\n(185 domains)\ndashed: identity (y=x)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=4.6, linespacing=0.98,
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.0))
fig.tight_layout()
fig.subplots_adjust(right=0.965)
save(fig, "fig3_encoding")

# ---------------- Fig 3: sampling budget ----------------
rel = list(csv.DictReader(open("results/reliability_scaling.tsv"), delimiter="\t"))
rep = list(csv.DictReader(open("results/reliability_retained_replicates.tsv"), delimiter="\t"))

fig, axes = plt.subplots(1, 2, figsize=(W, 62 * MM))
ax = axes[0]
k = np.array([int(r["k"]) for r in rep])
med = np.array([float(r["icc_median"]) for r in rep])
lo = np.array([float(r["icc_median"]) for r in rep]); hi = lo.copy()
inn = k <= 5  # same split as before
ax.plot(k[inn], med[inn], marker="o", ms=3.5, lw=1.1, color=OKABE["vermillion"], label="within 5 available replicates")
ax.plot(k[~inn], med[~inn], marker="o", ms=3, lw=1.0, ls="--", color=OKABE["vermillion"],
        mfc="white", label="Spearman–Brown extrapolation")
ax.fill_between(k[inn], lo[inn], hi[inn], color=OKABE["vermillion"], alpha=0.15, linewidth=0)
ax.axvline(5, ls=":", lw=0.8, color=OKABE["grey"])
ax.axhline(0.8, ls=":", lw=0.8, color=OKABE["grey"])
k26 = float(np.interp(0.8, med, k))
ax.plot([k26], [0.8], marker="*", ms=7, color=OKABE["blue"], zorder=4)
ax.annotate(f"ICC 0.8 reached at k ≈ {k26:.0f}", (k26, 0.8), xytext=(52, 0.52),
            textcoords="data", fontsize=5.6, ha="right", va="center", color=OKABE["blue"],
            arrowprops=dict(arrowstyle="-|>", lw=0.55, color=OKABE["blue"], shrinkA=2, shrinkB=2))
ax.text(5.35, 0.96, "mdCATH (5 reps)", fontsize=5.2, ha="left", va="top", color=OKABE["grey"])
ax.text(1.02, 0.82, "ICC 0.8", fontsize=5.2, ha="left", va="bottom", color=OKABE["grey"])
ax.set_xscale("log"); ax.set_xlim(0.85, 55)
ax.set_xticks([1, 2, 3, 5, 10, 20, 30]); ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "30"])
ax.legend(frameon=False, loc="lower right", fontsize=5.3)
ax.set_xlabel("replicates averaged"); ax.set_ylabel("ICC of the per-residue slope")
ax.set_ylim(0.0, 1.05)
ax.text(0.02, 0.96, "a", transform=ax.transAxes, fontweight="bold", va="top")

# (b) slope AUROC against the number of averaged replicates (Table 16 data):
#     points m = 1..5 are means over all C(5,m) subsets on the 659 positions with
#     complete replicate coverage (results/replicate_subsampling_exact.tsv, the same
#     series as Table 16); the exact fit (A_inf 0.670, 95% CI 0.576-0.773) is drawn
#     through m = 5..25 to the infinity point.
ax = axes[1]
Q = {(r["block"], r["quantity"]): r
     for r in csv.DictReader(open("results/replicate_subsampling_exact.tsv"), delimiter="\t")}
ms_a = [1, 2, 3, 4, 5]
a_curve = [float(Q[("points", f"m_{m}")]["value"]) for m in ms_a]   # 659-site series, same as Table 16
n_sites = 659   # positions with complete replicate coverage
n_prot = 18
A_inf = float(Q[("fit_exact", "A_inf")]["value"])                      # 0.669624
a_lo = float(Q[("bootstrap_exact", "A_inf_mean")]["ci_lo"])             # 0.575726
a_hi = float(Q[("bootstrap_exact", "A_inf_mean")]["ci_hi"])             # 0.772781
d_inf = float(Q[("fit_exact", "d_inf")]["value"])                       # 0.620663
c_fit = float(Q[("fit_exact", "c")]["value"])                           # 1.973743
rmsf_ref = float(Q[("observed", "rmsf320_auroc")]["value"])             # 0.760872
rasa_ref = None
for r in csv.DictReader(open("results/bootstrap_ci.tsv"), delimiter="\t"):
    if r["sample"] == "prereg" and r["scoring"] == "rank" and r["feature"] == "rsa":
        rasa_ref = float(r["auroc"])                                     # 0.8626
        break
assert rasa_ref is not None
ax.plot(ms_a, a_curve, "o-", color=OKABE["orange"], ms=3.4, lw=1.0, zorder=3)
# dashed extrapolation, interrupted at the cosmetic axis break (13.5-15.8)
for m_grid in (np.geomspace(5.0, 13.5, 70), np.geomspace(15.8, 25.0, 70)):
    ax.plot(m_grid, norm.cdf(d_inf / np.sqrt(2.0 * (1.0 + c_fit / m_grid))),
            ls="--", lw=0.9, color=OKABE["orange"], zorder=2)
ax.errorbar([25], [A_inf], yerr=[[A_inf - a_lo], [a_hi - A_inf]], fmt="o",
            color=OKABE["orange"], ms=3.4, capsize=1.8, elinewidth=0.7,
            capthick=0.7, zorder=3)
ESM2_ENTROPY = 0.802
TEAL = "#0D9488"
ax.axhline(rmsf_ref, ls=(0, (4, 2.5)), lw=0.7, color=OKABE["blue"], zorder=1)
ax.axhline(ESM2_ENTROPY, ls=(0, (4, 2.5)), lw=0.7, color=TEAL, zorder=1)
ax.axhline(rasa_ref, ls=(0, (4, 2.5)), lw=0.7, color=OKABE["green"], zorder=1)
ax.text(2.0, rmsf_ref + 0.004, "RMSF at 320 K 0.761", fontsize=5.0, color=OKABE["blue"], va="bottom")
ax.text(2.0, ESM2_ENTROPY + 0.004, "ESM-2 entropy 0.802", fontsize=5.0, color=TEAL, va="bottom")
ax.text(2.0, rasa_ref + 0.004, "RSA 0.863", fontsize=5.0, color=OKABE["green"], va="bottom")
ax.text(20, 0.700, "$A_\\infty$ = 0.670\n(0.576–0.773)", fontsize=5.0,
        color=OKABE["orange"], ha="right", va="center", linespacing=1.15)
ax.text(0.92, 0.548, f"points: mean over all subsets of m replicates\n({n_prot} proteins, {n_sites} sites)",
        fontsize=4.6, ha="left", va="bottom", linespacing=1.2)
ax.set_xscale("log"); ax.set_xlim(0.88, 40)
ax.set_xticks([1, 2, 3, 5, 10, 25])
ax.set_xticklabels(["1", "2", "3", "5", "10", "$\\infty$ (fit)"])
# keep log minor ticks only left of the break (no 20/30/40 marks on the right)
ax.xaxis.set_minor_locator(FixedLocator([0.9, 2, 3, 4, 5, 6, 7, 8, 9]))
# axis break between the measured replicates and the extrapolated infinity
for xb in (13.5, 15.8):
    ax.plot([xb * 0.88, xb * 1.12], [-0.02, 0.02],
            transform=ax.get_xaxis_transform(), color="black", lw=0.7,
            clip_on=False, zorder=5)
# mask the solid bottom spine between the two break marks; the white line sits
# below the black slashes (zorder 4 vs 5) and must be wide enough to span the
# whole broken interval (about 11.9-17.7 in data coordinates)
for xb in (13.5, 15.8):
    ax.plot([xb * 0.85, xb * 1.15], [0, 0], transform=ax.get_xaxis_transform(),
            color="white", lw=3.0, clip_on=False, zorder=4,
            solid_capstyle="butt")
ax.set_ylim(0.54, 0.90)
ax.set_yticks([0.6, 0.7, 0.8, 0.9])
ax.set_xlabel("replicates averaged, m")
ax.set_ylabel("slope AUROC (Domainome, oriented)")
ax.text(0.02, 0.96, "b", transform=ax.transAxes, fontweight="bold", va="top")
fig.tight_layout()
save(fig, "fig4_sampling_budget")

# ---------------- Fig 4: the bounded second observable (DSSP) ----------------
import subprocess
dssp = list(csv.DictReader(open("results/dssp_reference_fixed.tsv"), delimiter="\t"))  # per-domain ICCs, corrected reference state
d = [r for r in dssp if r.get("icc_d3_f0_5_B") and r.get("icc_rmsf_d3")]
occ = np.array([float(r["icc_d3_f0_5_B"]) for r in d])
rms = np.array([float(r["icc_rmsf_d3"]) for r in d])
occC = np.array([float(r["icc_d3_f0_5_C"]) if r.get("icc_d3_f0_5_C") not in (None, "", "nan") else np.nan for r in d])

fig, axes = plt.subplots(1, 2, figsize=(W, 66 * MM), gridspec_kw={"width_ratios": [1.0, 1.15]})

ax = axes[0]
diff = occ - rms
# the bootstrap CI of the MEDIAN comes from the frozen analysis, not the raw spread
ci = list(csv.DictReader(open("results/dssp_reference_paired.tsv"), delimiter="\t"))
prim = [r for r in ci if r["definition"] == "B" and r["window"] == "320-379" and r["reference"] == "f0_5"][0]
lo, hi, med = float(prim["boot_ci_lo"]), float(prim["boot_ci_hi"]), float(prim["median_delta"])
clip = 2.2
keep = diff[(diff >= -clip) & (diff <= clip)]
ax.hist(keep, bins=np.arange(-clip, clip + 0.2, 0.2), color=OKABE["green"], alpha=0.7,
        edgecolor="white", linewidth=0.4)
ax.axvline(0, lw=0.8, color=OKABE["grey"])
ax.axvline(med, lw=1.4, color=OKABE["vermillion"])
ax.text(med + 0.04, 0.96, f"median {med:+.3f}", transform=ax.get_xaxis_transform(),
        fontsize=5.0, color=OKABE["vermillion"], ha="left", va="top")
ax.set_xlim(-clip, clip)
ax.set_xlabel(r"ΔICC = ICC($\partial$(SS retention)/$\partial \mathrm{T}$) − ICC($\partial$RMSF/$\partial \mathrm{T}$)")
ax.set_ylabel("domains")
n_out = int((diff > clip).sum() + (diff < -clip).sum())
# the interval and the clipped count are given in the caption; only the small
# median label sits above the bars, in the empty top strip
ax.text(0.02, 0.98, "a", transform=ax.transAxes, fontweight="bold", va="top")

ax = axes[1]
h_all = ax.scatter(rms, occ, s=7, color=OKABE["green"], alpha=0.65, linewidths=0)
h_he = ax.scatter(rms, occC, s=6, facecolor="none", edgecolor=OKABE["purple"], linewidths=0.6, alpha=0.8)
lim = (-0.8, 1.02)
ax.plot(lim, lim, ls="--", lw=0.7, color=OKABE["grey"])
ax.axhline(0.8, ls=":", lw=0.8, color=OKABE["grey"], zorder=0.5)
ax.text(-0.35, 0.84, "ICC 0.8", fontsize=5.2, color=OKABE["grey"],
        ha="left", va="bottom")
ax.set_xlim(*lim); ax.set_ylim(-1.2, 1.02)
ax.set_xlabel(r"ICC, $\partial$RMSF/$\partial \mathrm{T}$ (320–379 K)", fontsize=6.8)
ax.set_ylabel(r"ICC, $\partial$(SS retention)/$\partial \mathrm{T}$", fontsize=6.8)
ax.legend([h_all, h_he], ["all residues", "H/E residues only"], loc="upper center",
          bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=5.4,
          handletextpad=0.25, columnspacing=1.2, borderaxespad=0)
ax.text(0.02, 0.98, "b", transform=ax.transAxes, fontweight="bold", va="top")

fig.tight_layout()
fig.subplots_adjust(bottom=0.24)
save(fig, "figS1_second_observable")

# ---------------- Fig 5: the span trade-off, two sides in one figure ----------
lib5 = list(csv.DictReader(open("results/full_library_domains.tsv"), delimiter="\t"))
n5 = np.array([int(r["n_res"]) for r in lib5])
icc3 = np.array([float(r["icc_slope_3"]) for r in lib5])
icc5 = np.array([float(r["icc_slope_5"]) for r in lib5])
c3h = np.array([float(r["corr_slope3_rmsf379"]) for r in lib5])
c3l = np.array([float(r["corr_slope3_rmsf320"]) for r in lib5])
c5h = np.array([float(r["corr_slope5_rmsf450"]) for r in lib5])
c5l = np.array([float(r["corr_slope5_rmsf320"]) for r in lib5])

fig, axes = plt.subplots(1, 3, figsize=(W, 70 * MM),
                         gridspec_kw={"width_ratios": [1.0, 1.15, 1.0], "wspace": 0.46})

# (a) benefit side: the length effect reverses with span
ax = axes[0]
q = np.percentile(n5, [25, 50, 75])
edges = [-1, q[0], q[1], q[2], 1e9]
labels = [f"≤ {q[0]:.0f}", f"{q[0]:.0f}–{q[1]:.0f}", f"{q[1]:.0f}–{q[2]:.0f}", f"> {q[2]:.0f}"]
m3, m5, iqr3, iqr5 = [], [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = (n5 > lo) & (n5 <= hi)
    m3.append(np.median(icc3[sel])); m5.append(np.median(icc5[sel]))
    iqr3.append(np.percentile(icc3[sel], [25, 75]))
    iqr5.append(np.percentile(icc5[sel], [25, 75]))
x = np.arange(len(labels))
ax.bar(x, m3, width=0.42, color=OKABE["vermillion"], alpha=0.75, label="320–379 K (59 K)")
ax.bar(x + 0.44, m5, width=0.42, color=OKABE["blue"], alpha=0.75, label="320–450 K (130 K)")
for xi, (lo3, hi3) in enumerate(zip([v[0] for v in iqr3], [v[1] for v in iqr3])):
    ax.plot([xi, xi], [lo3, hi3], color="black", lw=0.9, zorder=4)
    ax.plot([xi - 0.09, xi + 0.09], [lo3, lo3], color="black", lw=0.9, zorder=4)
    ax.plot([xi - 0.09, xi + 0.09], [hi3, hi3], color="black", lw=0.9, zorder=4)
for xi, (lo5, hi5) in enumerate(zip([v[0] for v in iqr5], [v[1] for v in iqr5])):
    xb = xi + 0.44
    ax.plot([xb, xb], [lo5, hi5], color="0.40", lw=0.75, zorder=4)
    ax.plot([xb - 0.08, xb + 0.08], [lo5, lo5], color="0.40", lw=0.75, zorder=4)
    ax.plot([xb - 0.08, xb + 0.08], [hi5, hi5], color="0.40", lw=0.75, zorder=4)
ax.axhline(0.8, ls=":", lw=0.8, color=OKABE["grey"])
ax.set_xticks(x + 0.22)
ax.set_xticklabels(labels, fontsize=6.5, rotation=40, ha="right", rotation_mode="anchor")
ax.set_xlabel("domain length (residues)")
ax.set_ylabel("median slope ICC")
ax.set_ylim(-0.68, 1.0)
ax.set_yticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(frameon=False, loc="lower right", fontsize=5.0)
ax.axhline(0, lw=0.5, color=OKABE["grey"])
ax.text(0.02, 0.98, "a", transform=ax.transAxes, fontweight="bold", va="top")

# (b) cost side: what the wider span actually measures
ax = axes[1]
data = [c3h, c3l, c5h, c5l]
pos = [0, 0.5, 2.0, 2.5]
cols = [OKABE["vermillion"], OKABE["vermillion"], OKABE["blue"], OKABE["blue"]]
parts = ax.violinplot(data, positions=pos, widths=0.34, showextrema=False)
for pc, c in zip(parts["bodies"], cols):
    pc.set_facecolor(c); pc.set_alpha(0.30); pc.set_edgecolor(c)
for p_, v, c in zip(pos, data, cols):
    ax.hlines(np.median(v), p_ - 0.14, p_ + 0.14, color=c, lw=1.6)
ax.axhline(0, lw=0.5, color=OKABE["grey"])
ax.set_xlim(-0.35, 2.85)
ax.set_xticks(pos)
ax.set_xticklabels(["379", "320", "450", "320"], fontsize=6.5)
ax.set_xlabel("RMSF temperature (K)", fontsize=6.8)
ax.set_ylabel("within-domain Spearman with the slope", fontsize=6.8, labelpad=0.5)
ax.tick_params(axis="y", pad=1.5)   # pull ticks/label toward (b), clear of (a)'s bars
ax.set_ylim(-0.75, 1.22)
# the first heading is nudged right of the panel letter, which occupies the
# upper-left corner; both sit above the violin tops and below the top spine.
ax.text(0.45, 1.05, "320–379 K", ha="center", va="center", fontsize=5.6,
        color=OKABE["vermillion"])
ax.text(2.25, 1.05, "320–450 K", ha="center", va="center", fontsize=5.6,
        color=OKABE["blue"])
# summary of the two span AUROCs, in the empty strip above the violins and
# between the two span headings (the old lower-middle box covered two tails)
ax.text(1.25, 1.14, "slope AUROC 0.645 → 0.528",
        ha="center", va="center", fontsize=4.8, color="0.25")
ax.text(0.02, 0.98, "b", transform=ax.transAxes, fontweight="bold", va="top")

# (c) reliability against validity: the path moves right and down
ax = axes[2]
icc_med = {r["span"]: float(r["icc_median"])
           for r in csv.DictReader(open("results/reliability_retained_spans.tsv"), delimiter="\t")}
# y values are the oriented pooled AUROCs reported in the manuscript (Table 10);
# results/span_auroc.tsv holds the 659-site equivalents 0.6452/0.6262/0.5280
SPANS = [("320-379", "320–379 K", 0.645, OKABE["vermillion"]),
         ("320-413", "320–413 K", 0.626, OKABE["purple"]),
         ("320-450", "320–450 K", 0.528, OKABE["blue"])]
xs_c = [icc_med[s] for s, _, _, _ in SPANS]
ys_c = [v for _, _, v, _ in SPANS]
for i, (s, lab, v, c) in enumerate(SPANS):
    ax.plot(xs_c[i], ys_c[i], "o", ms=4.2, color=c, zorder=4)
for i in range(2):
    ax.annotate("", xy=(xs_c[i + 1], ys_c[i + 1]), xytext=(xs_c[i], ys_c[i]),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.30",
                                shrinkA=3.5, shrinkB=3.5, mutation_scale=5))

# attenuation prediction: AUROC = Phi(d_true sqrt(ICC) / sqrt(2)), anchored so
# that ICC 0.948 (RMSF, 157 domains) gives AUROC 0.761
d_true = np.sqrt(2.0) * norm.ppf(0.761) / np.sqrt(0.948)
grid = np.linspace(0.30, 1.0, 300)
ax.plot(grid, norm.cdf(d_true * np.sqrt(grid) / np.sqrt(2.0)),
        ls=(0, (3, 2)), lw=0.9, color="0.35", zorder=1)
ax.text(0.32, 0.755, "attenuation prediction", fontsize=4.7, color="0.35",
        ha="left", va="bottom")
ax.text(0.98, 0.795, "320→450 K:\nICC ↑, AUROC ↓", fontsize=4.7,
        ha="right", va="top", linespacing=1.15)

ax.text(xs_c[0], ys_c[0] - 0.030, "320–379 K", ha="center", va="top",
        fontsize=5.2, color=OKABE["vermillion"])
ax.text(xs_c[1], ys_c[1] + 0.030, "320–413 K", ha="center", va="bottom",
        fontsize=5.2, color=OKABE["purple"])
ax.text(xs_c[2] + 0.022, ys_c[2] - 0.008, "320–450 K", ha="left", va="top",
        fontsize=5.2, color=OKABE["blue"])

ax.set_xlim(0.30, 1.02)
ax.set_ylim(0.46, 0.82)
ax.set_xticks([0.4, 0.6, 0.8, 1.0])
ax.set_yticks([0.5, 0.6, 0.7, 0.8])
ax.set_xlabel("median slope ICC", fontsize=6.5)
ax.set_ylabel("oriented pooled AUROC (Domainome)", fontsize=6.5)
ax.text(0.04, 0.98, "c", transform=ax.transAxes, fontweight="bold", va="top")

fig.tight_layout()
fig.subplots_adjust(wspace=0.46)   # tight_layout otherwise re-derives this gap
save(fig, "fig2_span_tradeoff")

print("done")
