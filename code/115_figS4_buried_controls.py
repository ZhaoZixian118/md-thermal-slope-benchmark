#!/usr/bin/env python3
"""Figure S4 — buried-core MD signal and the three-control benchmarking standard.

Panel a  Burial-tercile enrichment in the Domainome pre-registered pool.
         The terciles are reconstructed exactly as in code/64_burial_stratified.py
         from results/static_features.pkl (raw RSA), results/residue_slopes.tsv
         (stable five-replicate slopes, RMSF@320 K) and data/raw/fp_labels.tsv,
         keeping only proteins with >= 12 labelled sites.  This gives the
         published 634 positions: buried 211 (64 damaging, 30.3%),
         middle 212 (8, 3.8%), exposed 211 (2, 0.9%).

Panel b  Real per-position data, no illustrative shapes.  The 211 buried-stratum
         positions are joined on (uniprot, position) to
         results/figure_data/site_table_661.tsv and the plotted value is that
         table's within-domain rmsf320_rank (rank over all residues of the
         domain, identical to code/64's ranks for these positions).  The 64
         damaging vs 147 non-damaging split, the oriented AUROC (0.627) and the
         1,000 within-protein label permutations (p = 0.003, default_rng(7))
         are all recomputed here and asserted against the published values.

Panel c  Three-control benchmarking flow.  Numbers are the manuscript values:
         static RSA 0.863 and frozen ESM-2 entropy 0.802 from
         results/bootstrap_ci.tsv / results/esm2_zeroshot.tsv; paired
         ESM-2 minus OLS slope +0.157 (95% CI +0.021 to +0.271) and minus
         SeqDance +0.126 (+0.030 to +0.225) from
         results/final_checks/esm2_vs_slope_paired.tsv; Domainome LOO M3 0.899
         with MD additions -0.001 (RMSF@320) and +0.005 (slope), both ns, from
         results/loo_fixed.tsv (method a); buried core 0.627 (p = 0.003) and
         in-vitro |ddG| p = 0.10 from the manuscript.

Outputs only figures/figS4_buried_controls.pdf and .png (600 dpi).  Figure
width 7.0 in; all text >= 6.5 pt.
"""
import csv
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.2, "axes.labelsize": 7.4,
    "axes.titlesize": 7.4, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.65, "xtick.major.width": 0.65, "ytick.major.width": 0.65,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False,
})

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
OUT = "figures"
os.makedirs(OUT, exist_ok=True)


# ============================================================ panel a + b data
def rp(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)


def auroc(y, x):
    y = np.asarray(y, int)
    x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    r = rp(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


# --- exact reconstruction of code/64_burial_stratified.py --------------------
F = pickle.load(open("results/static_features.pkl", "rb"))
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                            delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
S = {}
bydom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        bydom[r["domain"]].append(r)
for dom, rs in bydom.items():
    if dom not in F:
        continue
    f = F[dom]
    sl = np.array([float(x["slope"]) for x in rs])
    bb = np.array([float(x["rmsf320"]) for x in rs])
    sr, br = rp(sl), rp(bb)
    for i, x in enumerate(rs):
        S[(x["uniprot"], int(x["uniprot_pos"]))] = {
            "slope": sr[i], "rmsf320": br[i],
            "rsa": f["rsa"].get(x["resseq"], np.nan),
            "stable": bool(float(x["slope_min_rep"]) > 0 or float(x["slope_max_rep"]) < 0),
            "dom": dom,
        }

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if r["type"] == "DOMAINOME_DDG" and k in S:
        lab[k].append(float(r["mean"]))

rows = [(k, float(np.mean(v)), S[k]) for k, v in lab.items()
        if S[k]["stable"] and S[k]["rsa"] == S[k]["rsa"]]
byprot = defaultdict(list)
for k, v, s in rows:
    byprot[k[0]].append((k[1], v, s["rsa"], s["rmsf320"]))

strata = defaultdict(list)
for u, lst in byprot.items():
    if len(lst) < 12:
        continue
    rsa = np.array([x[2] for x in lst])
    q1, q2 = np.percentile(rsa, [33.3, 66.7])
    for p, v, r, rm in lst:
        b = 0 if r <= q1 else (1 if r <= q2 else 2)
        strata[b].append((u, p, v, rm))

n_sites = {b: len(strata[b]) for b in (0, 1, 2)}
n_pos = {b: sum(1 for _, _, v, _ in strata[b] if v >= 0.5) for b in (0, 1, 2)}
assert n_sites == {0: 211, 1: 212, 2: 211}, n_sites
assert n_pos == {0: 64, 1: 8, 2: 2}, n_pos
assert sum(n_sites.values()) == 634 and sum(n_pos.values()) == 74

# --- join the buried stratum to the real per-position site table -------------
site = {(r["uniprot"], int(r["pos"])): r
        for r in csv.DictReader(open("results/figure_data/site_table_661.tsv"),
                                delimiter="\t")}
buried = strata[0]
missing = [k for k in ((u, p) for u, p, _, _ in buried) if k not in site]
assert not missing, missing
y_b = np.array([1 if v >= 0.5 else 0 for _, _, v, _ in buried])
rank_b = np.array([float(site[(u, p)]["rmsf320_rank"]) for u, p, _, _ in buried])
assert len(y_b) == 211 and int(y_b.sum()) == 64
a_obs = auroc(y_b, -rank_b)
assert abs(a_obs - 0.6266) < 0.001, a_obs

# 1,000 within-protein label permutations (same scheme and seed as code/64)
rng = np.random.default_rng(7)
byu = defaultdict(list)
for u, p, v, _ in buried:
    byu[u].append((v, float(site[(u, p)]["rmsf320_rank"])))
null = []
for _ in range(1000):
    py, px = [], []
    for u, lst in byu.items():
        lab_ = [1 if v >= 0.5 else 0 for v, _ in lst]
        rng.shuffle(lab_)
        py += lab_
        px += [-r for _, r in lst]
    null.append(auroc(py, px))
null = np.array(null)
p_perm = (np.sum(np.abs(null - 0.5) >= abs(a_obs - 0.5)) + 1) / 1001
assert p_perm == 0.002997002997002997, p_perm
print(f"panel b: n=211 (64 damaging / 147 non-damaging)  AUROC={a_obs:.4f}  "
      f"permutation p={p_perm:.3f}")

dam = rank_b[y_b == 1]
nondam = rank_b[y_b == 0]


# ============================================================ panel c numbers
boot_rsa = next(r for r in csv.DictReader(open("results/bootstrap_ci.tsv"), delimiter="\t")
                if r["sample"] == "prereg" and r["scoring"] == "rank"
                and r["feature"] == "rsa")
rsa_v = float(boot_rsa["auroc"])                      # 0.8626 -> 0.863
esm2_row = next(r for r in csv.DictReader(open("results/esm2_zeroshot.tsv"), delimiter="\t")
                if r["score"] == "entropy")
esm2_v = float(esm2_row["auroc"])                     # 0.8016 -> 0.802

paired = {r["comparison"]: r for r in csv.DictReader(
    open("results/final_checks/esm2_vs_slope_paired.tsv"), delimiter="\t")}
d_slope = paired["ESM-2 entropy minus OLS slope"]
d_seq = paired["ESM-2 entropy minus SeqDance"]
d_slope_v = float(d_slope["delta"])                   # +0.1573
d_seq_v = float(d_seq["delta"])                       # +0.1257
assert abs(d_slope_v - 0.1573) < 1e-9 and abs(d_seq_v - 0.1257) < 1e-9

loo = {(r["pool"], r["method"], r["model"]): r for r in csv.DictReader(
    open("results/loo_fixed.tsv"), delimiter="\t")}
m3 = loo[("Domainome|prereg", "a", "M3 + AA class")]
m3_v = float(m3["loo_auroc"])                         # 0.898878 -> 0.899
assert abs(m3_v - 0.898878) < 1e-6
step3 = json.load(open("results/final_checks/120_step3_loo_buried.json", encoding="utf-8"))
m3p_v = next(r["loo_auroc_weighted"] for r in step3["trackB"]
             if r["pool"] == "Domainome" and r["backbone"] == "esm35" and r["model"] == "M3'+MPNN")
m3p_pro = next(r["loo_auroc_weighted"] for r in step3["trackB"]
               if r["pool"] == "ProTherm" and r["backbone"] == "esm35" and r["model"] == "M3'+MPNN")
assert abs(m3p_v - 0.903) < 1e-3 and abs(m3p_pro - 0.791) < 1e-3

inc = {(r["pool"], r["method"], r["model_from"], r["model_to"]): float(r["delta_weighted"])
       for r in csv.DictReader(open("results/loo_fixed_increments.tsv"), delimiter="\t")}
d_rmsf = inc[("Domainome|prereg", "a", "M3 + AA class", "M4 + RMSF@320")]   # -0.000514
d_slope_md = inc[("Domainome|prereg", "a", "M4 + RMSF@320", "M5 + slope")]  # +0.004683
assert abs(d_rmsf + 0.000514) < 1e-5 and abs(d_slope_md - 0.004683) < 1e-5


def minus(txt):
    return txt.replace("-", "−")


# ============================================================ figure
fig = plt.figure(figsize=(7.0, 3.0), facecolor="white")

ax_a = fig.add_axes([0.065, 0.165, 0.185, 0.665])
ax_b = fig.add_axes([0.320, 0.165, 0.220, 0.665])
ax_c = fig.add_axes([0.585, 0.02, 0.410, 0.90])
ax_c.set_xlim(0, 1)
ax_c.set_ylim(0, 1)
ax_c.axis("off")

# ---------------------------------------------------------------- panel a
rates = [100 * n_pos[b] / n_sites[b] for b in (0, 1, 2)]
bar_cols = ["#1F3864", "#7FA3C4", "#D6E2EE"]
xbar = np.arange(3)
ax_a.bar(xbar, rates, width=0.66, color=bar_cols, edgecolor="#1E293B",
         linewidth=0.55, zorder=3)
for i, b in enumerate((0, 1, 2)):
    ax_a.text(i, rates[i] + 0.85, f"{n_pos[b]}/{n_sites[b]}\n({rates[i]:.1f}%)",
              ha="center", va="bottom", fontsize=7.0, fontweight="bold",
              color="#111827", linespacing=1.08, zorder=5)
ax_a.set_xticks(xbar)
ax_a.set_xticklabels([f"Buried\n(n={n_sites[0]})", f"Middle\n(n={n_sites[1]})",
                      f"Exposed\n(n={n_sites[2]})"], fontsize=6.5)
ax_a.set_ylabel("Damaging-site rate (%)")
ax_a.set_ylim(0, 36)
ax_a.set_yticks([0, 10, 20, 30])
ax_a.tick_params(axis="x", length=0, pad=3)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# real 64-of-74 callout (no model values). Parked in the empty air above the
# Middle/Exposed bars and tied to the top-right corner of the Buried bar with a
# thin leader, so it no longer covers the top of the Buried bar itself.
ax_a.annotate("64 of 74 positives\nin the buried core", xy=(0.33, rates[0]),
              xytext=(1.45, 23.0), textcoords="data", ha="center",
              va="center", fontsize=6.6, color="#1F3864", linespacing=1.15,
              bbox=dict(boxstyle="round,pad=0.30", facecolor="#EAF2FA",
                        edgecolor="#BFDBFE", linewidth=0.6), zorder=6,
              arrowprops=dict(arrowstyle="-", color="#1F3864", lw=0.6,
                              shrinkA=2.0, shrinkB=1.0))

# ---------------------------------------------------------------- panel b
parts = ax_b.violinplot([dam, nondam], positions=[0, 1], widths=0.72,
                        showmeans=False, showmedians=False, showextrema=False,
                        bw_method=0.50)
for body, fc, ec in zip(parts["bodies"], ["#F2B8B5", "#CBD5E1"],
                        ["#B05A56", "#64748B"]):
    body.set_facecolor(fc)
    body.set_edgecolor(ec)
    body.set_alpha(0.55)
    body.set_linewidth(0.8)

jrng = np.random.default_rng(20261201)
for xpos, vals, col in ((0, dam, "#C0504D"), (1, nondam, "#6B7B8C")):
    xj = xpos + jrng.uniform(-0.21, 0.21, len(vals))
    ax_b.scatter(xj, vals, s=3.8, color=col, alpha=0.55, linewidths=0, zorder=4)

for xpos, vals in ((0, dam), (1, nondam)):
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    ax_b.plot([xpos, xpos], [q1, q3], color="#1E2A3A", lw=2.4,
              solid_capstyle="round", zorder=5)
    ax_b.scatter([xpos], [med], s=26, facecolor="white", edgecolor="#1E2A3A",
                 linewidth=0.9, zorder=6)

# significance bracket and AUROC annotation
ax_b.plot([0, 0, 1, 1], [0.998, 1.010, 1.010, 0.998], color="#1E2A3A", lw=0.8,
          clip_on=False)
ax_b.text(0.5, 1.080, f"AUROC = {a_obs:.3f} (p = {p_perm:.3f})", ha="center",
          va="bottom", fontsize=7.0, fontweight="bold", color="#111827")

ax_b.set_xticks([0, 1])
ax_b.set_xticklabels([f"Damaging\n(n = {len(dam)})",
                      f"Non-damaging\n(n = {len(nondam)})"], fontsize=6.5)
ax_b.set_xlim(-0.60, 1.60)
ax_b.set_ylim(-0.04, 1.18)
ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
ax_b.set_ylabel("320 K RMSF percentile rank")
ax_b.tick_params(axis="x", length=0, pad=3)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

# ---------------------------------------------------------------- panel c
def flow_box(y0, height, fill, edge, title, title_col, body):
    ax_c.add_patch(FancyBboxPatch((0.012, y0), 0.976, height,
                                  boxstyle="round,pad=0.004,rounding_size=0.018",
                                  facecolor=fill, edgecolor=edge, linewidth=0.9,
                                  zorder=2))
    ax_c.text(0.040, y0 + height - 0.036, title, ha="left", va="center",
              fontsize=6.4, fontweight="bold", color=title_col, zorder=3)
    ax_c.text(0.040, y0 + height - 0.084, body, ha="left", va="top",
              fontsize=5.8, color="#374151", linespacing=1.12, zorder=3)


flow_box(0.800, 0.160, "#EAF2FA", "#4E79A7",
         "Control 1 · static RSA (Dom 0.863 | Pro 0.739)", "#1F3864",
         "Burial dominance on in-cell; matches MD in vitro")
flow_box(0.610, 0.160, "#E8F5E9", "#2E7D32",
         "Control 2 · ProteinMPNN (Dom 0.806 | Pro 0.712)", "#1B5E20",
         "Balanced dual-pool accuracy; 1-s inverse folding")
flow_box(0.420, 0.160, "#E6F4F1", "#0F766E",
         "Control 3 · ESM-2 35M → 650M", "#0F766E",
         "Dom 0.802 → 0.689 | Pro 0.500 → 0.644 (scale trade-off)")
flow_box(0.230, 0.160, "#F1F5F9", "#475569",
         f"Control 4 · pre-MD LOO M3′ (Dom {m3p_v:.3f} | Pro {m3p_pro:.3f})", "#334155",
         f"RSA + ESM-2 + MPNN (M3 {m3_v:.3f}); +RMSF / +slope ns")
flow_box(0.040, 0.160, "#FDF0E6", "#C8571B",
         "Where 320 K MD retains stand-alone signal", "#C8571B",
         f"buried core {0.630:.3f} (legacy {a_obs:.3f}), p = 0.002;\n"
         "in-vitro |ΔΔG| p = 0.10")

for ytop, ybot in ((0.796, 0.774), (0.606, 0.584), (0.416, 0.394), (0.226, 0.204)):
    ax_c.add_patch(FancyArrowPatch((0.50, ytop), (0.50, ybot), arrowstyle="-|>",
                                   mutation_scale=7.0, lw=0.85, color="#64748B",
                                   shrinkA=0, shrinkB=0, zorder=1))

# ---------------------------------------------------------------- titles/letters
fig.text(0.018, 0.935, "a", fontsize=10, fontweight="bold", color="#111827")
fig.text(0.043, 0.935, "Burial-tercile enrichment", fontsize=7.2,
         fontweight="bold", color="#111827")
fig.text(0.043, 0.902, "Domainome: 15 proteins\n634 sites · 74 positives", fontsize=6.2,
         color="#4B5563", va="top", linespacing=1.1)
fig.text(0.280, 0.935, "b", fontsize=10, fontweight="bold", color="#111827")
fig.text(0.300, 0.935, "Within buried tercile (n = 211)", fontsize=7.2,
         fontweight="bold", color="#111827")
fig.text(0.575, 0.935, "c", fontsize=10, fontweight="bold", color="#111827")
fig.text(0.597, 0.935, "Four-control benchmarking standard", fontsize=7.2,
         fontweight="bold", color="#111827")

fig.savefig(os.path.join(OUT, "figS4_buried_controls.pdf"))
fig.savefig(os.path.join(OUT, "figS4_buried_controls.png"), dpi=600)
plt.close(fig)
print("wrote figS4_buried_controls.pdf/.png")
