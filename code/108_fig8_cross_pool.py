import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

out_dir = "figures"
os.makedirs(out_dir, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.0,
    "axes.labelsize": 7.4,
    "axes.titlesize": 8.2,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.8,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_DOM = "#0F4C81"
C_DOM_FILL = "#BFDBFE"
C_PRO = "#D97706"
C_RED = "#C0392B"
C_TEAL = "#0D9488"
C_GRID = "#E2E8F0"

# Double-column figure: width fixed at 6.5 in; height opened up from the old
# 78 mm strip so the 2D plane and the stacked confounder panels can breathe.
fig = plt.figure(figsize=(6.5, 3.35), dpi=300, facecolor="#FFFFFF")
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.25, 1.0, 0.95],
              left=0.075, right=0.985, top=0.815, bottom=0.135, wspace=0.51)

# ==============================================================================
# PANEL A: 2D Cross-Pool Plane (ProTherm in-vitro x Domainome in-cell)
# ==============================================================================
ax_a = fig.add_subplot(gs[0, 0])

feature_names = [
    "RSA",
    "12 Å contacts",
    "GNM MSF",
    "RMSF 320 K",
    "Kyte–Doolittle",
    "Thermal slope",
    "t statistic",
]
dom_val = np.array([0.863, 0.832, 0.801, 0.761, 0.736, 0.644, 0.510])
dom_lo  = np.array([0.838, 0.787, 0.749, 0.712, 0.684, 0.564, 0.427])
dom_hi  = np.array([0.890, 0.877, 0.857, 0.806, 0.787, 0.728, 0.592])

pro_val = np.array([0.736, 0.727, 0.712, 0.696, 0.681, 0.618, 0.459])
pro_lo  = np.array([0.662, 0.681, 0.657, 0.618, 0.603, 0.532, 0.393])
pro_hi  = np.array([0.781, 0.761, 0.751, 0.742, 0.732, 0.666, 0.512])

# Warm colours for the dynamic / encoding probes, blue for the static ones,
# mirroring the prototype's grouping without adding a legend for it.
pt_colors = [C_DOM, C_DOM, C_DOM, "#D9481F", "#C69214", C_PRO, C_RED]

ax_a.grid(color=C_GRID, lw=0.5, zorder=0)
# Light dashed identity guide and dotted chance lines at 0.50
ax_a.plot([0.30, 1.02], [0.30, 1.02], color="#9DB8D2", lw=0.9,
          ls=(0, (4.0, 3.0)), zorder=1)
ax_a.axhline(0.50, color="#94A3B8", ls=":", lw=0.8, zorder=1)
ax_a.axvline(0.50, color="#94A3B8", ls=":", lw=0.8, zorder=1)

for i in range(len(feature_names)):
    ax_a.errorbar(
        pro_val[i], dom_val[i],
        xerr=[[pro_val[i] - pro_lo[i]], [pro_hi[i] - pro_val[i]]],
        yerr=[[dom_val[i] - dom_lo[i]], [dom_hi[i] - dom_val[i]]],
        fmt="o", ms=4.3, mfc=pt_colors[i], mec=pt_colors[i],
        ecolor=pt_colors[i], elinewidth=0.95, capsize=2.1, capthick=0.75,
        zorder=4,
    )

# Arrows: encoding drop (t statistic -> thermal slope) and the in-cell lead
# (RMSF 320 K -> RSA). The blue arrow is bowed left so it clears the points
# that sit on the straight RMSF-RSA chord.
ax_a.annotate("", xy=(0.607, 0.635), xytext=(0.472, 0.523),
              arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.5,
                              shrinkA=0, shrinkB=0, mutation_scale=9,
                              zorder=3))
arr_lead = FancyArrowPatch(
    (0.700, 0.779), (0.729, 0.855),
    connectionstyle="arc3,rad=-0.50", arrowstyle="-|>",
    mutation_scale=7, lw=1.4, color="#2563EB", zorder=6,
)
arr_lead.set_path_effects([pe.withStroke(linewidth=2.4, foreground="#FFFFFF")])
ax_a.add_patch(arr_lead)

# Point labels, anchored just beyond each feature's own CI caps
ax_a.annotate("RSA", (pro_val[0], dom_val[0]), xytext=(0, 10.0),
              textcoords="offset points", fontsize=6.6, fontweight="bold",
              color="#0F172A", ha="center", va="bottom", zorder=9)
ax_a.annotate("12 Å contacts", (pro_val[1], dom_val[1]), xytext=(-10.5, 0),
              textcoords="offset points", fontsize=6.6, color="#0F172A",
              ha="right", va="center", zorder=9)
ax_a.annotate("GNM MSF", (pro_val[2], dom_val[2]), xytext=(-12.5, 0),
              textcoords="offset points", fontsize=6.6, color="#0F172A",
              ha="right", va="center", zorder=9)
ax_a.annotate("RMSF 320 K", (pro_val[3], dom_val[3]), xytext=(-16.5, 0),
              textcoords="offset points", fontsize=6.6, fontweight="bold",
              color="#0F172A", ha="right", va="center", zorder=9)
ax_a.annotate("Kyte–Doolittle", (pro_val[4], dom_val[4]), xytext=(-16.5, -4.5),
              textcoords="offset points", fontsize=6.6, color="#0F172A",
              ha="right", va="center", zorder=9)
ax_a.annotate("Thermal slope", (pro_val[5], dom_val[5]), xytext=(11.0, 0),
              textcoords="offset points", fontsize=6.6, fontweight="bold",
              color="#0F172A", ha="left", va="center", zorder=9)
ax_a.annotate("t statistic", (pro_val[6], dom_val[6]), xytext=(0, -26.0),
              textcoords="offset points", fontsize=6.6, fontweight="bold",
              color="#0F172A", ha="center", va="top", zorder=9)

# Arrow callouts. The in-cell lead sits below-right of the RSA / 12 Å points
# (white bbox keeps it clear of the identity guide and grid); the encoding
# drop sits in the pocket between the red arrow and the thermal-slope row.
ax_a.text(0.760, 0.756,
          "In-cell lead\n+0.102***\n(in-vitro ns,\np = 0.10)",
          fontsize=5.8, color=C_DOM, ha="left", va="top",
          linespacing=1.18, zorder=8,
          bbox=dict(boxstyle="round,pad=0.08", facecolor="#FFFFFF",
                    edgecolor="none", alpha=1.0))
ax_a.text(0.630, 0.617,
          "Encoding drop\nreplicates\n(+0.134* /\n+0.159***)",
          fontsize=5.8, color=C_RED, ha="left", va="top",
          linespacing=1.18, zorder=8)

ax_a.set_xlim(0.315, 1.00)
ax_a.set_ylim(0.38, 0.94)
ax_a.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
ax_a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax_a.set_xlabel("ProTherm in-vitro\n|ΔΔG| ≥ 1.0 AUROC")
ax_a.set_ylabel("Domainome in-cell AUROC")
ax_a.set_title("Cross-pool comparison", fontweight="bold", pad=6, loc="left")
ax_a.text(-0.20, 1.05, "a", transform=ax_a.transAxes, fontsize=10, fontweight="bold", va="bottom")
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# ==============================================================================
# PANEL B: Dual-Pool LOO Multivariable Saturation Ladder (M0 -> M5)
# ==============================================================================
ax_b = fig.add_subplot(gs[0, 1])

models = ["M0\nnone", "M1\nRSA", "M2\nCons.", "M3\nAA", "M4\nRMSF", "M5\nslope"]
xm = np.arange(len(models))

loo_dom    = np.array([0.500, 0.873, 0.885, 0.899, 0.898, 0.903])
loo_dom_lo = np.array([0.500, 0.848, 0.856, 0.871, 0.873, 0.875])
loo_dom_hi = np.array([0.500, 0.898, 0.912, 0.928, 0.925, 0.931])
loo_pro    = np.array([0.500, 0.782, 0.775, 0.779, 0.779, 0.777])
loo_pro_lo = np.array([0.500, 0.700, 0.692, 0.709, 0.700, 0.700])
loo_pro_hi = np.array([0.500, 0.821, 0.816, 0.813, 0.816, 0.813])

ax_b.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
ax_b.axhline(0.50, color="#94A3B8", ls="--", lw=0.75, zorder=1)

# Shaded MD saturation plateau (M4-M5)
ax_b.axvspan(3.55, 5.40, color="#F1F5F9", zorder=0)
ax_b.axvline(3.55, color="#CBD5E1", ls=":", lw=0.85, zorder=1)
ax_b.text(4.35, 0.560, "no gain from MD", fontsize=6.6, color="#475569",
          ha="center", va="bottom", style="italic")

ax_b.fill_between(xm[1:], loo_dom_lo[1:], loo_dom_hi[1:], color=C_DOM_FILL, alpha=0.55, zorder=2)
ax_b.plot(xm, loo_dom, "-o", color=C_DOM, lw=1.55, markersize=4.1, zorder=4)
ax_b.fill_between(xm[1:], loo_pro_lo[1:], loo_pro_hi[1:], color="#FDE68A", alpha=0.45, zorder=2)
ax_b.plot(xm, loo_pro, "-s", color=C_PRO, lw=1.45, markersize=3.8, zorder=4)

# Clean non-overlapping value labels
ax_b.text(1.0, 0.910, "0.873", fontsize=6.6, color=C_DOM, ha="center", fontweight="bold")
ax_b.text(3.0, 0.936, "0.899", fontsize=6.6, color=C_DOM, ha="center", fontweight="bold")
ax_b.text(5.0, 0.938, "0.903", fontsize=6.6, color=C_DOM, ha="center", fontweight="bold")

# 0.782 belongs to M1 (RSA): sit it under the M1 marker, inside the yellow band,
# not halfway toward M2 where it reads as the M2 value. Nudged just right of the
# M0->M1 blue segment and drawn on top so the line never crosses the digits.
ax_b.text(1.18, 0.745, "0.782", fontsize=6.6, color=C_PRO, ha="center", va="center",
          fontweight="bold", zorder=10,
          bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="none", alpha=1.0))
ax_b.text(3.00, 0.742, "0.779", fontsize=6.6, color=C_PRO, ha="center")
ax_b.text(5.00, 0.740, "0.777", fontsize=6.6, color=C_PRO, ha="center", fontweight="bold")

# Compact delta callout strictly inside axes bounds
ax_b.text(
    3.55, 0.845,
    "Δ = −0.001 (RMSF)\nΔ = +0.005 (slope)",
    fontsize=6.6, color=C_DOM, ha="center", va="center",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.6),
    zorder=5,
)
# Moved down-left into the empty space under the yellow band and kept clear of
# the panel-c axes.
ax_b.text(3.2, 0.620, "ProTherm slope\nLR p = 0.41 (21 proteins)", fontsize=6.4, color=C_PRO,
          ha="center", va="center", linespacing=1.15)

ax_b.set_xticks(xm)
ax_b.set_xticklabels(models, fontsize=5.5)
ax_b.set_xlim(-0.35, 5.45)
ax_b.set_ylim(0.47, 0.975)
ax_b.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
ax_b.set_ylabel("Leave-one-protein-out AUROC")
ax_b.set_title("Nested LOO models", fontweight="bold", pad=6, loc="left")
ax_b.text(-0.20, 1.05, "b", transform=ax_b.transAxes, fontsize=10, fontweight="bold", va="bottom")
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

# ==============================================================================
# PANEL C: Confounder Controls (c1: Assembly State; c2: Buried-Tercile MD Signal)
# ==============================================================================
gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[1.35, 0.85], hspace=0.60)

ax_c1 = fig.add_subplot(gs_c[0])
ax_c1.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
ax_c1.axhline(0, color="#64748B", lw=0.7, zorder=1)

x_grp = np.array([0, 1])
w = 0.30
dom_asm = np.array([0.093, 0.128])
dom_asm_lo = np.array([0.041, 0.044])
dom_asm_hi = np.array([0.143, 0.276])
pro_asm = np.array([0.031, 0.076])
pro_asm_lo = np.array([-0.005, -0.065])
pro_asm_hi = np.array([0.084, 0.243])

ax_c1.bar(x_grp - w/2, dom_asm, width=w, color=C_DOM, alpha=0.88, zorder=3)
ax_c1.errorbar(
    x_grp - w/2, dom_asm,
    yerr=[dom_asm - dom_asm_lo, dom_asm_hi - dom_asm],
    fmt="none", ecolor="#0F172A", elinewidth=0.9, capsize=2.0, capthick=0.75, zorder=4,
)
ax_c1.bar(x_grp + w/2, pro_asm, width=w, color=C_PRO, alpha=0.88, zorder=3)
ax_c1.errorbar(
    x_grp + w/2, pro_asm,
    yerr=[pro_asm - pro_asm_lo, pro_asm_hi - pro_asm],
    fmt="none", ecolor="#7C2D12", elinewidth=0.9, capsize=2.0, capthick=0.75, zorder=4,
)

# Four bar labels, each centred just above its own error cap.
# The two multi-chain caps differ by 0.033 AUROC, enough vertical clearance for
# the labels to sit at the same offset without touching each other. The orange
# monomeric label is raised to ci_hi + 0.015 AUROC to clear its own error cap,
# and the two multi-chain labels are nudged sideways so the taller blue cap and
# the orange cap do not crowd them.
for xpos, ypos, txt, col, dx_pt, dy_pt in [
    (0 - w/2, dom_asm_hi[0], "+0.093", C_DOM, 0.0, 1.2),
    (0 + w/2, pro_asm_hi[0] + 0.015, "+0.031", C_PRO, 0.0, 0.0),
    (1 - w/2, dom_asm_hi[1], "+0.128", C_DOM, -2.5, 1.2),
    (1 + w/2, pro_asm_hi[1], "+0.076", C_PRO, 2.5, 1.2),
]:
    ax_c1.annotate(txt, xy=(xpos, ypos), xytext=(dx_pt, dy_pt), textcoords="offset points",
                   fontsize=5.9, color=col, ha="center", va="bottom",
                   fontweight="bold", zorder=5)

ax_c1.set_xticks(x_grp)
ax_c1.set_xticklabels(["Monomeric\n79% / 77%", "Multi-chain\n21% / 23%"], fontsize=6.2)
ax_c1.set_xlim(-0.58, 1.58)
ax_c1.set_ylim(-0.08, 0.36)
ax_c1.set_yticks([0.0, 0.1, 0.2, 0.3])
ax_c1.set_ylabel("ΔAUROC\n(RSA − RMSF)", fontsize=6.8)
ax_c1.set_title("State control", fontweight="bold", pad=6, loc="left")
ax_c1.text(-0.24, 1.10, "c", transform=ax_c1.transAxes, fontsize=10, fontweight="bold", va="bottom")
ax_c1.spines["top"].set_visible(False)
ax_c1.spines["right"].set_visible(False)

ax_c2 = fig.add_subplot(gs_c[1])
ax_c2.grid(axis="x", color=C_GRID, lw=0.5, zorder=0)
ax_c2.axvline(0.50, color="#94A3B8", ls="--", lw=0.85, zorder=1)

ax_c2.barh([0], [0.627 - 0.50], left=0.50, height=0.44, color=C_TEAL, alpha=0.88, zorder=3)
ax_c2.plot([0.627], [0], "o", color="#0F766E", markersize=4.5, zorder=4)
ax_c2.text(0.635, 0.0, "0.627\n(p = 0.003)", fontsize=6.6, color="#0F766E",
           va="center", ha="left", fontweight="bold", linespacing=1.15)
ax_c2.text(0.515, -0.28, "chance", fontsize=6.6, color="#64748B", ha="left", va="top")

ax_c2.set_yticks([0])
ax_c2.set_yticklabels(["RMSF\n(buried)"], fontsize=6.8)
ax_c2.set_xlim(0.46, 0.82)
ax_c2.set_xticks([0.50, 0.60, 0.70, 0.80])
ax_c2.set_ylim(-0.62, 0.52)
ax_c2.set_xlabel("Within-tercile AUROC", fontsize=6.8)
ax_c2.set_title("Buried tercile", fontweight="bold", pad=4, loc="left", fontsize=7.5)
ax_c2.spines["top"].set_visible(False)
ax_c2.spines["right"].set_visible(False)

# Shared legend for the two pools used by panels b and c. Anchored over the
# b-c pair only so it never sits over panel a, which has its own feature-class
# colours.
h_dom = Line2D([], [], color=C_DOM, marker="o", linestyle="-",
               lw=1.55, markersize=4.1)
h_pro = Line2D([], [], color=C_PRO, marker="s", linestyle="-",
               lw=1.45, markersize=3.8)
fig.legend(
    handles=[h_dom, h_pro],
    labels=["Domainome (18 proteins, 661 sites)",
            "ProTherm |ΔΔG| ≥ 1.0 (22 proteins, 374 sites)"],
    loc="upper center",
    ncol=2,
    frameon=True,
    facecolor="#F8FAFC",
    edgecolor="#CBD5E1",
    framealpha=1.0,
    bbox_to_anchor=(0.68, 0.995),
    columnspacing=0.85,
    handletextpad=0.35,
    fontsize=6.3,
)

pdf_path = os.path.join(out_dir, "fig8_cross_pool_loo.pdf")
png_path = os.path.join(out_dir, "fig8_cross_pool_loo.png")
fig.savefig(pdf_path, dpi=600)
fig.savefig(png_path, dpi=600)
plt.close(fig)
print("Saved polished Fig 8:", pdf_path, png_path)
