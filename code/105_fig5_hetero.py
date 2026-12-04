import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ==============================================================================
# AGENT BINDING HOOK: Set RESIDUE_CSV to your real 157-domain per-residue CSV with columns:
#   - slope_mean       (Å/K, positive slopes n=18,287 for Panel a)
#   - slope_sd         (Å/K, repeat-to-repeat SD across 5 replicates)
#   - rmsf320_rank     (within-domain percentile rank in [0, 1], n=18,285 for Panel c)
#   - sign_consistent  (0/1 or bool)
# When RESIDUE_CSV is None, Panels a and c render clearly marked layout previews
# matching the exact verified manuscript statistics (slope=0.74, R^2=0.60; medians 0.447 vs 0.597).
# Panel b uses 100% exact verified manuscript values directly.
# ==============================================================================
RESIDUE_CSV = "results/figure_data/residue_table.tsv"
SIGN_CSV = "results/figure_data/sign_filter_points.tsv"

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

C_NAVY = "#0F4C81"
C_NAVY_FILL = "#DBEAFE"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_RED = "#C0392B"
C_GRID = "#E2E8F0"

fig = plt.figure(figsize=(6.5, 72 / 25.4 * 6.5 / (180 / 25.4)), dpi=300, facecolor="#FFFFFF")
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.18, 0.92],
              left=0.060, right=0.985, top=0.865, bottom=0.17, wspace=0.70)

df = pd.read_csv(RESIDUE_CSV, sep="\t")
sub = df[(df["in_features"] == 1) & (df["slope_sd"] > 0) & (df["slope_mean"] != 0)]
log_slope = np.log10(np.abs(sub["slope_mean"].to_numpy()))
log_sd = np.log10(sub["slope_sd"].to_numpy())
n_het = len(log_slope)
fit_b, fit_a = np.polyfit(log_slope, log_sd, 1)
r2_het = np.corrcoef(log_slope, log_sd)[0, 1] ** 2

sig = pd.read_csv(SIGN_CSV, sep="\t")
ret_rank = sig.loc[sig["stable"].astype(bool), "rmsf320_rank"].to_numpy()
exc_rank = sig.loc[~sig["stable"].astype(bool), "rmsf320_rank"].to_numpy()
med_ret, med_exc = float(np.median(ret_rank)), float(np.median(exc_rank))
is_preview = False

# ==============================================================================
# PANEL A: Multiplicative Heteroscedasticity
# ==============================================================================
ax_a = fig.add_subplot(gs[0, 0])

ax_a.hexbin(log_slope, log_sd, gridsize=28, bins="log", cmap="YlOrBr",
            mincnt=1, linewidths=0.1, zorder=2)

edges = np.quantile(log_slope, np.linspace(0.02, 0.98, 11))
bx, by = [], []
for i in range(len(edges) - 1):
    m = (log_slope >= edges[i]) & (log_slope < edges[i + 1])
    if np.sum(m) > 20:
        bx.append(np.median(log_slope[m]))
        by.append(np.median(log_sd[m]))
ax_a.plot(bx, by, "o-", color="#0F172A", markersize=2.8, lw=1.1, zorder=4)

x_line = np.linspace(np.quantile(log_slope, 0.01), np.quantile(log_slope, 0.99), 50)
ax_a.plot(x_line, fit_a + fit_b * x_line, "--", color=C_RED, lw=1.4, zorder=5)

ax_a.text(
    0.04, 0.96,
    f"SD ∝ |slope|$^{{{fit_b:.2f}}}$   (R² = {r2_het:.2f})\nn = {n_het:,} residues\nAUROC 0.644 → 0.510",
    transform=ax_a.transAxes, fontsize=6.8, color="#0F172A",
    va="top", ha="left", linespacing=1.18,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.65, alpha=0.95),
    zorder=6,
)

if is_preview:
    ax_a.text(
        0.97, 0.04, "Preview — bind residue CSV",
        transform=ax_a.transAxes, fontsize=6.5, color="#64748B",
        va="bottom", ha="right", style="italic",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.5, alpha=0.92),
        zorder=6,
    )

ax_a.set_xlim(-3.55, -0.65)
ax_a.set_ylim(-3.15, -0.55)
ax_a.set_xticks([-3.0, -2.0, -1.0])
ax_a.set_yticks([-3.0, -2.0, -1.0])
ax_a.set_xlabel(r"$\log_{10}(|\mathrm{slope}|,\ \mathrm{\AA\ K^{-1}})$")
ax_a.set_ylabel(r"$\log_{10}(\mathrm{replicate\ SD})$")
ax_a.set_title("Multiplicative noise", fontweight="bold", pad=6, loc="left")
ax_a.text(-0.24, 1.05, "a", transform=ax_a.transAxes, fontsize=11.0, fontweight="bold", va="bottom")
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)

# ==============================================================================
# PANEL B: Alternative Physical Scalings vs. Single-Temperature RMSF (Exact Data)
# ==============================================================================
ax_b = fig.add_subplot(gs[0, 1])

scalings = [
    ("Harmonic\n(RMSF² ∝ T)",       0.683, "", C_TEAL),
    ("Inverse-variance\nweighted LS",           0.664, "", C_TEAL),
    ("Linear OLS\n(RMSF ∝ T)",                  0.644, "", C_AMBER),
    ("Arrhenius\n(ln RMSF² ∝ 1/T)", 0.476, "",          C_RED),
    ("Log-linear\n(ln RMSF ∝ T)",   0.473, "",          C_RED),
]
yb = np.arange(len(scalings))[::-1]

ax_b.axvspan(0.712, 0.806, color=C_NAVY_FILL, alpha=0.55, zorder=0)
ax_b.axvline(0.761, color=C_NAVY, ls="--", lw=1.15, zorder=2)
ax_b.axvline(0.500, color="#94A3B8", ls=":", lw=0.85, zorder=1)
ax_b.grid(axis="x", color=C_GRID, lw=0.5, zorder=0)

for i, (lbl, val, sub, col) in enumerate(scalings):
    yi = yb[i]
    ax_b.plot([0.50, val], [yi, yi], color=col, lw=2.2, alpha=0.85, zorder=3)
    ax_b.plot(val, yi, "o", color=col, markersize=4.8, zorder=4)
    ax_b.text(val, yi + 0.20, f"{val:.3f}", fontsize=7.0, color=col,
              va="bottom", ha="center", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.9))

# Clean horizontal double-headed gap arrow above Harmonic (y=4.42)
ax_b.annotate(
    "", xy=(0.761, 4.58), xytext=(0.683, 4.58),
    arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=0.85, shrinkA=0, shrinkB=0),
    zorder=5,
)
ax_b.text(0.722, 4.70, "Δ = −0.079*", fontsize=7.0, color=C_NAVY,
          ha="center", va="bottom", fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.92))

ax_b.text(0.772, 0.55, "RMSF 320 K\n0.761\n(95% CI)", fontsize=6.8, color=C_NAVY,
          va="center", ha="left", fontweight="bold", linespacing=1.15)
ax_b.text(0.508, -0.42, "chance", fontsize=6.5, color="#64748B", ha="left", va="bottom")

ax_b.set_yticks(yb)
ax_b.set_yticklabels([s[0] for s in scalings], fontsize=7.2)
ax_b.set_xlim(0.36, 0.90)
ax_b.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
ax_b.set_ylim(-0.62, 4.90)
ax_b.set_xlabel("Oriented Domainome AUROC")
ax_b.set_title("Alternative physical scalings", fontweight="bold", pad=6, loc="left")
ax_b.text(-0.34, 1.05, "b", transform=ax_b.transAxes, fontsize=11.0, fontweight="bold", va="bottom")
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

# ==============================================================================
# PANEL C: Sign-Filter Selection Bias (RMSF@320 K rank, n=18,285)
# ==============================================================================
ax_c = fig.add_subplot(gs[0, 2])

ax_c.grid(axis="y", color=C_GRID, lw=0.5, zorder=0)
parts = ax_c.violinplot([ret_rank, exc_rank], positions=[0, 1], widths=0.56,
                        showmeans=False, showmedians=False, showextrema=False)

for body, col in zip(parts["bodies"], [C_NAVY, C_AMBER]):
    body.set_facecolor(col)
    body.set_edgecolor(col)
    body.set_alpha(0.28)
    body.set_linewidth(0.8)

for pos, data, col, med_val in [(0, ret_rank, C_NAVY, med_ret), (1, exc_rank, C_AMBER, med_exc)]:
    q25, q75 = np.percentile(data, [25, 75])
    ax_c.plot([pos, pos], [q25, q75], color=col, lw=3.2, solid_capstyle="round", zorder=3)
    ax_c.plot(pos, med_val, "o", markerfacecolor="#FFFFFF", markeredgecolor=col,
              markeredgewidth=1.4, markersize=4.8, zorder=4)
    ax_c.text(pos + 0.14, med_val, f"{med_val:.3f}", fontsize=7.2, color=col,
              va="center", ha="left", fontweight="bold")

ax_c.plot([0, 0, 1, 1], [0.99, 1.03, 1.03, 0.99], color="#334155", lw=0.8)
ax_c.text(0.5, 1.06, "domain-level paired\np = 7.8 × 10$^{-16}$", fontsize=6.2, color="#0F172A",
          ha="center", va="bottom", fontweight="bold")


if is_preview:
    ax_c.text(
        0.50, 0.20, "Preview — bind residue CSV",
        transform=ax_c.transAxes, fontsize=6.5, color="#64748B",
        ha="center", va="bottom", style="italic",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#F8FAFC", edgecolor="none", alpha=0.85),
        zorder=4,
    )

ax_c.set_xticks([0, 1])
ax_c.set_xticklabels(["Retained", "Excluded"], fontsize=7.2)
ax_c.set_xlim(-0.55, 1.62)
ax_c.set_ylim(-0.10, 1.26)
ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
ax_c.set_ylabel("RMSF at 320 K rank")
ax_c.set_title("Sign filter", fontweight="bold", pad=6, loc="left")
ax_c.text(-0.32, 1.05, "c", transform=ax_c.transAxes, fontsize=11.0, fontweight="bold", va="bottom")
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)

pdf_path = os.path.join(out_dir, "fig5_heteroscedasticity_scalings.pdf")
png_path = os.path.join(out_dir, "fig5_heteroscedasticity_scalings.png")
fig.savefig(pdf_path, dpi=300)
fig.savefig(png_path, dpi=600)
plt.close(fig)
print("Saved polished Fig 5:", pdf_path, png_path)