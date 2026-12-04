#!/usr/bin/env python3
"""Figure 2, upgraded in place (no figure renumbering): the same domain seen through
the thermal slope, through static burial, and through one residue's replicate scatter.

Rather than add a seventh main figure, this panel uses
the one thing this study has that comparable papers do not: real RMSF data for
5,398 domains. Domain 2cssA00 (85 labelled positions, 11 of them damaging in the
abundance pool, slope ICC +0.54) carries enough labels to show the point directly.

  (a) cartoon coloured by the per-residue thermal slope (divergent, blue negative to
      red positive): the colouring is mottled, which is what a median ICC of 0.44
      looks like as a picture.
  (b) the same cartoon coloured by static relative solvent accessibility (buried blue,
      exposed red), with the damaging substitutions marked. The damaging positions sit
      in the buried core, where accessibility separates them cleanly and the slope does
      not.
  (c) the three-temperature fit behind one residue, five replicates per temperature.

Outputs: figures/fig2_structure_slope.pdf/.png and its source CSV.
"""
import csv, os, subprocess, sys
import numpy as np

DOMAIN = "2cssA00"
TEMPS = np.array([320., 348., 379.])
OUT = "figures/structure"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- features
rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["domain"] == DOMAIN and r["uniprot_pos"] != "NA"]
rows.sort(key=lambda r: int(r["res_index"]))
slope = np.array([float(r["slope"]) for r in rows])
resseq = [r["resseq"] for r in rows]
iccs = {r["domain"]: float(r["icc_slope"])
        for r in csv.DictReader(open("figures/fig1_icc_source.csv"), delimiter="\t")}
icc = iccs[DOMAIN]

STATIC = np.load("results/static_features.npy", allow_pickle=True) if False else None
import pickle
FEAT = pickle.load(open("results/static_features.pkl", "rb"))
rsa_map = FEAT.get(DOMAIN, {}).get("rsa", {}) if isinstance(FEAT.get(DOMAIN, {}), dict) else {}
rsa = np.array([rsa_map.get(k, np.nan) for k in resseq], float)
print(f"{DOMAIN}: {len(rows)} residues; rASA available for {np.sum(rsa == rsa)}")

# damaging positions from the abundance pool
labels = {}
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    if r["type"] == "DOMAINOME_DDG":
        labels.setdefault((r["uniprot"], int(r["position"])), []).append(float(r["mean"]))
damaging = []
for r in rows:
    v = labels.get((r["uniprot"], int(r["uniprot_pos"])))
    if v is not None and float(np.mean(v)) >= 0.5:
        damaging.append(r["resseq"])
print(f"damaging positions in this domain: {len(damaging)} -> {damaging}")


def write_pdb(values, path):
    lookup = {str(k).strip(): v for k, v in zip(resseq, values)}
    with open(f"data/processed/domains/{DOMAIN}.pdb") as fh, open(path, "w") as out:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")):
                v = lookup.get(line[22:26].strip())
                if v is not None and v == v:
                    line = line[:60] + f"{v:6.3f}" + line[66:]
            out.write(line)


def render(pdb, png, lo, hi, palette, extra="", zoom=1.10):
    pml = f"{OUT}/render_{os.path.basename(png)[:-4]}.pml"
    with open(pml, "w") as fh:
        fh.write(f"""
load {os.path.abspath(pdb)}, dom
hide everything
show cartoon, dom
color white, dom
spectrum b, {palette}, dom, {lo:.3f}, {hi:.3f}
{extra}
set ray_opaque_background, 0
set antialias, 2
set ray_shadows, 0
set ray_trace_mode, 1
bg_color white
orient dom
zoom dom, {zoom}
ray 1800, 1400
png {os.path.abspath(png)}, dpi=600
quit
""")
    r = subprocess.run(["pymol", "-cq", pml], capture_output=True, text=True, timeout=600)
    if not os.path.exists(png):
        sys.exit(f"PyMOL failed: {r.stderr[-300:]}")


lim = float(np.ceil(np.percentile(np.abs(slope), 95) / 0.005) * 0.005)
pdb_slope = f"{OUT}/{DOMAIN}_slope.pdb"
pdb_rsa = f"{OUT}/{DOMAIN}_rsa.pdb"
write_pdb(slope, pdb_slope)
write_pdb(rsa, pdb_rsa)

# the largest-|slope| residue is the one followed in panel (c); label it in (a)
best = int(np.nanargmax(np.abs(slope)))
dom_rs = rows[best]
AA3 = {"A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe", "G": "Gly",
       "H": "His", "I": "Ile", "K": "Lys", "L": "Leu", "M": "Met", "N": "Asn",
       "P": "Pro", "Q": "Gln", "R": "Arg", "S": "Ser", "T": "Thr", "V": "Val",
       "W": "Trp", "Y": "Tyr"}
# The residue label is added as vector text in the matplotlib panel below: PyMOL's
# raster label either clipped at the image edge or sat on the cartoon.  The Cα pixel
# of residue 51 (1354, 1015 in the 1800x1400 render) was located with a one-off
# magenta-sphere render of "resi 51 and name CA".
# grey80 centre instead of white, so the near-zero residues do not vanish on white
render(pdb_slope, f"{OUT}/{DOMAIN}_slope.png", -lim, lim, "blue grey80 red")

dam_sel = "+".join(damaging) if damaging else "none"
# bright Okabe-Ito gold (#E69F00) stands out against the deep-blue core; the
# cartoon itself is made 30% transparent so the buried spheres remain legible.
extra = (f"select dam, name CA and resi {dam_sel}\nshow spheres, dam\n"
         f"set sphere_scale, 0.65, dam\n"
         f"set_color okabe_gold, [0.902, 0.624, 0.0]\n"
         f"color okabe_gold, dam\n"
         f"set cartoon_transparency, 0.30\n")
render(pdb_rsa, f"{OUT}/{DOMAIN}_rsa.png", 0.0, 1.0, "blue_white_red", extra, zoom=0.0)

# ---------------------------------------------------------------- inset residue
mat = np.load(f"data/processed/domains/{DOMAIN}.npz")
reps = sorted({k.split("_")[1] for k in mat.files if k.startswith("320_")})
idx = int(dom_rs["res_index"])
series = np.array([[mat[f"{int(t)}_{r}"][idx] * 10.0 for t in TEMPS] for r in reps])
mean = series.mean(0)
sem = series.std(0, ddof=1) / np.sqrt(len(reps))
Tc = TEMPS - TEMPS.mean()
rep_slopes = (Tc[:, None] * (series - series.mean(1, keepdims=True)).T).sum(0) / (Tc ** 2).sum()
mean_slope = float(rep_slopes.mean())

with open("figures/fig2_structure_slope_source.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["domain", "resseq", "aa", "temperature_K", "mean_rmsf_A", "sem_A"] +
               [f"rep{i+1}" for i in range(len(reps))] + ["ols_slope_per_K", "icc_domain", "rASA"])
    for j, t in enumerate(TEMPS):
        w.writerow([DOMAIN, dom_rs["resseq"], dom_rs["aa"], t, round(float(mean[j]), 4),
                    round(float(sem[j]), 4)] + [round(float(series[i, j]), 4) for i in range(len(reps))] +
                   [round(float(rep_slopes[j]), 5), round(float(icc), 4),
                    "" if rsa[best] != rsa[best] else round(float(rsa[best]), 3)])
with open("figures/fig2_damaging_positions.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["domain", "resseq", "slope", "rASA"])
    for k in damaging:
        i = resseq.index(k)
        w.writerow([DOMAIN, k, round(float(slope[i]), 5), "" if rsa[i] != rsa[i] else round(float(rsa[i]), 3)])

# ---------------------------------------------------------------- compose
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import image as mpimg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

MM = 1 / 25.4
W = 144.0 * MM      # matches the manuscript line width, so nothing is downscaled
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})

# 50 mm (not 66) keeps the PyMOL image axes close to the 1800x1400 image
# aspect, so the raster no longer leaves a tall white strip under the model.
fig = plt.figure(figsize=(W, 50 * MM))
gs = GridSpec(2, 3, width_ratios=[1.15, 1.15, 0.74], height_ratios=[1, 0.065],
              wspace=0.22, hspace=0.10, figure=fig)

for k, (png, letter) in enumerate(((f"{OUT}/{DOMAIN}_slope.png", "a"), (f"{OUT}/{DOMAIN}_rsa.png", "b"))):
    ax = fig.add_subplot(gs[0, k])
    ax.imshow(mpimg.imread(png), interpolation="bilinear")
    ax.set_anchor("N")
    ax.axis("off")
    ax.text(0.02, 0.97, letter, transform=ax.transAxes, fontweight="bold", va="top", fontsize=8)
    if letter == "a":
        # same residue as panel (c); xy is its Cα in the 1800x1400 PyMOL raster
        ax.annotate("Leu51", xy=(1354, 1015), xytext=(1560, 885),
                    ha="center", va="center", fontsize=5.5, color="black",
                    arrowprops=dict(arrowstyle="->", lw=0.5, color="black",
                                    shrinkA=2, shrinkB=2, mutation_scale=5))
    if letter == "b":
        handle = Line2D([], [], marker="o", ls="none", mfc="#E69F00", mec="#E69F00", ms=3.4,
                        label="damaging substitutions\n(n = 11)")
        # Sit in the white band at the bottom of the PyMOL raster, just below
        # the cartoon and above the axes bottom.  The gap between the axes and
        # the colour bar is only ~1.8 mm, so a two-line legend placed outside
        # the axes at y = -0.10 would overlap the colour bar; anchoring inside
        # the axes keeps it in the same white band without touching either.
        ax.legend(handles=[handle], loc="upper center", bbox_to_anchor=(0.5, 0.13),
                  fontsize=4.6, frameon=False, borderpad=0.1, borderaxespad=0,
                  handletextpad=0.35, handlelength=0.9, labelspacing=0.15)

# horizontal colour bars under (a) and (b), on the same scales as the PyMOL spectra.
# The slope map mirrors PyMOL's "blue grey80 red", so zero is light grey, not white.
CMAP_SLOPE = LinearSegmentedColormap.from_list("slope_grey_center",
                                               ["#0000ff", "#cccccc", "#ff0000"])
cb_specs = ((0, ScalarMappable(norm=Normalize(-lim, lim), cmap=CMAP_SLOPE),
             [-lim, 0.0, lim], [f"${-lim:.3f}$", "$0$", f"${lim:.3f}$"],
             r"per-residue slope $\partial$RMSF/$\partial$T (Å K$^{-1}$)"),
            (1, ScalarMappable(norm=Normalize(0.0, 1.0), cmap="bwr"),
             [0.0, 0.5, 1.0], ["$0$", "$0.5$", "$1$"],
             "relative solvent accessibility"))
for col, sm, ticks, labels, label in cb_specs:
    cax = fig.add_subplot(gs[1, col])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1.2)
    cb.outline.set_linewidth(0.4)
    cb.set_label(label, fontsize=6.5, labelpad=1.2)

ax = fig.add_subplot(gs[:, 2])
xs = np.linspace(TEMPS[0] - 8, TEMPS[-1] + 8, 50)
ax.plot(xs, series.mean() + mean_slope * (xs - TEMPS.mean()), color="0.45", lw=1.2, zorder=1)
for i in range(len(reps)):
    ax.plot(TEMPS, series[i], "o", ms=3.0, mfc="none", mec="0.55", mew=0.6, zorder=2)
ax.errorbar(TEMPS, mean, yerr=sem, fmt="o", ms=4.5, color="#D55E00", capsize=2.2, lw=1.0, zorder=3)
ax.set_xticks(TEMPS)
ax.set_xlim(308, 391)
ax.set_ylim(2.3, 5.45)
ax.set_xlabel("temperature (K)")
ax.set_ylabel("RMSF of this residue (Å)")
ax.text(0.02, 0.97, "c", transform=ax.transAxes, fontweight="bold", va="top", fontsize=8)
# small and tight in the lower-right corner: at 5.8 pt the three-line box ran as
# far left as the 320 K mean, so it is set at 4.6 pt and sits under the fitted
# line and to the right of the 320 K point, with the 348 K cluster above it
ax.text(0.97, 0.02, f"residue {dom_rs['resseq']} ({dom_rs['aa']})\nslope {mean_slope:+.3f} Å K⁻¹\ndomain ICC {icc:+.2f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=4.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", lw=0.5, alpha=0.95))

fig.savefig("figures/fig2_structure_slope.pdf", bbox_inches="tight", dpi=600)  # 600 dpi embeds the PyMOL raster at full detail
fig.savefig("figures/fig2_structure_slope.png", dpi=300, bbox_inches="tight")
print("wrote figures/fig2_structure_slope.pdf/.png")
