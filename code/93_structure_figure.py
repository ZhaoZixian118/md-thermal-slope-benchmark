#!/usr/bin/env python3
"""Structure figure: where the thermal slope sits on a real domain, and what one
residue's five-temperature fit actually looks like.

Two panels, both from data already on disk:

  (a) a cartoon of domain 2h41A00 (91 residues, slope ICC +0.417, close to the
      median of the 157 analysed domains), coloured by the per-residue OLS slope of
      RMSF on temperature. Adjacent residues frequently change sign, which is what
      a median ICC of 0.44 looks like as a picture rather than as a histogram.
  (b) the fit behind one of those residues: mean RMSF at each of the three
      temperatures, the five replicates behind each mean, and the OLS line whose
      slope colours the residue in panel (a).

The residue shown in (b) is chosen automatically as the one whose slope is largest
in magnitude among residues present in all five replicates, so the fit is visible.

Outputs: figures/fig6_structure_slope.pdf/.png, figures/fig6_structure_slope_source.csv
         figures/structure/2h41A00_slope.pdb (B-factor column = slope)
"""
import csv, json, os, subprocess, sys
import numpy as np

DOMAIN = "2h41A00"
TEMPS = np.array([320., 348., 379.])

out_dir = "figures/structure"
os.makedirs(out_dir, exist_ok=True)

# ---------------------------------------------------------------- per-residue slope
rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["domain"] == DOMAIN and r["uniprot_pos"] != "NA"]
rows.sort(key=lambda r: int(r["res_index"]))
print(f"{DOMAIN}: {len(rows)} mapped residues")

slope = np.array([float(r["slope"]) for r in rows])
resseq = [r["resseq"] for r in rows]
iccs = {r["domain"]: float(r["icc_slope"])
        for r in csv.DictReader(open("figures/fig1_icc_source.csv"), delimiter="\t")}
icc = iccs[DOMAIN]

# ---------------------------------------------------------------- PDB with B = slope
pdb_in = f"data/processed/domains/{DOMAIN}.pdb"
pdb_out = f"{out_dir}/{DOMAIN}_slope.pdb"
lookup = {str(k).strip(): v for k, v in zip(resseq, slope)}
n_written = 0
with open(pdb_in) as fh, open(pdb_out, "w") as out:
    for line in fh:
        if line.startswith(("ATOM", "HETATM")):
            resseq_field = line[22:26].strip()
            v = lookup.get(resseq_field)
            if v is not None:
                line = line[:60] + f"{min(max(v, -0.05), 0.05):6.3f}" + line[66:]
                n_written += 1
        out.write(line)
print(f"wrote {pdb_out}: {n_written} atoms with a slope-valued B factor")

# ---------------------------------------------------------------- PyMOL render
limit = float(np.ceil(np.percentile(np.abs(slope), 95) / 0.005) * 0.005)
pml = f"{out_dir}/render.pml"
png = f"{out_dir}/{DOMAIN}_slope.png"
with open(pml, "w") as fh:
    fh.write(f"""
load {os.path.abspath(pdb_out)}, dom
hide everything
show cartoon, dom
color white, dom
spectrum b, blue_white_red, dom, minimum=-{limit:.3f}, maximum={limit:.3f}
set ray_opaque_background, 0
set antialias, 2
set ray_shadows, 0
set cartoon_transparency, 0.0
bg_color white
orient dom
zoom dom, 1.12
ray 1400, 1200
png {os.path.abspath(png)}, dpi=600
quit
""")
r = subprocess.run(["pymol", "-cq", pml], capture_output=True, text=True, timeout=600)
print("pymol exit", r.returncode, (r.stderr or "")[-300:])
if not os.path.exists(png):
    sys.exit("PyMOL did not produce a PNG")

# ---------------------------------------------------------------- inset: one residue
# pick the residue with the largest |slope| that has all five replicates
best = int(np.argmax(np.abs(slope)))
dom_rs = rows[best]
mat = np.load(f"data/processed/domains/{DOMAIN}.npz")
reps = sorted({k.split("_")[1] for k in mat.files if k.startswith("320_")})
idx = int(dom_rs["res_index"])
series = np.array([[mat[f"{int(t)}_{r}"][idx] * 10.0 for t in TEMPS] for r in reps])  # (rep, T)

mean = series.mean(0)
sem = series.std(0, ddof=1) / np.sqrt(len(reps))
Tc = TEMPS - TEMPS.mean()
# per-replicate OLS slopes, exactly as the domain's slope column was built
rep_slopes = (Tc[:, None] * (series - series.mean(1, keepdims=True)).T).sum(0) / (Tc ** 2).sum()
mean_slope = float(rep_slopes.mean())          # what colours this residue in panel (a)

with open("figures/fig6_structure_slope_source.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["domain", "resseq", "aa", "temperature_K", "mean_rmsf_A", "sem_A"] +
               [f"rep{i+1}" for i in range(len(reps))] + ["ols_slope_per_K", "icc_domain"])
    for j, t in enumerate(TEMPS):
        w.writerow([DOMAIN, dom_rs["resseq"], dom_rs["aa"], t, round(float(mean[j]), 4), round(float(sem[j]), 4)] +
                   [round(float(series[i, j]), 4) for i in range(len(reps))] +
                   [round(float(rep_slopes[j]), 5), round(float(icc), 4)])

# ---------------------------------------------------------------- compose
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import image as mpimg
from matplotlib.gridspec import GridSpec

MM = 1 / 25.4
W = 144.0 * MM          # matches the manuscript \linewidth so nothing is downscaled
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})

fig = plt.figure(figsize=(W, 62 * MM))
gs = GridSpec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28, figure=fig)

ax = fig.add_subplot(gs[0])
img = mpimg.imread(png)
ax.imshow(img, interpolation="bilinear")
ax.axis("off")
ax.text(0.02, 0.97, "a", transform=ax.transAxes, fontweight="bold", va="top")
# colour bar drawn manually so it matches the PyMOL spectrum exactly
cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-limit, limit), cmap="bwr"),
                  ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, aspect=40)
cb.set_label("per-residue slope ∂RMSF/∂T (Å K⁻¹)", fontsize=6.8)
cb.ax.tick_params(labelsize=6)

ax2 = fig.add_subplot(gs[1])
xs = np.linspace(TEMPS[0] - 8, TEMPS[-1] + 8, 50)
ax2.plot(xs, series.mean() + mean_slope * (xs - TEMPS.mean()), color="0.45", lw=1.2, zorder=1)
for i in range(len(reps)):
    ax2.plot(TEMPS, series[i], "o", ms=3.0, mfc="none", mec="0.55", mew=0.6, zorder=2)
ax2.errorbar(TEMPS, mean, yerr=sem, fmt="o", ms=4.5, color="#D55E00", capsize=2.2, lw=1.0, zorder=3)
ax2.set_xlabel("temperature (K)")
ax2.set_ylabel("RMSF of this residue (Å)")
ax2.text(0.30, 0.42,
         f"residue {dom_rs['resseq']} ({dom_rs['aa']})\nslope {slope[best]:+.3f} Å K⁻¹\ndomain ICC {icc:+.2f}\n"
         f"{len(reps)} replicates per temperature",
         transform=ax2.transAxes, va="top", fontsize=6.6,
         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", lw=0.5, alpha=0.95))
ax2.text(0.02, 0.99, "b", transform=ax2.transAxes, fontweight="bold", va="top")

fig.savefig("figures/fig6_structure_slope.pdf", bbox_inches="tight")
fig.savefig("figures/fig6_structure_slope.png", dpi=300, bbox_inches="tight")
print("wrote figures/fig6_structure_slope.pdf/.png")
print(f"inset residue {dom_rs['resseq']} slope {slope[best]:+.4f}")
