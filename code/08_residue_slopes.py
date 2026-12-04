#!/usr/bin/env python3
"""Per-residue thermal softening slope from mdCATH 3 temperatures x 5 replicates.

For each replicate r: least-squares line RMSF_r(T) over T = 320/348/379 K -> slope_r (Angstrom/K).
Reported value per residue: mean over the 5 replicates, SD across replicates,
plus the 320 K baseline (mean over replicates).  rmsf stored in nm by mdCATH -> x10 to Angstrom.
"""
import csv, glob, os
import numpy as np

TEMPS = np.array([320., 348., 379.])
OUT = "results/residue_slopes.tsv"

# residue map: domain -> ordered list of (chain, resseq, icode, aa, uniprot_pos)
resmap = {}
for row in csv.DictReader(open("results/domain_residue_map.tsv"), delimiter="\t"):
    resmap.setdefault(row["domain"], []).append(row)

w = open(OUT, "w")
w.write("domain\tuniprot\tres_index\tresseq\ticode\taa\tuniprot_pos\t"
        "rmsf320\trmsf348\trmsf379\tslope\tintercept\tslope_sd_rep\tslope_min_rep\tslope_max_rep\n")
nres = 0
for npz in sorted(glob.glob("data/processed/domains/*.npz")):
    dom = os.path.basename(npz)[:-4]
    rows = resmap.get(dom)
    if rows is None:
        continue
    acc = rows[0]["uniprot"]
    z = np.load(npz)
    reps = sorted({k.split("_")[1] for k in z.files if "_" in k})
    mat = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], axis=0) for t in TEMPS], axis=0)
    # mat: (T, rep, residue) in Angstrom
    if mat.shape[2] != len(rows):
        print(f"{dom}: rmsf {mat.shape[2]} vs map {len(rows)}", flush=True)
        continue
    mean_by_T = mat.mean(axis=1)                       # (3, nres)
    # per-replicate slopes
    Tc = TEMPS - TEMPS.mean()
    slopes = np.stack([(Tc[:, None] * (mat[:, i, :] - mat[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                       for i in range(mat.shape[1])], axis=0)     # (rep, nres)
    slope = slopes.mean(axis=0)
    sslope = slopes.std(axis=0, ddof=1)
    # regression on replicate means
    b = (Tc[:, None] * (mean_by_T - mean_by_T.mean(0))).sum(0) / (Tc ** 2).sum()
    a = mean_by_T.mean(0) - b * TEMPS.mean()
    for i, r in enumerate(rows):
        w.write(f"{dom}\t{acc}\t{i}\t{r['resseq']}\t{r['icode']}\t{r['aa']}\t{r['uniprot_pos']}\t"
                f"{mean_by_T[0, i]:.4f}\t{mean_by_T[1, i]:.4f}\t{mean_by_T[2, i]:.4f}\t"
                f"{slope[i]:.5f}\t{a[i]:.4f}\t{sslope[i]:.5f}\t"
                f"{slopes[:, i].min():.5f}\t{slopes[:, i].max():.5f}\n")
        nres += 1
w.close()
print(f"wrote {OUT}: {nres} residues")
