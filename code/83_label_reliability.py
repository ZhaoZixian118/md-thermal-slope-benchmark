#!/usr/bin/env python3
"""How much of the missing AUROC is label noise?

Every AUROC in this paper is computed against an experimental label that was itself
measured with error.  A ceiling therefore exists: no feature, however good, can
separate a noisy label perfectly.  Reporting an AUROC without that ceiling invites the
objection that all the numbers are compressed by label noise and the ranking means
little.

FireProtDB stores, for each Domainome variant, both the mean ddG and its standard
deviation across replicate measurements.  That gives a direct estimate of measurement
noise, and with it:

  * the repeatability of the label, R = between-position variance / observed variance;
  * the AUROC ceiling implied by that R, for a hypothetical predictor with perfect
    true discrimination (d_true = d_obs / sqrt(R), AUROC = Phi(d_true / sqrt 2));
  * how far the best feature we have sits below that ceiling.

Output: results/label_reliability.tsv
"""
import csv, gzip, os
import numpy as np
from collections import defaultdict
from scipy.stats import norm

FP = "./data/fireprotdb_dump_2025_09_22/extracted"

# ---- 1. per-mutant SD from the dump
sd_by_mutant = {}
with open(f"{FP}/measurement.tsv") as fh:
    fh.readline()
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if len(f) < 6 or f[4] != "DOMAINOME_DDG_STD" or f[5] == "\\N":
            continue
        try:
            sd_by_mutant[int(f[2])] = float(f[5])
        except ValueError:
            continue
print(f"variants with a reported SD: {len(sd_by_mutant):,}")

# ---- 2. join to (position) through our label table
by_pos = defaultdict(list)          # (uniprot, pos) -> [(mean, sd)]
with open("data/raw/fp_labels.tsv") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        if r["type"] != "DOMAINOME_DDG":
            continue
        mid = int(r["mutant_id"])
        sd = sd_by_mutant.get(mid)
        if sd is None:
            continue
        by_pos[(r["uniprot"], int(r["position"]))].append((float(r["mean"]), sd))

multi = {k: v for k, v in by_pos.items() if len(v) >= 2}
print(f"positions with >=2 measured variants: {len(multi):,}"
      f" (of {len(by_pos):,} positions with an SD)")

# ---- 3. variance decomposition
# within-position: mean squared SD across variants at that position (measurement noise)
# between-position: variance of the position means, corrected for the noise part
noise = []
means = []
for k, v in multi.items():
    sds = np.array([s for _, s in v], float)
    mus = np.array([m for m, _ in v], float)
    noise.append(float(np.mean(sds ** 2)))
    means.append(float(np.mean(mus)))
noise_var = float(np.mean(noise))
obs_var = float(np.var(means, ddof=1))
rel = max(obs_var - noise_var, 0.0) / obs_var if obs_var > 0 else np.nan
print(f"within-position measurement variance : {noise_var:.4f}")
print(f"observed between-position variance   : {obs_var:.4f}")
print(f"label repeatability R                : {rel:.3f}")

# ---- 4. implied AUROC ceiling
rows = []
for name, a in (("static rASA", 0.863), ("12 A contacts", 0.832), ("MD RMSF@320", 0.761),
                ("SeqDance", 0.675), ("thermal slope", 0.644)):
    d = np.sqrt(2) * norm.ppf(a)
    d_true = d / np.sqrt(rel)
    ceiling = norm.cdf(d_true / np.sqrt(2))
    rows.append((name, a, round(float(ceiling), 4), round(float(a / ceiling), 3)))

print("\nAUROC if the label were noiseless (perfect true discrimination):")
for name, a, ceil, frac in rows:
    print(f"  {name:16s} observed {a:.3f}   ceiling {ceil:.3f}   observed/ceiling {frac:.3f}")

with open("results/label_reliability.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["feature", "observed_auroc", "ceiling_auroc_if_label_noiseless", "fraction_of_ceiling"])
    for r in rows:
        w.writerow(r)
with open("results/label_reliability_stats.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["statistic", "value"])
    w.writerow(["within_position_measurement_variance", round(noise_var, 5)])
    w.writerow(["observed_between_position_variance", round(obs_var, 5)])
    w.writerow(["label_repeatability_R", round(rel, 4)])
    w.writerow(["n_positions_with_replicates", len(multi)])
    w.writerow(["n_variants_with_SD", len(sd_by_mutant)])
print("wrote results/label_reliability_stats.tsv")
print("\nwrote results/label_reliability.tsv")
