#!/usr/bin/env python3
"""Collect the scalar statistics quoted in the manuscript into one provenance file."""
import csv, glob
import numpy as np
from scipy.stats import fisher_exact

out = []
def add(k, v, note=""):
    out.append((k, v, note))

# --- R1: slope-level statistics
rows = list(csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"))
s = np.array([float(r["slope"]) for r in rows]); sd = np.array([float(r["slope_sd_rep"]) for r in rows])
lo = np.array([float(r["slope_min_rep"]) for r in rows]); hi = np.array([float(r["slope_max_rep"]) for r in rows])
add("n_residues", len(rows))
add("median_slope_A_per_K", round(float(np.median(s)), 5))
add("median_slope_sd_A_per_K", round(float(np.median(sd)), 5))
add("frac_abs_slope_gt_2sd_pct", round(float(100 * np.mean(np.abs(s) / sd > 2)), 2))
add("frac_same_sign_pct", round(float(100 * np.mean((lo > 0) | (hi < 0))), 2))
add("frac_positive_slope_pct", round(float(100 * np.mean(s > 0)), 2))
add("n_consistently_negative", int(np.sum(hi < 0)))

# --- R1: ICC and single-replicate back-calculation
icc = list(csv.DictReader(open("figures/fig1_icc_source.csv"), delimiter="\t"))
is_ = np.array([float(r["icc_slope"]) for r in icc]); ir = np.array([float(r["icc_rmsf320"]) for r in icc])
add("n_domains_icc", len(icc))
add("icc_slope_median_5rep", round(float(np.median(is_)), 3))
add("icc_rmsf320_median_5rep", round(float(np.median(ir)), 3))
add("n_domains_icc_neg_slope", int(np.sum(is_ < 0)))
add("n_domains_icc_neg_rmsf", int(np.sum(ir < 0)))
add("fisher_p_icc_neg_slope_vs_rmsf", f"{fisher_exact([[int(np.sum(is_<0)), int(np.sum(is_>=0))],[int(np.sum(ir<0)), int(np.sum(ir>=0))]])[1]:.3e}")
sb = lambda x: x / (5 - 4 * x)
add("single_rep_reliability_slope_median", round(float(np.median(sb(is_))), 3))
add("single_rep_reliability_rmsf_median", round(float(np.median(sb(ir))), 3))
add("single_rep_reliability_ratio", round(float(np.median(sb(ir)) / np.median(sb(is_))), 1))

# --- R2.4b: kappa / out-of-sample
oos = list(csv.DictReader(open("results/out_of_sample_formula.tsv"), delimiter="\t"))
k = np.array([float(r["kappa_train"]) for r in oos])
pK = np.array([float(r["pred_corr_delta_450"]) for r in oos]); oK = np.array([float(r["obs_corr_delta_450_test"]) for r in oos])
p1 = np.array([float(r["pred_corr_delta_320"]) for r in oos]); o1 = np.array([float(r["obs_corr_delta_320_test"]) for r in oos])
agree = (np.abs(pK) > np.abs(p1)) == (np.abs(oK) > np.abs(o1))
near1 = np.abs(k - 1) < 0.25
add("kappa_median", round(float(np.median(k)), 3))
add("frac_kappa_lt1_pct", round(float(100 * np.mean(k < 1)), 1))
add("dominance_agreement_pct", round(float(100 * np.mean(agree)), 1))
add("n_discordant", int((~agree).sum()))
add("kappa_near1_fraction_pct", round(float(100 * np.mean(near1)), 1))
add("discordance_rate_kappa_near1_pct", round(float(100 * (1 - agree[near1].mean())), 0))
add("discordance_rate_kappa_far_pct", round(float(100 * (1 - agree[~near1].mean())), 0))
add("kappa_median_discordant", round(float(np.median(k[~agree])), 3))
add("kappa_median_concordant", round(float(np.median(k[agree])), 3))

# --- mdCATH fetch facts (median across the 185 fetched domains, plus the initial probe)
import json
metas = [json.load(open(f)) for f in glob.glob("data/processed/domains/*.json")]
if metas:
    add("domains_fetched", len(metas))
    add("median_file_MB", round(float(np.median([m["file_size"] for m in metas])) / 1e6, 1))
    add("median_downloaded_MB", round(float(np.median([m["downloaded"] for m in metas])) / 1e6, 2))
    add("median_requests", int(np.median([m["requests"] for m in metas])))
    add("median_seconds", round(float(np.median([m["seconds"] for m in metas])), 1))
    add("median_transfer_pct_of_file", round(100 * float(np.median([m["downloaded"] for m in metas]))
                                             / float(np.median([m["file_size"] for m in metas])), 3))
# initial single-domain probe (1a0hA01, run before the 185-domain batch; logged in logs/PROGRESS.md)
add("probe_1a0hA01_file_MB", 397.6)
add("probe_1a0hA01_downloaded_MB", 0.13)
add("probe_1a0hA01_requests", 62)
add("probe_1a0hA01_seconds", 30.4)

# --- FireProtDB composition (computed from the dump itself)
FP = "./data/fireprotdb_dump_2025_09_22/extracted"
from collections import Counter as _C
_dss = {r["id"]: r["name"] for r in csv.DictReader(open(f"{FP}/dataset.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE)}
_exds = {r["id"]: r["dataset_id"] for r in csv.DictReader(open(f"{FP}/experiment.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE)}
_c = _C(); _tot = 0
for r in csv.DictReader(open(f"{FP}/measurement.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE):
    if r["type"] in ("DDG", "DTM") and r["num_value"] != "\\N":
        _c[_dss.get(_exds.get(r["experiment_id"]), "?")] += 1; _tot += 1
add("n_numeric_DDG_DTM_total", _tot)
add("megascale_share_of_numeric_DDG_DTM_pct", round(100 * _c["MegaScale"] / _tot, 1))
add("megascale_n_numeric_DDG_DTM", _c["MegaScale"])

with open("results/derived_stats.tsv", "w") as fh:
    fh.write("statistic\tvalue\tnote\n")
    for r in out:
        fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\n")
print(open("results/derived_stats.tsv").read())
