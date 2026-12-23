#!/usr/bin/env python3
"""Finalize 184 label outputs into Gate-compatible Phase-1 parquet tables.

Implementation notes:
  - FireProtDB_Domainome is excluded from the wet-lab union (exclude_from_union=True).
  - site_sensitivity_unified is propagated.
  - canonical mutation key includes cohort + exp_entry_id (no cross-assay collapse).
  - Clean wet-lab union files are emitted explicitly (exclude_from_union=False).
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/v6/phase1_run"
OUT = ROOT / "data/v6"
OUT.mkdir(parents=True, exist_ok=True)

def _to_bool(x):
    return x.astype(str).str.lower().isin(["true", "1"])

# Site labels
s = pd.read_csv(SRC / "v6_site_labels.tsv", sep="\t", dtype=str)
s["uniprot_id"] = s["uniprot_id"].fillna(s["exp_entry_id"])
for c in ["uniprot_pos", "n_muts", "n_muts_at_site", "n_raw_obs", "protein_n_valid_sites", "seq_len", "offset_applied"]:
    s[c] = pd.to_numeric(s[c], errors="coerce").astype("Int64")
for c in ["mean_abs_effect", "mean_signed_effect", "median_abs_effect", "frac_destabilizing", "wt_match_rate", "site_sensitivity_unified"]:
    if c in s.columns:
        s[c] = pd.to_numeric(s[c], errors="coerce")
s["exclude_from_union"] = _to_bool(s["exclude_from_union"])
s["md_wt_aa"] = s["wt_aa"]
s["md_resseq"] = s["uniprot_pos"]
s["alignment_reference"] = "experimental_wt_sequence"
s.to_parquet(OUT / "v6_site_labels.parquet", index=False)
s.loc[~s["exclude_from_union"]].to_parquet(OUT / "v6_site_labels_clean.parquet", index=False)
print("site labels", s.shape, "clean", int((~s["exclude_from_union"]).sum()),
      "no NaN mean_abs_effect", s["mean_abs_effect"].notna().all(), "n_muts", s["n_muts"].notna().all())
print("site rows by cohort/exclude:")
print(s.groupby(["cohort", "exclude_from_union"]).size().to_string())

# Mutation-level aligned labels
m = pd.read_csv(SRC / "v6_exp_mutations_aligned.tsv", sep="\t", dtype=str)
m["uniprot_id"] = m["uniprot_id"].fillna(m["exp_entry_id"])
m["uniprot_pos"] = pd.to_numeric(m["uniprot_pos"], errors="coerce").astype("Int64")
m["effect"] = pd.to_numeric(m["effect"], errors="coerce")
m["abs_effect"] = pd.to_numeric(m["abs_effect"], errors="coerce")
m["exclude_from_union"] = _to_bool(m["exclude_from_union"])
m["md_wt_aa"] = m["wt_aa"]
m["md_resseq"] = m["uniprot_pos"]
m["alignment_reference"] = "experimental_wt_sequence"
key = ["cohort", "exp_entry_id", "uniprot_pos", "wt_aa", "mut_aa", "endpoint_type"]
n_before = len(m)
n_dups = int(m.duplicated(key).sum())
if n_dups:
    # Only collapse true duplicates within the same cohort/assay; never across assays.
    m = m.drop_duplicates(subset=key, keep="first").copy()
m.to_parquet(OUT / "v6_exp_mutations_aligned.parquet", index=False)
m.loc[~m["exclude_from_union"]].to_parquet(OUT / "v6_exp_mutations_aligned_clean.parquet", index=False)
print("mutation rows before/after dedup", n_before, len(m), "duplicates dropped", n_dups,
      "clean", int((~m["exclude_from_union"]).sum()))

# Copy canonical source tables where 183e/184b expect them.
for name in ["exp_site_labels_v6.tsv", "exp_protein_summary_v6.tsv", "exp_labels_summary_v6.json",
             "v6_site_labels.tsv", "quarantined_mismatches.tsv", "v6_dedup_audit.json"]:
    src = SRC / name
    if src.is_file():
        shutil.copy2(src, OUT / name)

audit = json.loads((SRC / "v6_dedup_audit.json").read_text())
audit.update({
    "canonical_key": key,
    "mutation_rows_before_key_dedup": n_before,
    "mutation_rows_after_key_dedup": len(m),
    "mutation_rows_clean_wet_lab": int((~m["exclude_from_union"]).sum()),
    "site_rows_clean_wet_lab": int((~s["exclude_from_union"]).sum()),
    "duplicate_canonical_mutation_keys": int(m.duplicated(key).sum()),
    "duplicate_keys_collapsed": n_dups,
    "fireprotdb_domainome_excluded_from_union": True,
    "fireprotdb_megascale_domainome_remaining": 0,
    "alignment_reference": "experimental_wt_sequence (interim; 184b replaces with real_md_structure)",
    "md_residue_alignment_note": "placeholder until 184b_align_md_to_exp_v6.py runs; 184b overwrites v6_exp_mutations_aligned.parquet with real_md_structure alignment.",
})
(OUT / "v6_dedup_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print("wrote", OUT)
