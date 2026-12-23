#!/usr/bin/env python3
"""Adapter: build results/v6_tables for 186 from 184b unified table + 185 baselines."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V6 = ROOT / "data/v6"
OUT = ROOT / "results/v6_tables"
OUT.mkdir(parents=True, exist_ok=True)

u = pd.read_parquet(V6 / "v6_unified_md_exp_sites.parquet")
# cluster fallback
if "cluster_id_30pct" not in u.columns:
    u["cluster_id_30pct"] = np.nan
cl_p = V6 / "v6_cohort_clusters_30pct.tsv"
if cl_p.is_file():
    cl = pd.read_csv(cl_p, sep="\t", dtype=str)
    key = "prot_key" if "prot_key" in cl.columns else "protein_id"
    ccol = "cluster_30pct_id" if "cluster_30pct_id" in cl.columns else "cluster_id_30pct"
    cmap = cl.drop_duplicates(key).set_index(key)[ccol].to_dict()
    u["cluster_id_30pct"] = u["cluster_id_30pct"].where(u["cluster_id_30pct"].notna() & (u["cluster_id_30pct"].astype(str) != ""))
    miss = u["cluster_id_30pct"].isna()
    u.loc[miss, "cluster_id_30pct"] = u.loc[miss, "uniprot_id"].astype(str).map(cmap)
    miss = u["cluster_id_30pct"].isna()
    u.loc[miss, "cluster_id_30pct"] = u.loc[miss, "protein_id"].astype(str).map(cmap)
u["cluster_id_30pct"] = u["cluster_id_30pct"].fillna(u["protein_id"].astype(str))

cohort_bench = {
    "MegaScale": "MegaScale",
    "ProteinGym_nonMegaScale": "ProteinGym",
    "ProteinGym_TsuboyamaOverlap": "ProteinGym_Tsuboyama",
    "FireProtDB_ddG_invitro": "FireProtDB_ddG",
    "FireProtDB_dTm": "FireProtDB_dTm",
    "FireProtDB_Domainome": "Domainome",
}
def map_assay(row):
    c = str(row.get("coarse_selection_type", "") or "")
    cohort = str(row.get("cohort", ""))
    if c in ("Activity", "Binding"):
        return "Activity_Binding"
    if c in ("Expression", "OrganismalFitness"):
        return "Abundance"
    if c in ("Stability", "Thermostability_dTm"):
        return "Stability"
    if cohort in ("FireProtDB_ddG_invitro", "FireProtDB_dTm"):
        return "Stability"
    if cohort == "FireProtDB_Domainome":
        return "Abundance"
    return "Other"

u["benchmark"] = u["cohort"].map(cohort_bench).fillna(u["cohort"])
u["assay_group"] = u.apply(map_assay, axis=1)
u["score_continuous"] = pd.to_numeric(u["mean_signed_effect"], errors="coerce")
u["abs_score"] = pd.to_numeric(u["site_sensitivity_unified"], errors="coerce")
frac = pd.to_numeric(u.get("frac_destabilizing"), errors="coerce")
u["label_binary"] = (frac.fillna(0.5) >= 0.5).astype(int)
u["sign_consistent"] = 1
# Cross-force-field membership (exp entries with any cross-FF MD pair in 181 manifest)
_man = pd.read_csv(V6 / "v6_cohort_manifest.tsv", sep="\t", dtype=str)
_cf_mask = _man["is_cross_ff"].astype(str).str.lower().isin(["true", "1"]) if "is_cross_ff" in _man.columns else pd.Series(False, index=_man.index)
_cf_keys = set(_man.loc[_cf_mask, "prot_key"].astype(str))
_cf_exp = set(_man.loc[_cf_mask, "exp_entry_id"].astype(str))
u["is_cross_ff"] = (
    u["exp_entry_id"].astype(str).isin(_cf_exp)
    | u["uniprot_id"].astype(str).isin(_cf_keys)
    | u["protein_id"].astype(str).isin(_cf_exp)
)
# aliases expected by 186 loader
u["protein_id"] = u["exp_entry_id"].astype(str)
u["uniprot_pos"] = pd.to_numeric(u["uniprot_pos"], errors="coerce").astype("Int64")
# Keep only columns needed by 186 plus identifiers (drop long strings not needed)
keep_cols = [
    "protein_id", "uniprot_pos", "cluster_id_30pct", "benchmark", "assay_group",
    "score_continuous", "abs_score", "label_binary", "sign_consistent",
    "site_sensitivity_unified", "mean_abs_effect", "mean_signed_effect", "frac_destabilizing",
    "cohort", "exclude_from_union", "is_cross_ff", "exp_entry_id", "uniprot_id", "wt_aa", "n_muts_at_site",
    "rmsf_atlas_300k_npt", "rsa_atlas", "plddt_atlas", "bfactor_atlas",
    "rmsf_misato_amber_holo", "min_dist_ligand_A", "dist_to_ligand", "is_holo_pocket",
    "is_true_holo", "ligand_ccd_ids", "rsa_frame0", "spatial_zone", "pocket_contact_freq_6A",
    "ligand_stable_qc", "rmsf_mdcath_320k_nvt", "slope_mdcath_320_379", "eb_tstat_mdcath",
    "atlas_md_entry_id", "misato_md_entry_id", "misato_chain", "misato_resseq",
]
labels = u[[c for c in keep_cols if c in u.columns]].copy()
labels.to_csv(OUT / "exp_site_labels_v6.tsv", sep="\t", index=False)
print("wrote labels", labels.shape, "excluded", int(labels["exclude_from_union"].astype(str).str.lower().isin(["true","1"]).sum()))

# ---- Modern baselines mapping from 185 via bridge ----
base_src = ROOT / "results/v6_baselines/modern_baselines_v6_mdkeys.tsv"
if not base_src.is_file():
    alt = ROOT / "results/v6_baselines/modern_baselines_v6_merged.parquet"
    if alt.is_file():
        b = pd.read_parquet(alt)
    else:
        print("[WARN] no 185 baseline output yet; writing empty baseline table placeholder")
        pd.DataFrame(columns=["protein_id", "uniprot_pos", "rsa", "plddt", "contacts_12A",
                              "esm2_650m", "proteinmpnn_bb", "thermompnn", "saprot"]).to_csv(OUT / "modern_baselines_v6.tsv", sep="\t", index=False)
        sys.exit(0)
else:
    b = pd.read_csv(base_src, sep="\t")

bridge = pd.read_parquet(V6 / "v6_md_to_exp_residue_bridge.parquet")
# 185 rows have protein_id=md_entry_id, pdb_resseq; bridge has md_entry_id, md_resseq
_rename = {
    "afdb_plddt": "plddt", "cn12_ca": "contacts_12A", "pmpnn_bb_entropy": "proteinmpnn_bb",
    "pmpnn_bb_mean_llr": "proteinmpnn_bb_llr", "esm2_650m_mean_llr": "esm2_650m",
    "thermompnn_mean_abs_ddg": "thermompnn",
}
for _old, _new in _rename.items():
    if _old in b.columns:
        if _new in b.columns:
            b = b.drop(columns=[_old])
        else:
            b = b.rename(columns={_old: _new})
b = b.loc[:, ~b.columns.duplicated()].copy()
if "saprot" not in b.columns and "saprot_mean_llr" in b.columns:
    b["saprot"] = -pd.to_numeric(b["saprot_mean_llr"], errors="coerce")
keep_b = b[[c for c in ["protein_id", "pdb_resseq", "rsa", "plddt", "contacts_12A", "esm2_35m",
                         "esm2_650m", "proteinmpnn_bb", "proteinmpnn_bb_llr", "thermompnn", "saprot",
                         "saprot_entropy", "pmpnn_bb_entropy", "esm2_650m_entropy"] if c in b.columns]].copy()
keep_b = keep_b.loc[:, ~keep_b.columns.duplicated()].rename(columns={"protein_id": "md_entry_id", "pdb_resseq": "md_resseq"})
br = bridge[["md_entry_id", "md_resseq", "exp_entry_id", "exp_pos_1based"]].copy()
merged = keep_b.merge(br, on=["md_entry_id", "md_resseq"], how="inner")
merged["exp_pos_1based"] = pd.to_numeric(merged["exp_pos_1based"], errors="coerce").astype("Int64")
# aggregate across multiple MD entries (ATLAS/MISATO/mdCATH) per exp site
num_cols = [c for c in keep_b.columns if c not in ["md_entry_id", "md_resseq"]]
agg = merged.groupby(["exp_entry_id", "exp_pos_1based"], as_index=False)[num_cols].mean(numeric_only=True)
agg = agg.rename(columns={"exp_entry_id": "protein_id", "exp_pos_1based": "uniprot_pos"})
agg.to_csv(OUT / "modern_baselines_v6.tsv", sep="\t", index=False)
print("wrote baselines", agg.shape, "cols", agg.columns.tolist())
