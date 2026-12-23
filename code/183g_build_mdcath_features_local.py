#!/usr/bin/env python3
"""Build mdCATH v6 feature table for the cohort from local allrmsf NPZ + PDBs.

Local data/processed/allrmsf/{domain}.npz contains all 5,398 mdCATH domains
(320/348/379/413/450 K x 5 replicates, nm). This is faster and avoids
downloading ~60 GB of HDF5; PDB structures come from 183e/local dirs.
Schema matches 183e's mdcath_features_v6.parquet plus md_resseq/resseq aliases.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V6 = ROOT / "data/v6"
ALLRMSF = ROOT / "data/processed/allrmsf"
PDB_DIRS = [V6 / "structures/analysis/mdcath", V6 / "structures/singleframe/mdcath", V6 / "structures/mdcath", ROOT / "data/processed/domains"]

spec = importlib.util.spec_from_file_location("g183e", ROOT / "code/183e_fetch_mdcath_missing_domains.py")
g183e = importlib.util.module_from_spec(spec); spec.loader.exec_module(g183e)  # type: ignore

TEMPS = np.array([320.0, 348.0, 379.0])
W = (TEMPS - TEMPS.mean()) / np.sum((TEMPS - TEMPS.mean()) ** 2)

def find_pdb(dom: str):
    for d in PDB_DIRS:
        p = d / f"{dom}.pdb"
        if p.is_file() and p.stat().st_size > 200:
            return p
    return None

def main() -> int:
    man = pd.read_csv(V6 / "v6_cohort_manifest.tsv", sep="\t")
    doms = sorted(man.loc[man["md_atlas"] == "mdCATH", "md_entry_id"].astype(str).unique())
    dfs = []
    icc_rows = []
    n_pdb = 0
    for dom in doms:
        npz = ALLRMSF / f"{dom}.npz"
        if not npz.is_file():
            continue
        z = np.load(npz)
        try:
            r320 = np.stack([z[f"320_{i}"] for i in range(5)], axis=1).astype(float) * 10.0
            r348 = np.stack([z[f"348_{i}"] for i in range(5)], axis=1).astype(float) * 10.0
            r379 = np.stack([z[f"379_{i}"] for i in range(5)], axis=1).astype(float) * 10.0
        except KeyError:
            continue
        n_res = r320.shape[0]
        if n_res < 3:
            continue
        mean320 = np.nanmean(r320, axis=1)
        sd320 = np.nanstd(r320, axis=1, ddof=1)
        icc320 = g183e.one_way_icc_k(r320)
        slopes = W[0] * r320 + W[1] * r348 + W[2] * r379
        slope_mean = np.nanmean(slopes, axis=1)
        slope_sd = np.nanstd(slopes, axis=1, ddof=1)
        sign_cons = (np.all(slopes > 0, axis=1) | np.all(slopes < 0, axis=1)).astype(int)
        icc_slope = g183e.one_way_icc_k(slopes)
        # PDB-based residue numbering / chain / rSASA
        pdb = find_pdb(dom)
        res_df = None
        rsa = np.full(n_res, np.nan)
        cn12 = np.full(n_res, np.nan)
        if pdb is not None:
            res_df = g183e.parse_pdb_residues_from_text(pdb.read_text(errors="replace"))
            n_pdb += 1
            if len(res_df) >= n_res:
                res_df = res_df.iloc[:n_res].copy()
                rsa_i, cn12_i = g183e.compute_rsasa_and_cn12(pdb, res_df)
                rsa, cn12 = rsa_i, cn12_i
            else:
                # pad missing PDB residues with sequential placeholders
                res_df = pd.concat([res_df, pd.DataFrame([{
                    "md_res_idx": i + 1, "chain_id": "A", "pdb_resseq": i + 1,
                    "pdb_icode": "", "wt_aa": "X", "ca_x": np.nan, "ca_y": np.nan, "ca_z": np.nan
                } for i in range(len(res_df), n_res)])], ignore_index=True)
                rsa_i, cn12_i = g183e.compute_rsasa_and_cn12(pdb, res_df.iloc[:len(res_df)])
                rsa[:len(rsa_i)] = rsa_i; cn12[:len(cn12_i)] = cn12_i
        if res_df is None or len(res_df) < n_res:
            res_df = pd.DataFrame({
                "md_res_idx": np.arange(1, n_res + 1),
                "chain_id": "A",
                "pdb_resseq": np.arange(1, n_res + 1),
                "pdb_icode": "",
                "wt_aa": "X",
            })
        else:
            res_df = res_df.iloc[:n_res].reset_index(drop=True)
        df = pd.DataFrame({
            "md_entry_id": dom,
            "protein_id": dom,
            "md_res_idx": res_df["md_res_idx"].astype(int),
            "chain_id": res_df["chain_id"].astype(str),
            "pdb_resseq": res_df["pdb_resseq"].astype(int),
            "md_resseq": res_df["pdb_resseq"].astype(int),
            "resseq": res_df["pdb_resseq"].astype(int),
            "wt_aa": res_df["wt_aa"].astype(str),
            "rmsf_320k_r0": r320[:, 0], "rmsf_320k_r1": r320[:, 1],
            "rmsf_320k_r2": r320[:, 2], "rmsf_320k_r3": r320[:, 3], "rmsf_320k_r4": r320[:, 4],
            "rmsf_mdcath_320k_nvt": mean320,
            "rmsf_sd_320k": sd320,
            "slope_mdcath_320_379": slope_mean,
            "slope_sd_320_379": slope_sd,
            "sign_consistent_320_379": sign_cons,
            "rsa": rsa, "rSASA": rsa, "rsa_frame0": rsa,
            "cn12_ca": cn12,
            "is_buried_core": (rsa < 0.20).astype(float),
            "rank_rmsf_mdcath_320k_nvt": g183e.within_domain_rank_midpoint(mean320, sign=-1.0),
            "rank_slope_mdcath_320_379": g183e.within_domain_rank_midpoint(slope_mean, sign=-1.0),
            "rank_rsa": g183e.within_domain_rank_midpoint(rsa, sign=-1.0),
        })
        dfs.append(df)
        icc_rows.append({
            "md_entry_id": dom, "n_residues": n_res, "n_replicates_320k": 5,
            "icc_1_5_320k": icc320, "icc_1_5_slope_320_379": icc_slope,
            "median_rmsf_320k_A": float(np.nanmedian(mean320)),
            "rsa_coverage": float(np.mean(np.isfinite(rsa))),
            "has_pdb": pdb is not None,
            "source": "local_allrmsf_npz+local_or_183e_pdb",
        })
    out = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    out.to_parquet(V6 / "mdcath_features_v6.parquet", index=False)
    out.to_csv(V6 / "mdcath_features_v6.tsv", sep="\t", index=False)
    pd.DataFrame(icc_rows).to_csv(V6 / "mdcath_domain_icc_v6.tsv", sep="\t", index=False)
    print(f"wrote mdcath_features_v6: {len(out)} rows / {out['md_entry_id'].nunique()} domains; PDB matched {n_pdb}/{out['md_entry_id'].nunique()}")
    print("median ICC(1,5) 320K:", pd.DataFrame(icc_rows)["icc_1_5_320k"].median())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
