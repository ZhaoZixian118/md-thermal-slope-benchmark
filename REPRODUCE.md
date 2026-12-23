# REPRODUCE — MeltSlope-Dyn

This document describes how to regenerate the 12 figures and the main derived result tables from the files in this repository. It uses repository-relative paths only.

Environment: Python 3.13; NumPy 2.4.6; SciPy 1.17.1; h5py 3.16.0; Biopython; pandas; Matplotlib; Pillow. Core statistical and figure reproduction runs on CPU. Model-scoring stages (ThermoMPNN, SaProt, ESM-2, ProteinMPNN) were run separately with GPU inference and are not required to regenerate figures from the committed derived tables.

## 0. External data (not redistributed in this repository)

| Dataset / model | Version / scope | Access |
|---|---|---|
| mdCATH | CATH 4.2.0 S20 domains; 5,398 domains; 320–450 K × 5 NVT replicates; 5,398-domain ICC summaries and 185 retrieved domains in the benchmark | https://huggingface.co/datasets/compsciencelab/mdCATH ; DOI 10.57967/hf/5055 ; CATH v4.2.0 at https://www.cathdb.info/ |
| ATLAS | CHARMM36m, 300 K NPT, 81 full-length chains, 3 × 100 ns replicates | Vander Meersche et al. 2024, DOI 10.1093/nar/gkad1084 |
| MISATO | AMBER ff14SB/GAFF2, 300 K holo complexes, 350 complexes in the benchmark; 10 ns production RMSF | Siebenmorgen et al. 2024, DOI 10.1038/s43588-024-00627-2 ; Zenodo 7711953 / Hugging Face `StructureCloud/MISATO_MD` |
| MegaScale | cDNA display proteolysis ΔΔG | Tsuboyama et al. 2023, DOI 10.1038/s41586-023-06328-6 |
| ProteinGym | Deep mutational scanning assays (Activity/Binding, Abundance) | Notin et al. 2023, DOI 10.52202/075280-2810 |
| FireProtDB 2.0 | Release 2025-09-22; manually curated ΔΔG and ΔTm | https://loschmidt.chemi.muni.cz/fireprotdb/ |
| ProThermDB | Accessed through FireProtDB 2.0 | https://web.iitm.ac.in/bioinfo2/prothermdb/ |
| AlphaFold DB v6 | Precomputed pLDDT lookup for residue coverage | https://alphafold.ebi.ac.uk/ |
| SIFTS / UniProtKB / RCSB PDB | Chain mapping, canonical sequences, structures | https://www.ebi.ac.uk/pdbe/docs/sifts/ ; https://www.uniprot.org/ ; https://www.rcsb.org/ |
| ESM-2 650M | `esm2_t33_650M_UR50D` | https://github.com/facebookresearch/esm |
| ProteinMPNN | `v_48_020` | https://github.com/dauparas/ProteinMPNN |
| ThermoMPNN | Transfer-learning stability predictor | https://github.com/Kuhlman-Lab/ThermoMPNN |
| SaProt 650M | `SaProt_650M_AF2` (requires Foldseek 3Di encoding) | https://github.com/westlake-repl/SaProt ; https://github.com/steineggerlab/foldseek |
| MMseqs2 | 30% sequence-identity clustering | https://github.com/soedinglab/MMseqs2 |

See `data/MANIFEST.md` and `DATA_LICENSES.md` for upstream terms. The repository contains the derived tables required to regenerate all figures; raw trajectories and model weights are excluded.

## 1. Regenerate the 12 figures from committed derived tables (no raw data needed)

All figure scripts read tables from `results/ncs_v7/` and write PDF + 300-dpi PNG files to `figures/`. Default paths are repository-relative. To write test outputs elsewhere, set `MELTSLOPE_OUT_DIR=/path/to/out` or pass `--out-dir`.

```bash
# Main figures
python3 code/make_fig1_hero_workflow.py
python3 code/make_fig2_pareto_leaderboard.py
python3 code/make_fig3_context_niches.py
python3 code/make_fig4_nested_cv_routing.py
python3 code/make_fig5_law1_reliability.py
python3 code/make_fig6_law3_eb_moderation.py

# Extended Data figures
python3 code/v71_ncs_ed_figs_1_3.py
python3 code/v71_ncs_ed_figs_4_6.py
```

Figure map:

| Figure | Output file | Script | Principal input tables in `results/ncs_v7/` |
|---|---|---|---|
| Main Fig. 1 | `figures/fig_ncs_1.pdf/.png` | `code/make_fig1_hero_workflow.py` | `mdcath_5398_icc_summary.tsv`, `mdcath_5398_eb_scaling.tsv`, `atlas_domain_icc.tsv`, `atlas_features.tsv`, `ncs_cross_atlas_scaling_generalization.json`, `panel_a1_pymol.png` |
| Main Fig. 2 | `figures/fig_ncs_2.pdf/.png` | `code/make_fig2_pareto_leaderboard.py` | `test_a_global_pareto.tsv` |
| Main Fig. 3 | `figures/fig_ncs_3.pdf/.png` | `code/make_fig3_context_niches.py` | `test_b_ncs_dedup_summary.tsv`, `test_c_ncs_full_covariates.tsv` |
| Main Fig. 4 | `figures/fig_ncs_4.pdf/.png` | `code/make_fig4_nested_cv_routing.py` | `test_d_ncs_true_nested_cv.tsv`, `ncs_compute_cost_ledger.tsv` |
| Main Fig. 5 | `figures/fig_ncs_5.pdf/.png` | `code/make_fig5_law1_reliability.py` | `mdcath_5398_icc_summary.tsv`, `atlas_domain_icc.tsv`, `ncs_cross_atlas_scaling_generalization.json` |
| Main Fig. 6 | `figures/fig_ncs_6.pdf/.png` | `code/make_fig6_law3_eb_moderation.py` | `mdcath_5398_eb_scaling.tsv`, `ncs_cross_atlas_scaling_generalization.tsv/.json` |
| Extended Data Fig. 1 | `figures/ed_fig_ncs_1.pdf/.png` | `code/v71_ncs_ed_figs_1_3.py` | `test_a_global_pareto.tsv`, `v6_cohort_summary.json`, `v6_master_metrics.json`, `exp_labels_summary_v6.json` |
| Extended Data Fig. 2 | `figures/ed_fig_ncs_2.pdf/.png` | `code/v71_ncs_ed_figs_1_3.py` | `test_a_global_pareto.tsv` |
| Extended Data Fig. 3 | `figures/ed_fig_ncs_3.pdf/.png` | `code/v71_ncs_ed_figs_4_6.py` | `test_b_ncs_dedup_summary.tsv`, `plddt_fill_audit.json` |
| Extended Data Fig. 4 | `figures/ed_fig_ncs_4.pdf/.png` | `code/v71_ncs_ed_figs_4_6.py` | `test_d_ncs_fold_audit.tsv`, `ncs_compute_cost_ledger.tsv` |
| Extended Data Fig. 5 | `figures/ed_fig_ncs_5.pdf/.png` | `code/v71_ncs_ed_figs_4_6.py` | `test_a_global_pareto.tsv`, `test_b_cross_forcefield_per_protein.tsv`, `figures/legacy_sources/fig06_07_sampling_limits_rebuild.pdf` |
| Extended Data Fig. 6 | `figures/ed_fig_ncs_6.pdf/.png` | `code/v71_ncs_ed_figs_1_3.py` | `ncs_cross_atlas_scaling_generalization.json`, `figures/legacy_sources/fig3_encoding.pdf` |

`figures/legacy_sources/` keeps the two earlier source PDFs used only for cropped panels in Extended Data Figs. 5 and 6. The PyMOL source composite for Main Fig. 1a1 can be regenerated with:

```bash
pymol -cq code/render_panel_a1_2lfeA00.pml -- data/structures/2lfeA00.pdb results/ncs_v7/panel_a1_pymol.png
```

## 2. Rebuild the derived tables from upstream data

Raw downloads and intermediate structures are not committed. The scripts below are the analysis pipeline; each accepts `--help` and uses paths under `data/` and `results/` relative to the repository root.

### 2.1 Cohort manifest and cross-atlas pairing

| Step | Script | Output |
|---|---|---|
| 1 | `code/181_build_v6_cohort_manifest.py --pairs-tsv <overlap_pairs_verified.tsv> --out-dir data/v6 --fp-mutations-tsv data/raw/fp_mutations.tsv --cluster-backend mmseqs` | `data/v6/v6_cohort_manifest.tsv`, `v6_cohort_clusters_30pct.tsv`, `v6_cross_ff_pairs.tsv`, `v6_holo_targets.tsv`, `v6_cohort_summary.json` |
| 2 | `code/182_fetch_atlas_features.py --overlap-tsv <overlap_pairs_verified.tsv> --out-dir data/v6 --exp-seqs-tsv data/v6/exp_wt_sequences.tsv` | `atlas_features.tsv`, `atlas_domain_icc.tsv`, `atlas_exp_residue_map.tsv` |
| 3 | `code/183_fetch_misato_holo_features.py` or `code/183b_fetch_misato_holo_features_hf.py` | `data/v6/misato_holo_features.tsv` |
| 4 | `code/183e_fetch_mdcath_missing_domains.py` / `code/183g_build_mdcath_features_local.py` | `data/v6/mdcath_features_v6.tsv`, `mdcath_domain_icc_v6.tsv` |

### 2.2 Experimental labels and residue alignment

| Step | Script | Output |
|---|---|---|
| 5 | `code/184_prepare_exp_labels_v6.py` (optionally `--self-test` first) | unified MegaScale, ProteinGym, and FireProtDB site labels under `data/v6/` |
| 6 | `code/184a_finalize_v6_labels_phase1.py` | Phase-1 label tables and exclusion flags |
| 7 | `code/184b_align_md_to_exp_v6.py` | `data/v6/v6_unified_md_exp_sites.parquet` and residue-alignment audit |

### 2.3 Modern baselines and structure preparation

| Step | Script | Output |
|---|---|---|
| 8 | `code/185a_prepare_singleframe_pdbs.py`, `code/185c_prepare_analysis_pdbs.py`, `code/185d_verify_foldseek_alignment.py` | analysis-ready single-frame PDBs and alignment audit |
| 9 | `code/185_run_modern_baselines_v6.py --manifest data/v6/v6_manifest_for_185.tsv --out-dir results/v6_baselines --stages all` | `results/v6_baselines/` stage tables (RSA, pLDDT, ProteinMPNN, ThermoMPNN, ESM-2, SaProt) and timings |
| 10 | `code/185b_fill_plddt_fallback.py` | AFDB v6 pLDDT coverage audit (`results/v6_baselines/plddt_fill_audit.json`) |
| 11 | `code/186a_prepare_v6_tables.py` | `results/v6_tables/exp_site_labels_v6.tsv`, `modern_baselines_v6.tsv` |

### 2.4 Statistics and NCS table generation

| Step | Script | Output |
|---|---|---|
| 12 | `code/186_analyze_v6_benchmarks.py --data-dir results/v6_tables --out-dir results/v6_stats` | global Pareto, paired tests, cross-force-field, and nested-CV summaries |
| 13 | `code/186b_ncs_statistical_upgrades.py --repo-root .` | `test_b_ncs_dedup_summary.tsv`, `test_c_ncs_full_covariates.tsv`, audit JSON |
| 14 | `code/186c_true_nested_cv_and_compute_ledger.py --data-dir results/v6_tables --out-dir results/v6_stats` | `test_d_ncs_true_nested_cv.tsv`, `test_d_ncs_fold_audit.tsv`, `ncs_compute_cost_ledger.tsv` |
| 15 | `code/186d_cross_atlas_scaling_generalization.py --data-dir data/v6 --out-dir results/v6_stats` | `ncs_cross_atlas_scaling_generalization.tsv/.json`, `mdcath_5398_icc_summary.tsv`, `mdcath_5398_eb_scaling.tsv` |
| 16 | `code/186a_prepare_v6_tables_ncs.py --mode all` | NCS main/Extended Data tables and LaTeX macros |

The committed `results/ncs_v7/` directory is the frozen output of this pipeline used for the 12-figure analysis. Large per-residue/per-site products are gzip-compressed; decompress with `gunzip -k <file>.gz` before use.

## 3. Committed derived table inventory (`results/ncs_v7/`)

- **Cohort and curation:** `v6_cohort_manifest.tsv`, `v6_cohort_clusters_30pct.tsv`, `v6_cohort_summary.json`, `v6_dedup_audit.json`, `exp_labels_summary_v6.json`, `exp_protein_summary_v6.tsv`.
- **Features and scaling:** `atlas_features.tsv`, `atlas_domain_icc.tsv`, `mdcath_domain_icc_v6.tsv`, `mdcath_5398_icc_summary.tsv`, `mdcath_5398_eb_scaling.tsv`, `ncs_cross_atlas_scaling_generalization.tsv/.json`, `mdcath_features_v6.tsv.gz`, `misato_holo_features.tsv.gz`.
- **Predictions and labels:** `exp_site_labels_v6.tsv.gz`, `modern_baselines_v6.tsv.gz`.
- **Statistical outputs:** `test_a_global_pareto.tsv`, `test_a_pairwise_stats.tsv`, `test_b_ncs_dedup_summary.tsv`, `test_b_cross_forcefield_per_protein.tsv`, `test_b_cross_forcefield_paired.tsv`, `test_b_ff_rmsf_agreement.tsv`, `test_c_ncs_full_covariates.tsv`, `test_c_holo_and_core_orthogonal.tsv`, `test_d_ncs_true_nested_cv.tsv`, `test_d_ncs_fold_audit.tsv`, `test_d_nested_cv_fusion_and_triage.tsv`, `ncs_compute_cost_ledger.tsv/.json`, `plddt_fill_audit.json`, `v6_master_metrics.json`, `v6_master_summary.json`, decision-rule JSON files.
- **Figure assets:** `panel_a1_pymol.png`, `full_library_summary.tsv`.

## 4. Checks

- Figure scripts print text-overlap and canvas-clipping counts; the committed run has 0 overlaps and 0 clipping events for all 12 figures.
- Every figure PDF/PNG in `figures/` should be reproducible from the files in `results/ncs_v7/` and `figures/legacy_sources/`.
- File checksums and byte sizes for all tracked files are in `FILE_MANIFEST.tsv`.
