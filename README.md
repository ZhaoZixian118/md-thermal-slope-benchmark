# Scaling laws reveal when molecular dynamics adds predictive signal in protein engineering

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24833826.svg)](https://doi.org/10.5281/zenodo.24833826)

Archived releases: v1.4.0 at [10.5281/zenodo.25581024](https://doi.org/10.5281/zenodo.25581024); v1.3.0 at [10.5281/zenodo.25248387](https://doi.org/10.5281/zenodo.25248387); v1.2.1 at [10.5281/zenodo.25157239](https://doi.org/10.5281/zenodo.25157239); v1.2.0 at [10.5281/zenodo.25157155](https://doi.org/10.5281/zenodo.25157155); v1.1.0 at [10.5281/zenodo.25070101](https://doi.org/10.5281/zenodo.25070101); v1.0.0 at [10.5281/zenodo.24833827](https://doi.org/10.5281/zenodo.24833827).

Analysis code, derived benchmark tables, figures, and reproduction instructions for a multi-atlas benchmark of when explicit-solvent molecular dynamics (MD) adds predictive signal over fast structure-aware predictors in protein engineering.

## Overview

Across 5,398 mdCATH domains, 81 ATLAS chains, 350 MISATO holo complexes, and 161 curated experimental assays (144 UniProt proteins, 124 30%-identity clusters, and 25,488 mapped sites) spanning 14 matched atlas × benchmark × assay strata, this repository benchmarks static and pretrained predictors against explicit-solvent MD and derives three empirical scaling laws that define when MD adds signal.

1. **Law 1 — single-temperature fluctuations converge rapidly, whereas thermal slopes do not.** Five-replicate single-temperature RMSF reaches median ICC(1,5) = 0.948 in mdCATH at 320 K and ICC(1,3) = 0.931 in ATLAS at 300 K, outperforming three-temperature (3-T) sweeps (Δρ = +0.246, p = 0.0001) while saving 68% compute. By contrast, resolving 320–379 K thermal slopes (ICC(1,5) = 0.494) requires ~20.5 replicates, and wider spans enter unfolding above 379 K (κ = 0.507 versus the harmonic value 0.843 for 320–450 K).
2. **Law 2 — fluctuations track static burial geometry, while molecular context outweighs force-field choice.** Within-protein backbone RMSF correlates with static relative solvent accessibility (RSA) at median ρ = 0.627 in ATLAS and 0.619 in MISATO; pairwise cross-force-field RMSF profiles remain conserved (median ρ = 0.665–0.679), yet 0/8 paired comparisons establish TOST equivalence at ±0.03. Packing geometry therefore predicts bulk native-state flexibility, and explicit MD is reserved for contexts where static burial geometry lacks information.
3. **Law 3 — multiplicative heteroscedasticity requires empirical-Bayes variance moderation.** Replicate SD scales with signal magnitude: SD ∝ |slope|^0.74 in mdCATH (R² = 0.60) and SD ∝ RMSF^1.560 in ATLAS. Dividing by unmoderated replicate SD inverts the burial signal to ρ = −0.063; empirical-Bayes variance moderation with a constant prior (d₀ = 3.0, s₀² = 0.0271) restores the burial–dynamics correlation to ρ = +0.409 (a +0.472 gain) and stabilizes variance-weighted amplitudes.

<p align="center"><img src="figures/fig_ncs_1.png" width="100%" alt="Figure 1"></p>
<p align="center"><em>Figure 1. Empirical scaling laws and selective two-stage routing for explicit-solvent MD triage.</em></p>

Fast Stage-1 predictors (1.0–5.5 GPU-s per protein) outperform standalone explicit MD in 14/14 strata (Δρ = +0.079 to +0.486) and lead overall in 11/14 strata by Spearman ρ. Pairing Stage-1 models with L2-regularized simplex fusion (mean MD weight w_MD ≤ 0.040) and selective single-temperature routing cuts MD compute by 75–90% versus single-temperature runs and 92.0–96.8% versus 3-T sweeps, with 0/11 BH-FDR-significant accuracy losses. The 27,076 GPU-h Stage-1 pretraining cost breaks even after 22.6 proteins versus 3-T sweeps or 70.5 proteins versus single-temperature 320 K MD.

<p align="center"><img src="figures/fig_ncs_2.png" width="100%" alt="Figure 2"></p>
<p align="center"><em>Figure 2. Fast structure-aware models lead accuracy per GPU-second across six orders of magnitude in compute.</em></p>

Boundary tests localize the remaining value of explicit MD to ion-retained metal pockets (apo residual +0.095) and buried holo abundance cores (tentative +0.079, q = 0.030; sign-flip p = 0.080), while supporting a two-stage screening protocol that stops after Stage-1 for 75–90% of targets and escalates 10–25% to targeted single-temperature MD.

<p align="center"><img src="figures/fig_ncs_4.png" width="100%" alt="Figure 4"></p>
<p align="center"><em>Figure 4. Selective two-stage routing cuts MD compute 75–96.8% while preserving accuracy under nested cross-validation.</em></p>

## Selected quantitative findings

| Result | Reported value |
|---|---|
| Curated benchmark cohort | 161 assay entries, 144 UniProt proteins, 124 clusters at 30% identity, 25,488 sites, 14 strata |
| Single-temperature repeatability | ATLAS ICC(1,3) = 0.931; mdCATH 320 K ICC(1,5) = 0.948 |
| 3-T thermal-slope repeatability | mdCATH ICC(1,5) = 0.494; ~20.5 replicates required for ICC = 0.80 |
| Unfolding boundary | κ = 0.507 versus harmonic 0.843 (320–450 K); 1,236/5,398 domains rescued above ICC 0.80 |
| Burial–flexibility coupling | median within-protein RMSF–RSA ρ = 0.627 (ATLAS), 0.619 (MISATO) |
| Cross-force-field conservation | median RMSF ρ = 0.665–0.679; 0/8 TOST-equivalent comparisons |
| Heteroscedastic noise scaling | mdCATH SD ∝ |slope|^0.74; ATLAS SD ∝ RMSF^1.560 |
| Empirical-Bayes recovery | burial correlation ρ: −0.063 → +0.409 (+0.472) |
| Stage-1 versus standalone MD | 14/14 strata by Δρ; 11/14 strata led by ρ; 12/14 by tie-aware AUROC |
| Regularized fusion and routing | w_MD ≤ 0.040; 0/11 BH-FDR losses; 75–90% versus single-T; 92.0–96.8% versus 3-T |
| Pretraining break-even | 22.6 proteins versus 3-T sweeps; 70.5 proteins versus 320 K MD |

## Repository structure

```text
md-thermal-slope-benchmark/
├── README.md
├── LICENSE
├── DATA_LICENSES.md
├── REPRODUCE.md
├── FILE_MANIFEST.tsv
├── .gitignore
├── data/
│   ├── MANIFEST.md
│   └── structures/2lfeA00.pdb
├── code/
├── results/
│   └── ncs_v7/
└── figures/
    └── legacy_sources/
```

`results/ncs_v7/` contains the derived analysis tables, statistical outputs, cohort manifests, and metadata used by the current 12-figure analysis (six main figures and six Extended Data figures). The larger per-residue/per-site tables (`exp_site_labels_v6.tsv.gz`, `modern_baselines_v6.tsv.gz`, `mdcath_features_v6.tsv.gz`, `misato_holo_features.tsv.gz`) are stored gzip-compressed. Earlier derived tables from prior revisions remain under `results/`; `figures/legacy_sources/` retains the two source PDFs used only for crop panels in the Extended Data figures.

Raw third-party database dumps (mdCATH HDF5 files, raw ATLAS and MISATO archives, FireProtDB/ProThermDB tables, ProteinGym/MSA archives), pretrained model checkpoints, and the GPL-3.0 SeqDance source are excluded; derived scores and tables are deposited here. See `data/MANIFEST.md`, `DATA_LICENSES.md`, and `REPRODUCE.md`.

## Software environment and quick start

Core analyses used **Python 3.13**, **NumPy 2.4.6**, **SciPy 1.17.1**, **h5py 3.16.0**, **Biopython**, **pandas**, **Matplotlib**, and **Pillow**. Bootstrap and permutation routines use fixed seeds documented in `code/`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy==2.4.6 scipy==1.17.1 h5py==3.16.0 biopython matplotlib pandas pillow scikit-learn
```

Regenerate the 12 figures from the committed derived tables with repository-relative paths:

```bash
python3 code/make_fig1_hero_workflow.py
python3 code/make_fig2_pareto_leaderboard.py
python3 code/make_fig3_context_niches.py
python3 code/make_fig4_nested_cv_routing.py
python3 code/make_fig5_law1_reliability.py
python3 code/make_fig6_law3_eb_moderation.py
python3 code/v71_ncs_ed_figs_1_3.py
python3 code/v71_ncs_ed_figs_4_6.py
```

The figure scripts read from `results/ncs_v7/` and write PDF/PNG files to `figures/` by default; `MELTSLOPE_DATA_DIR` and `MELTSLOPE_OUT_DIR` override those paths. The PyMOL-rendered source panel can be regenerated with `code/render_panel_a1_2lfeA00.pml` and the included `data/structures/2lfeA00.pdb` (or `figures/` uses the committed `results/ncs_v7/panel_a1_pymol.png` composite). Verify all tables and figures from the committed derived tables in `results/` and `figures/`, or rebuild from upstream databases following `data/MANIFEST.md` and `REPRODUCE.md`.

## Citation and license

- **Code**: MIT License (see `LICENSE`).
- **Derived tables and figure source data**: academic reproducibility use, subject to upstream terms in `DATA_LICENSES.md`.
- **Upstream datasets and pretrained weights**: not redistributed in raw form.

```bibtex
@misc{meltslope_dyn_2026,
  author       = {[Author Name(s)]},
  title        = {Scaling laws reveal when molecular dynamics adds predictive signal in protein engineering},
  year         = {2026},
  howpublished = {GitHub repository and Zenodo archive},
  doi          = {10.5281/zenodo.25581024},
  url          = {https://github.com/ZhaoZixian118/md-thermal-slope-benchmark}
}
```
