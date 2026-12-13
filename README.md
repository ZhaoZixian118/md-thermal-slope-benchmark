# Accuracy–cost design principles for combining equilibrium molecular dynamics and protein language models in mutation-site ranking

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24833826.svg)](https://doi.org/10.5281/zenodo.24833826)

Archived releases: v1.2.1 at [10.5281/zenodo.25157239](https://doi.org/10.5281/zenodo.25157239); v1.2.0 at [10.5281/zenodo.25157155](https://doi.org/10.5281/zenodo.25157155); v1.1.0 at [10.5281/zenodo.25070101](https://doi.org/10.5281/zenodo.25070101); v1.0.0 at [10.5281/zenodo.24833827](https://doi.org/10.5281/zenodo.24833827).

Analysis code, derived benchmark tables, and reproduction instructions evaluating whether multi-temperature molecular dynamics (MD) thermal fluctuation slopes (dRMSF/dT) and wild-type trajectory-distilled protein language models improve per-residue mutation-site ranking over fast static, evolutionary, and single-temperature baselines.


## Overview

Across 5,398 CATH domains from mdCATH (five temperatures, five independent trajectories each) and 24,158 single-point substitutions from Human Domainome in-cell abundance (22,878 substitutions) and ProTherm in-vitro stability (1,280 substitutions) mapped onto 157 sequence-verified domains (18,363 residues, 145 proteins), the pre-specified thermal slope t-statistic ranks at chance (AUROC 0.49-0.52; permutation p = 0.75-0.84).

<p align="center"><img src="figures/fig1_concept.png" width="100%" alt="Figure 1"></p>
<p align="center"><em>Figure 1. Thermal-slope workflow and the accuracy–cost context of the benchmark.</em></p>


Three linked biophysical and statistical limits drive this behavior:

1. **Low folded-state repeatability**: five-replicate intraclass correlation (ICC) for the 320-379 K slope has a library-wide median of 0.494 (24.1% negative) versus 0.948 (0.2% negative) for single-temperature 320 K RMSF.
2. **Temperature-span unfolding trade-off**: widening the fitted window from 320-379 K to 320-450 K raises median slope ICC across the 157 labeled domains (0.444 to 0.783) only by sampling thermal unfolding, reducing Domainome AUROC from 0.645 to 0.528.
3. **Multiplicative heteroscedasticity**: replicate standard deviation scales with slope magnitude (SD proportional to |slope|^0.74, R^2 = 0.60), causing unmoderated t-statistic normalization to erase amplitude signal (AUROC 0.644 to 0.510). Empirical-Bayes variance moderation restores 0.604, but neither moderation nor harmonic scaling (RMSF^2 proportional to T, AUROC 0.683) reaches 320 K RMSF (0.761).

<p align="center"><img src="figures/fig2_phase_diagram.png" width="100%" alt="Figure 2"></p>
<p align="center"><em>Figure 2. The 5,398-domain phase diagram separating slope repeatability from label validity.</em></p>


On matched sites, 1-s static and zero-shot controls outperform multi-temperature slopes and wild-type trajectory-distilled surrogates (ESMDance, SeqDance). Rather than overwriting frozen language-model representations via trajectory distillation, zero-parameter equal-weight rank fusion with 320 K RMSF improves joint ranking across both 35M and 650M ESM-2 backbones, while 320 K RMSF retains stand-alone signal inside the buried core.

## Key quantitative findings

| Method / feature | Category | Domainome AUROC (18 proteins, 661 sites) | ProTherm abs(ddG) >= 1.0 AUROC (22 proteins, 374 sites) |
|---|---|---:|---:|
| Static RSA | 3D static (~1 s) | **0.863** | **0.739** |
| ProteinMPNN backbone-only entropy | 3D inverse folding (~1.3 s) | **0.806** | **0.712** |
| ESM-2 35M masked marginal entropy | Zero-shot pLM (~1 s) | **0.802** | 0.500 |
| ESM-2 650M FP32 masked marginal entropy | Zero-shot pLM (~3.4 s) | 0.689 | **0.644** |
| 320 K RMSF | Single-temperature MD (5 x <=500 ns) | 0.761 | 0.700 |
| Raw OLS thermal slope (320-379 K) | Multi-temperature MD (15 x <=500 ns) | 0.644 | 0.621 |
| ESMDance | Wild-type trajectory distillation | 0.597 | 0.644 |
| A1 35M (ESM-2 35M + 320 K RMSF) | Zero-parameter rank fusion | **0.844** | 0.634 |
| A1 650M (ESM-2 650M + 320 K RMSF) | Zero-parameter rank fusion | **0.776** | **0.721** |

Inside the buried core (Domainome buried tercile, 15 proteins, 211 sites), 320 K RMSF retains stand-alone ranking signal (tie-aware AUROC **0.630**, p = 0.002).

<p align="center"><img src="figures/fig10_pareto_sop.png" width="100%" alt="Figure 10"></p>
<p align="center"><em>Figure 10. Accuracy–cost Pareto front and the two-stage screening protocol.</em></p>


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
│   └── MANIFEST.md
├── code/
├── results/
└── figures/
```

Raw third-party database dumps (FireProtDB 2.0, ProThermDB, ConSurf-DB, mdCATH HDF5 files), pretrained model checkpoints, and the GPL-3.0 SeqDance/ESMDance inference source are excluded; derived per-residue scores are in `results/`. See `data/MANIFEST.md` and `DATA_LICENSES.md`.

## Software environment and quick start

Core analyses used **Python 3.13**, **NumPy 2.4.6**, **SciPy 1.17.1**, **h5py 3.16.0**, and **Biopython**. Bootstrap and permutation routines use fixed seeds documented in `code/`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install numpy==2.4.6 scipy==1.17.1 h5py==3.16.0 biopython matplotlib pandas scikit-learn
```

Verify all tables and figures from the committed derived tables in `results/` and `figures/`, or rebuild from upstream databases following `data/MANIFEST.md` and `REPRODUCE.md`. mdCATH is queried via HTTP Range requests, transferring a small fraction of each HDF5 file instead of the full archive.

## Citation and license

- **Code**: MIT License (see `LICENSE`).
- **Derived tables and figure source data**: academic reproducibility use, subject to upstream terms in `DATA_LICENSES.md`.
- **Upstream datasets and pretrained weights**: not redistributed in raw form.

```bibtex
@misc{meltslope_dyn_2026,
  author       = {[Author Name(s)]},
  title        = {Accuracy–cost design principles for combining equilibrium molecular dynamics and protein language models in mutation-site ranking},
  year         = {2026},
  howpublished = {GitHub repository and Zenodo archive},
  doi          = {10.5281/zenodo.25070101},
  url          = {https://github.com/ZhaoZixian118/md-thermal-slope-benchmark}
}
```
