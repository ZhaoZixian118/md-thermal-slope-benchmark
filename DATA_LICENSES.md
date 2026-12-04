# Data, Model, and Code Licenses

## Repository Licensing Scope

- **Original analysis code (`code/`)**: Released under the **MIT License** (see `LICENSE`).
- **Derived benchmark tables and figure source data (`results/`, `figures/`)**: Released for academic reproducibility, **subject to the upstream license terms** of the primary databases below. Where derived metrics incorporate labels originating from non-commercial databases (FireProtDB 2.0, ProThermDB, ConSurf-DB), downstream users must comply with those non-commercial terms.
- **No raw third-party dumps are redistributed**: Raw dumps from FireProtDB 2.0, ProThermDB, Human Domainome 1.0, ConSurf-DB, mdCATH, SIFTS, UniProtKB, RCSB PDB, and pretrained model checkpoints are excluded. See `data/MANIFEST.md`.

## Upstream Datasets

| Dataset | Version / Scope Used | Source URL / DOI | Upstream License / Terms | Redistributed Here? |
|---|---|---|---|---|
| **mdCATH** | 5,398 CATH 4.2.0 S20 domains (320–450 K × 5 NVT replicates) | https://huggingface.co/datasets/compsciencelab/mdCATH ; https://doi.org/10.57967/hf/5055 | **CC BY 4.0** | No (HTTP Range retrieval) |
| **CATH** | v4.2.0 domain list & fold classes | https://www.cathdb.info/ | **CC BY 4.0** | No |
| **FireProtDB 2.0** | Release `2025-09-22` | https://loschmidt.chemi.muni.cz/fireprotdb/ | **Non-commercial / academic**; no third-party redistribution of raw dumps | **No (prohibited)** |
| **ProThermDB** | Originating in-vitro ΔΔG / ΔTm labels (via FireProtDB 2.0) | https://web.iitm.ac.in/bioinfo2/prothermdb/ | **CC BY-NC 4.0** (non-commercial) | **No** |
| **Human Domainome 1.0** | Originating in-cell abundance ddG labels (via FireProtDB 2.0) | https://doi.org/10.5281/zenodo.11043642 | Open-access Zenodo record (accessed via FireProtDB 2.0) | **No** |
| **SIFTS** | PDB chain-to-UniProtKB mappings | https://www.ebi.ac.uk/pdbe/docs/sifts/ | **CC BY 4.0** | No |
| **UniProtKB** | Canonical sequences & `ACT_SITE` / `METAL` / `BINDING` annotations | https://www.uniprot.org/ | **CC BY 4.0** | No |
| **RCSB PDB** | Experimental Cα B-factors & biological-assembly annotations | https://www.rcsb.org/ | **CC0 1.0 Universal** | No |
| **ConSurf-DB** | Precomputed per-site evolutionary rates (155/157 retained domains) | https://consurfdb.tau.ac.il/ | **Non-commercial / academic**; no third-party redistribution of raw dumps | **No (prohibited)** |

## Pretrained Model Repositories

| Model Family | Checkpoints Used | Source URL(s) | Code License | Weights License |
|---|---|---|---|---|
| **ESM-2** | `esm2_t12_35M`, `esm2_t33_650M_UR50D` (FP32) | https://github.com/facebookresearch/esm | **MIT** | **MIT** |
| **ProteinMPNN** | `v_48_020` (`num_edges=48`, 21-token alphabet) | https://github.com/dauparas/ProteinMPNN | **MIT** | **MIT** |
| **SeqDance / ESMDance** | Pretrained wild-type RMSF predictor checkpoints | Code: https://github.com/ShenLab/SeqDance ; Weights: https://huggingface.co/ChaoHou/SeqDance | **GNU GPL-3.0** | **MIT** |

**GPL-3.0 Isolation Notice**: Because `ShenLab/SeqDance` source code is licensed under GNU GPL-3.0 while its weights are MIT, no SeqDance/ESMDance source code is embedded or modified inside `code/`. Inference was performed externally against the installed upstream package and checkpoints; only derived per-residue scores are included.
