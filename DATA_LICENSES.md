# Data, Model, and Code Licenses

## Repository Licensing Scope

- **Original analysis code (`code/`)**: Released under the **MIT License** (see `LICENSE`).
- **Derived benchmark tables and figure source data (`results/`, `figures/`)**: Released for academic reproducibility, **subject to the upstream license terms** of the primary databases below. Where derived metrics incorporate labels originating from non-commercial databases (FireProtDB 2.0, ProThermDB), downstream users must comply with those non-commercial terms.
- **No raw third-party dumps are redistributed**: Raw dumps from FireProtDB 2.0, ProThermDB, mdCATH, ATLAS, MISATO, MegaScale, ProteinGym, SIFTS, UniProtKB, RCSB PDB, AlphaFold DB, and pretrained model checkpoints are excluded. See `data/MANIFEST.md`.

## Upstream Datasets

| Dataset | Version / Scope Used | Source URL / DOI | Upstream License / Terms | Redistributed Here? |
|---|---|---|---|---|
| **mdCATH** | 5,398 CATH 4.2.0 S20 domains (320–450 K × 5 NVT replicates) | https://huggingface.co/datasets/compsciencelab/mdCATH ; https://doi.org/10.57967/hf/5055 | **CC BY 4.0** | No (HTTP Range retrieval) |
| **CATH** | v4.2.0 domain list & fold classes | https://www.cathdb.info/ | **CC BY 4.0** | No |
| **ATLAS** | 81 chains, CHARMM36m 300 K NPT, 3 × 100 ns | https://doi.org/10.1093/nar/gkad1084 | **CC BY 4.0** (see source publication) | No |
| **MISATO** | 350 holo complexes, AMBER ff14SB/GAFF2, 300 K | https://doi.org/10.1038/s43588-024-00627-2 ; Zenodo 7711953 | **CC BY 4.0** (see source record) | No |
| **MegaScale** | cDNA display proteolysis ΔΔG | https://doi.org/10.1038/s41586-023-06328-6 | **See source publication/repository** | No |
| **ProteinGym** | DMS assays (Activity/Binding, Abundance) | https://doi.org/10.52202/075280-2810 | **Per-assay upstream terms** (see ProteinGym record) | No |
| **FireProtDB 2.0** | Release `2025-09-22` | https://loschmidt.chemi.muni.cz/fireprotdb/ | **Non-commercial / academic**; no third-party redistribution of raw dumps | **No (prohibited)** |
| **ProThermDB** | In-vitro ΔΔG / ΔTm labels (via FireProtDB 2.0) | https://web.iitm.ac.in/bioinfo2/prothermdb/ | **CC BY-NC 4.0** (non-commercial) | **No** |
| **AlphaFold DB** | v6 precomputed pLDDT lookup | https://alphafold.ebi.ac.uk/ | **CC BY 4.0** | No (summary coverage records only) |
| **SIFTS** | PDB chain-to-UniProtKB mappings | https://www.ebi.ac.uk/pdbe/docs/sifts/ | **CC BY 4.0** | No |
| **UniProtKB** | Canonical sequences & `ACT_SITE` / `METAL` / `BINDING` annotations | https://www.uniprot.org/ | **CC BY 4.0** | No |
| **RCSB PDB** | Experimental structures & biological assemblies | https://www.rcsb.org/ | **CC0 1.0 Universal** | No |
| **MMseqs2** | Sequence clustering | https://github.com/soedinglab/MMseqs2 | **GPL-3.0** (tool; not redistributed) | No |
| **Foldseek** | 3Di structural alphabet | https://github.com/steineggerlab/foldseek | **GPL-3.0** (tool; not redistributed) | No |

## Pretrained Model Repositories

| Model Family | Checkpoints Used | Source URL(s) | Code License | Weights License |
|---|---|---|---|---|
| **ESM-2** | `esm2_t33_650M_UR50D` | https://github.com/facebookresearch/esm | **MIT** | **MIT** |
| **ProteinMPNN** | `v_48_020` (`num_edges=48`, 21-token alphabet) | https://github.com/dauparas/ProteinMPNN | **MIT** | **MIT** |
| **ThermoMPNN** | MegaScale-trained stability model | https://github.com/Kuhlman-Lab/ThermoMPNN | **See upstream repository** | **See upstream repository** |
| **SaProt** | `SaProt_650M_AF2` | https://github.com/westlake-repl/SaProt | **See upstream repository** | **See upstream repository** |

**Copyleft isolation notice**: MMseqs2 and Foldseek (GPL-3.0) were used as external command-line tools only; no GPL source code is embedded in `code/`. Pretrained model weights are not redistributed in this repository.
