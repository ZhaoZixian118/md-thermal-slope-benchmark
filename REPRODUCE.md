# REPRODUCE — MeltSlope-Dyn

> 目标：**不看对话历史**，只按本文件就能从公开数据重跑出论文里的每一个数字。
> 环境：Python 3.13；numpy 2.4.6；scipy 1.17.1；h5py 3.16.0；Biopython；matplotlib 3.10.9。**全程 CPU，无需 GPU。**

## 0. 外部数据（需自行下载，不在仓库内）

| 数据 | 地址 | 落到哪 |
|---|---|---|
| mdCATH 域索引 | `https://huggingface.co/api/datasets/compsciencelab/mdCATH/tree/main/data`（由脚本分页拉取） | `data/raw/mdcath_meta/mdcath_domain_index.csv` |
| mdCATH 每个域的 HDF5 | `https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_<DOM>.h5`（**用 HTTP Range 只读，不整包下载**） | `data/processed/domains*/` |
| SIFTS PDB↔UniProt | `https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz` | `data/sifts/`（共享只读） |
| SIFTS CATH↔UniProt | `https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/csv/pdb_chain_cath_uniprot.csv.gz` | `data/raw/sifts/` |
| UniProt canonical 序列 | `https://rest.uniprot.org/uniprotkb/search?query=accession:(...)&format=fasta` | `data/raw/uniprot_canonical.fasta` |
| FireProtDB 2.0 dump | `https://loschmidt.chemi.muni.cz/static/fireprotdb/fireprotdb_dump_2025_09_22.zip` | 共享只读 `data/fireprotdb_dump_2025_09_22/extracted/` |

## 1. 按顺序执行

| 步骤 | 命令 | 产出 | 耗时 |
|---|---|---|---|
| 1 | `python3 -I code/00_fetch_mdcath_index.py data/raw/mdcath_meta/mdcath_domain_index.csv` | 5,398 域索引 | <1 min |
| 2 | `python3 -I code/01_build_fp_mutations.py data/raw/fp_mutations.tsv` | 4,298,090 条替换 | ~10 min |
| 3 | `python3 -I code/02_intersect_fp_mdcath.py` | `results/intersect_fp_mdcath.tsv`（180 蛋白） | ~2 min |
| 4 | `python3 -I code/03_count_candidate_domains.py` | `results/candidate_domains.tsv`（185 域） | ~2 min |
| 5 | `python3 -I code/04_fetch_domain_data.py results/candidate_domains.tsv 20` | `data/processed/domains/`（三温度） | **~5 min** |
| 6 | `python3 -I code/17_fetch_all_temps.py` | `data/processed/domains5/`（五温度） | ~60 min（HF 限流时更久） |
| 7 | `python3 -I code/06_map_domain_residues.py` | `results/domain_residue_map.tsv` | ~3 min |
| 8 | `python3 -I code/39_fix_mapping.py` | `results/domain_assignment_fixed.tsv`（157 域） | ~5 min |
| 9 | `python3 -I code/12_build_labels.py` | `data/raw/fp_labels.tsv` | ~10 min |
| 10 | `python3 -I code/08_residue_slopes.py` | `results/residue_slopes.tsv` | ~1 min |
| 11 | `python3 -I code/38_final_analysis.py` | `results/final_analysis.json`（**主结果**） | ~15 min（10,000 次置换） |
| 12 | `python3 -I code/40_reliability_retained.py` | `results/reliability_retained*.tsv`、`figures/fig1_icc_source.csv` | ~5 min |
| 13 | `python3 -I code/45_label_counts.py` | `results/label_counts.tsv`（**Table S0 的来源**） | <1 min |
| 14 | `python3 -I code/20_slope_vs_rmsf_by_temp.py` | `figures/fig2_slope_vs_rmsf_source.csv` | ~3 min |
| 15 | `python3 -I code/31_difference_formula_check.py` | `results/difference_formula_check.tsv` | ~3 min |
| 16 | `python3 -I code/33_out_of_sample_check.py` | `results/out_of_sample_formula.tsv` | ~3 min |
| 17 | `python3 -I code/23_partial_and_r2.py`、`code/24_collinearity_check.py` | `results/partial_correlations.tsv`、`results/collinearity.tsv` | ~2 min |
| 18 | `python3 -I code/29_mde.py`、`code/28_sensitivity_R1_R4.py` | `results/mde.tsv`、`results/sensitivity_R1_R4.tsv` | ~3 min |
| 19 | `python3 -I code/32_fig1_data.py`（可选，40 已覆盖）→ `python3 -I code/34_make_figures.py` | `figures/*.pdf`、`*.png` | ~1 min |

**总耗时约 1.5–2 小时**（第 6 步受 HuggingFace 限流影响最大）。

## 2. 每张表/每个图的来源

| 论文中的东西 | 由哪一步生成 |
|---|---|
| Table S0（纳入漏斗） | 步骤 1–13；计数汇总在 `results/label_counts.tsv` |
| Table 1 A（可重复性） | 步骤 12 |
| Table 1 B/C/D（主终点、配对检验、各特征判别力） | 步骤 11 |
| Table 1 E（信息含量） | 步骤 14–17 |
| Table 1 F（采样预算） | 步骤 12 |
| 图件（Fig. 1–10、Fig. S1–S5） | 见 `figures/`；绘图输入在 `results/figure_data/` 与 `figures/*_source.csv`。部分图由 `code/` 中的分析脚本加派生表生成，合成排版见各图文件名。 |
| 新颖性检索（Table S1） | `code/25_novelty_search.py`、`code/27_funnel_final.py`（需联网，约 5 min） |


## 2bis. 最终稿图件清单（v1.3.0）

| 论文位置（NC / ACS） | 文件 | 生成脚本 |
|---|---|---|
| Fig. 1 / Fig. 1 | `figures/fig1_concept.pdf` | `code/121_fig1_hero_v4.py`（示意图雏形 `code/99_fig1_concept.py`） |
| Fig. 2 / Fig. 2 | `figures/fig9_plm_objective_mismatch.pdf` | `code/106_fig9_plm.py` / `code/126_fig8_plm_fusion_final.py` |
| Fig. 3 / Fig. 3 | `figures/fig8_cross_pool_loo.pdf` | `code/108_fig8_cross_pool_v4.py` |
| Fig. 4 / Fig. 4 | `figures/fig9_physical_boundaries.pdf` | `code/130_fig9_physical_boundaries_v4.py` |
| Fig. 5 / Fig. 5 | `figures/fig10_pareto_sop.pdf` | `code/127_fig10_pareto_sop_v4_1.py` |
| Fig. 6 / Fig. 6 | `figures/fig2_phase_diagram.pdf` | `code/129_fig2_phase_diagram_v4.py` |
| — / Fig. 7（NC SI Fig. S6） | `figures/fig2_structure_slope.pdf` | `code/94_structure_figure_v2.py` / `code/122_fig2_structure_final.py` |
| Fig. 7 / Fig. 8 | `figures/fig3_encoding.pdf` | `code/123_fig3_encoding_v4.py` |
| Fig. 8 / Fig. 9 | `figures/fig5_heteroscedasticity_scalings.pdf` | `code/124_fig5_hetero_final.py` |
| Fig. 9 / Fig. 10 | `figures/fig06_07_sampling_limits_rebuild.pdf` | `code/125_fig6_7_sampling_v4.py` |
| Fig. S1 / Fig. S1 | `figures/fig1_reliability.pdf` | `code/34_make_figures.py` |
| Fig. S2 / Fig. S2 | `figures/fig10_per_protein_heatmap.pdf` | `code/107_fig10_heatmap.py` |
| Fig. S3 / Fig. S3 | `figures/figS1_second_observable.pdf` | `code/34_make_figures.py` |
| Fig. S4 / Fig. S4 | `figures/figS4_buried_controls.pdf` | `code/115_figS4_buried_controls.py` |
| Fig. S5 / Fig. S5 | `figures/fig0_workflow.pdf` | `code/34_make_figures.py` |

> Note: the SeqDance/ESMDance inference wrapper is not redistributed because the upstream source is GPL-3.0. The derived per-residue scores used by all analyses are committed as `results/seqdance_raw.tsv` and `results/esmdance_raw.tsv`; re-running the upstream model is optional and requires installing it separately.

## 3. 已知的不可复现项

| 项 | 原因 |
|---|---|
| 引文核验记录（本仓库不单独保存） | 依赖 Crossref/PubMed 当时的返回，可能随时间变化 |
| 步骤 6 的耗时 | 受 HuggingFace 限流影响，与本机网络有关 |

## 4. 校验

```bash
sha256sum results/*.tsv figures/*_source.csv > SHA256SUMS.txt
```

当前关键产物的哈希见 `FILE_MANIFEST.tsv`。
