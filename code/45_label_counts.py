#!/usr/bin/env python3
"""Provenance file for every pool/label count quoted in the manuscript (Table S0)."""
import csv
from collections import defaultdict

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}

rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")]
dom_all = {r["domain"] for r in rows}
prot_all = {r["uniprot"] for r in rows}
prot_keep = {r["uniprot"] for r in rows if r["domain"] in KEEP}
pos_all = {(r["uniprot"], int(r["uniprot_pos"])) for r in rows if r["uniprot_pos"] != "NA"}
pos_keep = {(r["uniprot"], int(r["uniprot_pos"])) for r in rows
            if r["domain"] in KEEP and r["uniprot_pos"] != "NA"}

lab = list(csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"))
mut_all = {r["mutant_id"] for r in lab if (r["uniprot"], int(r["position"])) in pos_all}
mut_keep = {r["mutant_id"] for r in lab if (r["uniprot"], int(r["position"])) in pos_keep}

per_pool_mut = defaultdict(set)
per_pool_prot = defaultdict(set)
pt_ddgdtm = set(); pt_ddgdtm_prot = set()
dm = set(); dm_prot = set()
for r in lab:
    k = (r["uniprot"], int(r["position"]))
    if k not in pos_keep:
        continue
    per_pool_mut[r["dataset"]].add(r["mutant_id"])
    per_pool_prot[r["dataset"]].add(r["uniprot"])
    if r["dataset"] == "ProTherm" and r["type"] in ("DDG", "DTM"):
        pt_ddgdtm.add(r["mutant_id"]); pt_ddgdtm_prot.add(r["uniprot"])
    if r["dataset"] == "Domainome DDG":
        dm.add(r["mutant_id"]); dm_prot.add(r["uniprot"])

with open("results/label_counts.tsv", "w") as fh:
    fh.write("metric\tvalue\n")
    fh.write(f"domains_fetched\t{len(dom_all)}\n")
    fh.write(f"domains_retained_identity_ge_0.90\t{len(KEEP)}\n")
    fh.write(f"domains_excluded_identity\t{len(dom_all - KEEP)}\n")
    fh.write(f"proteins_with_mapped_domain\t{len(prot_all)}\n")
    fh.write(f"proteins_retained\t{len(prot_keep)}\n")
    fh.write(f"labelled_single_point_mutations_all_domains\t{len(mut_all)}\n")
    fh.write(f"labelled_single_point_mutations_retained\t{len(mut_keep)}\n")
    fh.write(f"protherm_ddgdtm_mutations\t{len(pt_ddgdtm)}\n")
    fh.write(f"protherm_ddgdtm_proteins\t{len(pt_ddgdtm_prot)}\n")
    fh.write(f"domainome_ddg_mutations\t{len(dm)}\n")
    fh.write(f"domainome_ddg_proteins\t{len(dm_prot)}\n")
    fh.write(f"pool_protein_overlap\t{len(pt_ddgdtm_prot & dm_prot)}\n")
    for k_ in sorted(per_pool_mut):
        fh.write(f"dataset_{k_.replace(' ', '_')}_mutations\t{len(per_pool_mut[k_])}\n")
        fh.write(f"dataset_{k_.replace(' ', '_')}_proteins\t{len(per_pool_prot[k_])}\n")
print(open("results/label_counts.tsv").read())
