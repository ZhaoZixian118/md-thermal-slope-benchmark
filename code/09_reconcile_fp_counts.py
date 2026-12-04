#!/usr/bin/env python3
"""Reconcile FireProtDB mutation counts: all rows vs single-substitution mutants vs deduped."""
import csv
from collections import Counter, defaultdict

FP = "./data/fireprotdb_dump_2025_09_22/extracted"

# substitutions per mutant
nsub = Counter()
with open(f"{FP}/substitution.tsv", newline="") as fh:
    for row in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
        nsub[int(row["mutant_id"])] += 1
print("substitution rows:", sum(nsub.values()), "distinct mutants:", len(nsub))
print("mutants with exactly 1 substitution:", sum(1 for v in nsub.values() if v == 1))
print("distribution:", Counter(nsub.values()).most_common(6))

rows = list(csv.DictReader(open("data/raw/fp_mutations.tsv"), delimiter="\t"))
print("\nmapped rows in fp_mutations.tsv:", len(rows))
single = [r for r in rows if nsub[int(r["mutant_id"])] == 1]
print("  ... from single-substitution mutants:", len(single))
uniq_all = {(r["uniprot"], r["position"], r["source_aa"], r["target_aa"]) for r in rows}
uniq_single = {(r["uniprot"], r["position"], r["source_aa"], r["target_aa"]) for r in single}
print("  ... unique (uniprot,pos,src,dst), all:", len(uniq_all))
print("  ... unique (uniprot,pos,src,dst), single only:", len(uniq_single))

# per-accession counts under each definition
for label, subset in (("all rows", rows), ("single-sub rows", single)):
    c = Counter(r["uniprot"] for r in subset)
    print(f"\n{label}: accessions {len(c)}, with >=10 mutations {sum(1 for v in c.values() if v >= 10)}")
c_uniq = Counter(u for u, *_ in uniq_single)
print(f"unique single mutations: accessions {len(c_uniq)}, with >=10 {sum(1 for v in c_uniq.values() if v >= 10)}")
