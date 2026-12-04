#!/usr/bin/env python3
"""Which definition reproduces 115 proteins / 152,271 mutations?"""
import csv, gzip
from collections import Counter, defaultdict

FP = "./data/fireprotdb_dump_2025_09_22/extracted"
nsub = Counter()
for row in csv.DictReader(open(f"{FP}/substitution.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE):
    nsub[int(row["mutant_id"])] += 1

rows = list(csv.DictReader(open("data/raw/fp_mutations.tsv"), delimiter="\t"))
sets = {
    "all_rows": rows,
    "single_sub": [r for r in rows if nsub[int(r["mutant_id"])] == 1],
    "unique_single": list({(r["uniprot"], r["position"], r["source_aa"], r["target_aa"]): r
                           for r in rows if nsub[int(r["mutant_id"])] == 1}.values()),
    "unique_single_pos": list({(r["uniprot"], r["position"]): r
                               for r in rows if nsub[int(r["mutant_id"])] == 1}.values()),
}

mdc = {l.strip() for l in open("data/raw/mdcath_meta/mdcath_domains.txt")}
pdb_entries = {d[:4].lower() for d in mdc}
pdb_chains = {(d[:4].lower(), d[4]) for d in mdc}

# SIFTS A: pdb_chain_uniprot (entry level / chain level)
uni_entry, uni_chain = set(), set()
with gzip.open("./data/sifts/pdb_chain_uniprot.tsv.gz", "rt") as fh:
    for line in fh:
        if line.startswith("#") or line.startswith("PDB\t"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 3:
            continue
        if f[0].lower() in pdb_entries:
            uni_entry.add(f[2])
            if (f[0].lower(), f[1]) in pdb_chains:
                uni_chain.add(f[2])
# SIFTS B: pdb_chain_cath_uniprot restricted to the 5,398 domain IDs
uni_cath = set()
with gzip.open("data/raw/sifts/pdb_chain_cath_uniprot.csv.gz", "rt") as fh:
    for line in fh:
        if line.startswith("#") or line.startswith("PDB,"):
            continue
        f = line.strip().split(",")
        if len(f) >= 4 and f[3] in mdc:
            uni_cath.add(f[2])

print(f"{'set':16s} {'map':10s} {'minmut':>6s} {'proteins':>8s} {'mutations':>9s}")
for sname, subset in sets.items():
    per = Counter(r["uniprot"] for r in subset)
    for mname, uni in (("entry", uni_entry), ("chain", uni_chain), ("cath_sifts", uni_cath)):
        for minm in (0, 5, 10):
            accs = [u for u in per if u in uni and per[u] >= minm]
            print(f"{sname:16s} {mname:10s} {minm:6d} {len(accs):8d} {sum(per[u] for u in accs):9d}")
