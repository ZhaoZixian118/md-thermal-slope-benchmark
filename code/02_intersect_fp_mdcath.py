#!/usr/bin/env python3
"""Intersect FireProtDB UniProt-keyed substitutions with mdCATH-covered PDB chains (via SIFTS)."""
import csv, gzip, sys
from collections import defaultdict, Counter

INDEX = "data/raw/mdcath_meta/mdcath_domain_index.csv"
SIFTS = "./data/sifts/pdb_chain_uniprot.tsv.gz"
FP = "data/raw/fp_mutations.tsv"

# mdCATH domains -> (pdb, chain)
doms = []
with open(INDEX) as fh:
    for row in csv.DictReader(fh, delimiter="\t"):
        d = row["domain_id"]
        doms.append((d, d[:4].lower(), d[4]))
print(f"mdCATH domains: {len(doms)}", file=sys.stderr)
pdb_entries = {p for _, p, _ in doms}
pdb_chains = {(p, c) for _, p, c in doms}
print(f"distinct PDB entries: {len(pdb_entries)}, distinct (pdb,chain): {len(pdb_chains)}", file=sys.stderr)

# SIFTS: uniprot -> set of (pdb, chain)
uni2pdb = defaultdict(set)
with gzip.open(SIFTS, "rt") as fh:
    for line in fh:
        if line.startswith("#") or line.startswith("PDB\t"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 3:
            continue
        pdb, chain, sp = f[0].lower(), f[1], f[2]
        if pdb in pdb_entries:
            uni2pdb[sp].add((pdb, chain))
print(f"UniProt accessions with an mdCATH PDB entry: {len(uni2pdb)}", file=sys.stderr)
# how many of those actually hit an mdCATH (pdb, chain) exactly
uni_hit_chain = {u: s for u, s in uni2pdb.items() if s & pdb_chains}
uni_hit_entry = {u: s for u, s in uni2pdb.items() if any(p in pdb_entries for p, _ in s)}
print(f"  ... and the exact (pdb,chain) is in mdCATH: {len(uni_hit_chain)}", file=sys.stderr)

# FireProtDB mutations
per_uni = Counter()
per_uni_types = defaultdict(Counter)
with open(FP) as fh:
    for row in csv.DictReader(fh, delimiter="\t"):
        per_uni[row["uniprot"]] += 1
        for t in row["meas_types"].split(";"):
            if t:
                per_uni_types[row["uniprot"]][t] += 1

hits = sorted(u for u in per_uni if u in uni_hit_entry)
print(f"FireProtDB proteins with mutations: {len(per_uni)}", file=sys.stderr)
print(f"OVERLAP (UniProt with mdCATH PDB entry): {len(hits)}", file=sys.stderr)
print(f"  mutations on those proteins: {sum(per_uni[u] for u in hits)}", file=sys.stderr)
hits2 = sorted(u for u in per_uni if u in uni_hit_chain)
print(f"OVERLAP strict (pdb+chain match): {len(hits2)}, mutations {sum(per_uni[u] for u in hits2)}", file=sys.stderr)

with open("results/intersect_fp_mdcath.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["uniprot", "n_mutations", "n_chain_hit", "n_entry_hit", "top_meas_types"])
    for u in hits:
        w.writerow([u, per_uni[u], len(uni_hit_chain.get(u, ())), len(uni_hit_entry.get(u, ())),
                    ";".join(f"{k}:{v}" for k, v in per_uni_types[u].most_common(3))])
print("wrote results/intersect_fp_mdcath.tsv")
