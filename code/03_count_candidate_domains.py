#!/usr/bin/env python3
"""How many mdCATH domains belong to the FireProtDB-overlapping proteins?"""
import csv, gzip
from collections import defaultdict, Counter

SIFTS = "./data/sifts/pdb_chain_uniprot.tsv.gz"
doms = []
for row in csv.DictReader(open("data/raw/mdcath_meta/mdcath_domain_index.csv"), delimiter="\t"):
    d = row["domain_id"]
    doms.append((d, d[:4].lower(), d[4]))
pdb_chains = defaultdict(set)     # (pdb,chain) -> domains
for d, p, c in doms:
    pdb_chains[(p, c)].add(d)

# uniprot -> set of (pdb,chain) restricted to mdCATH entries
target = {r["uniprot"]: int(r["n_mutations"])
          for r in csv.DictReader(open("results/intersect_fp_mdcath.tsv"), delimiter="\t")}
uni2pc = defaultdict(set)
with gzip.open(SIFTS, "rt") as fh:
    for line in fh:
        if line.startswith("#") or line.startswith("PDB\t"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 3:
            continue
        u = f[2]
        if u in target:
            uni2pc[u].add((f[0].lower(), f[1]))

n_dom_by_protein = {}
for u in target:
    ds = set()
    for pc in uni2pc[u]:
        ds |= pdb_chains.get(pc, set())
    n_dom_by_protein[u] = len(ds)
all_domains = set()
for u in target:
    for pc in uni2pc[u]:
        all_domains |= pdb_chains.get(pc, set())
print(f"proteins: {len(target)}; proteins with >=1 mdCATH domain: {sum(1 for v in n_dom_by_protein.values() if v)}")
print(f"distinct domains to read: {len(all_domains)}")
print("domains per protein distribution:", Counter(n_dom_by_protein.values()).most_common(8))
print(f"total file size of those domains: {sum(int(r['size_bytes']) for r in csv.DictReader(open('data/raw/mdcath_meta/mdcath_domain_index.csv'), delimiter='\t') if r['domain_id'] in all_domains)/1e9:.1f} GB")
with open("results/candidate_domains.tsv", "w") as fh:
    fh.write("uniprot\tn_mutations\tn_domains\tdomains\n")
    for u, n in sorted(target.items(), key=lambda kv: -kv[1]):
        ds = sorted({d for pc in uni2pc[u] for d in pdb_chains.get(pc, set())})
        fh.write(f"{u}\t{n}\t{len(ds)}\t{','.join(ds)}\n")
print("wrote results/candidate_domains.tsv")
