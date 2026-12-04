#!/usr/bin/env python3
"""Gate: how many proteins keep experimental single-point mutations inside an mdCATH-simulated CATH domain?

QC included: (a) mutation source_aa must equal the UniProt canonical residue;
             (b) mutation position must equal the mapped residue's own amino acid in the domain PDB.
"""
import csv, sys
from collections import defaultdict, Counter

FASTA = "data/raw/uniprot_canonical.fasta"

seqs = {}
acc = None
chunks = []
for line in open(FASTA):
    line = line.rstrip()
    if line.startswith(">"):
        if acc:
            seqs[acc] = "".join(chunks)
        acc = line[1:].split("|")[1] if "|" in line else line[1:].split()[0]
        chunks = []
    else:
        chunks.append(line)
if acc:
    seqs[acc] = "".join(chunks)

# domain -> uniprot -> {uniprot_pos: aa}
dom_pos = defaultdict(lambda: defaultdict(dict))
cur = None
for row in csv.DictReader(open("results/domain_residue_map.tsv"), delimiter="\t"):
    if row["uniprot_pos"] == "NA":
        continue
    dom_pos[row["domain"]][row["uniprot"]][int(row["uniprot_pos"])] = row["aa"]

# protein -> {pos: (aa, set(domains))}
prot_pos = defaultdict(dict)
for dom, byu in dom_pos.items():
    for u, posmap in byu.items():
        for p, aa in posmap.items():
            e = prot_pos[u].setdefault(p, {"aa": set(), "doms": set()})
            e["aa"].add(aa)
            e["doms"].add(dom)

# mutations
mut_by_prot = defaultdict(list)
for row in csv.DictReader(open("data/raw/fp_mutations.tsv"), delimiter="\t"):
    mut_by_prot[row["uniprot"]].append(row)

stats = Counter()
rows_out = []
for u, muts in sorted(mut_by_prot.items(), key=lambda kv: -len(kv[1])):
    seq = seqs.get(u)
    if not seq:
        stats["no_sequence"] += 1
        continue
    dommap = prot_pos.get(u, {})
    n_seq_ok = n_seq_bad = 0
    n_in = n_in_aa_ok = 0
    n_in_ddg = 0
    for m in muts:
        p = int(m["position"]); sa = m["source_aa"]
        if not (1 <= p <= len(seq)):
            n_seq_bad += 1
            continue
        if seq[p - 1] != sa:
            n_seq_bad += 1
            continue
        n_seq_ok += 1
        if p in dommap:
            n_in += 1
            if sa in dommap[p]["aa"]:
                n_in_aa_ok += 1
                if "DDG" in m["meas_types"] or "DTM" in m["meas_types"]:
                    n_in_ddg += 1
    rows_out.append((u, len(muts), n_seq_ok, n_seq_bad, len(dommap), n_in, n_in_aa_ok, n_in_ddg,
                     len({d for e in dommap.values() for d in e["doms"]})))
    if n_in_aa_ok:
        stats["proteins_with_inDomain_mut"] += 1
    if n_in_ddg:
        stats["proteins_with_inDomain_DDG_mut"] += 1

rows_out.sort(key=lambda r: -r[6])
with open("results/domain_gate.tsv", "w") as fh:
    fh.write("uniprot\tn_mut_total\tn_mut_seq_ok\tn_mut_seq_bad\tn_domain_residues\t"
             "n_mut_in_domain\tn_mut_in_domain_aaOK\tn_mut_in_domain_DDG\t"
             "n_domain_span_sum\n")
    for r in rows_out:
        fh.write("\t".join(map(str, r)) + "\n")

tot = lambda i: sum(r[i] for r in rows_out)
print(f"proteins with any mapped domain: {sum(1 for r in rows_out if r[4])}")
print(f"total mutations on analysed proteins: {tot(1)}")
print(f"  ... with source_aa matching UniProt: {tot(2)}  (bad {tot(3)})")
print(f"  ... inside an mdCATH domain:        {tot(5)}")
print(f"  ... inside and residue AA matches:  {tot(6)}")
print(f"  ... inside and has DDG/DTM label:   {tot(7)}")
print(f"PROTEINS with >=1 in-domain mutation (AA-checked): {stats['proteins_with_inDomain_mut']}")
print(f"PROTEINS with >=1 in-domain DDG/DTM mutation:      {stats['proteins_with_inDomain_DDG_mut']}")
big = [r for r in rows_out if r[6] >= 100]
print(f"proteins with >=100 in-domain mutations: {len(big)}")
print("top 12:", [(r[0], r[6]) for r in rows_out[:12]])
