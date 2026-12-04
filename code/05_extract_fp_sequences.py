#!/usr/bin/env python3
"""Extract the FireProtDB protein sequences (UniProt canonical constructs) for the overlap proteins."""
import csv, sys
from collections import defaultdict

FP = "./data/fireprotdb_dump_2025_09_22/extracted"
target = set()
for row in csv.DictReader(open("results/candidate_domains.tsv"), delimiter="\t"):
    target.add(row["uniprot"])

# uniprot -> protein ids
acc2prot = defaultdict(set)
with open(f"{FP}/protein_reference.tsv", newline="") as fh:
    for row in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["type"] == "UNIPROTKB" and row["accession"] in target:
            acc2prot[row["accession"]].add(int(row["protein_id"]))
prot_ids = {p for s in acc2prot.values() for p in s}

# protein -> sequence ids (isoform null preferred)
prot2seq = defaultdict(set)
with open(f"{FP}/protein_sequence.tsv", newline="") as fh:
    for row in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
        pid = int(row["protein_id"])
        if pid in prot_ids:
            prot2seq[pid].add((int(row["sequence_id"]), row["isoform"]))
seq_ids = {s for v in prot2seq.values() for s, _ in v}
print(f"proteins {len(prot_ids)}, sequences {len(seq_ids)}", file=sys.stderr)

# stream the big sequence table once
seqs = {}
with open(f"{FP}/sequence.tsv", newline="") as fh:
    for row in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
        sid = int(row["id"])
        if sid in seq_ids:
            seqs[sid] = row["sequence"]
    print(f"  collected {len(seqs)}", file=sys.stderr)

with open("data/raw/fp_sequences.tsv", "w") as out:
    out.write("uniprot\tprotein_id\tsequence_id\tisoform\tlength\tsequence\n")
    for acc, pids in sorted(acc2prot.items()):
        for pid in sorted(pids):
            for sid, iso in sorted(prot2seq.get(pid, ())):
                s = seqs.get(sid, "")
                out.write(f"{acc}\t{pid}\t{sid}\t{iso}\t{len(s)}\t{s}\n")
print("wrote data/raw/fp_sequences.tsv")
