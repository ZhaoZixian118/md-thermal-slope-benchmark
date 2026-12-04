#!/usr/bin/env python3
"""Build FireProtDB single-point-substitution table keyed by UniProt accession.

Schema facts (verified from pg_dump CREATE TABLE + 03_search_index_view.sql):
  mutant.source_id / target_id  -> sequence.id   (NOT residue.id)
  substitution.mutant_id        -> mutant.id ; position is 1-based in source sequence
  sequence -> protein_sequence -> protein -> protein_reference(type='UNIPROTKB')
"""
import csv, sys
from collections import defaultdict

FP = "./data/fireprotdb_dump_2025_09_22/extracted"
OUT = sys.argv[1] if len(sys.argv) > 1 else "data/raw/fp_mutations.tsv"

def rdr(name):
    with open(f"{FP}/{name}.tsv", newline="") as fh:
        r = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in r:
            yield row

# 1. protein -> uniprot accession (prefer primary+unique)
prot2acc = defaultdict(set)
acc_kind = {}
for row in rdr("protein_reference"):
    if row["type"] != "UNIPROTKB":
        continue
    pid, acc = int(row["protein_id"]), row["accession"]
    prot2acc[pid].add(acc)
    acc_kind.setdefault(acc, set()).add((row.get("primary"), row.get("unique")))
print(f"UNIPROTKB refs: {sum(len(v) for v in prot2acc.values())} across {len(prot2acc)} proteins, {len(acc_kind)} accessions", file=sys.stderr)

# 2. sequence -> protein
seq2prot = defaultdict(set)
for row in rdr("protein_sequence"):
    seq2prot[int(row["sequence_id"])].add(int(row["protein_id"]))
print(f"protein_sequence rows: {sum(len(v) for v in seq2prot.values())} seqs -> {len(seq2prot)}", file=sys.stderr)

# 3. mutant -> source sequence
mut2seq = {}
for row in rdr("mutant"):
    mut2seq[int(row["id"])] = int(row["source_id"])

# 4. measurements per mutant (type + dataset)
mut2meas = defaultdict(set)
dataset_name = {}
for row in rdr("dataset"):
    dataset_name[int(row["id"])] = row["name"]
exp2ds = {}
for row in rdr("experiment"):
    exp2ds[int(row["id"])] = int(row["dataset_id"])
for row in rdr("measurement"):
    mid = row["mutant_id"]
    if mid == "\\N":
        continue
    ds = dataset_name.get(exp2ds.get(int(row["experiment_id"]), -1), "?")
    mut2meas[int(mid)].add((row["type"], ds))

# 5. substitutions
n_sub = n_out = 0
with open(OUT, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["mutant_id", "uniprot", "position", "source_aa", "target_aa", "meas_types", "datasets"])
    for row in rdr("substitution"):
        n_sub += 1
        mid = int(row["mutant_id"])
        sid = mut2seq.get(mid)
        if sid is None:
            continue
        prots = seq2prot.get(sid)
        if not prots:
            continue
        accs = sorted({a for p in prots for a in prot2acc.get(p, ())})
        if len(accs) != 1:      # ambiguous / missing -> keep only unambiguous
            continue
        types, dsets = set(), set()
        for t, d in mut2meas.get(mid, ()):
            types.add(t); dsets.add(d)
        w.writerow([mid, accs[0], row["position"], row["source_aa"], row["target_aa"],
                    ";".join(sorted(types)), ";".join(sorted(dsets))])
        n_out += 1
print(f"substitutions: {n_sub}, written: {n_out} -> {OUT}", file=sys.stderr)
