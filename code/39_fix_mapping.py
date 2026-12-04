#!/usr/bin/env python3
"""Re-assign each domain to the UniProt protein it actually matches (fixes F4).

For every domain we align its PDB sequence against (i) the UniProt accessions that SIFTS
maps to its (pdb, chain), and (ii) if that fails, against all 180 FireProtDB proteins.
The best alignment (identity x coverage) wins; the full distribution is reported.
"""
import csv, glob, gzip, os
from collections import defaultdict
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices

AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
       'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
       'THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M','SEC':'U','PYL':'O',
       'HSD':'H','HSE':'H','HSP':'H','HID':'H','HIE':'H','HIP':'H','CYX':'C','CYM':'C',
       'ASH':'D','GLH':'E','LYN':'K','AR0':'R'}

def read_pdb(path):
    seen, out = set(), []
    for line in open(path):
        if not line.startswith(("ATOM", "HETATM")): continue
        aa = AA3.get(line[17:20].strip())
        if aa is None: continue
        key = (line[21], line[22:26], line[26])
        if key in seen: continue
        seen.add(key)
        out.append((line[21], int(line[22:26]), line[26].strip(), aa))
    return out

# target sequences
seqs = {}
acc = None; chunks = []
for line in open("data/raw/uniprot_canonical.fasta"):
    line = line.rstrip()
    if line.startswith(">"):
        if acc: seqs[acc] = "".join(chunks)
        acc = line[1:].split("|")[1]; chunks = []
    else: chunks.append(line)
if acc: seqs[acc] = "".join(chunks)

# SIFTS candidates per (pdb, chain)
cand = defaultdict(set)
with gzip.open("./data/sifts/pdb_chain_uniprot.tsv.gz", "rt") as fh:
    for line in fh:
        if line.startswith("#") or line.startswith("PDB\t"): continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 3: continue
        cand[(f[0].lower(), f[1])].add(f[2])

al = Align.PairwiseAligner()
al.substitution_matrix = substitution_matrices.load("BLOSUM62")
al.open_gap_score = -11; al.extend_gap_score = -1; al.mode = "local"

def best_align(dseq, candidates):
    best = None
    for a in candidates:
        if a not in seqs: continue
        aln = al.align(seqs[a], dseq)[0]
        idx = aln.indices
        pairs = sum(1 for p, q in zip(idx[0], idx[1]) if p >= 0 and q >= 0 and seqs[a][p] == dseq[q])
        ident = pairs / len(dseq)
        if best is None or ident > best[1]:
            best = (a, ident)
    return best

rows = []
for f in sorted(glob.glob("data/processed/domains/*.pdb")):
    dom = os.path.basename(f)[:-4]
    res = read_pdb(f)
    dseq = "".join(r[3] for r in res)
    pdb, chain = dom[:4].lower(), dom[4]
    first = best_align(dseq, cand.get((pdb, chain), set()))
    ident0 = first[1] if first else 0.0
    acc0 = first[0] if first else None
    if ident0 >= 0.9:
        rows.append((dom, acc0, ident0, ident0, "sifts"))
    else:
        any_best = best_align(dseq, seqs.keys())
        if any_best and any_best[1] > ident0:
            rows.append((dom, any_best[0], any_best[1], ident0, "rescued"))
        else:
            rows.append((dom, acc0, ident0, ident0, "unchanged_low"))

with open("results/domain_assignment_fixed.tsv", "w") as fh:
    fh.write("domain\tuniprot_fixed\tidentity_fixed\tidentity_sifts_only\tstatus\n")
    for r in rows:
        fh.write(f"{r[0]}\t{r[1]}\t{r[2]:.3f}\t{r[3]:.3f}\t{r[4]}\n")

ident = np.array([r[2] for r in rows])
old = np.array([r[3] for r in rows])
print(f"domains: {len(rows)}")
print(f"old (SIFTS chain only): <0.95 {(old<0.95).sum()}  <0.9 {(old<0.9).sum()}  <0.6 {(old<0.6).sum()}")
print(f"fixed                 : <0.95 {(ident<0.95).sum()}  <0.9 {(ident<0.9).sum()}  <0.6 {(ident<0.6).sum()}")
from collections import Counter
print("status:", Counter(r[4] for r in rows).most_common())
print(f"median identity fixed {np.median(ident):.3f}  min {ident.min():.3f}")
