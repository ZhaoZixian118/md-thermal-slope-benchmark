#!/usr/bin/env python3
"""Five-minute MegaScale pilot: can sequence matching expand the labeled set?

MegaScale entries reach FireProtDB without UniProtKB references.  This script
takes every MegaScale measurement sequence from the local FireProtDB 2.0 dump,
aligns it against the 185 retrieved mdCATH domain sequences (BLOSUM62 local,
gap -11/-1, the same aligner used for domain assignment) and reports how many
domains reach >=90% identity at >=80% coverage of the domain.

Decision rule fixed before the pilot: >=10 domains GO, 5-9 domains SI only, <5 NO-GO.
"""
import csv
import importlib.util
import os
from collections import defaultdict

import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
DUMP = "./data/fireprotdb_dump_2025_09_22/extracted"

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                            delimiter="\t") if float(r["identity_fixed"]) >= 0.90}
DOMS = {r["domain"]: r["sequence"] for r in csv.DictReader(open("data/processed/domain_sequences.tsv"),
                                                           delimiter="\t")}

# MegaScale experiment ids
mega_exps = {r["id"] for r in csv.DictReader(open(f"{DUMP}/experiment.tsv"), delimiter="\t")
             if r["dataset_id"] == "2"}
print("MegaScale experiments:", len(mega_exps))
seq_ids = set()
for r in csv.DictReader(open(f"{DUMP}/measurement.tsv"), delimiter="\t"):
    if r["experiment_id"] in mega_exps and r["sequence_id"] not in ("", "\\N"):
        seq_ids.add(r["sequence_id"])
print("MegaScale measurement sequences:", len(seq_ids))
seqs = {}
for r in csv.DictReader(open(f"{DUMP}/sequence.tsv"), delimiter="\t"):
    if r["id"] in seq_ids:
        seqs[r["id"]] = r["sequence"]
uniq = sorted(set(seqs.values()))
print("unique MegaScale sequences:", len(uniq), "length range", min(map(len, uniq)), max(map(len, uniq)))

aligner = Align.PairwiseAligner()
aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
aligner.open_gap_score = -11
aligner.extend_gap_score = -1
aligner.mode = "local"

hits = []
for ms in uniq:
    best = (0.0, None, 0.0)
    for dom, ds in DOMS.items():
        if abs(len(ds) - len(ms)) > 60:
            continue
        try:
            al = aligner.align(ds, ms)[0]
        except Exception:
            continue
        a, b = al[0], al[1]
        ident = sum(1 for x, y in zip(a, b) if x == y and x != "-") / max(len(a), 1)
        cov = sum(1 for x in a if x != "-") / len(ds)
        if ident >= 0.90 and cov >= 0.80 and ident > best[0]:
            best = (ident, dom, cov)
    if best[1] is not None:
        hits.append((ms[:20], len(ms), best[1], round(best[0], 3), round(best[2], 3)))

kept = [h for h in hits if h[2] in KEEP]
rows = [["mega_prefix", "length", "domain", "identity", "domain_coverage"]]
rows += [list(h) for h in hits]
with open("results/megascale_pilot.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)
print(f"hits >=90% id / >=80% cov: {len(hits)} MegaScale sequences -> "
      f"{len({h[2] for h in hits})} mdCATH domains ({len({h[2] for h in kept})} retained)")
for h in hits[:20]:
    print(h)
print("VERDICT:", "GO" if len({h[2] for h in kept}) >= 10 else ("SI only" if len({h[2] for h in kept}) >= 5 else "NO-GO"))
