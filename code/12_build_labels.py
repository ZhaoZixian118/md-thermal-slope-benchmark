#!/usr/bin/env python3
"""Attach experimental values to the in-domain, AA-checked single-point substitutions.

Only the ~45k mutations that survive the domain filter are carried, so the 1 GB
measurement table is scanned once with plain split() (DictReader is much slower).

Sign conventions (verified locally, see the pre-specified sign rules):
  ProTherm DDG / DOMAINOME_DDG : positive = destabilising / abundance-lowering
  ProTherm DTM                 : positive = stabilising (Tm up)
  MegaScale DDG                : positive = STABILISING (absent on these proteins)
  *_STD                        : standard deviations, never effect sizes
"""
import csv
from collections import defaultdict

FP = "./data/fireprotdb_dump_2025_09_22/extracted"
OUT = "data/raw/fp_labels.tsv"

# --- domain residue sets with wild-type AA
domaa = defaultdict(lambda: defaultdict(set))
for r in csv.DictReader(open("results/domain_residue_map.tsv"), delimiter="\t"):
    if r["uniprot_pos"] != "NA":
        domaa[r["uniprot"]][int(r["uniprot_pos"])].add(r["aa"])

# --- substitution rows per mutant (keep single-point only)
nsub = defaultdict(int)
with open(f"{FP}/substitution.tsv") as fh:
    fh.readline()
    for line in fh:
        nsub[line.split("\t", 1)[0]] += 1

keep = {}
for r in csv.DictReader(open("data/raw/fp_mutations.tsv"), delimiter="\t"):
    if nsub.get(r["mutant_id"], 0) != 1:
        continue
    u, p = r["uniprot"], int(r["position"])
    if p not in domaa.get(u, {}):
        continue
    if r["source_aa"] not in domaa[u][p]:
        continue
    keep[int(r["mutant_id"])] = (u, p, r["source_aa"], r["target_aa"])
print(f"in-domain single-point mutations: {len(keep)}", flush=True)

# --- experiment -> dataset name
dss = {}
with open(f"{FP}/dataset.tsv") as fh:
    fh.readline()
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if len(f) > 2:
            dss[f[0]] = f[2]
exds = {}
with open(f"{FP}/experiment.tsv") as fh:
    fh.readline()
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if len(f) > 2:
            exds[f[0]] = f[2]

# --- measurement.id, experiment_id, mutant_id, sequence_id, type, num_value, ...
vals = defaultdict(list)
with open(f"{FP}/measurement.tsv") as fh:
    fh.readline()
    for line in fh:
        f = line.rstrip("\n").split("\t")
        mid = f[2]
        if mid == "\\N" or f[5] == "\\N":
            continue
        try:
            m = int(mid)
        except ValueError:
            continue
        if m not in keep:
            continue
        try:
            v = float(f[5])
        except ValueError:
            continue
        vals[(m, f[4])].append((v, dss.get(exds.get(f[1], ""), "?")))
print(f"measurement rows kept: {sum(len(v) for v in vals.values())}", flush=True)

with open(OUT, "w") as out:
    out.write("mutant_id\tuniprot\tposition\tsource_aa\ttarget_aa\ttype\tdataset\tn\tmean\tmin\tmax\n")
    for (m, t), v in sorted(vals.items()):
        u, p, sa, ta = keep[m]
        xs = [x for x, _ in v]
        ds = sorted({d for _, d in v})
        out.write(f"{m}\t{u}\t{p}\t{sa}\t{ta}\t{t}\t{';'.join(ds)}\t{len(xs)}\t"
                  f"{sum(xs)/len(xs):.4f}\t{min(xs):.4f}\t{max(xs):.4f}\n")
print(f"wrote {OUT}")
