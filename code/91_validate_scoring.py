#!/usr/bin/env python3
"""Validation for the ESM2 zero-shot analysis (code/90).

Three checks:
 1. Reproduce the paper's baseline AUROCs (RMSF@320 0.7606, rASA 0.8626) with the
    exact same within-domain-rank / stable / Domainome / oriented / bootstrap code
    path used for the new ESM2 scores.  If they match results/bootstrap_ci.tsv, the
    scoring pipeline is the paper's.
 2. Compare Domainome `source_aa` with the wild-type residue at every mapped
    position (feature/label alignment).
 3. Compare the set of evaluation positions implied by the paper's feature table
    (F.table) with the set used by code/90's score stage.
No files are modified; prints only.
"""
import csv, importlib.util as ilu, os
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))
_spec = ilu.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = ilu.module_from_spec(_spec); _spec.loader.exec_module(F)

S = F.build()
lab = F.labels()
SGN = {"rmsf320": -1, "rsa": -1}
print(f"S positions: {len(S)}, labels: {len(lab)}")

# ---- 1. baseline reproduction, with the same bootstrap draws as code/70 ------------
prots = F.table(S, "prereg", "rank", ["rmsf320", "rsa"], lab=lab)
units = sorted(prots)
print(f"paper sample: {len(units)} proteins / "
      f"{sum(len(v) for v in prots.values())} positions / "
      f"{sum(int(t[1]) for v in prots.values() for t in v)} positives")

B = 2000
rng = np.random.default_rng(20261126)
draws = [rng.choice(len(units), len(units), replace=True) for _ in range(B)]
start, i0 = {}, 0
for u in units:
    start[u] = i0; i0 += len(prots[u])
sels = [np.concatenate([np.arange(start[units[j]], start[units[j]] + len(prots[units[j]]))
                        for j in d]) for d in draws]

for f in ("rmsf320", "rsa"):
    xs = np.array([SGN[f] * rec[f] for u in units for _p, _y, rec in prots[u]])
    ys = np.array([int(y) for u in units for _p, y, _r in prots[u]])
    a = F.auroc(ys, xs)
    vals = np.array([F.auroc(ys[s], xs[s]) for s in sels])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    print(f"  {f:8s} AUROC {a:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  n={len(xs)} pos={int(ys.sum())}")

# expected from results/bootstrap_ci.tsv
for r in csv.DictReader(open("results/bootstrap_ci.tsv"), delimiter="\t"):
    if r["sample"] == "prereg" and r["scoring"] == "rank" and r["feature"] in SGN:
        print(f"  stored   {r['feature']:8s} AUROC {float(r['auroc']):.4f}  "
              f"95% CI [{float(r['ci_lo']):.4f}, {float(r['ci_hi']):.4f}]")

# ---- 2. Domainome source_aa vs feature-table wild type ----------------------------
src = defaultdict(set)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    if r["type"] == "DOMAINOME_DDG":
        src[(r["uniprot"], int(r["position"]))].add(r["source_aa"])
n_ok = n_bad = n_missing = n_multi = 0
bad_examples = []
for k, aas in src.items():
    if len(aas) > 1:
        n_multi += 1
    if k not in S:
        n_missing += 1
        continue
    if S[k]["aa"] in aas:
        n_ok += 1
    else:
        n_bad += 1
        if len(bad_examples) < 8:
            bad_examples.append((k, sorted(aas), S[k]["aa"], S[k]["dom"]))
print(f"source_aa vs S[k]['aa']: ok={n_ok} bad={n_bad} missing_from_S={n_missing} "
      f"multi_source_aa={n_multi}")
for e in bad_examples:
    print("   mismatch:", e)

# ---- 3. evaluation-position set implied by paper features vs code/90 sample -------
paper_eval = {(u, t[0]) for u, v in prots.items() for t in v}
# code/90 takes every stable labeled position that has all four scores; PC1/probe
# exist for every S position, so this is exactly F.table(prereg) restricted to
# positions with finite pc1/probe.
emb = {}
for r in csv.DictReader(open("results/esm2_zeroshot_parts/embed_pc1_probe.tsv"), delimiter="\t"):
    emb[(r["domain"], int(r["res_index"]))] = (float(r["pc1"]), float(r["probe"]))
resmap = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["uniprot_pos"] != "NA":
        resmap.setdefault((r["domain"], int(r["uniprot_pos"])), int(r["res_index"]))
new_eval = set()
for k, rec in S.items():
    if k not in lab or not rec["stable"]:
        continue
    ri = resmap.get((rec["dom"], k[1]))
    if ri is None:
        continue
    v = emb.get((rec["dom"], ri))
    if v is not None and np.isfinite(v[0]) and np.isfinite(v[1]):
        new_eval.add(k)
print(f"paper eval positions: {len(paper_eval)}   ESM2 eval positions available: {len(new_eval)}")
print(f"  in paper not ESM2: {len(paper_eval - new_eval)}   in ESM2 not paper: {len(new_eval - paper_eval)}")
