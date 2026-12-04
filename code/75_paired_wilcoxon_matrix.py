#!/usr/bin/env python3
"""Per-protein paired Wilcoxon matrix across every feature pair.

The cluster bootstrap in 70 answers "how precise is the pooled number".  This adds
the within-protein answer a reviewer also wants: for how many proteins is feature A
ranked above feature B, and is the per-protein difference consistent in sign?
Both are reported because they can disagree (a pooled edge can come from a few
proteins with many labelled sites).

Outputs: results/paired_wilcoxon_matrix.tsv
"""
import csv, os, pickle, sys
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

S = pickle.load(open("results/positions_features.pkl", "rb"))
FEATS = ["rsa", "n12", "n8", "gnm", "rmsf320", "slope", "zdiff", "kd", "resid", "rel", "t_rank"]

raw = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    if r["type"] == "DOMAINOME_DDG":
        raw[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
lab = {k: float(np.mean(v)) for k, v in raw.items()}
ddg = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    if r["type"] == "DDG":
        ddg[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
ddg = {k: float(np.mean(v)) for k, v in ddg.items()}

POOLS = [("Domainome|prereg", lab, "prereg", lambda v: v >= 0.5),
         ("Domainome|all", lab, "all", lambda v: v >= 0.5),
         ("ProTherm|ddG|>=1.0|prereg", ddg, "prereg", lambda v: abs(v) >= 1.0),
         ("ProTherm|ddG|>=1.0|all", ddg, "all", lambda v: abs(v) >= 1.0)]

rows = []
for pname, labels, sample, make_y in POOLS:
    prots = defaultdict(list)
    for k, v in labels.items():
        rec = S.get(k)
        if rec is None:
            continue
        if sample == "prereg" and not rec["stable"]:
            continue
        vals = {f: rec[("rank", f)] for f in FEATS}
        if any(x != x for x in vals.values()):
            continue
        prots[k[0]].append((k[1], make_y(v), vals))
    prots = {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}
    per = {}
    for f in FEATS:
        a = {}
        for u, v in prots.items():
            yy = np.array([t[1] for t in v], int)
            xs = np.array([F.SGN[f] * t[2][f] for t in v], float)
            a[u] = F.auroc(yy, xs)
        per[f] = a
    ps, recs = [], []
    for i, f1 in enumerate(FEATS):
        for f2 in FEATS[i + 1:]:
            common = [u for u in prots if not np.isnan(per[f1][u]) and not np.isnan(per[f2][u])]
            if len(common) < 6:
                continue
            a = np.array([per[f1][u] for u in common]); b = np.array([per[f2][u] for u in common])
            d = a - b
            try:
                p = wilcoxon(a, b).pvalue
            except ValueError:
                p = np.nan
            recs.append((pname, f1, f2, len(common), round(float(np.median(d)), 4),
                         int((d > 0).sum()), round(float(p), 4)))
            ps.append(p)
    q = F.bh(ps) if ps else []
    print(f"\n=== {pname}: {len(prots)} proteins ===")
    print(f"  {'per-feature median AUROC':32s}")
    for f in FEATS:
        v = [x for x in per[f].values() if not np.isnan(x)]
        print(f"    {F.NICE[f]:44s} {np.median(v):.3f}")
    for r_, qq in zip(recs, q):
        rows.append(list(r_) + [round(float(qq), 4)])
    for r_, qq in zip(recs, q):
        if abs(r_[4]) >= 0.03:
            print(f"  {r_[1]:7s} vs {r_[2]:7s} median {r_[4]:+.3f}  {r_[5]}/{r_[3]} proteins  p={r_[6]:.4f} q={qq:.4f}")

with open("results/paired_wilcoxon_matrix.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "feat_a", "feat_b", "n_proteins", "median_delta_a_minus_b",
                "n_proteins_a_gt_b", "wilcoxon_p", "bh_q"])
    w.writerows(rows)
print("\nwrote results/paired_wilcoxon_matrix.tsv")
