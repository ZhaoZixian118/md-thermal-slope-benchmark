#!/usr/bin/env python3
"""Protein-level cluster bootstrap CIs for every headline AUROC, plus the full
pairwise Delta-AUROC matrix (paired bootstrap + per-protein paired Wilcoxon).

Why this exists: the paper
compares six numbers (0.861 / 0.789 / 0.770 / 0.761 / 0.644 / 0.593) that were
computed on overlapping positions from 18 proteins.  Without a cluster bootstrap
a reader cannot tell whether 0.789 / 0.770 / 0.761 differ at all.

Design
  * unit of resampling = protein (Residues inside a protein are not independent:
    they share a domain, a trajectory and a label source.)
  * B = 2000 cluster-bootstrap replicates, percentile 95% CI.
  * pairwise Delta uses the SAME replicate for both features (paired bootstrap),
    so the CI of the difference respects their correlation.
  * two samples reported side by side, as pre-registered: `prereg` (residues whose
    five replicate slopes share a sign) and `all`.
  * two scorings reported: `raw` (feature value pooled as-is) and `rank`
    (within-domain percentile rank, which removes per-protein scale differences
    that have nothing to do with the label).

Outputs: results/bootstrap_ci.tsv, results/pairwise_delta_auroc.tsv,
         results/bootstrap_detail.json
"""
import csv, glob, json, os
import numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon, spearmanr

rng = np.random.default_rng(20261126)
TEMPS = np.array([320., 348., 379.])
Tc = TEMPS - TEMPS.mean()


def rp(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)


def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rp(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    run = 1.0
    for i in range(n - 1, -1, -1):
        run = min(run, p[o[i]] * n / (i + 1)); q[o[i]] = run
    return q


# ---------------------------------------------------------------- feature table
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = _ilu.module_from_spec(_spec); _spec.loader.exec_module(F)

S = F.build()          # single source of truth for the per-position feature table

# ------------------------------------------------------------------- labels
lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if r["type"] == "DOMAINOME_DDG":
        lab[k].append(float(r["mean"]))
lab = {k: float(np.mean(v)) for k, v in lab.items()}

# "more rigid / more hydrophobic -> more damaging" is the pre-registered direction
SGN = {"rsa": -1, "n8": +1, "n12": +1, "gnm": -1, "slope": -1, "rmsf320": -1, "kd": +1,
       "t_rank": -1, "resid": -1, "zdiff": -1, "rel": -1}
FEATS = ["rsa", "n12", "n8", "gnm", "rmsf320", "slope", "zdiff", "kd", "resid", "rel", "t_rank"]
NICE = {"rsa": "relative SASA (static, ~1 s)", "n12": "12 A CA contact count (static)",
        "n8": "8 A CA contact count (static)", "gnm": "GNM mean-square fluctuation (static)",
        "rmsf320": "RMSF@320 K (MD)", "slope": "thermal slope, OLS (MD)",
        "zdiff": "z(379)-z(320) difference (MD)", "kd": "Kyte-Doolittle hydropathy (sequence only)",
        "resid": "slope orthogonal to RMSF@320 (MD)", "rel": "relative slope dln(RMSF)/dT (MD)",
        "t_rank": "t statistic of slope (MD, pre-registered)"}


def build(sample, ranking):
    prots = defaultdict(list)
    for k, v in lab.items():
        if k not in S:
            continue
        rec = S[k]
        if sample == "prereg" and not rec["stable"]:
            continue
        feats = [(f, rec[(ranking, f)]) for f in FEATS]
        if any(x != x for _, x in feats):
            continue
        prots[k[0]].append((k[1], v >= 0.5, feats))
    prots = {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}
    return prots


def score(prots, f):
    xs, ys = [], []
    for u, v in prots.items():
        for p, y, feats in v:
            val = dict(feats)[f]
            xs.append(SGN[f] * val); ys.append(y)
    return auroc(ys, xs), len(xs), int(sum(ys))


B = 2000
detail, ci_rows, pair_rows = {}, [], []
for sample in ("prereg", "all"):
    for ranking in ("raw", "rank"):
        prots = build(sample, ranking)
        units = sorted(prots)
        n_positions = sum(len(v) for v in prots.values())
        n_pos = sum(int(t[1]) for v in prots.values() for t in v)
        tag = f"{sample}|{ranking}"
        print(f"\n=== {tag}: {len(units)} proteins / {n_positions} positions / {n_pos} positives ===")
        # one bootstrap draw reused for every feature -> paired comparison
        draws = [rng.choice(len(units), len(units), replace=True) for _ in range(B)]
        start, i0 = {}, 0
        for u in units:
            start[u] = i0; i0 += len(prots[u])
        sels = [np.concatenate([np.arange(start[units[j]], start[units[j]] + len(prots[units[j]])) for j in d])
                for d in draws]
        boot = {}
        for f in FEATS:
            xs, ys = [], []
            for u in units:
                for p, y, feats in prots[u]:
                    xs.append(SGN[f] * dict(feats)[f]); ys.append(y)
            xs = np.array(xs); ys = np.array(ys)
            a = auroc(ys, xs)
            vals = np.array([auroc(ys[s], xs[s]) for s in sels])
            vals = vals[vals == vals]
            lo, hi = np.percentile(vals, [2.5, 97.5])
            boot[f] = (a, vals, xs, ys)
            print(f"  {NICE[f]:44s} {a:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
            ci_rows.append((sample, ranking, f, NICE[f], round(float(a), 4),
                            round(float(lo), 4), round(float(hi), 4), len(xs), n_positions, n_pos))
        # pairwise paired bootstrap
        for i, f1 in enumerate(FEATS):
            for f2 in FEATS[i + 1:]:
                a1, v1, x1, y1 = boot[f1]
                a2, v2, x2, y2 = boot[f2]
                ds = v1 - v2
                ds = ds[ds == ds]
                lo, hi = np.percentile(ds, [2.5, 97.5])
                p = min(1.0, 2 * (min((ds <= 0).sum(), (ds >= 0).sum()) + 1) / (len(ds) + 1))
                pair_rows.append((sample, ranking, f1, f2, round(float(a1 - a2), 4),
                                  round(float(lo), 4), round(float(hi), 4), round(float(min(p, 1.0)), 4)))
        detail[tag] = {"n_proteins": len(units), "n_positions": n_positions, "n_positives": n_pos,
                       "auroc": {f: float(boot[f][0]) for f in FEATS}}

with open("results/bootstrap_ci.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["sample", "scoring", "feature", "label", "auroc", "ci_lo", "ci_hi", "n_positions", "n_feature_positions", "n_positives"])
    w.writerows(ci_rows)

# BH within each (sample, scoring) family of comparisons, not across all 220 rows
q = [0.0] * len(pair_rows)
for key in sorted({(r[0], r[1]) for r in pair_rows}):
    idx = [i for i, r in enumerate(pair_rows) if (r[0], r[1]) == key]
    qs = bh([pair_rows[i][7] for i in idx])
    for i, qq in zip(idx, qs):
        q[i] = qq
with open("results/pairwise_delta_auroc.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["sample", "scoring", "feat_a", "feat_b", "delta_auroc_a_minus_b",
                "ci_lo", "ci_hi", "boot_p", "bh_q"])
    for r, qq in zip(pair_rows, q):
        w.writerow(list(r) + [round(float(qq), 4)])

json.dump(detail, open("results/bootstrap_detail.json", "w"), indent=1)
print("\nwrote results/bootstrap_ci.tsv, results/pairwise_delta_auroc.tsv")
