#!/usr/bin/env python3
"""Unsigned |ddG| endpoint on the ProTherm pool.

Rationale.  The pre-registered ProTherm endpoint keeps only stabilising mutations
(ddG <= -0.5), which leaves 16 proteins / 45 positives and is therefore badly
under-powered.  Switching to |ddG| turns the endpoint into "this position is
mutation-sensitive in either direction", which (i) multiplies the positive count,
(ii) matches the physical definition of the Domainome endpoint (loss of abundance
on mutation), and (iii) lets us ask whether the encoding collapse and the
compute-reward inversion reproduce in an in-vitro thermodynamic pool.

Direction stays "more rigid -> more mutation-sensitive", the same orientation used
for the Domainome pool, so the two pools are now directly comparable.

Outputs: results/abs_ddg_endpoint.tsv, results/abs_ddg_bootstrap.tsv
"""
import csv, os, sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

rng = np.random.default_rng(20261126)
S = F.build()
FEATS = ["rsa", "n12", "n8", "gnm", "rmsf320", "slope", "zdiff", "kd", "resid", "rel", "t_rank"]
B = 2000


def pool(agg="mean", thr=0.5, sample="prereg"):
    """-> {protein: [(pos, y, {feat: oriented value})]}"""
    raw = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] != "DDG":
            continue
        k = (r["uniprot"], int(r["position"]))
        if k in S:
            raw[k].append(float(r["mean"]))
    red = {k: (float(np.mean(v)) if agg == "mean" else float(max(v, key=abs))) for k, v in raw.items()}
    prots = defaultdict(list)
    for k, v in red.items():
        if k not in S:
            continue
        if sample == "prereg" and not S[k]["stable"]:
            continue
        rec = S[k]
        vals = {f: rec[("rank", f)] for f in FEATS}
        if any(x != x for x in vals.values()):
            continue
        prots[k[0]].append((k[1], abs(v) >= thr, vals))
    return {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}


def score(prots, f):
    xs, ys = [], []
    for u in sorted(prots):
        for p, y, feats in prots[u]:
            xs.append(F.SGN[f] * feats[f]); ys.append(y)
    return np.array(xs, float), np.array(ys, int)


def perm_p(prots, f, n=10000):
    xs, ys = score(prots, f)
    obs = F.auroc(ys, xs)
    null = []
    order = [(u, n_) for u in sorted(prots) for n_ in range(len(prots[u]))]
    idx_by_prot = defaultdict(list)
    for i, (u, _) in enumerate(order):
        idx_by_prot[u].append(i)
    for _ in range(n):
        yp = ys.copy()
        for u, ii in idx_by_prot.items():
            yp[ii] = rng.permutation(yp[ii])
        null.append(F.auroc(yp, xs))
    null = np.array(null)
    return float((np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / (n + 1))


rows, boot_rows = [], []
for agg in ("mean", "max_abs"):
    for thr in (0.5, 1.0, 1.5, 2.0):
        for sample in ("prereg", "all"):
            pr = pool(agg, thr, sample)
            if not pr:
                continue
            np_pos = sum(int(t[1]) for v in pr.values() for t in v)
            n_pos_sites = sum(len(v) for v in pr.values())
            print(f"\n=== |ddG|>={thr} ({agg}, {sample}): {len(pr)} proteins / {n_pos_sites} sites / {np_pos} positive ===")
            units = sorted(pr)
            start, i0 = {}, 0
            for u in units:
                start[u] = i0; i0 += len(pr[u])
            sels = [np.concatenate([np.arange(start[units[j]], start[units[j]] + len(pr[units[j]]))
                                    for j in rng.choice(len(units), len(units), replace=True)])
                    for _ in range(B)]
            for f in FEATS:
                xs, ys = score(pr, f)
                a = F.auroc(ys, xs)
                vals = np.array([F.auroc(ys[s], xs[s]) for s in sels]); vals = vals[vals == vals]
                lo, hi = np.percentile(vals, [2.5, 97.5])
                rows.append((f"|ddG|>={thr}", agg, sample, f, round(float(a), 4),
                             round(float(lo), 4), round(float(hi), 4), len(xs), np_pos))
                if agg == "mean":
                    print(f"  {F.NICE[f]:44s} {a:.3f}  [{lo:.3f}, {hi:.3f}]")
            if agg == "mean":
                # paired RMSF vs slope, and slope vs t_rank
                for f1, f2 in (("rmsf320", "slope"), ("slope", "t_rank"), ("rsa", "rmsf320"), ("rmsf320", "kd")):
                    x1, y1 = score(pr, f1); x2, y2 = score(pr, f2)
                    d = np.array([F.auroc(y1[s], x1[s]) - F.auroc(y2[s], x2[s]) for s in sels])
                    d = d[d == d]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
                    boot_rows.append((f"|ddG|>={thr}", sample, f1, f2,
                                      round(float(F.auroc(y1, x1) - F.auroc(y2, x2)), 4),
                                      round(float(lo), 4), round(float(hi), 4), round(float(min(p, 1)), 4)))

with open("results/abs_ddg_endpoint.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["endpoint", "aggregation", "sample", "feature", "oriented_auroc", "ci_lo", "ci_hi", "n_sites", "n_positives"])
    w.writerows(rows)
with open("results/abs_ddg_bootstrap.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["endpoint", "sample", "feat_a", "feat_b", "delta_a_minus_b", "ci_lo", "ci_hi", "boot_p"])
    w.writerows(boot_rows)
print("\nwrote results/abs_ddg_endpoint.tsv, results/abs_ddg_bootstrap.tsv")
