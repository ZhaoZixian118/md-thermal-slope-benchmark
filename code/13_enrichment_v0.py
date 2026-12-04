#!/usr/bin/env python3
"""v0 enrichment following the pre-specified analysis plan.

Primary endpoint : pooled AUROC, scores as within-protein percentile ranks, feature `t_rank`.
Primary pool     : B (ProTherm, thermodynamic).  A (Domainome) is reported in parallel.
Denominator      : only measured positions (labels present, domain + wild-type AA checked).
"""
import csv, json, sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

def roc_auc_score(y, x):
    """AUROC via the Mann-Whitney U statistic (ties handled by average ranks)."""
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rank_pct(x) * len(x)            # average ranks in 1..n
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def rank_pct(x):
    x = np.asarray(x, float)
    order = x.argsort().argsort()
    return (order + 0.5) / len(x)


def ef_at(scores, labels, frac=0.1):
    n = len(scores)
    k = max(1, int(round(n * frac)))
    top = np.argsort(-np.asarray(scores))[:k]
    pos_total = int(np.sum(labels))
    if pos_total == 0:
        return None
    return (np.sum(np.asarray(labels)[top]) / k) / (pos_total / n)


# ---------- scores ----------
rows = []
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["uniprot_pos"] == "NA":
        continue
    rows.append(r)

by_prot = defaultdict(list)
for r in rows:
    by_prot[r["uniprot"]].append(r)

scores = {}      # (uniprot,pos) -> dict
for u, rs in by_prot.items():
    t = np.array([float(x["slope"]) / (float(x["slope_sd_rep"]) / np.sqrt(5))
                  if float(x["slope_sd_rep"]) > 0 else 0.0 for x in rs])
    s = np.array([float(x["slope"]) for x in rs])
    b = np.array([float(x["rmsf320"]) for x in rs])
    lo = np.array([float(x["slope_min_rep"]) for x in rs])
    hi = np.array([float(x["slope_max_rep"]) for x in rs])
    tr, sr, br = rank_pct(t), rank_pct(s), rank_pct(b)
    for i, x in enumerate(rs):
        scores[(u, int(x["uniprot_pos"]))] = {
            "t_rank": tr[i], "slope_rank": sr[i], "rmsf320_rank": br[i],
            "stable_sign": bool(lo[i] > 0 or hi[i] < 0),
        }


def load_labels(types, thresh, direction):
    """position -> mean label value, for single-point mutants only."""
    lab = {}
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] not in types:
            continue
        lab.setdefault((r["uniprot"], int(r["position"])), []).append(float(r["mean"]))
    out = {}
    for k, v in lab.items():
        if k not in scores:
            continue
        m = float(np.mean(v))
        out[k] = (m <= -thresh) if direction == "stabilising" else (m >= thresh)
    return out, lab


def analyse(pool_name, types, thresh, direction, only_stable=False):
    y, raw = load_labels(types, thresh, direction)
    if only_stable:
        y = {k: v for k, v in y.items() if scores[k]["stable_sign"]}
    prots = defaultdict(list)
    for k, v in y.items():
        prots[k[0]].append((k[1], v))
    res = {}
    pooled = defaultdict(lambda: ([], []))
    per_prot = []
    for u, lst in prots.items():
        ys = np.array([v for _, v in lst], int)
        if ys.sum() == 0 or ys.sum() == len(ys):
            continue
        rec = {"uniprot": u, "n": len(ys), "pos": int(ys.sum())}
        for f in ("t_rank", "slope_rank", "rmsf320_rank"):
            xs = np.array([scores[(u, p)][f] for p, _ in lst])
            rec["auc_" + f] = roc_auc_score(ys, xs)
            rec["ef_" + f] = ef_at(xs, ys)
            pooled[f][0].extend(xs)
            pooled[f][1].extend(ys)
        per_prot.append(rec)

    out = {"pool": pool_name, "threshold": thresh, "direction": direction,
           "only_stable": only_stable,
           "n_positions": len(y), "n_positive": int(sum(y.values())),
           "n_proteins": len(prots),
           "n_proteins_both_classes": len(per_prot)}
    for f in ("t_rank", "slope_rank", "rmsf320_rank"):
        xs, ys = pooled[f]
        out["pooled_auc_" + f] = float(roc_auc_score(ys, xs))
        out["pooled_ef10_" + f] = float(ef_at(xs, ys) or np.nan)
    # per-protein paired comparison (primary feature vs baseline)
    a = [r["auc_t_rank"] for r in per_prot]
    b = [r["auc_rmsf320_rank"] for r in per_prot]
    if len(a) > 5:
        st = wilcoxon(a, b)
        out["paired_t_vs_rmsf"] = {"median_diff": float(np.median(np.array(a) - np.array(b))),
                                   "p": float(st.pvalue), "n": len(a)}
    # protein bootstrap of the pooled AUROC difference
    if per_prot:
        rng = np.random.default_rng(0)
        diffs = []
        arr = np.array([[r["auc_t_rank"], r["auc_rmsf320_rank"]] for r in per_prot])
        for _ in range(2000):
            idx = rng.integers(0, len(arr), len(arr))
            diffs.append(arr[idx, 0].mean() - arr[idx, 1].mean())
        out["boot_median_auc_diff"] = float(np.median(diffs))
        out["boot_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    out["proteins"] = sorted(per_prot, key=lambda r: -r["n"])
    return out


if __name__ == "__main__":
    results = []
    results.append(analyse("B_ProTherm_DDG", {"DDG"}, 0.5, "stabilising"))
    results.append(analyse("B_ProTherm_DTM", {"DTM"}, 0.5, "stabilising"))
    results.append(analyse("A_Domainome_DDG", {"DOMAINOME_DDG"}, 0.5, "damaging"))
    for r in results:
        print(f"\n=== {r['pool']} ===")
        print(f"positions {r['n_positions']}  positives {r['n_positive']}  "
              f"proteins {r['n_proteins']}  both-class proteins {r['n_proteins_both_classes']}")
        print(f"  pooled AUROC  t_rank {r['pooled_auc_t_rank']:.3f} | "
              f"slope_rank {r['pooled_auc_slope_rank']:.3f} | rmsf320_rank {r['pooled_auc_rmsf320_rank']:.3f}")
        print(f"  pooled EF@10% t_rank {r['pooled_ef10_t_rank']:.2f} | "
              f"slope_rank {r['pooled_ef10_slope_rank']:.2f} | rmsf320_rank {r['pooled_ef10_rmsf320_rank']:.2f}")
        pp = r.get("paired_t_vs_rmsf")
        print(f"  paired t vs rmsf: {pp}" if pp else "  paired: too few proteins")
        if "boot_ci" in r:
            print(f"  bootstrap median AUROC diff {r['boot_median_auc_diff']:+.3f} "
                  f"95% CI [{r['boot_ci'][0]:+.3f}, {r['boot_ci'][1]:+.3f}]")
    json.dump(results, open("results/enrichment_v0.json", "w"), indent=1)
    print("\nwrote results/enrichment_v0.json")
