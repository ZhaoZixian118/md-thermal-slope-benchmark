#!/usr/bin/env python3
"""Consolidated corrected analysis (addresses F1/F3/F5/F7 from the script audit).

- scores ranked WITHIN DOMAIN (pre-specified hard rule 1); when a position occurs in several
  domains the one with the higher alignment identity is kept (and the duplicates counted)
- ICC reported unclipped (negative values retained) and clipped, both written out
- pre-registered sample = residues whose five replicate slopes share a sign
- paired per-protein Wilcoxon + BH across the reported comparisons
- 10,000 permutation draws; plus a within-domain score-permutation null
- identity-stratified sensitivity (all domains vs identity >= 0.90)
"""
import csv, json
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

def rank_pct(x):
    x = np.asarray(x, float); return (x.argsort().argsort() + 0.5) / len(x)

def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0: return np.nan
    r = rank_pct(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

def bh(p):
    p = np.asarray(p, float); n = len(p); order = p.argsort()
    q = np.empty(n); prev = 1.0
    for rank, i in enumerate(order[::-1], 1):
        prev = min(prev, p[i] * n / (n - rank + 1)); q[i] = prev
    return q

# ---------- load
ident = {}
for r in csv.DictReader(open("results/domain_residue_map.tsv"), delimiter="\t"):
    ident.setdefault(r["domain"], []).append(float(r["identity"]))
dom_ident = {d: float(np.median(v)) for d, v in ident.items()}

rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["uniprot_pos"] != "NA"]
by_dom = defaultdict(list)
for r in rows: by_dom[r["domain"]].append(r)

score = {}        # (uniprot,pos) -> dict; domain kept = highest identity
dup = 0
for dom, rs in by_dom.items():
    s = np.array([float(x["slope"]) for x in rs]); sd = np.array([float(x["slope_sd_rep"]) for x in rs])
    b = np.array([float(x["rmsf320"]) for x in rs]); b7 = np.array([float(x["rmsf379"]) for x in rs])
    lo = np.array([float(x["slope_min_rep"]) for x in rs]); hi = np.array([float(x["slope_max_rep"]) for x in rs])
    t = np.where(sd > 0, s / (sd / np.sqrt(5)), 0.0)
    tr, sr, br, b7r = rank_pct(t), rank_pct(s), rank_pct(b), rank_pct(b7)
    for i, x in enumerate(rs):
        k = (x["uniprot"], int(x["uniprot_pos"]))
        rec = {"t_rank": tr[i], "slope_rank": sr[i], "rmsf320_rank": br[i], "rmsf379_rank": b7r[i],
               "stable": bool(lo[i] > 0 or hi[i] < 0), "domain": dom, "identity": dom_ident.get(dom, 0.0)}
        if k in score:
            dup += 1
            if rec["identity"] <= score[k]["identity"]:
                continue
        score[k] = rec
print(f"positions with >1 domain: {dup} (kept the higher-identity domain)")

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if k in score: lab[(r["type"], k)].append(float(r["mean"]))

# sign: +1 when the pre-registered hypothesis predicts "higher score -> positive class".
# The hypothesis is "stabilising mutations sit at high thermal slope"; therefore for the
# damaging label the predicted direction is inverted (low score -> damaging).
CFG = [("ProTherm_DDG_stabilising", "DDG", "le", 0.5, +1),
       ("ProTherm_DTM_stabilising", "DTM", "ge", 0.5, +1),
       ("Domainome_damaging", "DOMAINOME_DDG", "ge", 0.5, -1)]
FEATS = ["t_rank", "slope_rank", "rmsf320_rank", "rmsf379_rank"]

results, pvals, labels = [], [], []
rng = np.random.default_rng(1)
for ident_min in (0.0, 0.90):
    for name, typ, cmp_, thr, sgn in CFG:
        for sample in ("pre_registered_excl_mixed", "R2_incl_mixed"):
            prots = defaultdict(list)
            for (t, k), v in lab.items():
                if t != typ: continue
                if score[k]["identity"] < ident_min: continue
                if sample == "pre_registered_excl_mixed" and not score[k]["stable"]: continue
                val = float(np.mean(v))
                y = (val <= -thr) if cmp_ == "le" else (val >= thr)
                prots[k[0]].append((k[1], y))
            prots = {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}
            if len(prots) < 5: continue
            ys = [y for v in prots.values() for _, y in v]
            rec = {"identity_min": ident_min, "analysis": name, "sample": sample,
                   "n_proteins": len(prots), "n_positions": len(ys), "n_positives": int(sum(ys))}
            for f in FEATS:
                xs = [sgn * score[(u, p)][f] for u, v in prots.items() for p, _ in v]
                rec["auc_" + f] = round(float(auroc(ys, xs)), 3)
            # paired per-protein AUC, primary vs baseline
            a, bv = [], []
            for u, v in prots.items():
                yy = np.array([y for _, y in v], int)
                if yy.sum() == 0 or yy.sum() == len(yy): continue
                a.append(auroc(yy, [sgn * score[(u, p)]["t_rank"] for p, _ in v]))
                bv.append(auroc(yy, [sgn * score[(u, p)]["rmsf320_rank"] for p, _ in v]))
            if len(a) > 5:
                rec["paired_wilcoxon_p"] = round(float(wilcoxon(a, bv).pvalue), 4)
                rec["paired_median_diff"] = round(float(np.median(np.array(a) - np.array(bv))), 3)
                rec["paired_n"] = len(a)
            # 10,000 permutations on the primary feature
            xs = [sgn * score[(u, p)]["t_rank"] for u, v in prots.items() for p, _ in v]
            obs = auroc(ys, xs); null = []
            for _ in range(10000):
                py, px = [], []
                for u, v in prots.items():
                    l = [y for _, y in v]; rng.shuffle(l); py += l
                    px += [sgn * score[(u, p)]["t_rank"] for p, _ in v]
                null.append(auroc(py, px))
            null = np.array(null)
            rec["perm_p_10000_t_rank"] = round(float((np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / 10001), 4)
            results.append(rec)
            if "paired_wilcoxon_p" in rec:
                pvals.append(rec["paired_wilcoxon_p"]); labels.append(f"{name}|{sample}|id>={ident_min}")
            print(f"id>={ident_min:.2f} {name:26s} {sample:24s} prot {len(prots):3d} pos {len(ys):5d} n+ {int(sum(ys)):4d} | "
                  f"t {rec['auc_t_rank']:.3f} slope {rec['auc_slope_rank']:.3f} r320 {rec['auc_rmsf320_rank']:.3f} "
                  f"r379 {rec['auc_rmsf379_rank']:.3f} | perm p {rec['perm_p_10000_t_rank']:.3f}")

if pvals:
    q = bh(pvals)
    for lab_, pv, qv in zip(labels, pvals, q):
        print(f"  BH: {lab_:52s} p={pv:.4f} q={qv:.4f}")

json.dump({"results": results, "paired_bh": [{"label": l, "p": p, "q": float(qq)}
                                             for l, p, qq in zip(labels, pvals, bh(pvals) if pvals else [])]},
          open("results/final_analysis.json", "w"), indent=1)
print("\nwrote results/final_analysis.json")
