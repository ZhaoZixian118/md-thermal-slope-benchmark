#!/usr/bin/env python3
"""Corrected enrichment: per-label-type direction, and the pre-registered sample (mixed excluded).

Sign conventions (pre-specified):
  DDG  : positive = destabilising   -> stabilising = value <= -threshold
  DTM  : positive = stabilising     -> stabilising = value >= +threshold
  DOMAINOME_DDG : positive = destabilising -> damaging = value >= +threshold

The pre-registered primary analysis excludes residues whose five replicate slopes are not
all the same sign (pre-specified hard rule 2); including them is sensitivity analysis R2.
"""
import csv, json
from collections import defaultdict
import numpy as np

def rank_pct(x):
    x = np.asarray(x, float); return (x.argsort().argsort() + 0.5) / len(x)

def auroc(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0: return np.nan
    r = rank_pct(x) * len(x)
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)

rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["uniprot_pos"] != "NA"]
byp = defaultdict(list)
for r in rows: byp[r["uniprot"]].append(r)
sc = {}
for u, rs in byp.items():
    s = np.array([float(x["slope"]) for x in rs]); sd = np.array([float(x["slope_sd_rep"]) for x in rs])
    b = np.array([float(x["rmsf320"]) for x in rs]); b7 = np.array([float(x["rmsf379"]) for x in rs])
    lo = np.array([float(x["slope_min_rep"]) for x in rs]); hi = np.array([float(x["slope_max_rep"]) for x in rs])
    t = np.where(sd > 0, s / (sd / np.sqrt(5)), 0.0)
    for i, x in enumerate(rs):
        sc[(u, int(x["uniprot_pos"]))] = {"t_rank": rank_pct(t)[i], "slope_rank": rank_pct(s)[i],
                                          "rmsf320_rank": rank_pct(b)[i], "rmsf379_rank": rank_pct(b7)[i],
                                          "stable": bool(lo[i] > 0 or hi[i] < 0)}

lab = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if k in sc: lab[(r["type"], k)].append(float(r["mean"]))

CFG = [("ProTherm_DDG_stabilising", "DDG", "le", 0.5, "stabilising"),
       ("ProTherm_DTM_stabilising", "DTM", "ge", 0.5, "stabilising"),
       ("Domainome_damaging", "DOMAINOME_DDG", "ge", 0.5, "damaging")]

out = []
for name, typ, cmp_, thr, direction in CFG:
    for subset in ("pre_registered_excl_mixed", "R2_incl_mixed"):
        prots = defaultdict(list)
        for (t, k), v in lab.items():
            if t != typ: continue
            if subset == "pre_registered_excl_mixed" and not sc[k]["stable"]: continue
            val = float(np.mean(v))
            y = (val <= -thr) if cmp_ == "le" else (val >= thr)
            prots[k[0]].append((k[1], y))
        prots = {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}
        if not prots:
            continue
        ys = [y for v in prots.values() for _, y in v]
        rec = {"analysis": name, "subset": subset, "n_proteins": len(prots),
               "n_positions": len(ys), "n_positives": int(sum(ys))}
        for f in ("t_rank", "slope_rank", "rmsf320_rank", "rmsf379_rank"):
            xs = [sc[(u, p)][f] for u, v in prots.items() for p, _ in v]
            rec["auc_" + f] = round(float(auroc(ys, xs)), 3)
        out.append(rec)
        print(f"{name:28s} {subset:26s} prot {len(prots):3d} pos {len(ys):5d} n+ {int(sum(ys)):4d} | "
              f"t {rec['auc_t_rank']:.3f} slope {rec['auc_slope_rank']:.3f} "
              f"rmsf320 {rec['auc_rmsf320_rank']:.3f} rmsf379 {rec['auc_rmsf379_rank']:.3f}")

json.dump(out, open("results/enrichment_corrected.json", "w"), indent=1)
print("\nwrote results/enrichment_corrected.json")

# ---- permutation p-values for the corrected configurations
import itertools
rng = np.random.default_rng(5)
print("\npermutation tests (2,000 draws, protein-wise label shuffle):")
perm_rows = []
for name, typ, cmp_, thr, direction in CFG:
    for subset in ("pre_registered_excl_mixed", "R2_incl_mixed"):
        prots = defaultdict(list)
        for (t, k), v in lab.items():
            if t != typ: continue
            if subset == "pre_registered_excl_mixed" and not sc[k]["stable"]: continue
            val = float(np.mean(v))
            y = (val <= -thr) if cmp_ == "le" else (val >= thr)
            prots[k[0]].append((k[1], y))
        prots = {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}
        if len(prots) < 5: continue
        row = {"analysis": name, "subset": subset}
        for f in ("t_rank", "slope_rank", "rmsf320_rank", "rmsf379_rank"):
            ys = [y for v in prots.values() for _, y in v]
            xs = [sc[(u, p)][f] for u, v in prots.items() for p, _ in v]
            obs = auroc(ys, xs)
            null = []
            for _ in range(2000):
                py, px = [], []
                for u, v in prots.items():
                    l = [y for _, y in v]; rng.shuffle(l); py += l
                    px += [sc[(u, p)][f] for p, _ in v]
                null.append(auroc(py, px))
            null = np.array(null)
            row[f + "_p"] = round(float((np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)) + 1) / 2001), 3)
        perm_rows.append(row)
        print(f"  {name:28s} {subset:26s} p(t)={row.get('t_rank_p')}  p(slope)={row.get('slope_rank_p')}  "
              f"p(rmsf320)={row.get('rmsf320_rank_p')}  p(rmsf379)={row.get('rmsf379_rank_p')}")
json.dump(perm_rows, open("results/enrichment_corrected_perm.json", "w"), indent=1)
print("wrote results/enrichment_corrected_perm.json")
