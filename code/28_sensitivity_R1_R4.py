#!/usr/bin/env python3
"""Pre-registered sensitivity analyses R1-R4 (pre-specified sensitivity analyses)."""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

def rank_pct(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)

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
    b = np.array([float(x["rmsf320"]) for x in rs])
    lo = np.array([float(x["slope_min_rep"]) for x in rs]); hi = np.array([float(x["slope_max_rep"]) for x in rs])
    t = np.where(sd > 0, s / (sd / np.sqrt(5)), 0.0)
    for i, x in enumerate(rs):
        sc[(u, int(x["uniprot_pos"]))] = {"t": t[i], "t_rank": rank_pct(t)[i], "slope": s[i],
                                          "slope_rank": rank_pct(s)[i], "rmsf320": b[i],
                                          "rmsf320_rank": rank_pct(b)[i],
                                          "stable_sign": bool(lo[i] > 0 or hi[i] < 0)}

labels = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    k = (r["uniprot"], int(r["position"]))
    if k in sc:
        labels[(r["type"], k)].append(float(r["mean"]))
pos_val = defaultdict(dict)
for (typ, k), v in labels.items():
    pos_val[typ][k] = float(np.mean(v))

def run(types, thr, direction, subset=None, only_stable=True):
    lab = pos_val[types]
    prots = defaultdict(list)
    for k, v in lab.items():
        if subset is not None and k[0] not in subset: continue
        if only_stable and not sc[k]["stable_sign"]: continue
        y = (v <= -thr) if direction == "stabilising" else (v >= thr)
        prots[k[0]].append((k[1], y))
    prots = {u: v for u, v in prots.items() if 0 < sum(y for _, y in v) < len(v)}
    out = {}
    if not prots: return None
    ys = [y for v in prots.values() for _, y in v]
    for f in ("t_rank", "slope_rank", "rmsf320_rank"):
        xs = [sc[(u, p)][f] for u, v in prots.items() for p, _ in v]
        out[f] = auroc(ys, xs)
    out["n_prot"] = len(prots); out["n_pos"] = len(prots); out["n_positions"] = len(ys)
    # coverage: measured positions / domain residues per protein
    cov = {}
    for u, v in prots.items():
        ndom = len({p for (uu, p) in sc if uu == u})
        cov[u] = len(v) / ndom if ndom else 0
    out["coverage"] = cov
    return out

OUT = []
def rec(tag, r, note=""):
    if r: OUT.append([tag, note, r["n_prot"], r["n_positions"],
                      round(r["t_rank"],3), round(r["slope_rank"],3), round(r["rmsf320_rank"],3)])

print("=== R1: label threshold ===")
for thr in (0.3, 0.5, 0.7):
    r = run("DDG", thr, "stabilising")
    print(f"  ProTherm stabilising, |ddG|>={thr}: t_rank {r['t_rank']:.3f}  slope_rank {r['slope_rank']:.3f}  "
          f"rmsf320 {r['rmsf320_rank']:.3f}  (proteins {r['n_prot']}, positions {r['n_positions']})")
    rec(f"R1_threshold_{thr}", r, "stable-sign residues only")

print("\n=== R2: mixed-sign residues re-included ===")
r_inc = run("DDG", 0.5, "stabilising", only_stable=False)
print(f"  all residues: t_rank {r_inc['t_rank']:.3f}  slope_rank {r_inc['slope_rank']:.3f}  "
      f"rmsf320 {r_inc['rmsf320_rank']:.3f}  (proteins {r_inc['n_prot']}, positions {r_inc['n_positions']})")
rec("R2_mixed_included", r_inc, "all residues (main analysis)")

print("\n=== R3: B pool, proteins with >=50 in-domain mutations ===")
gate = {r["uniprot"]: int(r["n_mut_in_domain_aaOK"]) for r in csv.DictReader(open("results/domain_gate.tsv"), delimiter="\t")}
big = {u for u, n in gate.items() if n >= 50}
r_big = run("DDG", 0.5, "stabilising", subset=big)
if r_big:
    print(f"  subset of {len(big)} proteins: t_rank {r_big['t_rank']:.3f}  "
          f"(proteins used {r_big['n_prot']}, positions {r_big['n_positions']})")
    rec("R3_highmutation_proteins", r_big, ">=50 in-domain mutations")

print("\n=== R4: pooled AUROC by coverage tertile (Domainome) ===")
r = run("DOMAINOME_DDG", 0.5, "damaging", only_stable=False)
if r:
    cov = r["coverage"]; vals = np.array(list(cov.values()))
    q1, q2 = np.percentile(vals, [33.3, 66.7])
    for name, sel in (("low", {u for u, c in cov.items() if c <= q1}),
                      ("mid", {u for u, c in cov.items() if q1 < c <= q2}),
                      ("high", {u for u, c in cov.items() if c > q2})):
        rr = run("DOMAINOME_DDG", 0.5, "damaging", subset=sel, only_stable=False)
        if rr:
            print(f"  coverage {name}: {rr['n_prot']} proteins, rmsf320 AUROC {rr['rmsf320_rank']:.3f}, "
                  f"slope AUROC {rr['slope_rank']:.3f}")
            rec(f"R4_coverage_{name}", rr, "Domainome, damaging label")

with open("results/sensitivity_R1_R4.tsv", "w") as fh:
    fh.write("analysis\tnote\tn_proteins\tn_positions\tauc_t_rank\tauc_slope_rank\tauc_rmsf320\n")
    for row in OUT:
        fh.write("\t".join(str(x) for x in row) + "\n")
print("\nwrote results/sensitivity_R1_R4.tsv")
