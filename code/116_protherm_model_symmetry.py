#!/usr/bin/env python3
"""Add ESM-2 entropy, SeqDance and ESMDance to the ProTherm |ddG| >= 1.0 endpoint.

The new title covers protein stability and abundance.  Table S12 currently has
seven non-language features for the in-vitro ProTherm endpoint; the Domainome
table has the same models.  This script scores the three existing per-residue
model outputs on exactly the 22-protein / 374-site Table S12 pool, using the
same within-domain percentile ranks and "more rigid -> more damaging" orientation
as every other feature.  No model inference is run; raw outputs already exist.

Inputs:
  results/positions_features.pkl
  results/esm2_zeroshot_raw.tsv
  results/seqdance_raw.tsv
  results/esmdance_raw.tsv
  results/residue_slopes.tsv
  data/raw/fp_labels.tsv

Output:
  results/final_checks/protherm_model_symmetry.tsv
  results/final_checks/protherm_model_symmetry.json
"""
import csv, json, os, pickle
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)

import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

S = pickle.load(open("results/positions_features.pkl", "rb"))
DOMAIN_OF = {k: v["dom"] for k, v in S.items()}
BASE_FEATS = ["rsa", "n12", "n8", "gnm", "rmsf320", "slope", "zdiff", "kd", "resid", "rel", "t_rank"]
B = 2000
RNG = np.random.default_rng(20261203)

# ---------------------------------------------------------------- Table S12 pool
raw = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    if r["type"] != "DDG":
        continue
    k = (r["uniprot"], int(r["position"]))
    if k in S:
        raw[k].append(float(r["mean"]))
red = {k: float(np.mean(v)) for k, v in raw.items()}

prots = defaultdict(list)
for k, v in red.items():
    if k not in S or not S[k]["stable"]:
        continue
    rec = S[k]
    vals = {f: rec[("rank", f)] for f in BASE_FEATS}
    if any(x != x for x in vals.values()):
        continue
    prots[k[0]].append((k[1], abs(v) >= 1.0, vals))
prots = {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}
# Keep this in sorted(prots) order: the bootstrap blocks below index sorted(prots).
sites = [(u, p, int(y), vals) for u in sorted(prots) for (p, y, vals) in prots[u]]
print(f"Table S12 pool: {len(prots)} proteins / {len(sites)} sites / {sum(s[2] for s in sites)} positives")
assert len(prots) == 22 and len(sites) == 374 and sum(s[2] for s in sites) == 211


def auroc_legacy(y, x):
    """The Table S12 convention: rp(x) * n gives ranks 0.5..n-0.5.

    The current tie-aware AUROC is 0.5/n_neg higher; the two are reported
    together so the added rows match the seven existing rows in Table S12.
    """
    r = F.rp(x) * len(x)
    npos = int(y.sum()); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def auroc_feat(feat, sgn):
    y = np.array([s[2] for s in sites], int)
    x = np.array([sgn * s[3][feat] for s in sites], float)
    return F.auroc(y, x), auroc_legacy(y, x)


# reproduction check against the published Table S12 rows (legacy convention)
for feat, expect in (("rsa", 0.7359), ("n12", 0.7270), ("gnm", 0.7120),
                     ("rmsf320", 0.6964), ("kd", 0.6806), ("slope", 0.6176),
                     ("t_rank", 0.4589)):
    cur, old = auroc_feat(feat, F.SGN[feat])
    print(f"check {feat:8s} current {cur:.4f} | legacy {old:.4f} (published {expect:.4f})")
    assert abs(old - expect) < 5e-4, (feat, old, expect)

# ---------------------------------------------------------------- model ranks
def rank_within_domain(rows):
    """rows: (domain, res_index, uniprot, pos, value) -> {(uniprot,pos): percentile}.

    Only the retained domain recorded in S is accepted for each (uniprot,pos);
    first encountered wins.  This matches Section 4.10 and prevents a residue
    seen in a discarded domain from overwriting its retained-domain rank.
    """
    bydom = defaultdict(list)
    for d, ri, u, p, v in rows:
        if DOMAIN_OF.get((u, p)) != d:
            continue
        bydom[d].append((u, p, v))
    out = {}
    for d, vals in bydom.items():
        arr = np.array([v for _, _, v in vals], float)
        ok = arr == arr
        if ok.sum() < 3:
            continue
        r = np.full(len(arr), np.nan)
        r[ok] = F.rp(arr[ok])
        for (u, p, _), rv in zip(vals, r):
            if rv == rv:
                out.setdefault((u, p), float(rv))
    return out

# ESM-2: raw file already carries UniProt coordinates
rows = []
for r in csv.DictReader(open("results/esm2_zeroshot_raw.tsv"), delimiter="\t"):
    if r["uniprot_pos"] == "NA":
        continue
    rows.append((r["domain"], int(r["res_index"]), r["uniprot"], int(r["uniprot_pos"]), float(r["entropy"])))
esm2 = rank_within_domain(rows)
print("ESM-2 ranks:", len(esm2))

# map (domain,res_index) -> UniProt for SeqDance/ESMDance
key = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["uniprot_pos"] == "NA":
        continue
    key[(r["domain"], int(r["res_index"]))] = (r["uniprot"], int(r["uniprot_pos"]))

def raw_model(path, col):
    rows = []
    for r in csv.DictReader(open(path), delimiter="\t"):
        k = key.get((r["domain"], int(r["res_index"])))
        if k is None:
            continue
        rows.append((r["domain"], int(r["res_index"]), k[0], k[1], float(r[col])))
    return rank_within_domain(rows)

seqdance = raw_model("results/seqdance_raw.tsv", "seqdance_rmsf")
esmdance = raw_model("results/esmdance_raw.tsv", "esmdance_rmsf")
print("SeqDance ranks:", len(seqdance), "ESMDance ranks:", len(esmdance))

models = {"ESM-2 entropy": esm2, "SeqDance": seqdance, "ESMDance": esmdance}
missing = {name: sum(1 for u, p, _, _ in sites if (u, p) not in m) for name, m in models.items()}
print("missing model ranks in pool:", missing)
assert all(v == 0 for v in missing.values()), missing

# ---------------------------------------------------------------- AUROC + bootstrap
units = sorted(prots)
start, i0 = {}, 0
for u in units:
    start[u] = i0; i0 += len(prots[u])
sels = [np.concatenate([np.arange(start[units[j]], start[units[j]] + len(prots[units[j]]))
                        for j in RNG.choice(len(units), len(units), replace=True)])
        for _ in range(B)]

def vec(feat, sgn):
    y = np.array([s[2] for s in sites], int)
    x = np.array([sgn * s[3][feat] for s in sites], float)
    return y, x

def boot_ci(y, x):
    vals = np.array([auroc_legacy(y[s], x[s]) for s in sels])
    vals = vals[vals == vals]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

rows_out = []
for feat, sgn, label in ([(f, F.SGN[f], f) for f in BASE_FEATS] +
                         [("esm2", -1, "ESM-2 entropy"), ("seqdance", -1, "SeqDance"),
                          ("esmdance", -1, "ESMDance")]):
    if label in models:
        # attach model rank to each site record so the same scoring path applies
        for u, p, y, vals in sites:
            vals[feat] = models[label][(u, p)]
    y, x = vec(feat, sgn)
    a = F.auroc(y, x)
    old = auroc_legacy(y, x)
    lo, hi = boot_ci(y, x)
    rows_out.append((label, round(float(old), 4), round(float(lo), 4), round(float(hi), 4),
                     round(float(a), 4)))
    print(f"{label:18s} legacy {old:.4f} | current {a:.4f} [{lo:.4f}, {hi:.4f}]")

# paired deltas
MODEL_FEAT = {"esm2": "ESM-2 entropy", "seqdance": "SeqDance", "esmdance": "ESMDance"}

def delta_boot(f1, f2):
    y1, x1 = vec(f1, -1 if f1 in MODEL_FEAT else F.SGN[f1])
    y2, x2 = vec(f2, -1 if f2 in MODEL_FEAT else F.SGN[f2])
    d_obs = auroc_legacy(y1, x1) - auroc_legacy(y2, x2)
    d = np.array([auroc_legacy(y1[s], x1[s]) - auroc_legacy(y2[s], x2[s]) for s in sels])
    d = d[d == d]
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(d_obs), float(lo), float(hi), float(min(p, 1)), float((d <= 0).mean())

paired = []
for a, b in (("esm2", "slope"), ("esm2", "seqdance"), ("esmdance", "esm2")):
    d, lo, hi, p, fle = delta_boot(a, b)
    paired.append({"a": a, "b": b, "delta": round(d, 4), "ci_lo": round(lo, 4),
                   "ci_hi": round(hi, 4), "p": round(p, 4), "frac_le_0": round(fle, 3)})
    print(f"{a} - {b}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] p={p:.3f}")

os.makedirs("results/final_checks", exist_ok=True)
with open("results/final_checks/protherm_model_symmetry.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["feature", "oriented_auroc_legacy", "ci_lo", "ci_hi", "auroc_tie_aware"])
    w.writerows(rows_out)
with open("results/final_checks/protherm_model_symmetry.json", "w") as fh:
    json.dump({"n_proteins": len(prots), "n_sites": len(sites),
               "n_positives": sum(s[2] for s in sites),
               "auroc_convention": "legacy Table S12 0.5-offset ranking; tie-aware value also recorded",
               "rows": [{"feature": r[0], "auroc_legacy": r[1], "ci_lo": r[2], "ci_hi": r[3],
                         "auroc_tie_aware": r[4]} for r in rows_out],
               "paired": paired, "B": B, "seed": 20261203}, fh, indent=1)
print("wrote results/final_checks/protherm_model_symmetry.tsv/.json")
