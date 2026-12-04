#!/usr/bin/env python3
"""Auxiliary-channel fusion and extended feature comparison for extended analysis.

Reads:
  results/positions_features.pkl
  results/esm2_zeroshot_raw.tsv
  results/esm2_650m_zeroshot.tsv
  results/proteinmpnn_zeroshot.tsv
  results/seqdance_raw.tsv
  data/raw/fp_labels.tsv
  results/figure_data/site_table_661.tsv

Writes:
  results/final_checks/119_auxiliary_fusion_summary.json
  results/final_checks/119_auxiliary_fusion_summary.tsv
"""
import csv, json, os, pickle
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(ROOT, "code/_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

S = pickle.load(open("results/positions_features.pkl", "rb"))
DOMAIN_OF = {k: v["dom"] for k, v in S.items()}
B = 2000
RNG = np.random.default_rng(20261203)
SELS = {}
BASE = ["rsa", "rmsf320", "slope"]


def rp(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)


def auroc(y, x):
    return F.auroc(np.asarray(y, int), np.asarray(x, float))


def auroc_legacy(y, x):
    y = np.asarray(y, int); x = np.asarray(x, float)
    r = rp(x) * len(x); npos = int(y.sum()); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def model_rank(path, col):
    """within-domain percentile rank keyed by (domain, uniprot, pos)."""
    rows = defaultdict(list)
    for r in csv.DictReader(open(path), delimiter="\t"):
        if r["uniprot"] == "NA" or r["uniprot_pos"] in ("NA", "0"):
            continue
        rows[r["domain"]].append((r["uniprot"], int(r["uniprot_pos"]), float(r[col])))
    out = {}
    for d, v in rows.items():
        r = rp([x[2] for x in v])
        for (u, p, _), rv in zip(v, r):
            if (u, p) in S and DOMAIN_OF[(u, p)] == d:
                out.setdefault((u, p), float(rv))
    return out


def raw_rank(path, col):
    rows = defaultdict(list)
    for r in csv.DictReader(open(path), delimiter="\t"):
        k = (r["domain"], int(r["res_index"]))
        rows[r["domain"]].append(k)
    vals = {}
    for d, v in rows.items():
        vals[d] = rp([float(r[col]) for r in csv.DictReader(open(path), delimiter="\t")
                      if r["domain"] == d])
    # rebuild cleanly by domain order
    out = {}
    by = defaultdict(list)
    for r in csv.DictReader(open(path), delimiter="\t"):
        by[r["domain"]].append(r)
    for d, rs in by.items():
        r = rp([float(x[col]) for x in rs])
        for rec, rv in zip(rs, r):
            key = None
            for k, v in S.items():
                if v["dom"] == d and v.get("resseq") == rec.get("res_index"):
                    key = k; break
            # prefer residue_slopes map below for models
    return out


# generic rank map from (domain,res_index) via residue_slopes
keymap = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["uniprot_pos"] != "NA":
        keymap[(r["domain"], int(r["res_index"]))] = (r["uniprot"], int(r["uniprot_pos"]))

def rank_model_raw(path, col):
    by = defaultdict(list)
    for r in csv.DictReader(open(path), delimiter="\t"):
        k = keymap.get((r["domain"], int(r["res_index"])))
        if k is None or k not in S or DOMAIN_OF[k] != r["domain"]:
            continue
        by[r["domain"]].append((k, float(r[col])))
    out = {}
    for d, v in by.items():
        r = rp([x[1] for x in v])
        for (k, _), rv in zip(v, r):
            out.setdefault(k, float(rv))
    return out

E35 = rank_model_raw("results/esm2_zeroshot_raw.tsv", "entropy")
E650_FILE = os.environ.get("ESM650_FILE", "results/esm2_650m_zeroshot_fp32.tsv")
E650 = model_rank(E650_FILE, "entropy_rank")
MPNN = model_rank("results/proteinmpnn_zeroshot.tsv", "bb_entropy_rank")
MPNN_TF = model_rank("results/proteinmpnn_zeroshot.tsv", "tf_entropy_rank")
E650_NLL = model_rank(E650_FILE, "wt_nll_rank")
MPNN_NLL = model_rank("results/proteinmpnn_zeroshot.tsv", "bb_wt_nll_rank")
MPNN_TF_NLL = model_rank("results/proteinmpnn_zeroshot.tsv", "tf_wt_nll_rank")
ESMD = rank_model_raw("results/esmdance_raw.tsv", "esmdance_rmsf")
SD = rank_model_raw("results/seqdance_raw.tsv", "seqdance_rmsf")

# pools
dom_rows = list(csv.DictReader(open("results/figure_data/site_table_661.tsv"), delimiter="\t"))
dom = {(r["uniprot"], int(r["pos"])): r for r in dom_rows}
# ProTherm pool: stable labels, both classes, base ranks finite
raw = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    if r["type"] == "DDG":
        raw[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
prots = defaultdict(list)
for k, v in raw.items():
    if k not in S or not S[k]["stable"]:
        continue
    if any(S[k][("rank", f)] != S[k][("rank", f)] for f in BASE):
        continue
    prots[k[0]].append((k[1], abs(float(np.mean(v))) >= 1.0, S[k]))
prots = {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}
pt = {(u, p): (int(y), rec) for u, v in prots.items() for p, y, rec in v}


def build_dom():
    out = defaultdict(list)
    for (u, p), r in dom.items():
        if (u, p) not in S:
            continue
        rec = S[(u, p)]
        feats = {f: -float(rec[("rank", f)]) for f in BASE}
        feats["esm35"] = -E35.get((u, p), np.nan)
        feats["esm650"] = -E650.get((u, p), np.nan)
        feats["mpnn"] = -MPNN.get((u, p), np.nan)
        feats["mpnn_tf"] = -MPNN_TF.get((u, p), np.nan)
        feats["esm650_nll"] = -E650_NLL.get((u, p), np.nan)
        feats["mpnn_nll"] = -MPNN_NLL.get((u, p), np.nan)
        feats["mpnn_tf_nll"] = -MPNN_TF_NLL.get((u, p), np.nan)
        feats["seqdance"] = -SD.get((u, p), np.nan)
        feats["esmdance"] = -ESMD.get((u, p), np.nan)
        if any(v != v for v in feats.values()):
            continue
        out[u].append((p, int(r["is_positive"]), feats))
    return {u: v for u, v in out.items() if 0 < sum(t[1] for t in v) < len(v)}


def build_pt():
    out = defaultdict(list)
    for (u, p), (y, rec) in pt.items():
        feats = {f: -float(rec[("rank", f)]) for f in BASE}
        feats["esm35"] = -E35.get((u, p), np.nan)
        feats["esm650"] = -E650.get((u, p), np.nan)
        feats["mpnn"] = -MPNN.get((u, p), np.nan)
        feats["mpnn_tf"] = -MPNN_TF.get((u, p), np.nan)
        feats["esm650_nll"] = -E650_NLL.get((u, p), np.nan)
        feats["mpnn_nll"] = -MPNN_NLL.get((u, p), np.nan)
        feats["mpnn_tf_nll"] = -MPNN_TF_NLL.get((u, p), np.nan)
        feats["seqdance"] = -SD.get((u, p), np.nan)
        feats["esmdance"] = -ESMD.get((u, p), np.nan)
        if any(v != v for v in feats.values()):
            continue
        out[u].append((p, y, feats))
    return {u: v for u, v in out.items() if 0 < sum(t[1] for t in v) < len(v)}

DOM = build_dom(); PT = build_pt()
print("Domainome", len(DOM), sum(len(v) for v in DOM.values()))
print("ProTherm", len(PT), sum(len(v) for v in PT.values()))


def scores(pool, feats):
    by = defaultdict(list)
    for u, v in pool.items():
        for p, y, d in v:
            by[u].append((u, p, int(y), {f: sum(d[f] for f in fs) / len(fs) for fs in [feats]}))
    return by


def flat(pool, feat):
    y, x = [], []
    for u in sorted(pool):
        for p, yy, d in pool[u]:
            y.append(int(yy)); x.append(d[feat])
    return np.array(y), np.array(x)


def sels_for(pool):
    key = id(pool)
    if key in SELS:
        return SELS[key]
    units = sorted(pool); start = {}; i = 0
    for u in units:
        start[u] = i; i += len(pool[u])
    sels = [np.concatenate([np.arange(start[units[j]], start[units[j]] + len(pool[units[j]]))
                            for j in RNG.integers(0, len(units), len(units))]) for _ in range(B)]
    SELS[key] = (units, start, sels)
    return SELS[key]


def boot(pool, feat):
    y, x = flat(pool, feat)
    a = auroc(y, x); al = auroc_legacy(y, x)
    _, _, sels = sels_for(pool)
    vals = np.array([auroc_legacy(y[s], x[s]) for s in sels]); vals = vals[vals == vals]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return a, al, lo, hi, len(y), int(y.sum())


def paired(pool, f1, f2):
    y1, x1 = flat(pool, f1); y2, x2 = flat(pool, f2)
    _, _, sels = sels_for(pool)
    d0 = auroc_legacy(y1, x1) - auroc_legacy(y2, x2)
    d = np.array([auroc_legacy(y1[s], x1[s]) - auroc_legacy(y2[s], x2[s]) for s in sels])
    d = d[d == d]; lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(d0), float(lo), float(hi), float(min(p, 1)), float((d <= 0).mean())


# rank-average fusion: equal-weight mean of oriented scores
def add_fusion(pool, name, comps):
    for u in pool:
        for p, y, d in pool[u]:
            d[name] = sum(d[c] for c in comps) / len(comps)

for pool in (DOM, PT):
    add_fusion(pool, "A1", ["esm650", "rmsf320"])
    add_fusion(pool, "A2", ["esm650", "seqdance"])
    add_fusion(pool, "A3", ["esm650", "rmsf320", "slope"])
    add_fusion(pool, "A1_35", ["esm35", "rmsf320"])
    add_fusion(pool, "A2_35", ["esm35", "seqdance"])
    add_fusion(pool, "A3_35", ["esm35", "rmsf320", "slope"])

features = ["rsa", "esm35", "esm650", "esm650_nll", "mpnn", "mpnn_nll", "mpnn_tf", "mpnn_tf_nll", "seqdance", "esmdance", "rmsf320", "slope", "A1", "A2", "A3", "A1_35", "A2_35", "A3_35"]
rows = []
for pool_name, pool in (("Domainome", DOM), ("ProTherm", PT)):
    for f in features:
        a, al, lo, hi, n, npos = boot(pool, f)
        rows.append((pool_name, f, round(al, 4), round(a, 4), round(lo, 4), round(hi, 4), n, npos))
        print(f"{pool_name:10s} {f:10s} legacy {al:.4f} [{lo:.4f},{hi:.4f}] n={n} pos={npos}")

pairs = [("esm650", "esm35"), ("mpnn", "rsa"), ("mpnn", "rmsf320"),
         ("mpnn", "esm650"), ("mpnn", "mpnn_tf"), ("mpnn", "esm35"),
         ("A1", "esm650"), ("A2", "esm650"), ("A3", "A1"),
         ("A1", "rmsf320"), ("A2", "seqdance"),
         ("A1_35", "esm35"), ("A2_35", "esm35"),
         ("A1_35", "rmsf320"), ("A2_35", "seqdance"),
         ("A1_35", "esmdance"), ("A2_35", "esmdance"), ("A3_35", "A1_35"),
         ("A1_35", "rsa"), ("A1", "rsa"), ("A1", "mpnn")]
prows = []
for pool_name, pool in (("Domainome", DOM), ("ProTherm", PT)):
    for a_, b_ in pairs:
        d, lo, hi, p, fle = paired(pool, a_, b_)
        prows.append((pool_name, a_, b_, round(d, 4), round(lo, 4), round(hi, 4), round(p, 4), round(fle, 3)))
        print(f"{pool_name:10s} {a_} - {b_}: {d:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.3f}")

os.makedirs("results/final_checks", exist_ok=True)
with open("results/final_checks/119_auxiliary_fusion_summary.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "feature", "auroc_legacy", "auroc_tie", "ci_lo", "ci_hi", "n_sites", "n_positives"])
    w.writerows(rows)
    w.writerow([])
    w.writerow(["pool", "a", "b", "delta_a_minus_b", "ci_lo", "ci_hi", "p", "frac_le_0"])
    w.writerows(prows)
ROW_KEYS = ["pool", "feature", "auroc_legacy", "auroc_tie", "ci_lo", "ci_hi", "n_sites", "n_positives"]
PAIR_KEYS = ["pool", "a", "b", "delta", "ci_lo", "ci_hi", "p", "frac_le_0"]
json.dump({"rows": [dict(zip(ROW_KEYS, r, strict=True)) for r in rows],
           "paired": [dict(zip(PAIR_KEYS, r, strict=True)) for r in prows],
           "B": B, "seed": 20261203, "esm650_file": E650_FILE},
          open("results/final_checks/119_auxiliary_fusion_summary.json", "w"), indent=1)
print("wrote 119 summary")
