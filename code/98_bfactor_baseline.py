#!/usr/bin/env python3
"""Task D1: crystal Ca B-factor as a cheap structural baseline.

The local mdCATH PDB files have all B-factors set to 0.00, so the B-factor has to
come from the original PDB entries.  We use the local RCSB cache in
/tmp/rcsb_cache/<PDB>.pdb (downloaded from https://files.rcsb.org/download/;
SHA256 recorded in results/bfactor_pdb_manifest.tsv).  Only X-ray entries are
used: NMR/models do not carry a crystal B-factor, and 2XDF is a solution
structure (NMR+SAXS) despite its "Multiple methods" label.

For each X-ray domain, match the domain residue map to the original chain
(dom[4]) + resseq + icode, read the CA B-factor (columns 61-66), rank B within
the domain over all matched CA atoms, and score labelled sites as -rank(B)
(more rigid -> more damaging, the paper's direction).

Comparison is on the same B-covered sites for B-factor, RMSF@320 and rASA, with
a protein-cluster bootstrap.

Outputs
    results/bfactor_baseline.tsv
    results/bfactor_coverage.tsv
    results/bfactor_pdb_manifest.tsv
    results/FIX_bfactor.md

Run with: python3 -I code/98_bfactor_baseline.py
"""
import os
import sys
import csv
import json
import pickle
import hashlib
import importlib.util
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)

_spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

SEED = 20261126
B = 2000
CACHE = "/tmp/rcsb_cache"
ASM = json.load(open("results/rcsb_assembly.json"))

S = pickle.load(open("results/positions_features.pkl", "rb"))
LAB = F.labels()


def method(pid):
    e = ASM.get(pid)
    return (e.get("rcsb_entry_info") or {}).get("experimental_method") if e else None


def parse_ca(path):
    """(chain, resseq, icode) -> CA B-factor; first altloc blank/A."""
    ca = {}
    with open(path) as fh:
        for line in fh:
            if line[:6] not in ("ATOM  ", "HETATM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            if line[16] not in (" ", "A"):
                continue
            ch = line[21]
            resseq = line[22:26].strip()
            icode = line[26].strip() or "-"
            try:
                b = float(line[60:66])
            except ValueError:
                continue
            ca.setdefault((ch, resseq, icode), b)
    return ca


# ---------------------------------------------------------------------------
# B ranks per domain
# ---------------------------------------------------------------------------
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
ROWS = defaultdict(list)
for r in csv.DictReader(open("results/domain_residue_map.tsv"), delimiter="\t"):
    if r["domain"] in KEEP:
        ROWS[r["domain"]].append(r)

B_RANK = {}
DOM_B = {}
dom_method = {}
missing = []
for d in sorted(KEEP):
    pid = d[:4].upper()
    m = method(pid)
    dom_method[d] = m
    path = os.path.join(CACHE, f"{pid}.pdb")
    if not os.path.exists(path):
        missing.append((d, pid))
        continue
    if m != "X-ray":
        continue
    ca = parse_ca(path)
    ch = d[4]
    vals, keys = [], []
    for r in ROWS[d]:
        k = (ch, r["resseq"], r["icode"])
        if k in ca:
            vals.append(ca[k])
            keys.append(r)
    if len(vals) < 5:
        continue
    rk = F.rp(np.array(vals, float))
    kept = 0
    for r, rv in zip(keys, rk):
        if r["uniprot_pos"] == "NA":
            continue
        key = (r["uniprot"], int(r["uniprot_pos"]))
        if key in S and S[key]["dom"] == d:
            B_RANK[key] = float(rv)
            kept += 1
    DOM_B[d] = dict(n_atoms=len(vals), n_mapped=kept, match_frac=len(vals) / max(len(ROWS[d]), 1))

xray_doms = {d for d, m in dom_method.items() if m == "X-ray"}
print(f"domains: {len(KEEP)}; X-ray {len(xray_doms)}; NMR/other {len(KEEP)-len(xray_doms)}; "
      f"B-mapped positions {len(B_RANK)}; domains with B {len(DOM_B)}; missing PDB files {len(missing)}")
assert len(xray_doms) == 106, len(xray_doms)
assert len(DOM_B) == 106, len(DOM_B)
assert max(v["match_frac"] for v in DOM_B.values()) <= 1.0
print(f"match fraction: min {min(v['match_frac'] for v in DOM_B.values()):.4f}, "
      f"median {np.median([v['match_frac'] for v in DOM_B.values()]):.4f}")

# ---------------------------------------------------------------------------
# pools (same as Task C)
# ---------------------------------------------------------------------------
def domain_pool(sample):
    t = F.table(S, sample, "rank", ["slope", "rmsf320", "rsa"], lab=LAB)
    out = defaultdict(list)
    for u, v in t.items():
        for p, y, vals in v:
            out[u].append((p, int(y), dict(vals, dom=S[(u, p)]["dom"])))
    return out


def protherm_pool(sample, thr=1.0):
    raw = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] != "DDG":
            continue
        k = (r["uniprot"], int(r["position"]))
        if k in S:
            raw[k].append(float(r["mean"]))
    out = defaultdict(list)
    for k, v in raw.items():
        rec = S[k]
        if sample == "prereg" and not rec["stable"]:
            continue
        vals = {f: rec[("rank", f)] for f in ("rsa", "rmsf320", "slope")}
        if any(x != x for x in vals.values()):
            continue
        out[k[0]].append((k[1], int(abs(float(np.mean(v))) >= thr),
                          dict(vals, dom=rec["dom"])))
    return {u: v for u, v in out.items() if 0 < sum(t[1] for t in v) < len(v)}


POOLS = [
    ("ProTherm|ddG|>=1.0|prereg", protherm_pool("prereg")),
    ("ProTherm|ddG|>=1.0|all", protherm_pool("all")),
    ("Domainome|prereg", domain_pool("prereg")),
    ("Domainome|all", domain_pool("all")),
]

# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------
def boot(recs, feats=("bfactor", "rmsf320", "rsa"), B=B, seed=SEED):
    prots = sorted({r[0] for r in recs})
    by = defaultdict(list)
    for r in recs:
        by[r[0]].append(r)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(prots), size=(B, len(prots)))
    vals = {f: [] for f in feats}
    dvals = {f: [] for f in feats if f != "rmsf320"}
    used = 0
    for draw in draws:
        rr = [r for i in draw for r in by[prots[i]]]
        ys = np.array([r[2] for r in rr], int)
        if ys.sum() == 0 or ys.sum() == len(ys):
            continue
        a = {f: F.auroc(ys, np.array([-r[3][f] for r in rr], float)) for f in feats}
        if any(x != x for x in a.values()):
            continue
        used += 1
        for f in feats:
            vals[f].append(a[f])
        for f in dvals:
            dvals[f].append(a[f] - a["rmsf320"])
    out = {}
    for f in feats:
        v = np.array(vals[f])
        out[f] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), used) if len(v) else (np.nan, np.nan, 0)
    for f in dvals:
        v = np.array(dvals[f])
        out[f + "_delta"] = ((float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)),
                              float(np.mean(v <= 0)), used) if len(v) else (np.nan, np.nan, np.nan, 0))
    return out


def fmt(x):
    return f"{x:.6f}" if isinstance(x, float) and x == x else "NA"


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------
rows = []
coverage = []
for pool_name, pr in POOLS:
    recs = []
    for u, v in pr.items():
        for p, y, d in v:
            if d["dom"] in DOM_B and (u, p) in B_RANK:
                recs.append((u, p, y, dict(d, bfactor=B_RANK[(u, p)])))
    nprot = len({r[0] for r in recs})
    nsite = len(recs)
    npos = int(sum(r[2] for r in recs))
    ndom = len({r[3]["dom"] for r in recs})
    print(f"\n{pool_name}: B-covered {nprot} proteins / {nsite} sites / {npos} positives / {ndom} domains")
    if nsite == 0:
        continue
    point = {f: F.auroc(np.array([r[2] for r in recs], int),
                        np.array([-r[3][f] for r in recs], float))
             for f in ("bfactor", "rmsf320", "rsa")}
    bt = boot(recs) if nprot >= 2 else None
    for f, label in [("bfactor", "crystal_CA_Bfactor"),
                     ("rmsf320", "RMSF@320K"),
                     ("rsa", "rASA")]:
        if bt is None:
            lo = hi = np.nan
            dlo = dhi = pfrac = np.nan
        else:
            lo, hi, _ = bt[f]
            if f == "rmsf320":
                dlo = dhi = pfrac = np.nan
            else:
                dlo, dhi, pfrac, _ = bt[f + "_delta"]
        rows.append(dict(
            pool=pool_name, feature=label, auroc=point[f], ci_lo=lo, ci_hi=hi,
            delta_vs_rmsf=(point[f] - point["rmsf320"] if f != "rmsf320" else np.nan),
            delta_ci_lo=dlo, delta_ci_hi=dhi, p_delta_le_0=pfrac,
            n_proteins=nprot, n_sites=nsite, n_positives=npos, n_domains=ndom,
            note="X-ray domains only; same B-covered sites for all features; "
                 "B rank within domain over all matched CA; score=-rank"))
    # coverage relative to the full pool
    full = sum(len(v) for v in pr.values())
    full_prot = len(pr)
    full_pos = sum(int(t[1]) for v in pr.values() for t in v)
    coverage.append(dict(pool=pool_name, n_proteins_full=full_prot, n_sites_full=full,
                         n_positives_full=full_pos, n_proteins_xray=nprot,
                         n_sites_xray=nsite, n_positives_xray=npos, n_domains_xray=ndom,
                         xray_site_share=nsite / full if full else np.nan,
                         note="NMR/other domains excluded"))

cols = ["pool", "feature", "auroc", "ci_lo", "ci_hi", "delta_vs_rmsf",
        "delta_ci_lo", "delta_ci_hi", "p_delta_le_0", "n_proteins", "n_sites",
        "n_positives", "n_domains", "note"]
with open("results/bfactor_baseline.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
    w.writeheader()
    for r in rows:
        w.writerow({k: (fmt(v) if isinstance(v, float) else v) for k, v in r.items()})
print("\nwrote results/bfactor_baseline.tsv")

with open("results/bfactor_coverage.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(coverage[0].keys()), delimiter="\t")
    w.writeheader()
    for r in coverage:
        w.writerow({k: (fmt(v) if isinstance(v, float) else v) for k, v in r.items()})
print("wrote results/bfactor_coverage.tsv")

# PDB manifest (SHA256 for provenance)
man = []
for pid in sorted({d[:4].upper() for d in KEEP}):
    path = os.path.join(CACHE, f"{pid}.pdb")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else "MISSING"
    man.append(dict(pdb_id=pid, method=method(pid), n_domains=sum(1 for d in KEEP if d[:4].upper() == pid),
                    sha256=h, url=f"https://files.rcsb.org/download/{pid}.pdb"))
with open("results/bfactor_pdb_manifest.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["pdb_id", "method", "n_domains", "sha256", "url"], delimiter="\t")
    w.writeheader()
    for r in man:
        w.writerow(r)
print(f"wrote results/bfactor_pdb_manifest.tsv ({len(man)} PDB entries)")

pickle.dump({"rows": rows, "coverage": coverage, "dom_b": DOM_B,
             "manifest": man}, open("results/bfactor_summary.pkl", "wb"))
print("wrote results/bfactor_summary.pkl")
