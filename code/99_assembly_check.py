#!/usr/bin/env python3
"""Task D2: biological assembly context and the cross-pool rASA advantage.

rASA is computed from the isolated mdCATH domain.  If a domain is part of a
biological oligomer or complex, the isolated structure overestimates its exposed
surface at the interface.  The reviewer asks whether this can explain why rASA
beats RMSF strongly on Domainome (in-cell abundance) but only at p ~ 0.10 on
ProTherm (in-vitro |ddG|).

We queried the RCSB GraphQL `entry.assemblies` field for all 151 PDB entries of
the 157 retained domains (zero failures, `results/rcsb_assembly.json`).  Each
domain is classified by the assembly with the largest protein-chain count:

    monomer           <= 1 protein chain
    homo-oligomer     >1 chain, homomeric composition
    hetero-complex    >1 chain, heteromeric composition
    multi-protein     >1 chain, composition not classified

We then score rASA and RMSF@320 within each class in the four pools and compare
the rASA-minus-RMSF advantage.  The classification is deliberately coarse: it
describes the PDB entry, not whether the mapped domain itself is at an interface.

Outputs
    results/assembly_annotations.tsv
    results/assembly_pool_stratification.tsv
    results/assembly_check.md

Run with: python3 -I code/99_assembly_check.py
"""
import os
import sys
import csv
import json
import pickle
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
ASM = json.load(open("results/rcsb_assembly.json"))
S = pickle.load(open("results/positions_features.pkl", "rb"))
LAB = F.labels()

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}


def classify(ent):
    """-> (class, n_protein_chains, oligomeric_details, n_assemblies, method)."""
    if not ent:
        return "UNKNOWN", 0, "", 0, None
    info = ent.get("rcsb_entry_info") or {}
    m = info.get("experimental_method")
    asm = ent.get("assemblies") or []
    if not asm:
        n = info.get("deposited_polymer_entity_instance_count") or 0
        return ("multichain" if n > 1 else "monomer"), int(n), "no assembly record", 0, m
    best = max(asm, key=lambda a: (a.get("rcsb_assembly_info") or {}).get(
        "polymer_entity_instance_count_protein") or 0)
    ai = best.get("rcsb_assembly_info") or {}
    pa = best.get("pdbx_struct_assembly") or {}
    n = int(ai.get("polymer_entity_instance_count_protein") or 0)
    comp = ai.get("polymer_composition") or ""
    det = pa.get("oligomeric_details") or ""
    if n <= 1:
        cls = "monomer"
    elif "homomeric" in comp:
        cls = "homo-oligomer"
    elif "heteromeric" in comp:
        cls = "hetero-complex"
    else:
        cls = "multi-protein"
    return cls, n, det, len(asm), m


DOM = {}
for d in sorted(KEEP):
    pid = d[:4].upper()
    cls, n, det, nasm, m = classify(ASM.get(pid))
    DOM[d] = dict(domain=d, pdb_id=pid, method=m, assembly_class=cls,
                  n_protein_chains=n, oligomeric_details=det, n_assemblies=nasm)

with open("results/assembly_annotations.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(next(iter(DOM.values())).keys()), delimiter="\t")
    w.writeheader()
    for d in sorted(DOM):
        w.writerow(DOM[d])
print("wrote results/assembly_annotations.tsv")

from collections import Counter
cnt = Counter(v["assembly_class"] for v in DOM.values())
print("domain classes:", dict(cnt))
print("domains with >1 protein chain:", sum(v["n_protein_chains"] > 1 for v in DOM.values()))
assert sum(cnt.values()) == 157
assert cnt["monomer"] == 89 and cnt["hetero-complex"] == 33 and cnt["homo-oligomer"] == 31
assert sum(v["n_protein_chains"] > 1 for v in DOM.values()) == 68

# sanity checks on two known entries (not part of the pools necessarily)
for pid, want in [("1AAM", 2), ("1A1Z", 1)]:
    _, n, det, _, _ = classify(ASM[pid])
    print(f"  RCSB sanity {pid}: n_protein_chains={n} ({det}) expected {want}")
    assert n == want

# ---------------------------------------------------------------------------
# pools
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
def boot(recs, B=B, seed=SEED):
    prots = sorted({r[0] for r in recs})
    if len(prots) < 2:
        return None
    by = defaultdict(list)
    for r in recs:
        by[r[0]].append(r)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(prots), size=(B, len(prots)))
    a_rsa, a_rms, d = [], [], []
    for draw in draws:
        rr = [r for i in draw for r in by[prots[i]]]
        ys = np.array([r[2] for r in rr], int)
        if ys.sum() == 0 or ys.sum() == len(ys):
            continue
        xr = F.auroc(ys, np.array([-r[3]["rsa"] for r in rr], float))
        xm = F.auroc(ys, np.array([-r[3]["rmsf320"] for r in rr], float))
        if xr != xr or xm != xm:
            continue
        a_rsa.append(xr); a_rms.append(xm); d.append(xr - xm)
    if not d:
        return None
    return dict(
        rsa=(float(np.percentile(a_rsa, 2.5)), float(np.percentile(a_rsa, 97.5)), len(d)),
        rmsf=(float(np.percentile(a_rms, 2.5)), float(np.percentile(a_rms, 97.5)), len(d)),
        delta=(float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)),
               float(np.mean(np.array(d) <= 0)), len(d)))


def fmt(x):
    return f"{x:.6f}" if isinstance(x, float) and x == x else "NA"


# ---------------------------------------------------------------------------
# score by class
# ---------------------------------------------------------------------------
CLASSES = [
    ("monomer", lambda c: c == "monomer"),
    ("multi(any)", lambda c: c in ("homo-oligomer", "hetero-complex", "multi-protein")),
    ("homo-oligomer", lambda c: c == "homo-oligomer"),
    ("hetero-complex", lambda c: c == "hetero-complex"),
]
rows = []
for pool_name, pr in POOLS:
    print(f"\n{pool_name}")
    for cname, pred in CLASSES + [("all", lambda c: True)]:
        recs = [(u, p, y, d) for u, v in pr.items() for p, y, d in v if pred(DOM[d["dom"]]["assembly_class"])]
        if not recs:
            continue
        nprot = len({r[0] for r in recs})
        nsite = len(recs)
        npos = int(sum(r[2] for r in recs))
        ndom = len({r[3]["dom"] for r in recs})
        ar = F.auroc(np.array([r[2] for r in recs], int), np.array([-r[3]["rsa"] for r in recs], float))
        am = F.auroc(np.array([r[2] for r in recs], int), np.array([-r[3]["rmsf320"] for r in recs], float))
        evaluable = int(nprot >= 3 and npos >= 5 and nsite - npos >= 5)
        bt = boot(recs) if evaluable else None
        if bt is None:
            rlo = rhi = mlo = mhi = dlo = dhi = pfrac = np.nan
        else:
            rlo, rhi, _ = bt["rsa"]; mlo, mhi, _ = bt["rmsf"]
            dlo, dhi, pfrac, _ = bt["delta"]
        rows.append(dict(pool=pool_name, assembly_class=cname,
                         n_domains=ndom, n_proteins=nprot, n_sites=nsite,
                         n_positives=npos, n_negatives=nsite - npos,
                         auroc_rsa=ar, rsa_ci_lo=rlo, rsa_ci_hi=rhi,
                         auroc_rmsf320=am, rmsf_ci_lo=mlo, rmsf_ci_hi=mhi,
                         delta_rsa_minus_rmsf=ar - am, delta_ci_lo=dlo, delta_ci_hi=dhi,
                         p_delta_le_0=pfrac, evaluable=evaluable))
        print(f"  {cname:14s} dom {ndom:2d} prot {nprot:2d} sit {nsite:4d} pos {npos:3d} | "
              f"rASA {ar:.3f} RMSF {am:.3f} d {ar-am:+.3f} "
              f"[{fmt(dlo)}, {fmt(dhi)}] p_le0 {fmt(pfrac)}")

with open("results/assembly_pool_stratification.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
    w.writeheader()
    for r in rows:
        w.writerow({k: (fmt(v) if isinstance(v, float) else v) for k, v in r.items()})
print("\nwrote results/assembly_pool_stratification.tsv")

pickle.dump({"domains": DOM, "rows": rows}, open("results/assembly_summary.pkl", "wb"))
print("wrote results/assembly_summary.pkl")
