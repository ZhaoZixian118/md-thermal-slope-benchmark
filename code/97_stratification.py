#!/usr/bin/env python3
"""Task C: length / reliability stratification, unfiltered ladder, sign-filter check.

Part 1  ProTherm |ddG| >= 1.0 pool stratified by domain length tertile and by
        domain ICC(1,5) >= 0.7 (with ICC(C,5) >= 0.7 as a sensitivity), plus the
        combined long-and-high-reliability stratum.  Directional AUROC of
        RMSF@320, slope and rASA, with protein-cluster bootstrap CIs and
        within-stratum site counts.

Part 2  The leave-one-protein-out feature ladder on the sign-consistent
        (stable) sample and on the unfiltered sample, side by side.  Values are
        read from the authoritative `code/90_loo_fix.py` outputs, method (a):
        a protein fixed-effect logistic fit, within-protein z-scoring, ridge
        1e-3, held-out protein scored by x^T beta, per-protein AUROC aggregated
        by site count.

Part 3  Characterization of the sign filter: are the excluded residues the
        rigid core?  Stable vs unstable labelled sites are compared on RMSF rank,
        rASA rank, |slope|, positive rate and the lowest-RMSF / lowest-rASA
        quartiles.

Outputs
    results/stratified_by_length_icc.tsv
    results/unfiltered_ladder.tsv
    results/sign_filter_characterization.tsv
    results/FIX_stratification.md

Run with: python3 -I code/97_stratification.py
"""
import os
import sys
import csv
import pickle
import importlib.util
from collections import defaultdict

import numpy as np
from scipy.stats import mannwhitneyu, fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)

_spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

SEED = 20261126
B = 2000

S = pickle.load(open("results/positions_features.pkl", "rb"))
LAB = F.labels()

# per-domain length and ICC from Task B
ICC = {}
for r in csv.DictReader(open("results/icc_two_way.tsv"), delimiter="\t"):
    ICC[r["domain"]] = dict(length=int(r["length"]),
                            icc1=float(r["icc1_5"]), iccc=float(r["icc_c5"]))

# ---------------------------------------------------------------------------
# pools
# ---------------------------------------------------------------------------
def domain_pool(sample):
    """F.table's Domainome pool; each site carries its domain."""
    t = F.table(S, sample, "rank", ["slope", "rmsf320", "rsa"], lab=LAB)
    out = defaultdict(list)
    for u, v in t.items():
        for p, y, vals in v:
            out[u].append((p, int(y), dict(vals, dom=S[(u, p)]["dom"])))
    return out


def protherm_pool(sample, thr=1.0):
    """All DDG sites; y = |mean ddG| >= thr; stable filter for sample=='prereg'."""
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
    ("ProTherm|ddG|>=1.0|prereg", protherm_pool("prereg"), "ProTherm"),
    ("ProTherm|ddG|>=1.0|all", protherm_pool("all"), "ProTherm"),
    ("Domainome|prereg", domain_pool("prereg"), "Domainome"),
    ("Domainome|all", domain_pool("all"), "Domainome"),
]
for nm, pr, _ in POOLS:
    print(f"{nm:30s} {len(pr):2d} proteins / {sum(len(v) for v in pr.values()):4d} sites / "
          f"{sum(int(t[1]) for v in pr.values() for t in v):3d} positives")

# ---------------------------------------------------------------------------
# bootstrap helpers
# ---------------------------------------------------------------------------
def stratum_records(pr, sel):
    return [(u, p, y, d) for u, v in pr.items() for p, y, d in v if sel(d["dom"])]


def auroc_records(recs, feat):
    if not recs:
        return np.nan
    ys = np.array([y for _, _, y, _ in recs], int)
    xs = np.array([-d[feat] for _, _, _, d in recs], float)
    return F.auroc(ys, xs)


def boot_stratum(recs, feats=("rmsf320", "slope", "rsa"), B=B, seed=SEED):
    """Protein-cluster bootstrap; returns dict feature -> (lo, hi, n_used) and delta."""
    prots = sorted({u for u, _, _, _ in recs})
    if len(prots) < 2:
        return None
    by = defaultdict(list)
    for r in recs:
        by[r[0]].append(r)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(prots), size=(B, len(prots)))
    vals = {f: [] for f in feats}
    dvals = []
    used = 0
    for draw in draws:
        rr = [r for i in draw for r in by[prots[i]]]
        ys = np.array([y for _, _, y, _ in rr], int)
        npos, nneg = int(ys.sum()), len(ys) - int(ys.sum())
        if npos == 0 or nneg == 0:
            continue
        a = {f: F.auroc(ys, np.array([-d[f] for _, _, _, d in rr], float)) for f in feats}
        if any(x != x for x in a.values()):
            continue
        used += 1
        for f in feats:
            vals[f].append(a[f])
        dvals.append(a["slope"] - a["rmsf320"])
    out = {}
    for f in feats:
        v = np.array(vals[f])
        out[f] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), used) if len(v) else (np.nan, np.nan, 0)
    v = np.array(dvals)
    out["delta"] = ((float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)),
                     float(np.mean(v <= 0)), used) if len(v) else (np.nan, np.nan, np.nan, 0))
    return out


def fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, float) and x == x else "NA"


# ---------------------------------------------------------------------------
# Part 1: stratification
# ---------------------------------------------------------------------------
rows = []
for pool_name, pr, base in POOLS:
    doms = sorted({d["dom"] for v in pr.values() for _, _, d in v})
    lengths = np.array([ICC[x]["length"] for x in doms], float)
    cuts = np.percentile(lengths, [100 / 3, 200 / 3])
    print(f"\n{pool_name}: {len(doms)} domains; length min/median/max "
          f"{lengths.min():.0f}/{np.median(lengths):.0f}/{lengths.max():.0f}; cuts {cuts}")

    strata = [
        ("len_T1", f"length <= {cuts[0]:.1f}", lambda d: ICC[d]["length"] <= cuts[0]),
        ("len_T2", f"{cuts[0]:.1f} < length <= {cuts[1]:.1f}",
         lambda d: cuts[0] < ICC[d]["length"] <= cuts[1]),
        ("len_T3", f"length > {cuts[1]:.1f}", lambda d: ICC[d]["length"] > cuts[1]),
        ("icc1_ge_0.7", "ICC(1,5) >= 0.7", lambda d: ICC[d]["icc1"] >= 0.7),
        ("iccC_ge_0.7", "ICC(C,5) >= 0.7", lambda d: ICC[d]["iccc"] >= 0.7),
        ("lenT3_and_icc1_ge_0.7", f"length > {cuts[1]:.1f} and ICC(1,5) >= 0.7",
         lambda d: ICC[d]["length"] > cuts[1] and ICC[d]["icc1"] >= 0.7),
        ("all", "all labelled sites", lambda d: True),
    ]
    for sname, definition, sel in strata:
        recs = stratum_records(pr, sel)
        ndom = len({d["dom"] for _, _, _, d in recs})
        nprot = len({u for u, _, _, _ in recs})
        nsite = len(recs)
        npos = int(sum(y for _, _, y, _ in recs))
        nneg = nsite - npos
        if nsite == 0:
            rows.append(dict(pool=pool_name, base=base, stratum=sname, definition=definition,
                             n_domains=0, n_proteins=0, n_sites=0, n_positives=0, n_negatives=0,
                             auroc_rmsf320="NA", rmsf_ci_lo="NA", rmsf_ci_hi="NA",
                             auroc_slope="NA", slope_ci_lo="NA", slope_ci_hi="NA",
                             auroc_rsa="NA", rsa_ci_lo="NA", rsa_ci_hi="NA",
                             delta_slope_minus_rmsf="NA", delta_ci_lo="NA", delta_ci_hi="NA",
                             p_delta_le_0="NA", evaluable=0, note="empty stratum"))
            continue
        point = {f: auroc_records(recs, f) for f in ("rmsf320", "slope", "rsa")}
        # A bootstrap on <3 proteins or <5 positives/negatives is not informative.
        evaluable = int(nprot >= 3 and npos >= 5 and nneg >= 5)
        bt = boot_stratum(recs) if evaluable else None
        if bt is None:
            cis = {f: (np.nan, np.nan, 0) for f in ("rmsf320", "slope", "rsa")}
            dci = (np.nan, np.nan, np.nan, 0)
            note = ("few proteins / positives; bootstrap not reported"
                    if nsite else "empty")
        else:
            cis = {f: bt[f] for f in ("rmsf320", "slope", "rsa")}
            dci = bt["delta"]
            note = ""
        if nsite < 10:
            note = (note + "; " if note else "") + f"only {nsite} sites"
        rows.append(dict(
            pool=pool_name, base=base, stratum=sname, definition=definition,
            n_domains=ndom, n_proteins=nprot, n_sites=nsite,
            n_positives=npos, n_negatives=nneg,
            auroc_rmsf320=point["rmsf320"], rmsf_ci_lo=cis["rmsf320"][0], rmsf_ci_hi=cis["rmsf320"][1],
            auroc_slope=point["slope"], slope_ci_lo=cis["slope"][0], slope_ci_hi=cis["slope"][1],
            auroc_rsa=point["rsa"], rsa_ci_lo=cis["rsa"][0], rsa_ci_hi=cis["rsa"][1],
            delta_slope_minus_rmsf=point["slope"] - point["rmsf320"],
            delta_ci_lo=dci[0], delta_ci_hi=dci[1], p_delta_le_0=dci[2],
            evaluable=evaluable, note=note))
        print(f"  {sname:22s} dom {ndom:2d} prot {nprot:2d} sit {nsite:4d} pos {npos:3d} | "
              f"RMSF {point['rmsf320']:.3f} [{fmt(cis['rmsf320'][0],3)},{fmt(cis['rmsf320'][1],3)}] "
              f"slope {point['slope']:.3f} [{fmt(cis['slope'][0],3)},{fmt(cis['slope'][1],3)}] "
              f"delta {point['slope']-point['rmsf320']:+.3f} [{fmt(dci[0],3)},{fmt(dci[1],3)}]")

cols1 = ["pool", "base", "stratum", "definition", "n_domains", "n_proteins", "n_sites",
         "n_positives", "n_negatives", "auroc_rmsf320", "rmsf_ci_lo", "rmsf_ci_hi",
         "auroc_slope", "slope_ci_lo", "slope_ci_hi", "auroc_rsa", "rsa_ci_lo", "rsa_ci_hi",
         "delta_slope_minus_rmsf", "delta_ci_lo", "delta_ci_hi", "p_delta_le_0",
         "evaluable", "note"]
with open("results/stratified_by_length_icc.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols1, delimiter="\t")
    w.writeheader()
    for r in rows:
        w.writerow({k: (fmt(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
print("\nwrote results/stratified_by_length_icc.tsv")

# ---------------------------------------------------------------------------
# Part 2: unfiltered ladder, read from code/90_loo_fix.py method (a)
# ---------------------------------------------------------------------------
LOO = {}
for r in csv.DictReader(open("results/loo_fixed.tsv"), delimiter="\t"):
    if r["method"] != "a":
        continue
    LOO[(r["pool"], r["model"])] = r
INC = {}
for r in csv.DictReader(open("results/loo_fixed_increments.tsv"), delimiter="\t"):
    if r["method"] != "a":
        continue
    INC[(r["pool"], r["model_to"])] = r

MODELS = ["M0 protein only", "M1 + RSA", "M2 + conservation", "M3 + AA class",
          "M4 + RMSF@320", "M5 + slope", "M6 + slope + SeqDance"]
POOL_MAP = {
    "Domainome": ("Domainome|prereg", "Domainome|all"),
    "ProTherm|ddG|>=1.0": ("ProTherm|ddG|>=1.0|prereg", "ProTherm|ddG|>=1.0|all"),
}
POOL_INFO = {
    ("Domainome", "stable"): (18, 661, 81),
    ("Domainome", "unfiltered"): (20, 1207, 143),
    ("ProTherm|ddG|>=1.0", "stable"): (21, 372, 210),
    ("ProTherm|ddG|>=1.0", "unfiltered"): (24, 490, 277),
}
ladder = []
for base, (p_stable, p_all) in POOL_MAP.items():
    for model in MODELS:
        a = LOO[(p_stable, model)]
        b = LOO[(p_all, model)]
        ia = INC.get((p_stable, model))
        ib = INC.get((p_all, model))
        ns, ss, ps = POOL_INFO[(base, "stable")]
        nu, su, pu = POOL_INFO[(base, "unfiltered")]
        ladder.append(dict(
            pool_base=base, model=model,
            stable_n_proteins=ns, stable_n_sites=ss, stable_n_positives=ps,
            stable_auroc=a["loo_auroc"], stable_ci_lo=a["ci_lo"], stable_ci_hi=a["ci_hi"],
            unfiltered_n_proteins=nu, unfiltered_n_sites=su, unfiltered_n_positives=pu,
            unfiltered_auroc=b["loo_auroc"], unfiltered_ci_lo=b["ci_lo"], unfiltered_ci_hi=b["ci_hi"],
            stable_delta_vs_prev=(ia["delta_weighted"] if ia else ""),
            stable_delta_ci_lo=(ia["ci_lo"] if ia else ""),
            stable_delta_ci_hi=(ia["ci_hi"] if ia else ""),
            stable_p_delta_le_0=(ia["boot_frac_delta_le_0"] if ia else ""),
            unfiltered_delta_vs_prev=(ib["delta_weighted"] if ib else ""),
            unfiltered_delta_ci_lo=(ib["ci_lo"] if ib else ""),
            unfiltered_delta_ci_hi=(ib["ci_hi"] if ib else ""),
            unfiltered_p_delta_le_0=(ib["boot_frac_delta_le_0"] if ib else ""),
            note=("protein-only baseline (0.500 by construction)" if model.startswith("M0")
                  else ("slope rung" if model.startswith("M5") else
                        ("SeqDance added after slope" if model.startswith("M6") else "")))))

cols2 = list(ladder[0].keys())
with open("results/unfiltered_ladder.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols2, delimiter="\t")
    w.writeheader()
    for r in ladder:
        w.writerow(r)
print("wrote results/unfiltered_ladder.tsv")
for base in POOL_MAP:
    print(f"\n{base} ladder (method a):")
    for r in ladder:
        if r["pool_base"] != base:
            continue
        print(f"  {r['model']:30s} stable {r['stable_auroc']} unfiltered {r['unfiltered_auroc']} "
              f"| d(stable) {r['stable_delta_vs_prev']} [{r['stable_delta_ci_lo']},{r['stable_delta_ci_hi']}] "
              f"| d(unfilt) {r['unfiltered_delta_vs_prev']} [{r['unfiltered_delta_ci_lo']},{r['unfiltered_delta_ci_hi']}]")

# ---------------------------------------------------------------------------
# Part 3: sign-filter characterization on the Domainome|all labelled pool
# ---------------------------------------------------------------------------
pr = domain_pool("all")
recs = []
for u, v in pr.items():
    for p, y, d in v:
        rec = S[(u, p)]
        recs.append(dict(u=u, p=p, y=int(y), stable=bool(rec["stable"]),
                         rmsf=d["rmsf320"], rsa=d["rsa"],
                         abs_slope=abs(float(rec[("raw", "slope")])),
                         raw_slope=float(rec[("raw", "slope")]),
                         slope_rank=float(d["slope"]), dom=d["dom"]))
print(f"\nsign-filter pool: {len(recs)} labelled sites; "
      f"stable {sum(r['stable'] for r in recs)} / unstable {sum(not r['stable'] for r in recs)}")

# within-domain rank of |slope|, over the same S records
absrank = {}
bydom = defaultdict(list)
for k, rec in S.items():
    bydom[rec["dom"]].append(k)
for d, ks in bydom.items():
    vals = np.array([abs(S[k][("raw", "slope")]) for k in ks], float)
    rk = F.rp(vals)
    for k, rv in zip(ks, rk):
        absrank[k] = float(rv)
for r in recs:
    r["abs_slope_rank"] = absrank.get((r["u"], r["p"]), np.nan)

stable = [r for r in recs if r["stable"]]
unstable = [r for r in recs if not r["stable"]]
allr = recs


def med(rr, key):
    return float(np.median([r[key] for r in rr]))


def p_mw(a, b, key):
    return float(mannwhitneyu([r[key] for r in a], [r[key] for r in b],
                              alternative="two-sided").pvalue)


def posrate(rr):
    return float(np.mean([r["y"] for r in rr]))


def fisher_pos(a, b):
    return float(fisher_exact([[sum(r["y"] for r in a), len(a) - sum(r["y"] for r in a)],
                               [sum(r["y"] for r in b), len(b) - sum(r["y"] for r in b)]])[1])


def auc_rows(rr, key):
    return F.auroc(np.array([r["y"] for r in rr], int),
                   np.array([-r[key] for r in rr], float))


q_rmsf = float(np.percentile([r["rmsf"] for r in allr], 25))
q_rsa = float(np.percentile([r["rsa"] for r in allr], 25))
low_rmsf = [r for r in allr if r["rmsf"] <= q_rmsf]
low_rsa = [r for r in allr if r["rsa"] <= q_rsa]
high_rmsf = [r for r in allr if r["rmsf"] >= np.percentile([r["rmsf"] for r in allr], 75)]

sf = []
def add(group, metric, value, n="", p="", note=""):
    sf.append(dict(group=group, metric=metric, value=value, n=n, p_vs_stable=p, note=note))

for gname, rr in [("stable", stable), ("unstable", unstable), ("all_labelled", allr)]:
    add(gname, "n_sites", len(rr), len(rr))
    add(gname, "n_proteins", len({r["u"] for r in rr}), len(rr))
    add(gname, "n_positives", sum(r["y"] for r in rr), len(rr))
    add(gname, "positive_rate", posrate(rr), len(rr),
        (fisher_pos(stable, unstable) if gname == "unstable" else ""))
    add(gname, "median_rmsf_rank", med(rr, "rmsf"), len(rr),
        (p_mw(stable, unstable, "rmsf") if gname == "unstable" else ""))
    add(gname, "median_rsa_rank", med(rr, "rsa"), len(rr),
        (p_mw(stable, unstable, "rsa") if gname == "unstable" else ""))
    add(gname, "median_abs_slope_raw", med(rr, "abs_slope"), len(rr),
        (p_mw(stable, unstable, "abs_slope") if gname == "unstable" else ""))
    add(gname, "median_abs_slope_rank", med(rr, "abs_slope_rank"), len(rr),
        (p_mw(stable, unstable, "abs_slope_rank") if gname == "unstable" else ""))
    add(gname, "auroc_rmsf320", auc_rows(rr, "rmsf"), len(rr))
    add(gname, "auroc_slope", auc_rows(rr, "slope_rank"), len(rr))

add("lowest_RMSF_quartile", "n_sites", len(low_rmsf), len(low_rmsf),
    note=f"cutoff rank <= {q_rmsf:.4f}")
add("lowest_RMSF_quartile", "stable_share", float(np.mean([r["stable"] for r in low_rmsf])), len(low_rmsf))
add("lowest_RMSF_quartile", "positive_rate", posrate(low_rmsf), len(low_rmsf))
add("lowest_RSA_quartile", "n_sites", len(low_rsa), len(low_rsa),
    note=f"cutoff rank <= {q_rsa:.4f}")
add("lowest_RSA_quartile", "stable_share", float(np.mean([r["stable"] for r in low_rsa])), len(low_rsa))
add("lowest_RSA_quartile", "positive_rate", posrate(low_rsa), len(low_rsa))
add("highest_RMSF_quartile", "n_sites", len(high_rmsf), len(high_rmsf))
add("highest_RMSF_quartile", "stable_share", float(np.mean([r["stable"] for r in high_rmsf])), len(high_rmsf))
add("highest_RMSF_quartile", "positive_rate", posrate(high_rmsf), len(high_rmsf))
add("all_labelled", "stable_share", float(np.mean([r["stable"] for r in allr])), len(allr))
add("lowest_RMSF_quartile", "stable_share_vs_all",
    float(np.mean([r["stable"] for r in low_rmsf]) - np.mean([r["stable"] for r in allr])), len(low_rmsf))
add("lowest_RMSF_quartile", "positive_rate_vs_all",
    posrate(low_rmsf) - posrate(allr), len(low_rmsf))

with open("results/sign_filter_characterization.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["group", "metric", "value", "n", "p_vs_stable", "note"], delimiter="\t")
    w.writeheader()
    for r in sf:
        w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
print("wrote results/sign_filter_characterization.tsv")
for g in ("stable", "unstable", "all_labelled"):
    rr = {"stable": stable, "unstable": unstable, "all_labelled": allr}[g]
    print(f"  {g:12s} n={len(rr)} pos={sum(r['y'] for r in rr)} rate={posrate(rr):.3f} "
          f"rmsf_rank={med(rr,'rmsf'):.3f} rsa_rank={med(rr,'rsa'):.3f} "
          f"|slope|={med(rr,'abs_slope'):.4f} |slope|_rank={med(rr,'abs_slope_rank'):.3f}")
print(f"  lowest RMSF quartile: n={len(low_rmsf)} stable_share={np.mean([r['stable'] for r in low_rmsf]):.3f} "
      f"posrate={posrate(low_rmsf):.3f} (all stable_share={np.mean([r['stable'] for r in allr]):.3f}, "
      f"posrate={posrate(allr):.3f})")
print(f"  lowest RSA quartile: n={len(low_rsa)} stable_share={np.mean([r['stable'] for r in low_rsa]):.3f} "
      f"posrate={posrate(low_rsa):.3f}")

pickle.dump({"strata": rows, "ladder": ladder, "sign_filter": sf,
             "quartiles": {"q_rmsf": q_rmsf, "q_rsa": q_rsa}},
            open("results/stratification_summary.pkl", "wb"))
print("wrote results/stratification_summary.pkl")
