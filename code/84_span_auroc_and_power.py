#!/usr/bin/env python3
"""Two questions the reviewers will ask, both answerable with data already on disk.

Q1. Reliability improves when the fit is widened to 320-450 K.  Does discrimination on
    the experimental labels improve too?  Until now every encoding was fitted over
    320/348/379 K, so the "reliability versus physical purity" trade-off had no
    measured outcome on the labels -- only an argument about what the slope means.
    This script scores the 4- and 5-point slopes (and RMSF at 413/450 K) exactly as the
    3-point slope was scored, on both label pools.

Q2. If the noise is multiplicative with SD proportional to |slope|^0.800, then the
    variance-stabilising transform of Taylor (1961) / Box-Cox (1964) is a power with
    exponent 1 - 0.800 = 0.2.  Dividing by SD (the t statistic) corresponds to the
    over-corrected exponent 0, and the log ratio to another fixed exponent.  Scoring a
    family of powers turns "the encoding matters" into a quantitative statement about
    which power is right.

Outputs: results/span_auroc.tsv, results/power_family.tsv
"""
import csv, os, sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

rng = np.random.default_rng(20261126)
SPANS = {"3pt_320-379": np.array([320., 348., 379.]),
         "4pt_320-413": np.array([320., 348., 379., 413.]),
         "5pt_320-450": np.array([320., 348., 379., 413., 450.])}

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
rows_by_dom = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        rows_by_dom[r["domain"]].append(r)

S = {}          # (uniprot,pos) -> {feature: within-domain rank}
for dom, rs in rows_by_dom.items():
    rs = sorted(rs, key=lambda x: int(x["res_index"]))
    idx = [int(x["res_index"]) for x in rs]
    npz = f"data/processed/domains5/{dom}.npz"
    if not os.path.exists(npz):
        continue
    z = np.load(npz)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    mats = {}
    for name, T in SPANS.items():
        mats[name] = np.stack([np.stack([z[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in T], 0)[:, :, idx]
        mats[name + "_T"] = T
    feats = {}
    for name, T in SPANS.items():
        m = mats[name]; Tc = T - T.mean()
        sl = np.stack([(Tc[:, None] * (m[:, i, :] - m[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                       for i in range(len(reps))], 0)
        feats["slope_" + name] = sl.mean(0)
        feats["sd_" + name] = sl.std(0, ddof=1)
    feats["rmsf379"] = mats["3pt_320-379"][2].mean(0)
    feats["rmsf413"] = mats["4pt_320-413"][3].mean(0)
    feats["rmsf450"] = mats["5pt_320-450"][4].mean(0)
    rk = {k: F.rp(v) for k, v in feats.items()}
    # the pre-registered stability flag comes straight from residue_slopes.tsv, so the
    # sample is identical to every other analysis in the paper
    smin = np.array([float(x["slope_min_rep"]) for x in rs])
    smax = np.array([float(x["slope_max_rep"]) for x in rs])
    stable = (smin > 0) | (smax < 0)
    for i, x in enumerate(rs):
        rec = {"dom": dom, "stable": bool(stable[i]), "aa": x["aa"]}
        for k in feats:
            rec[("raw", k)] = float(feats[k][i])
            rec[("rank", k)] = float(rk[k][i])
        S[(x["uniprot"], int(x["uniprot_pos"]))] = rec

lab = F.labels()
ddg = defaultdict(list)
for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
    if r["type"] == "DDG":
        ddg[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
ddg = {k: float(np.mean(v)) for k, v in ddg.items()}

SGN = {"slope": -1, "rmsf379": -1, "rmsf413": -1, "rmsf450": -1}


def pool(labels, sample, make_y):
    prots = defaultdict(list)
    for k, v in labels.items():
        rec = S.get(k)
        if rec is None:
            continue
        if sample == "prereg" and not rec["stable"]:
            continue
        prots[k[0]].append((k[1], make_y(v), rec))
    return {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}


def score(feat, sgn, prots, B=2000):
    units = sorted(prots)
    xs, ys, gi = [], [], []
    for j, u in enumerate(units):
        for p, y, rec in prots[u]:
            v = rec[("rank", feat)]
            if v != v:
                continue
            xs.append(sgn * v); ys.append(y); gi.append(j)
    xs = np.array(xs); ys = np.array(ys); gi = np.array(gi)
    a = F.auroc(ys, xs)
    vals = []
    for _ in range(B):
        d = rng.choice(len(units), len(units), replace=True)
        sel = np.concatenate([np.where(gi == j)[0] for j in d])
        vals.append(F.auroc(ys[sel], xs[sel]))
    vals = np.array([v for v in vals if v == v])
    return a, np.percentile(vals, [2.5, 97.5]), len(xs), int(ys.sum())


POOLS = [("Domainome|prereg", F.labels(), "prereg", lambda v: v >= 0.5),
         ("Domainome|all", F.labels(), "all", lambda v: v >= 0.5),
         ("ProTherm|ddG|>=1.0|prereg", ddg, "prereg", lambda v: abs(v) >= 1.0)]

FEATS = ["slope_3pt_320-379", "slope_4pt_320-413", "slope_5pt_320-450",
         "rmsf379", "rmsf413", "rmsf450"]
rows = []
for pname, labels, sample, make_y in POOLS:
    prots = pool(labels, sample, make_y)
    print(f"\n=== {pname}: {len(prots)} proteins ===")
    for f in FEATS:
        a, (lo, hi), n, npos = score(f, SGN["slope"], prots)
        rows.append((pname, f, round(float(a), 4), round(float(lo), 4), round(float(hi), 4), n, npos))
        print(f"  {f:22s} AUROC {a:.3f} [{lo:.3f}, {hi:.3f}]  n={n} pos={npos}")

with open("results/span_auroc.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["pool", "feature", "auroc", "ci_lo", "ci_hi", "n_positions", "n_positives"])
    w.writerows(rows)

# ---------------------------------------------------------------- power family
LAMBDAS = {"identity (lambda=1)": 1.0, "sqrt (lambda=0.5)": 0.5,
           "variance-stabilising (lambda=0.2)": 0.2, "log (lambda=0)": 0.0,
           "inverse SD, t-like (lambda=-1)": -1.0}
prots = pool(F.labels(), "prereg", lambda v: v >= 0.5)
rows2 = []
print("\n=== power family, Domainome pre-registered sample ===")
print("    (each transform is applied within domain and then ranked within domain,")
print("     which is how every feature in the paper is scored)")
for name, lam in LAMBDAS.items():
    xs, ys = [], []
    for u in sorted(prots):
        vals, labs = [], []
        for p, y, rec in prots[u]:
            s_ = rec[("raw", "slope_3pt_320-379")]
            sd = rec[("raw", "sd_3pt_320-379")]
            eps = 1e-9
            if name.startswith("inverse"):
                g = s_ / sd if sd > 0 else 0.0
            elif lam == 0:
                g = np.sign(s_) * np.log1p(abs(s_) / eps)
            else:
                g = np.sign(s_) * (((abs(s_) + eps) ** lam) - eps ** lam) / lam
            vals.append(-g); labs.append(y)
        r = F.rp(np.array(vals))
        xs += list(r); ys += labs
    a = F.auroc(ys, xs)
    rows2.append((name, lam, round(float(a), 4), len(xs)))
    print(f"  {name:34s} AUROC {a:.3f}")

# control: the same family WITHOUT dividing by the per-residue SD must be identical
# across all monotone members -- that is the point, not a bug.
print("\n  note: lambda = 1, 0.5, 0.2 and 0 are monotone maps of the same number, so their")
print("  within-domain ranks are identical by construction. Only the t-like member, which")
print("  divides by a residue-specific SD, can differ.")

with open("results/power_family.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["encoding", "lambda", "auroc", "n_positions"])
    w.writerows(rows2)
print("\nwrote results/span_auroc.tsv, results/power_family.tsv")
