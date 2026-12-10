#!/usr/bin/env python3
"""Final pre-revision computations requested by the three-model review (2026-11-28).

Produces, under results/final_checks/:
  moderated_t.tsv        t statistic variants (standard, moderated constant prior,
                         moderated trend prior, noiseless power law) on the three pools
  hetero_domains.tsv     per-domain heteroscedasticity exponent, and 10 three-vs-two splits
  endpoint_cis.tsv       protein-bootstrap 95% CIs for all three pre-specified pools
  fig5c_tests.tsv        domain-level and protein-level paired Wilcoxon for the sign filter
  icc_c5_counts.tsv      ICC(C,5) threshold counts for Table 1
  span_paired.tsv        paired Delta AUROC CIs between fitted windows
  dssp_retention.tsv     native H/E retention at the five temperatures (157 domains)
  misc_checks.tsv        Table 2 0.761 four-decimal check, pool sizes, harmonic intercept note

CPU only; no new data.
"""
import csv
import glob
import importlib.util
import os
import pickle
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
OUT = "results/final_checks"
os.makedirs(OUT, exist_ok=True)

spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                            delimiter="\t") if float(r["identity_fixed"]) >= 0.90}
S = pickle.load(open("results/positions_features.pkl", "rb"))
LAB = F.labels("DOMAINOME_DDG")
LAB_DDG = F.labels("DDG")
LAB_DTM = F.labels("DTM")


def pct(x):
    x = np.asarray(x, float)
    return (rankdata(x) - 1) / (len(x) - 1) if len(x) > 1 else np.full(len(x), 0.5)


# ---------------------------------------------------------------- replicate slopes
DATA = {}
for f in sorted(glob.glob("data/processed/domains5/*.npz")):
    dom = os.path.basename(f)[:-4]
    if dom not in KEEP:
        continue
    z = np.load(f)
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith("320_")})
    m = {t: np.stack([z[f"{t}_{r}"] * 10.0 for r in reps], 0) for t in (320, 348, 379, 413, 450)}

    def slopes(temps):
        T = np.array(temps, float); Tc = T - T.mean()
        mat = np.stack([m[t] for t in temps], 0)           # (k, rep, res)
        return (Tc[:, None, None] * (mat - mat.mean(0))).sum(0) / (Tc ** 2).sum()

    DATA[dom] = {"b3": slopes([320, 348, 379]), "b4": slopes([320, 348, 379, 413]),
                 "b5": slopes([320, 348, 379, 413, 450]),
                 "rmsf": {t: m[t].mean(0) for t in (320, 348, 379, 413, 450)}}

dom_of = {}
res_of = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        dom_of[(r["uniprot"], int(r["uniprot_pos"]))] = r["domain"]
        res_of[(r["uniprot"], int(r["uniprot_pos"]))] = int(r["res_index"])

# per-residue feature values for every label-eligible site
feat = {}
for (u, p), rec in S.items():
    dom = rec["dom"]; ri = res_of.get((u, p))
    if dom not in DATA or ri is None:
        continue
    b = DATA[dom]["b3"][:, ri]
    mean = b.mean(); sd = b.std(ddof=1)
    feat[(u, p)] = {"beta": mean, "sd": sd,
                    "t_std": mean / (sd / np.sqrt(5)) if sd > 0 else 0.0,
                    "rmsf320": DATA[dom]["rmsf"][320][ri],
                    "rank_rmsf320": rec[("rank", "rmsf320")]}

# moderated t: Smyth-style moment estimation on all label-eligible residues
keys = list(feat)
s2 = np.array([feat[k]["sd"] ** 2 for k in keys])
ok = s2 > 0
d = 4.0
from scipy.special import digamma, polygamma
e = np.log(s2[ok]) - digamma(d / 2.0) + np.log(d / 2.0)
emean, evar = float(e.mean()), float(e.var(ddof=1))
from scipy.special import digamma, polygamma
def d0_solve(target):
    if target <= 0:
        return 1e4
    grid = np.geomspace(1e-3, 1e4, 20000)
    tg = polygamma(1, grid / 2.0)
    if target >= tg[0]:
        return float(grid[0])
    if target <= tg[-1]:
        return float(grid[-1])
    return float(np.interp(target, tg[::-1], grid[::-1]))
d0 = d0_solve(evar - float(polygamma(1, d / 2.0)))
s0sq = float(np.exp(emean + digamma(d0 / 2.0) - np.log(d0 / 2.0)))
be = np.array([abs(feat[k]["beta"]) for k in keys])
mask = (s2 > 0) & (be > 0)
alpha_fit, loga = np.polyfit(np.log10(be[mask]), np.log10(np.sqrt(s2[mask])), 1)
trend_resid_lns2 = 2.0 * np.log(10.0) * (
    np.log10(np.sqrt(s2[mask])) - (loga + alpha_fit * np.log10(be[mask]))
)
d0_t = d0_solve(float(trend_resid_lns2.var(ddof=1)) - float(polygamma(1, d / 2.0)))
for k in keys:
    m = feat[k]
    if m["sd"] <= 0:
        m["t_mod_const"] = m["t_mod_trend"] = m["powerlaw"] = 0.0
        continue
    st2 = (d0 * s0sq + d * m["sd"] ** 2) / (d0 + d)
    m["t_mod_const"] = m["beta"] / (np.sqrt(st2) / np.sqrt(5))
    s0i = 10 ** (loga + alpha_fit * np.log10(max(abs(m["beta"]), 1e-12)))
    st2t = (d0_t * s0i ** 2 + d * m["sd"] ** 2) / (d0_t + d)
    m["t_mod_trend"] = m["beta"] / (np.sqrt(st2t) / np.sqrt(5))
    m["powerlaw"] = np.sign(m["beta"]) * abs(m["beta"]) ** (1 - alpha_fit)

# within-domain percentile ranks for the new scores
by_dom = defaultdict(list)
for k in keys:
    by_dom[dom_of[k]].append(k)
for dom, ks in by_dom.items():
    for name in ("t_std", "t_mod_const", "t_mod_trend", "powerlaw", "beta"):
        vals = [feat[k][name] for k in ks]
        for k, r in zip(ks, pct(vals)):
            feat[k]["rank_" + name] = float(r)


def auroc_pool(sites):
    if len(sites[0]) == 4:
        y = np.array([s[2] for s in sites]); x = np.array([s[3] for s in sites])
    else:
        y = np.array([s[1] for s in sites]); x = np.array([s[2] for s in sites])
    return F.auroc(y, x)


def boot_ci(by_prot, B=2000, seed=11):
    rng = np.random.default_rng(seed)
    prots = [u for u in by_prot if by_prot[u]]
    vals = []
    for _ in range(B):
        idx = rng.integers(0, len(prots), len(prots))
        sites = [s for i in idx for s in by_prot[prots[i]]]
        vals.append(auroc_pool(sites))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def pool_sites(sel, score, by_prot_out=False):
    by = defaultdict(list)
    for (u, p), rec in S.items():
        if not sel(u, p):
            continue
        by[u].append((u, p, -feat[(u, p)]["rank_" + score]))
    return by if by_prot_out else [s for v in by.values() for s in v]


# pools
sel_prereg = lambda u, p: (u, p) in LAB and S[(u, p)]["stable"] and 0 < sum(
    1 for q in by_dom[S[(u, p)]["dom"]] if (u, q[1]) in LAB and LAB[(u, q[1])] >= 0.5)  # placeholder
# simpler: rebuild prereg sites exactly as F.table
prereg = F.table(S, "prereg", "rank", ["slope"], lab=LAB)
sel_pre = {(u, p) for u, v in prereg.items() for p, _, _ in v}
sel_all = {(u, p) for (u, p) in S if (u, p) in LAB}
_feats_all = ("rsa", "n12", "n8", "gnm", "rmsf320", "slope", "zdiff", "kd", "resid", "rel", "t_rank")
sel_inv = {(u, p) for (u, p) in S if (u, p) in LAB_DDG and S[(u, p)]["stable"]
           and all(np.isfinite(S[(u, p)][("rank", f)]) for f in _feats_all)}
print(f"pools: prereg {len(sel_pre)}, all {len(sel_all)}, |ddG|>=1 {len(sel_inv)}")

rows = [["pool", "score", "auroc", "ci_lo", "ci_hi", "n_sites", "n_pos"]]
for pool, sel, yfun in [
    ("Domainome|prereg", sel_pre, lambda u, p: LAB[(u, p)] >= 0.5),
    ("Domainome|all", sel_all, lambda u, p: LAB[(u, p)] >= 0.5),
    ("ProTherm|absDDG>=1.0", sel_inv, lambda u, p: abs(LAB_DDG[(u, p)]) >= 1.0),
]:
    by = defaultdict(list)
    for (u, p) in sel:
        by[u].append((u, p, yfun(u, p)))
    # sites with both classes per protein for AUROC validity
    by = {u: v for u, v in by.items() if 0 < sum(s[2] for s in v) < len(v)}
    for score in ("t_std", "t_mod_const", "t_mod_trend", "powerlaw", "beta", "rmsf320"):
        sites = [(u, p, int(y), -feat[(u, p)]["rank_" + score]) for u, v in by.items() for (u, p, y) in v]
        a = auroc_pool(sites)
        bp = defaultdict(list)
        for s in sites:
            bp[s[0]].append(s)
        lo, hi = boot_ci(bp)
        rows.append([pool, score, f"{a:.4f}", f"{lo:.4f}", f"{hi:.4f}", len(sites), int(sum(s[2] for s in sites))])
        print(pool, score, f"{a:.4f}", f"[{lo:.4f},{hi:.4f}]")
with open(f"{OUT}/moderated_t.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)
print(f"[moderated t] d0={d0:.2f} s0^2={s0sq:.5g}; trend alpha={alpha_fit:.3f} d0_t={d0_t:.2f}")

# ---------------------------------------------------------------- per-domain hetero
het = []
for dom in sorted(DATA):
    b = DATA[dom]["b3"]
    mean = b.mean(0); sd = b.std(0, ddof=1)
    m = (sd > 0) & (np.abs(mean) > 0)
    if m.sum() < 20:
        continue
    a, _ = np.polyfit(np.log10(np.abs(mean[m])), np.log10(sd[m]), 1)
    het.append((dom, int(m.sum()), float(a)))
alphas = np.array([h[2] for h in het])
with open(f"{OUT}/hetero_domains.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["domain", "n_residues", "alpha_domain"]); w.writerows(het)
print(f"[hetero] domains {len(alphas)} median {np.median(alphas):.3f} IQR {np.percentile(alphas,25):.3f}-{np.percentile(alphas,75):.3f}")

# 10 three-vs-two splits; corrected for attenuation in log|slope| by the
# split-half reliability of log|slope| estimated on the complementary half
from itertools import combinations
splits, corr_splits = [], []
for A in combinations(range(5), 3):
    B = tuple(i for i in range(5) if i not in A)
    vals, cvals = [], []
    for dom in DATA:
        b = DATA[dom]["b3"]
        sl = b[list(A)].mean(0); sl2 = b[list(B)].mean(0)
        sd2 = b[list(B)].std(0, ddof=1)
        m = (sd2 > 0) & (np.abs(sl) > 0) & (np.abs(sl2) > 0)
        if m.sum() < 20:
            continue
        x = np.log10(np.abs(sl[m]))
        a, _ = np.polyfit(x, np.log10(sd2[m]), 1)
        vals.append(a)
        lam = float(np.corrcoef(np.log10(np.abs(sl[m])), np.log10(np.abs(sl2[m])))[0, 1] ** 2)
        if lam > 0.05:
            cvals.append(a / lam)
    splits.append(float(np.median(vals)))
    corr_splits.append(float(np.median(cvals)))
print(f"[splits] alpha_split median {np.median(splits):.3f} (range {min(splits):.3f}-{max(splits):.3f}); "
      f"attenuation-corrected {np.median(corr_splits):.3f}")
with open(f"{OUT}/hetero_splits.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["split", "median_alpha_split", "median_alpha_corrected"])
    for i, (v, c) in enumerate(zip(splits, corr_splits)):
        w.writerow([i + 1, f"{v:.4f}", f"{c:.4f}"])

# ---------------------------------------------------------------- endpoint CIs (t rank)
def pool_from(labels, posfun, stable=True, sgn=-1):
    by = defaultdict(list)
    for (u, p), v in labels.items():
        rec = S.get((u, p))
        if rec is None or (stable and not rec["stable"]) or (u, p) not in feat:
            continue
        by[u].append((u, p, int(posfun(v)), sgn * rec[("rank", "t_rank")]))
    return {u: v for u, v in by.items() if 0 < sum(s[2] for s in v) < len(v)}

rows = [["pool", "n_prot", "n_sites", "n_pos", "auroc", "ci_lo", "ci_hi", "boot_upper95"]]
for name, labels, posfun, sgn in [
    ("ProTherm DDG (ddG<=-0.5)", LAB_DDG, lambda v: v <= -0.5, +1),
    ("ProTherm DTm (dTm>=+0.5)", LAB_DTM, lambda v: v >= 0.5, +1),
    ("Domainome (ddG>=+0.5)", LAB, lambda v: v >= 0.5, -1),
]:
    by = pool_from(labels, posfun, sgn=sgn)
    sites = [s for v in by.values() for s in v]
    a = auroc_pool(sites)
    rng = np.random.default_rng(5)
    prots = list(by); boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(prots), len(prots))
        boots.append(auroc_pool([s for i in idx for s in by[prots[i]]]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    upper = float(np.percentile(boots, 95))
    rows.append([name, len(by), len(sites), int(sum(s[2] for s in sites)), f"{a:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{upper:.4f}"])
    print("[endpoint]", rows[-1])
with open(f"{OUT}/endpoint_cis.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)

# ---------------------------------------------------------------- Fig 5c tests
dom_ret, dom_exc = {}, {}
prot_pos = defaultdict(lambda: [[], []])
for (u, p), rec in S.items():
    dom = rec["dom"]
    r = rec[("rank", "rmsf320")]
    (dom_ret if rec["stable"] else dom_exc).setdefault(dom, []).append(r)
    if (u, p) in LAB:
        prot_pos[u][0 if rec["stable"] else 1].append(int(LAB[(u, p)] >= 0.5))
doms = sorted(set(dom_ret) & set(dom_exc))
med_ret = np.array([np.median(dom_ret[d]) for d in doms])
med_exc = np.array([np.median(dom_exc[d]) for d in doms])
p_dom = wilcoxon(med_ret, med_exc).pvalue
rate_ret, rate_exc = [], []
for u, (a, b) in prot_pos.items():
    if a and b:
        rate_ret.append(np.mean(a)); rate_exc.append(np.mean(b))
p_prot = wilcoxon(rate_ret, rate_exc).pvalue if len(rate_ret) > 5 else float("nan")
with open(f"{OUT}/fig5c_tests.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["test", "n", "stat", "p"])
    w.writerow(["domain_level_median_rmsf_rank", len(doms), f"{np.median(med_ret):.3f} vs {np.median(med_exc):.3f}", f"{p_dom:.3g}"])
    w.writerow(["protein_level_positive_rate", len(rate_ret), f"{np.mean(rate_ret):.3f} vs {np.mean(rate_exc):.3f}", f"{p_prot:.3g}"])
print(f"[fig5c] domain Wilcoxon n={len(doms)} p={p_dom:.2e}; protein n={len(rate_ret)} p={p_prot:.3f}")

# ---------------------------------------------------------------- ICC(C,5) counts
icc = list(csv.DictReader(open("results/icc_two_way.tsv"), delimiter="\t"))
c5 = np.array([float(r["icc_c5"]) for r in icc])
rows = [["quantity", "n", "lt0.5", "ge0.8", "lt0"]]
rows.append(["ICC(C,5) across 157 domains", len(c5), int((c5 < 0.5).sum()), int((c5 >= 0.8).sum()), int((c5 < 0).sum())])
with open(f"{OUT}/icc_c5_counts.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)
print("[ICC C5]", rows[-1])

# ---------------------------------------------------------------- span paired CIs
sel659 = {(u, p) for (u, p) in S if S[(u, p)]["stable"] and (u, p) in LAB}
by_span = {}
for span in ("b3", "b4", "b5"):
    vals = {}
    for (u, p) in sel659:
        dom = S[(u, p)]["dom"]; ri = res_of.get((u, p))
        if ri is None:
            continue
        vals[(u, p)] = DATA[dom][span][:, ri].mean()
    # rank within domain over label-eligible residues
    rank = {}
    for dom, ks in by_dom.items():
        ks2 = [k for k in ks if k in vals]
        rk = pct([vals[k] for k in ks2])
        for k, r in zip(ks2, rk):
            rank[k] = r
    by_span[span] = rank
pre_by_prot = defaultdict(list)
for (u, p) in sel659:
    y = int(LAB[(u, p)] >= 0.5)
    pre_by_prot[u].append(((u, p), y))
pre_by_prot = {u: v for u, v in pre_by_prot.items() if 0 < sum(x[1] for x in v) < len(v)}

def span_auroc(rank, byprot, subset=None):
    sites = [((u, p), y, -rank[(u, p)]) for u, v in byprot.items() for (u, p), y in v if (u, p) in rank]
    y = np.array([s[1] for s in sites]); x = np.array([s[2] for s in sites])
    return F.auroc(y, x)

sites_by_prot = {u: [((u, p), y) for (u, p), y in v] for u, v in pre_by_prot.items()}
a3 = span_auroc(by_span["b3"], sites_by_prot); a4 = span_auroc(by_span["b4"], sites_by_prot); a5 = span_auroc(by_span["b5"], sites_by_prot)
rng = np.random.default_rng(21)
prots = list(sites_by_prot)
d43, d54 = [], []
def span_auroc_blocks(rank, blocks):
    sites = [((u, p), y, -rank[(u, p)]) for u, v in blocks for (u, p), y in v if (u, p) in rank]
    y = np.array([s[1] for s in sites]); x = np.array([s[2] for s in sites])
    return F.auroc(y, x)

for _ in range(2000):
    idx = rng.integers(0, len(prots), len(prots))
    sub = [(prots[i], sites_by_prot[prots[i]]) for i in idx]
    d43.append(span_auroc_blocks(by_span["b4"], sub) - span_auroc_blocks(by_span["b3"], sub))
    d54.append(span_auroc_blocks(by_span["b5"], sub) - span_auroc_blocks(by_span["b4"], sub))
rows = [["comparison", "delta", "ci_lo", "ci_hi"],
        ["320-413 vs 320-379 (Domainome prereg)", f"{a4 - a3:+.4f}", f"{np.percentile(d43,2.5):+.4f}", f"{np.percentile(d43,97.5):+.4f}"],
        ["320-450 vs 320-413 (Domainome prereg)", f"{a5 - a4:+.4f}", f"{np.percentile(d54,2.5):+.4f}", f"{np.percentile(d54,97.5):+.4f}"]]
with open(f"{OUT}/span_paired.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)
print("[span]", rows[1], rows[2])

# ---------------------------------------------------------------- DSSP retention by T
TEMPS = [320, 348, 379, 413, 450]
ret = {t: [] for t in TEMPS}
for f in sorted(glob.glob("data/processed/dssp/*.npz")):
    dom = os.path.basename(f)[:-4]
    if dom not in KEEP:
        continue
    z = np.load(f)
    reps = sorted({k.split("_")[2] for k in z.files if k.startswith("ss_320_")})
    nres = z[f"ss_320_{reps[0]}"].shape[1]
    frame0 = [z[f"ss_320_{r}"][0] for r in reps]
    native = []
    for i in range(nres):
        c = np.unique([fr[i] for fr in frame0], return_counts=True)
        best = c[0][np.argmax(c[1])]
        native.append(best if (c[1] == c[1].max()).sum() == 1 else c[0][np.argmax(c[1])])
    native = np.array(native)
    he = np.isin(native, ["H", "E"])
    if he.sum() < 5:
        continue
    for t in TEMPS:
        vals = []
        for r in reps:
            ss = z[f"ss_{t}_{r}"]
            vals.append(float((ss[:, he] == native[he]).mean(axis=0).mean()))
        ret[t].append(float(np.mean(vals)))
rows = [["temperature_K", "n_domains", "median_retention", "q25", "q75", "frac_domains_below_0.8"]]
for t in TEMPS:
    v = np.array(ret[t])
    rows.append([t, len(v), f"{np.median(v):.3f}", f"{np.percentile(v,25):.3f}", f"{np.percentile(v,75):.3f}", f"{np.mean(v < 0.8):.3f}"])
    print("[dssp]", rows[-1])
with open(f"{OUT}/dssp_retention.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)

# ---------------------------------------------------------------- protein-level ranks (code/13 convention)
prot_rows = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["uniprot_pos"] == "NA" or r["domain"] not in KEEP:
        continue
    prot_rows[r["uniprot"]].append(r)
prot_score = {}
for u, rs in prot_rows.items():
    b = np.array([float(x["slope"]) for x in rs]); sd = np.array([float(x["slope_sd_rep"]) for x in rs])
    t = np.array([bb / (ss / np.sqrt(5)) if ss > 0 else 0.0 for bb, ss in zip(b, sd)])
    lo = np.array([float(x["slope_min_rep"]) for x in rs]); hi = np.array([float(x["slope_max_rep"]) for x in rs])
    rmsf = np.array([float(x["rmsf320"]) for x in rs])
    for name, vals in (("t", t), ("slope", b), ("rmsf", rmsf)):
        rk = pct(vals)
        for i, x in enumerate(rs):
            prot_score.setdefault((u, int(x["uniprot_pos"])), {})[name + "_prank"] = float(rk[i])
    for i, x in enumerate(rs):
        prot_score[(u, int(x["uniprot_pos"]))]["stable"] = bool(lo[i] > 0 or hi[i] < 0)

def pool_prot(labels, posfun, stable_req=True, sgn=-1):
    by = defaultdict(list)
    for (u, p), v in labels.items():
        rec = prot_score.get((u, p))
        if rec is None or (stable_req and not rec["stable"]):
            continue
        by[u].append((u, p, int(posfun(v)), sgn * rec["t_prank"]))
    return {u: v for u, v in by.items() if 0 < sum(s[2] for s in v) < len(v)}

rows = [["pool", "n_prot", "n_sites", "n_pos", "auroc_t", "ci_lo", "ci_hi"]]
for name, labels, posfun, sgn in [
    ("ProTherm DDG (ddG<=-0.5, stable)", LAB_DDG, lambda v: v <= -0.5, +1),
    ("ProTherm DTm (dTm>=+0.5, stable)", LAB_DTM, lambda v: v >= 0.5, +1),
    ("Domainome (ddG>=+0.5, stable)", LAB, lambda v: v >= 0.5, -1),
]:
    by = pool_prot(labels, posfun, sgn=sgn)
    sites = [s for v in by.values() for s in v]
    a = auroc_pool(sites)
    rng = np.random.default_rng(9); prots = list(by); boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(prots), len(prots))
        boots.append(auroc_pool([s for i in idx for s in by[prots[i]]]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows.append([name, len(by), len(sites), int(sum(s[2] for s in sites)), f"{a:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
    print("[S6-CI]", rows[-1])
with open(f"{OUT}/table_s6_cis.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)

# |ddG|>=1.0 endpoint with protein-level ranks (compare with Table S12)
by = defaultdict(list)
for (u, p), v in LAB_DDG.items():
    rec = prot_score.get((u, p))
    if rec is None:
        continue
    by[u].append((u, p, int(abs(v) >= 1.0), rec))
by = {u: v for u, v in by.items() if 0 < sum(s[2] for s in v) < len(v)}
rows = [["feature", "auroc", "n_sites", "n_pos"]]
for feat in ("t_prank", "slope_prank", "rmsf_prank"):
    sites = [(u, p, y, -s[3][feat]) for u, v in by.items() for (u, p, y, s3) in v]
    rows.append([feat, f"{auroc_pool(sites):.4f}", len(sites), int(sum(s[2] for s in sites))])
    print("[DDG-endpoint]", rows[-1])
with open(f"{OUT}/abs_ddg_endpoint_check.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)

# ---------------------------------------------------------------- misc checks
rows = [["check", "value"]]
for pool, sel in [("Domainome|prereg", sel_pre), ("Domainome|all", sel_all)]:
    by = [(u, p) for (u, p) in sel]
    y = np.array([int(LAB[(u, p)] >= 0.5) for (u, p) in by])
    x = np.array([-S[(u, p)][("rank", "rmsf320")] for (u, p) in by])
    rows.append([f"rmsf320 AUROC {pool} (4 dp)", f"{F.auroc(y, x):.4f}"])
rows.append(["harmonic fit", "RMSF^2 = a + b*T, free intercept (centred OLS in code/95_alt_scaling.py)"])
rows.append(["pool sizes", f"prereg 661; all 1207; |ddG|>=1.0 {len(sel_inv)}"])
with open(f"{OUT}/misc_checks.tsv", "w", newline="") as fh:
    csv.writer(fh, delimiter="\t").writerows(rows)
print("[misc]", rows[1], rows[2])
print("done")
