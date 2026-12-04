#!/usr/bin/env python3
"""Functional-site classes tested separately, against three quantities.

code/89 merged ACT_SITE, BINDING and METAL into one "active/binding" category and
tested only RMSF at 320 K.  That merge is not biologically neutral: catalytic
residues, metal-coordinating residues and general ligand-binding residues can have
different expected flexibility.  It also ignored the thermal slope, which is the
quantity the paper is about.

This script therefore:
  * separates ACT_SITE (catalytic), METAL (metal-ion coordination) and BINDING
    (general, non-metal binding);
  * tests RMSF@320, the thermal slope dRMSF/dT (320/348/379 K), and the slope
    orthogonalised on RMSF@320 within each domain;
  * uses the code/89 convention: within-domain percentile ranks, one rank-difference
    per domain (mean rank of annotated residues minus mean rank of the rest), paired
    two-sided Wilcoxon across domains.

UniProt no longer emits FT METAL keys for these proteins.  Metal coordination is
recovered from the /ligand="..." continuation lines of FT BINDING features: a binding
site is METAL when its ligand is a metal ion or "a divalent metal cation".  Heme is
kept in BINDING because its residues bind the porphyrin, not necessarily the iron.
SITE features are not part of any of the three classes and are excluded.

Sparsity: catalytic sites are rare.  The original code/89 rule (>=3 annotated
residues per domain) leaves only 3 ACT_SITE domains, so the paired test is not
estimable.  The primary analysis therefore requires >=1 annotated and >=3
unannotated residues per domain, which keeps the same estimator and allows all
three classes to be compared.  The strict >=3 rule is reported alongside as a
sensitivity analysis.

Outputs:
  results/uniprot_features_with_ligands.tsv   ligand-aware annotation cache (if absent)
  results/functional_sites_split.tsv          class x quantity results
  results/functional_sites_split_by_domain.tsv per-domain rank differences
"""
import csv
import os
import re
import time
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

FEATURE_CACHE = "results/uniprot_features_with_ligands.tsv"
METAL_RE = re.compile(
    r"^(Zn|Mg|Ca|Cu|Mn|Fe|Na|K|Co|Ni|Cd|Hg|Mo|W|Se|Ba|Sr|Cs|Li|Al|Pb|Pt|Au|Ag|"
    r"V|Cr|Ti|Zr|U|Eu|Tb|Gd|Sm|Yb|La|Ce|Nd|Pr|Ho|Er|Tm|Lu|Y|Sc|Hf|Nb|Ta|Re|"
    r"Os|Ir|Pd|Rh|Ru|Tc|Ge|Sn|Sb|Bi|Te|As|B|Si)(\s|\(|$)|divalent metal|cation",
    re.I)
QUANTITIES = ("rmsf320", "slope", "resid")
CLASSES = ("ACT_SITE", "METAL", "BINDING")


def fetch_ligand_features():
    """Fetch FT features with their /ligand continuation lines for every protein
    that has any feature in the original cache.  Written once, then reused."""
    import requests

    accs = sorted({r["uniprot"] for r in csv.DictReader(
        open("data/raw/uniprot_features.tsv"), delimiter="\t")})
    keep = {"ACT_SITE", "BINDING", "SITE", "METAL"}
    out = []
    for i, acc in enumerate(accs, 1):
        r = None
        for attempt in range(3):
            try:
                r = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.txt", timeout=30)
                if r.status_code == 200:
                    break
                r = None
            except requests.RequestException:
                r = None
            time.sleep(1.0 * (attempt + 1))
        if r is None:
            print(f"  WARNING: could not fetch {acc}", flush=True)
            continue
        cur = None
        lo = hi = None
        lig = ""

        def flush():
            if cur in keep and lo is not None:
                out.append((acc, cur, lo, hi, lig))

        for line in r.text.splitlines():
            if not line.startswith("FT   "):
                continue
            body = line[5:]
            if not body.strip():
                continue
            if body[:1] not in (" ", "\t"):
                flush()
                cur = body.split()[0]
                lo = hi = None
                lig = ""
                rest = line[21:].strip()
                seg = rest.split()[0] if rest else ""
                if seg and seg[0].isdigit():
                    try:
                        lo = int(seg.split("..")[0])
                        hi = int(seg.split("..")[1]) if ".." in seg else lo
                    except ValueError:
                        lo = hi = None
            else:
                m = re.search(r'/ligand="([^"]+)"', line)
                if m:
                    lig = m.group(1)
        flush()
        if i % 25 == 0:
            print(f"  fetched {i}/{len(accs)}", flush=True)
        time.sleep(0.03)
    with open(FEATURE_CACHE, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["uniprot", "feature", "start", "end", "ligand"])
        w.writerows(out)
    print(f"wrote {FEATURE_CACHE}: {len(out)} features", flush=True)


def rp(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)


def rank_diff(items, hits, feat, min_hits):
    """One domain's mean within-domain rank difference, or None."""
    if sum(hits) < min_hits or sum(hits) > len(items) - 3:
        return None
    vals = np.array([r[("raw", feat)] for _, r in items], float)
    ok = vals == vals
    if ok.sum() < 10:
        return None
    rk = np.full(len(items), np.nan)
    rk[ok] = rp(vals[ok])
    a = [rk[i] for i, h in enumerate(hits) if h and rk[i] == rk[i]]
    b = [rk[i] for i, h in enumerate(hits) if not h and rk[i] == rk[i]]
    if len(a) < min_hits or len(b) < 3:
        return None
    return float(np.mean(a) - np.mean(b)), len(a)


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    run = 1.0
    for i in range(n - 1, -1, -1):
        run = min(run, p[order[i]] * n / (i + 1))
        q[order[i]] = run
    return q


def boot_ci(diffs, n_boot=2000):
    """Percentile bootstrap CI for the median domain-level rank difference."""
    d = np.asarray(diffs, float)
    if len(d) < 6:
        return np.nan, np.nan
    rng = np.random.default_rng(20261126)
    boots = np.array([np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)])
    return tuple(float(x) for x in np.percentile(boots, [2.5, 97.5]))


def main():
    import importlib.util
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location("F", os.path.join(here, "_features.py"))
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)

    if not os.path.exists(FEATURE_CACHE):
        print("ligand-aware feature cache absent; fetching", flush=True)
        fetch_ligand_features()

    # ---- annotate positions
    cls = defaultdict(set)
    ligands = defaultdict(set)
    n_intervals = defaultdict(int)
    for r in csv.DictReader(open(FEATURE_CACHE), delimiter="\t"):
        feat, lig = r["feature"], r["ligand"]
        if feat == "SITE":
            continue
        if feat == "ACT_SITE":
            c = "ACT_SITE"
        elif feat == "METAL":
            c = "METAL"
        elif feat == "BINDING" and METAL_RE.search(lig):
            c = "METAL"
        elif feat == "BINDING":
            c = "BINDING"
        else:
            continue
        n_intervals[c] += 1
        for p in range(int(r["start"]), int(r["end"]) + 1):
            cls[(r["uniprot"], p)].add(c)
            if lig:
                ligands[(r["uniprot"], p)].add(lig)

    S = F.build()
    bydom = defaultdict(list)
    for k, rec in S.items():
        bydom[rec["dom"]].append((k, rec))

    # ---- per class x quantity
    rows_out = []
    detail = []
    tests = []
    for c in CLASSES:
        all_hits = [k for k in S if c in cls.get(k, set())]
        for feat in QUANTITIES:
            diffs, nres, doms = [], 0, []
            strict_diffs, strict_nres = [], 0
            inside_raw, outside_raw = [], []
            for dom, items in sorted(bydom.items()):
                hits = [c in cls.get(k, set()) for k, _ in items]
                if sum(hits) == 0:
                    continue
                got = rank_diff(items, hits, feat, 1)
                if got is None:
                    continue
                d, na = got
                diffs.append(d)
                nres += na
                doms.append(dom)
                for i, (k, rec) in enumerate(items):
                    v = rec[("raw", feat)]
                    if v == v:
                        (inside_raw if hits[i] else outside_raw).append(v)
                got3 = rank_diff(items, hits, feat, 3)
                if got3 is not None:
                    strict_diffs.append(got3[0])
                    strict_nres += got3[1]
            p = float(wilcoxon(diffs).pvalue) if len(diffs) > 5 else np.nan
            p3 = float(wilcoxon(strict_diffs).pvalue) if len(strict_diffs) > 5 else np.nan
            lo, hi = boot_ci(diffs)
            rows_out.append({
                "class": c, "quantity": feat,
                "n_proteins": len({k[0] for k in all_hits}),
                "n_residues_total": len(all_hits),
                "n_domains_annotated": len({S[k]["dom"] for k in all_hits}),
                "n_domains_test": len(diffs),
                "n_residues_test": nres,
                "median_rank_diff": round(float(np.median(diffs)), 4) if diffs else "",
                "median_inside_value": round(float(np.median(inside_raw)), 4) if inside_raw else "",
                "median_outside_value": round(float(np.median(outside_raw)), 4) if outside_raw else "",
                "wilcoxon_p": round(p, 6) if p == p else "",
                "boot_ci_lo": round(lo, 4) if lo == lo else "",
                "boot_ci_hi": round(hi, 4) if hi == hi else "",
                "strict_n_domains": len(strict_diffs),
                "strict_n_residues": strict_nres,
                "strict_median_rank_diff": (round(float(np.median(strict_diffs)), 4)
                                            if strict_diffs else ""),
                "strict_wilcoxon_p": round(p3, 6) if p3 == p3 else "",
                "n_feature_intervals": n_intervals[c],
            })
            tests.append((c, feat, p))
            for dom, d in zip(doms, diffs):
                detail.append({"class": c, "quantity": feat, "domain": dom,
                               "rank_diff": round(d, 4)})

    good = [(c, f, p) for c, f, p in tests if p == p]
    qs = bh([p for _, _, p in good]) if good else []
    qmap = {(c, f): q for (c, f, _), q in zip(good, qs)}
    for r in rows_out:
        q = qmap.get((r["class"], r["quantity"]), np.nan)
        r["bh_q_all_9"] = round(float(q), 6) if q == q else ""
        r["direction"] = ("annotated higher" if isinstance(r["median_rank_diff"], float)
                          and r["median_rank_diff"] > 0 else
                          "annotated lower" if isinstance(r["median_rank_diff"], float)
                          and r["median_rank_diff"] < 0 else "")

    with open("results/functional_sites_split.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    with open("results/functional_sites_split_by_domain.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(detail[0].keys()))
        w.writeheader()
        w.writerows(detail)

    print(f"S positions: {len(S)}; annotated ACT_SITE {sum(1 for k in S if 'ACT_SITE' in cls.get(k,set()))}, "
          f"METAL {sum(1 for k in S if 'METAL' in cls.get(k,set()))}, "
          f"BINDING {sum(1 for k in S if 'BINDING' in cls.get(k,set()))}")
    print(f"\n{'class':9s} {'quantity':8s} {'ndom':>4s} {'nres':>5s} {'median':>8s} {'CI':>17s} {'p':>9s} {'q':>9s} {'strict_n':>8s} {'strict_p':>9s}")
    for r in rows_out:
        ci = (f"[{r['boot_ci_lo']:+.3f},{r['boot_ci_hi']:+.3f}]"
              if isinstance(r["boot_ci_lo"], float) else "")
        print(f"{r['class']:9s} {r['quantity']:8s} {r['n_domains_test']:4d} {r['n_residues_test']:5d} "
              f"{str(r['median_rank_diff']):>8s} {ci:>17s} {str(r['wilcoxon_p']):>9s} {str(r['bh_q_all_9']):>9s} "
              f"{r['strict_n_domains']:8d} {str(r['strict_wilcoxon_p']):>9s}")

    # class overlaps and ligand composition, for the audit note
    print("\nclass overlaps in analysed positions:")
    for a, b in (("ACT_SITE", "METAL"), ("ACT_SITE", "BINDING"), ("METAL", "BINDING")):
        n = sum(1 for k in S if {a, b} <= cls.get(k, set()))
        print(f"  {a} & {b}: {n}")
    print("\nMETAL ligand composition (positions):")
    ligc = defaultdict(int)
    for k in S:
        if "METAL" in cls.get(k, set()):
            for l in ligands[k]:
                if METAL_RE.search(l):
                    ligc[l] += 1
    for l, n in sorted(ligc.items(), key=lambda kv: -kv[1]):
        print(f"  {n:3d} {l}")
    print("\nwrote results/functional_sites_split.tsv, results/functional_sites_split_by_domain.tsv")


if __name__ == "__main__":
    main()
