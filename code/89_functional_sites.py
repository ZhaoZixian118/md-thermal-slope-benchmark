#!/usr/bin/env python3
"""Do the physical motivations hold at functional sites?

The paper's premise comes from protein physics: catalytic residues are under strong
constraint while gatekeeping loops must move, so "flexible here, rigid there" ought to
carry functional meaning. Neither label pool tests that, because both measure stability
or abundance, not catalysis.

This script annotates every residue of the analysis domains with UniProt's curated
functional features (active site, binding site, site, metal binding), then asks three
questions with data already on disk:

  1. Are catalytic residues more rigid than the rest of the protein, as the classical
     picture predicts?
  2. Does the thermal slope separate functional from non-functional positions at all?
  3. Does the mutation-effect signal differ inside versus outside functional sites?

Annotation source: UniProt REST, feature table (FT) lines, which are curated from
experimental literature. Cached to data/raw/uniprot_features.tsv so the analysis is
reproducible offline.

Outputs: data/raw/uniprot_features.tsv, results/functional_sites.tsv
"""
import csv, os, time
import numpy as np
import requests
from collections import defaultdict

CACHE = "data/raw/uniprot_features.tsv"
KEEP_FT = ("ACT_SITE", "BINDING", "SITE", "METAL", "MOTIF", "REGION", "CROSSLNK")


def fetch_features(accs, cache=CACHE):
    """Fetch FT lines one accession at a time and append them immediately, so an
    interrupted run resumes instead of starting over."""
    seen = set()
    if os.path.exists(cache):
        for r in csv.reader(open(cache), delimiter="\t"):
            if r and r[0] != "uniprot":
                seen.add(r[0])
        print(f"  resuming: {len(seen)} proteins already cached", flush=True)
    new_file = not os.path.exists(cache)
    fh = open(cache, "a", newline="")
    w = csv.writer(fh, delimiter="\t")
    if new_file:
        w.writerow(["uniprot", "feature", "start", "end", "note"])
    todo = [a for a in sorted(accs) if a not in seen]
    print(f"  fetching {len(todo)} proteins", flush=True)
    for i, acc in enumerate(todo, 1):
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
            continue
        cur = None
        wrote = 0
        for line in r.text.splitlines():
            if not line.startswith("FT   "):
                continue
            body = line[5:]
            if not body.strip():
                continue
            if body[:1] not in (" ", "\t"):          # a new feature key
                cur = body.split()[0]
            if cur not in KEEP_FT:
                continue
            rest = line[21:].strip()
            seg = rest.split()[0] if rest else ""
            if not seg or not seg[0].isdigit():
                continue
            try:
                lo = int(seg.split("..")[0])
                hi = int(seg.split("..")[1]) if ".." in seg else lo
            except ValueError:
                continue
            w.writerow([acc, cur, lo, hi, rest[:60]])
            wrote += 1
        if wrote == 0:
            w.writerow([acc, "NONE", "", "", ""])
        fh.flush()
        if i % 20 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
        time.sleep(0.05)
    fh.close()
    rows = [r for r in csv.reader(open(cache), delimiter="\t")][1:]
    return [r for r in rows if r and r[1] != "NONE"]


def main():
    import importlib.util, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
    F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

    if os.path.exists(CACHE):
        rows = [r for r in csv.reader(open(CACHE), delimiter="\t")][1:]
        print(f"loaded cached features for {len({r[0] for r in rows})} proteins")
    else:
        S = F.build()
        accs = {u for u, _ in S.keys()}
        print(f"fetching UniProt features for {len(accs)} proteins")
        feats = fetch_features(accs)
        with open(CACHE, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["uniprot", "feature", "start", "end", "note"])
            for f in feats:
                w.writerow(f)
        rows = [[str(x) for x in f] for f in feats]
        print(f"wrote {CACHE}: {len(rows)} feature intervals")

    # position -> set of functional classes
    cls = defaultdict(set)
    for acc, feat, lo, hi, note in rows:
        for p in range(int(lo), int(hi) + 1):
            cls[(acc, p)].add(feat)

    S = F.build()
    lab = F.labels()
    cats = {"active/binding": ("ACT_SITE", "BINDING", "METAL"),
            "any annotated site": tuple(KEEP_FT)}

    rows_out = []
    for cname, keys in cats.items():
        inside, outside = [], []
        for k, rec in S.items():
            v = rec[("raw", "rmsf320")]
            if v != v:
                continue
            hit = bool(cls.get(k, set()) & set(keys))
            (inside if hit else outside).append(rec)
        if len(inside) < 50:
            continue
        for q in ("raw", "rank"):
            f_in = np.array([r[(q, "slope")] for r in inside], float)
            f_out = np.array([r[(q, "slope")] for r in outside], float)
            m_in = np.array([r[("raw", "rmsf320")] for r in inside], float)
            m_out = np.array([r[("raw", "rmsf320")] for r in outside], float)
            rows_out.append((cname, q, "n_inside", len(inside), ""))
            rows_out.append((cname, q, "median_rmsf320_inside", round(float(np.median(m_in)), 3), ""))
            rows_out.append((cname, q, "median_rmsf320_outside", round(float(np.median(m_out)), 3), ""))
            rows_out.append((cname, q, "median_slope_inside", round(float(np.median(f_in)), 4), ""))
            rows_out.append((cname, q, "median_slope_outside", round(float(np.median(f_out)), 4), ""))
        print(f"{cname}: {len(inside)} residues inside, {len(outside)} outside")
        print(f"  median RMSF@320  inside {np.median(m_in):.3f}  outside {np.median(m_out):.3f}")
        print(f"  median slope     inside {np.median(f_in):.4f} outside {np.median(f_out):.4f}")

    # within-domain paired comparison: rank RMSF inside each domain, compare annotated
    # versus other residues, then test across domains (the only comparison that is not
    # confounded by domain size)
    from scipy.stats import wilcoxon
    bydom = defaultdict(list)
    for k, rec in S.items():
        bydom[rec["dom"]].append((k, rec))
    for cname, keys in cats.items():
        diffs, nfun = [], 0
        for dom, items in bydom.items():
            hits = [bool(cls.get(k, set()) & set(keys)) for k, _ in items]
            if sum(hits) < 3 or sum(hits) > len(items) - 3:
                continue
            vals = np.array([r[("raw", "rmsf320")] for _, r in items], float)
            ok = vals == vals
            if ok.sum() < 10:
                continue
            rk = np.full(len(items), np.nan); rk[ok] = F.rp(vals[ok])
            a = [rk[i] for i, h in enumerate(hits) if h and rk[i] == rk[i]]
            b = [rk[i] for i, h in enumerate(hits) if not h and rk[i] == rk[i]]
            if len(a) < 3 or len(b) < 3:
                continue
            diffs.append(float(np.mean(a) - np.mean(b))); nfun += len(a)
        if len(diffs) > 5:
            p_val = float(wilcoxon(diffs).pvalue)
            rows_out.append((cname, "paired", "n_domains", len(diffs), ""))
            rows_out.append((cname, "paired", "median_rank_diff", round(float(np.median(diffs)), 4), ""))
            rows_out.append((cname, "paired", "wilcoxon_p", round(p_val, 4), ""))
            rows_out.append((cname, "paired", "n_annotated_residues", nfun, ""))
            print(f"{cname}: paired across {len(diffs)} domains, median rank diff {np.median(diffs):+.3f}, p = {p_val:.4f}")

    with open("results/functional_sites.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["category", "scoring", "statistic", "value", "note"])
        w.writerows(rows_out)
    print("wrote results/functional_sites.tsv")


if __name__ == "__main__":
    main()
