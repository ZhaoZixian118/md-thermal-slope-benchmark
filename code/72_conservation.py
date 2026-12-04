#!/usr/bin/env python3
"""Precomputed evolutionary conservation from ConSurf-DB.

Why not BLOSUM62 or UniProt annotation: those describe the wild-type residue's own
chemistry, not its evolutionary constraint, so they would be a fake conservation
baseline.  ConSurf-DB (Yariv et al. 2023, Protein Sci 32:e4582) already stores, for
most PDB chains, a Bayesian rate-based conservation score computed from a UniRef90
HMMER MSA.  We only read what is already computed, so nothing is installed and the
user's environments are untouched.

Access path (discovered from the site's own JS):
   /get_identical_chain/?unique_pdb=XXXX&unique_chain=Y   -> canonical PDB/chain
   /get_final_data/?unique_pdb=&identical_pdb=&identical_chain=  -> JSON, Score_File URL
   <Score_File>  -> tab-separated table, one row per residue

ConSurf sign convention: SCORE negative = conserved, COLOR 9 = most conserved
(1 = most variable).  We store `cons = -SCORE` so that higher = more conserved.

Output: data/processed/consurf/<domain>.tsv  (resseq, aa, score, grade, n_msa)
        results/consurf_coverage.tsv
"""
import csv, glob, os, time
import requests

OUT = "data/processed/consurf"
BASE = "https://consurfdb.tau.ac.il"
S = requests.Session()
S.headers.update({"User-Agent": "melt-slope-dyn/1.0 (academic reuse of precomputed scores)"})
KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
        if float(r["identity_fixed"]) >= 0.90}
doms = [os.path.basename(p)[:-4] for p in sorted(glob.glob("data/processed/domains/*.pdb")) if
        os.path.basename(p)[:-4] in KEEP]


def get(url, **kw):
    for attempt in range(4):
        try:
            r = S.get(url, timeout=kw.get("timeout", 90))
            if r.status_code == 200:
                return r
            if r.status_code in (404, 400):
                return None
        except requests.RequestException:
            pass
        time.sleep(1.5 * (attempt + 1))
    return None


def one(dom):
    out = f"{OUT}/{dom}.tsv"
    if os.path.exists(out):
        return dom, "cached", -1
    pdb, chain = dom[:4].upper(), dom[4].upper()
    r = get(f"{BASE}/get_identical_chain/?unique_pdb={pdb}&unique_chain={chain}")
    if r is None:
        return dom, "no_chain_lookup", -1
    ipdb, ichain = r.json().get("identical_pdb"), r.json().get("identical_chain")
    if not ipdb or not ichain:
        return dom, "no_identical", -1
    r = get(f"{BASE}/get_final_data/?unique_pdb={pdb}&identical_pdb={ipdb}&identical_chain={ichain}")
    if r is None:
        return dom, "no_final_data", -1
    try:
        score_url = r.json().get("Score_File")
    except ValueError:
        return dom, "bad_json", -1
    if not score_url:
        return dom, "no_score_file", -1
    r = get(score_url)
    if r is None:
        return dom, "score_download_failed", -1
    rows = []
    for line in r.text.splitlines():
        p = line.split("\t")
        if len(p) < 6 or not p[0].strip().isdigit():
            continue
        atom = p[2].strip()
        try:
            resseq = int(atom.split(":")[1])
            score = float(p[3])
        except (IndexError, ValueError):
            continue
        grade = p[4].strip()
        nmsa = p[8].strip() if len(p) > 8 else ""
        rows.append((resseq, p[1].strip(), f"{score:.4f}", grade, nmsa))
    if not rows:
        return dom, "empty_table", -1
    os.makedirs(OUT, exist_ok=True)
    with open(out, "w") as fh:
        fh.write("resseq\taa\tscore\tgrade\tn_msa\n")
        for t in rows:
            fh.write("\t".join(str(x) for x in t) + "\n")
    return dom, "ok", len(rows)


if __name__ == "__main__":
    print(f"{len(doms)} retained domains", flush=True)
    stats = []
    t0 = time.time()
    for i, d in enumerate(doms, 1):
        st, n = one(d)[1:]
        stats.append((d, st, n))
        if st == "ok":
            time.sleep(0.35)
        if i % 20 == 0:
            print(f"  {i}/{len(doms)}  {time.time()-t0:.0f}s", flush=True)
    ok = sum(1 for _, s, _ in stats if s in ("ok", "cached"))
    print(f"DONE {time.time()-t0:.0f}s  covered {ok}/{len(doms)}", flush=True)
    with open("results/consurf_coverage.tsv", "w") as fh:
        fh.write("domain\tstatus\tn_residues\n")
        for t in stats:
            fh.write("\t".join(str(x) for x in t) + "\n")
