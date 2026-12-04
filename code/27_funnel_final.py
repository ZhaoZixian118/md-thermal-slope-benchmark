#!/usr/bin/env python3
"""Final novelty-screening funnel with explicit denominators.

Retrieval was relevance-ranked and capped by API paging (PubMed retmax=40 per query,
Europe PMC pageSize=25 per query).  The funnel therefore describes a relevance-ranked
top-N screen, NOT an exhaustive screen of every hit -- this distinction is reported.
"""
import json, re, time
import requests

E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
src = json.load(open("refs/NOVELTY_SEARCH_WIDE.json"))

pm_hits = {q: v.get("pubmed_count", 0) for q, v in src.items()}
epmc_hits = {q: v.get("europepmc_count", 0) for q, v in src.items()}
print("reported hit counts:")
for q in src:
    print(f"  {q}: PubMed {pm_hits[q]:>6}  EuropePMC {epmc_hits[q]:>7}")

ids = sorted({i for v in src.values() for i in v.get("pubmed_ids", [])})
print(f"\nPubMed records retrieved (retmax=40/query): {len(ids)} unique")

text = {}
for k in range(0, len(ids), 100):
    r = requests.get(f"{E}/efetch.fcgi", params={"db": "pubmed", "id": ",".join(ids[k:k+100]),
                                                 "rettype": "abstract", "retmode": "text"}, timeout=120)
    for block in re.split(r"\n\n(?=\d+\.)", r.text):
        pm = re.search(r"PMID:\s*(\d+)", block)
        if pm:
            text[pm.group(1)] = re.sub(r"\s+", " ", block).strip()
    time.sleep(0.5)

epmc = []
for q, v in src.items():
    for rid, yr, title in v.get("europepmc_titles", []):
        epmc.append((rid, yr, title))
seen_titles = set()
epmc_unique = []
for rid, yr, title in epmc:
    key = re.sub(r"[^a-z0-9]", "", title.lower())[:80]
    if key and key not in seen_titles:
        seen_titles.add(key)
        epmc_unique.append((rid, yr, title))
print(f"Europe PMC records retrieved (pageSize=25/query): {len(epmc)} -> {len(epmc_unique)} unique titles")

TEMP = re.compile(r"temperatur|thermal|heat|thermo", re.I)
FLEX = re.compile(r"flexib|fluctuat|rmsf|b-?factor|dynamic", re.I)
RESID = re.compile(r"per[- ]residue|residue[- ]level|site[- ]level|rmsf|b-?factor|each residue|residue-specific", re.I)
MUT = re.compile(r"mutat|variant|ddg|stability|stabiliz|stabilis|deltatm|melting", re.I)

def screen(txt):
    return bool(TEMP.search(txt) and FLEX.search(txt)), bool(RESID.search(txt)), bool(MUT.search(txt))

c1 = c2 = c3 = 0
survivors = []
for pmid, txt in text.items():
    a, b, c = screen(txt)
    if a:
        c1 += 1
        if b:
            c2 += 1
            if c:
                c3 += 1
                survivors.append(("PubMed:" + pmid, txt))
for rid, yr, title in epmc_unique:
    a, b, c = screen(title)          # title only for Europe PMC records
    if a:
        c1 += 1
        if b:
            c2 += 1
            if c:
                c3 += 1
                survivors.append((f"EPMC:{rid}", title))

n = len(text) + len(epmc_unique)
print(f"\nrecords screened (PubMed abstracts + Europe PMC titles): {n}")
print(f"  C1 temperature AND flexibility : {c1}")
print(f"  C2 ...AND residue-level wording: {c2}")
print(f"  C3 ...AND mutation/stability   : {c3}")

json.dump({"screened": n, "c1": c1, "c2": c2, "c3": c3,
           "survivors": [(s, t[:200]) for s, t in survivors],
           "pubmed_hits": pm_hits, "epmc_hits": epmc_hits},
          open("refs/FUNNEL_FINAL.json", "w"), indent=1, ensure_ascii=False)
print("wrote refs/FUNNEL_FINAL.json")
for s, t in survivors:
    print(f"  {s}: {t[:130]}")
