#!/usr/bin/env python3
"""Terminology search for reliability methods (split-half / Spearman-Brown on
per-residue MD quantities), with hit counts recorded for Supplementary Table S2.

The main novelty search (code/25) screened a relevance-ranked top-N of five
strings and is tabulated in Supplementary Table S1.  This script covers the
second, terminology-oriented route: it records the reported hit count of each
string in PubMed, Europe PMC and OpenAlex so that Table S2 carries denominators
instead of an unqualified "we searched".

Output: refs/TERMINOLOGY_SEARCH.json
"""
import json
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "melt-slope-dyn/1.0 (mailto:melt-slope-dyn@example.invalid)"}

STRINGS = [
    ("T1", '"split-half" AND ("molecular dynamics" OR "molecular simulation")'),
    ("T2", '"Spearman-Brown" AND ("molecular dynamics" OR "protein" OR "simulation")'),
    ("T3", '("split-half reliability" OR "split-half correlation") AND protein'),
    ("T4", '"Spearman-Brown" AND residue'),
]


def get(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.load(fh)


def pubmed(q):
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed"
           f"&term={urllib.parse.quote(q)}&retmode=json&retmax=0")
    return int(get(url)["esearchresult"]["count"])


def europepmc(q):
    url = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search"
           f"?query={urllib.parse.quote(q)}&format=json&pageSize=1")
    return int(get(url)["hitCount"])


def openalex(q):
    url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=1"
    return int(get(url)["meta"]["count"])


out = []
for sid, q in STRINGS:
    row = {"id": sid, "query": q}
    for name, fn in (("pubmed", pubmed), ("europepmc", europepmc), ("openalex", openalex)):
        try:
            row[name] = fn(q)
        except Exception as exc:                       # record, do not guess
            row[name] = None
            row[f"{name}_error"] = f"{type(exc).__name__}: {exc}"
        time.sleep(0.4)
    out.append(row)
    print(sid, row)

json.dump({"date": "2026-11-27", "strings": out}, open("refs/TERMINOLOGY_SEARCH.json", "w"), indent=1)
print("wrote refs/TERMINOLOGY_SEARCH.json")
