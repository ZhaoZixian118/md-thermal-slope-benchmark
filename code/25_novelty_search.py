#!/usr/bin/env python3
"""Novelty search across PubMed, Europe PMC (indexes bioRxiv) and OpenAlex.

Records hits / top titles so the Introduction can carry a reproducible search strategy.
"""
import json, time
import requests

E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
Q = {
 "W1": 'RMSF AND temperature AND protein',
 "W2": '"temperature-dependent" AND fluctuation* AND protein* AND dynamics',
 "W3": 'thermal AND flexibility AND residue* AND mutation*',
 "W4": '"molecular dynamics" AND ("multiple temperatures" OR "several temperatures") AND mutation*',
 "N1": '(RMSF OR "root mean square fluctuation") AND (slope OR derivative)',
}
out = {}
for name, q in Q.items():
    rec = {"query": q}
    try:
        r = requests.get(f"{E}/esearch.fcgi", params={"db": "pubmed", "term": q, "retmode": "json",
                                                     "retmax": 40, "sort": "relevance"}, timeout=60)
        js = r.json()["esearchresult"]
        ids = js.get("idlist", [])
        rec["pubmed_count"] = int(js.get("count", 0))
        rec["pubmed_ids"] = ids
        if ids:
            s = requests.get(f"{E}/esummary.fcgi", params={"db": "pubmed", "id": ",".join(ids),
                                                           "retmode": "json"}, timeout=60).json()["result"]
            rec["pubmed_titles"] = [(i, s.get(i, {}).get("title", "")[:130],
                                     s.get(i, {}).get("pubdate", "")[:4]) for i in ids]
    except Exception as e:
        rec["pubmed_error"] = str(e)
    time.sleep(0.5)
    try:
        r = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                         params={"query": q, "format": "json", "pageSize": 25, "resultType": "lite"}, timeout=60)
        js = r.json()
        rec["europepmc_count"] = js.get("hitCount")
        rec["europepmc_titles"] = [(x.get("id"), x.get("pubYear"), x.get("title", "")[:130])
                                   for x in js.get("resultList", {}).get("result", [])]
    except Exception as e:
        rec["europepmc_error"] = str(e)
    time.sleep(0.5)
    try:
        r = requests.get("https://api.openalex.org/works",
                         params={"search": q, "per-page": 25, "mailto": "none@example.org"}, timeout=60)
        js = r.json()
        rec["openalex_count"] = js.get("meta", {}).get("count")
        rec["openalex_titles"] = [(w.get("doi"), w.get("publication_year"), (w.get("title") or "")[:130])
                                  for w in js.get("results", [])]
    except Exception as e:
        rec["openalex_error"] = str(e)
    out[name] = rec
    print(f"{name}: pubmed={rec.get('pubmed_count')} epmc={rec.get('europepmc_count')} "
          f"openalex={rec.get('openalex_count')}", flush=True)
    time.sleep(0.5)

json.dump(out, open("refs/NOVELTY_SEARCH_WIDE.json", "w"), indent=1, ensure_ascii=False)
print("wrote refs/NOVELTY_SEARCH_WIDE.json")
