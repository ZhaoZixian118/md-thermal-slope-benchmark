#!/usr/bin/env python3
"""Verify the reference-list DOIs against Crossref; writes results incrementally."""
import csv, re, sys, time
import requests

KEY = [  # the citations this manuscript would actually use
    "10.1038/s41597-024-04140-z",   # mdCATH
    "10.1038/s42004-025-01737-2",   # aSAMt
    "10.1073/pnas.2530466123",      # SeqDance
    "10.1093/bioinformatics/btag254",  # DynamicsPLM (Kalifa)
    "10.1101/2025.06.12.659353",    # RocketSHP
    "10.1093/bioinformatics/btag175",  # FastProtFlex
    "10.1016/j.chemolab.2009.09.001",  # Tellinghuisen 2009
    "10.1021/acs.jctc.8b00391",     # Knapp 2018
    "10.2307/2529876",              # Laird & Ware 1982
    "10.1214/ss/1177011926",        # Robinson 1991
    "10.2202/1544-6115.1027",       # Smyth 2004
    "10.1080/01621459.1968.10480934",  # Sen 1968
    "10.18637/jss.v067.i01",        # lme4
    "10.1093/evlett/qraf026",       # adenylate kinase multi-T MD
]

out = open("results/doi_verify.tsv", "w", newline="")
w = csv.writer(out, delimiter="\t")
w.writerow(["doi", "status", "title", "journal", "year", "first_author"])
for d in KEY:
    row = [d, "", "", "", "", ""]
    for attempt in range(2):
        try:
            r = requests.get(f"https://api.crossref.org/works/{d}", timeout=45,
                             headers={"User-Agent": "melt-slope-dyn/1.0 (mailto:none@example.org)"})
            if r.status_code == 200:
                m = r.json()["message"]
                row[1] = "OK"
                row[2] = (m.get("title") or [""])[0][:150]
                row[3] = ((m.get("container-title") or [""])[0])[:60]
                dp = m.get("issued", {}).get("date-parts", [[None]])[0]
                row[4] = dp[0] if dp else ""
                au = m.get("author") or []
                row[5] = (au[0].get("family", "") if au else "")
                break
            row[1] = f"HTTP {r.status_code}"
        except Exception as e:
            row[1] = f"ERR {type(e).__name__}"
        time.sleep(2)
    w.writerow(row)
    out.flush()
    print("\t".join(str(x) for x in row), flush=True)
out.close()
