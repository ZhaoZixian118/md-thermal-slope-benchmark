#!/usr/bin/env python3
"""Keyword pre-screen funnel over the wide novelty searches (reproducible, explicit criteria)."""
import json, re, time
import requests

E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
src = json.load(open("refs/NOVELTY_SEARCH_WIDE.json"))

ids = sorted({i for q in src.values() for i in q.get("pubmed_ids", [])})
print(f"unique PubMed records across all queries: {len(ids)}")

abs_text = {}
for k in range(0, len(ids), 100):
    chunk = ids[k:k + 100]
    r = requests.get(f"{E}/efetch.fcgi", params={"db": "pubmed", "id": ",".join(chunk),
                                                 "rettype": "abstract", "retmode": "text"}, timeout=120)
    for block in re.split(r"\n\n(?=\d+\.)", r.text):
        block = block.strip()
        pm = re.search(r"PMID:\s*(\d+)", block)
        if pm:
            abs_text[pm.group(1)] = block
    time.sleep(0.5)

TEMP = re.compile(r"temperatur|thermal|heat|thermo", re.I)
FLEX = re.compile(r"flexib|fluctuat|rmsf|b-?factor|dynamic", re.I)
RESID = re.compile(r"per[- ]residue|residue[- ]level|site[- ]level|rmsf|b-?factor|each residue|residue-specific", re.I)
MUT = re.compile(r"mutat|variant|ddg|ΔΔG|stability|stabiliz|stabilis|deltatm|tm\b|melting", re.I)

buckets = {"retrieved": set(abs_text), "C1_temp_and_flex": set(), "C2_residue_level": set(),
           "C3_mutation_effect": set()}
for pmid, txt in abs_text.items():
    t = TEMP.search(txt); f = FLEX.search(txt); r_ = RESID.search(txt); m = MUT.search(txt)
    if t and f:
        buckets["C1_temp_and_flex"].add(pmid)
        if r_:
            buckets["C2_residue_level"].add(pmid)
            if m:
                buckets["C3_mutation_effect"].add(pmid)

print("\nfunnel (keyword pre-screen; titles need manual reading at the end):")
print(f"  retrieved abstracts            : {len(buckets['retrieved'])}")
print(f"  C1 mentions temp AND flex      : {len(buckets['C1_temp_and_flex'])}")
print(f"  C2 ...AND residue-level wording: {len(buckets['C2_residue_level'])}")
print(f"  C3 ...AND mutation/stability   : {len(buckets['C3_mutation_effect'])}")

def title_of(txt):
    lines = [l.strip() for l in txt.split("\n") if l.strip()]
    # line 0 is "N. Journal. Year..." ; the title follows the citation block
    for l in lines[1:4]:
        if not re.match(r"^(doi:|Erratum|Update of|Comment in|Author information)", l) and len(l) > 25:
            return l[:140]
    return lines[1][:140] if len(lines) > 1 else "?"

print("\nC3 survivors (manual reading list):")
for pmid in sorted(buckets["C3_mutation_effect"], key=lambda x: int(x)):
    print(f"  PMID {pmid}: {title_of(abs_text[pmid])}")

json.dump({k: sorted(v) for k, v in buckets.items()}, open("refs/FUNNEL.json", "w"), indent=1)
print("\nwrote refs/FUNNEL.json")
