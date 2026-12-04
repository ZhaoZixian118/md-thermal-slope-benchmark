#!/usr/bin/env python3
"""Fetch the mdCATH file listing from the HuggingFace API (paginated) -> domain index CSV."""
import csv, json, re, sys, time
from urllib.parse import urljoin
import requests

BASE = "https://huggingface.co/api/datasets/compsciencelab/mdCATH/tree/main/data?recursive=true&limit=1000"
out = sys.argv[1] if len(sys.argv) > 1 else "data/raw/mdcath_meta/mdcath_domain_index.csv"

s = requests.Session()
url, rows = BASE, []
while url:
    r = s.get(url, timeout=120)
    r.raise_for_status()
    rows.extend(r.json())
    link = r.headers.get("link", "")
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    url = m.group(1) if m else None
    print(f"got {len(rows)} entries", file=sys.stderr)

files = [x for x in rows if x["type"] == "file" and x["path"].endswith(".h5")]
print(f"h5 files: {len(files)}", file=sys.stderr)
with open(out, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["domain_id", "hf_path", "size_bytes"])
    for x in sorted(files, key=lambda d: d["path"]):
        dom = x["path"].split("mdcath_dataset_")[-1][:-3]
        w.writerow([dom, x["path"], x["size"]])
print(f"wrote {out}")
