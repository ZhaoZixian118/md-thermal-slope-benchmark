#!/usr/bin/env python3
"""Fetch per-domain mdCATH data over HTTP Range: pdbProteinAtoms + rmsf at 320/348/379 K x 5 reps.

Resumable: existing outputs are skipped. Uses processes (h5py is not thread-safe).
"""
import csv, io, json, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import requests

OUTDIR = "data/processed/domains"
TEMPS = ("320", "348", "379")
URL = "https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom}.h5"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, session=None):
        self.url = url
        self.pos = 0
        self.session = session or requests.Session()
        self.downloaded = 0
        self.requests_made = 0
        r = self.session.head(url, allow_redirects=True, timeout=60)
        self.size = int(r.headers["Content-Length"])
        self.url = r.url

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        if whence == 0: self.pos = off
        elif whence == 1: self.pos += off
        else: self.pos = self.size + off
        return self.pos

    def readinto(self, b):
        start, end = self.pos, min(self.pos + len(b) - 1, self.size - 1)
        if start > end: return 0
        r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=180)
        r.raise_for_status()
        data = r.content
        self.requests_made += 1
        self.downloaded += len(data)
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def fetch_one(dom, outdir=OUTDIR, retries=3):
    out_pdb = os.path.join(outdir, f"{dom}.pdb")
    out_npz = os.path.join(outdir, f"{dom}.npz")
    meta_path = os.path.join(outdir, f"{dom}.json")
    if os.path.exists(out_pdb) and os.path.exists(out_npz) and os.path.exists(meta_path):
        return dom, "skip", json.load(open(meta_path))
    last = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            fh = HTTPRangeFile(URL.format(dom=dom))
            with h5py.File(fh, "r") as h5:
                g = h5[dom]
                raw = g["pdbProteinAtoms"][()]
                pdb = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                arrs = {}
                for t in TEMPS:
                    if t not in g:
                        continue
                    for rep in g[t]:
                        arrs[f"{t}_{rep}"] = g[t][rep]["rmsf"][:].astype("float32")
                meta = {"domain": dom, "file_size": fh.size, "downloaded": fh.downloaded,
                        "requests": fh.requests_made, "seconds": round(time.time() - t0, 1),
                        "rmsf_keys": sorted(arrs), "pdb_chars": len(pdb)}
            os.makedirs(outdir, exist_ok=True)
            open(out_pdb, "w").write(pdb)
            np.savez_compressed(out_npz, **arrs)
            json.dump(meta, open(meta_path, "w"))
            return dom, "ok", meta
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(3 * (attempt + 1))
    return dom, f"FAIL {last}", {}


def main():
    listfile = sys.argv[1] if len(sys.argv) > 1 else "results/candidate_domains.tsv"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    doms = []
    with open(listfile) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            doms += [d for d in row["domains"].split(",") if d]
    doms = sorted(set(doms))
    os.makedirs(OUTDIR, exist_ok=True)
    print(f"{len(doms)} domains, {workers} workers", flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, d): d for d in doms}
        for f in as_completed(futs):
            dom, status, meta = f.result()
            done += 1
            if status != "ok" and status != "skip":
                print(f"[{done}/{len(doms)}] {dom} {status}", flush=True)
            elif done % 20 == 0:
                print(f"[{done}/{len(doms)}] {dom} {status} ({meta.get('downloaded',0)/1e6:.2f} MB, "
                      f"{meta.get('seconds')} s) elapsed {time.time()-t0:.0f}s", flush=True)
    print(f"DONE in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
