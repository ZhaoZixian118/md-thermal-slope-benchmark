#!/usr/bin/env python3
"""Fetch rmsf at 413 and 450 K for the 185 domains (kept next to the 3-temperature data).

Written into data/processed/domains5/<dom>.npz with keys <T>_<rep> for all five temperatures.
"""
import io, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import requests

OUT = "data/processed/domains5"
TEMPS = ("320", "348", "379", "413", "450")
URL = "https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom}.h5"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, session=None):
        self.url = url; self.pos = 0; self.session = session or requests.Session()
        self.downloaded = 0; self.requests_made = 0
        r = self.session.head(url, allow_redirects=True, timeout=60)
        self.size = int(r.headers["Content-Length"]); self.url = r.url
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
        self.requests_made += 1; self.downloaded += len(data)
        n = len(data); b[:n] = data; self.pos += n
        return n


def one(dom):
    out = os.path.join(OUT, f"{dom}.npz")
    if os.path.exists(out):
        return dom, "skip"
    for attempt in range(3):
        try:
            fh = HTTPRangeFile(URL.format(dom=dom))
            arrs = {}
            with h5py.File(fh, "r") as h5:
                g = h5[dom]
                for t in TEMPS:
                    if t in g:
                        for rep in g[t]:
                            arrs[f"{t}_{rep}"] = g[t][rep]["rmsf"][:].astype("float32")
            os.makedirs(OUT, exist_ok=True)
            np.savez_compressed(out, **arrs)
            return dom, f"ok {len(arrs)} arrays"
        except Exception as e:
            time.sleep(2 * (attempt + 1))
    return dom, "FAIL"


if __name__ == "__main__":
    doms = sorted(os.path.basename(p)[:-4] for p in __import__("glob").glob("data/processed/domains/*.npz"))
    print(f"{len(doms)} domains", flush=True)
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(max_workers=20) as ex:
        for f in as_completed([ex.submit(one, d) for d in doms]):
            dom, st = f.result(); done += 1
            if st == "FAIL":
                print(dom, st, flush=True)
            elif done % 40 == 0:
                print(f"[{done}/{len(doms)}] {time.time()-t0:.0f}s", flush=True)
    print(f"DONE {time.time()-t0:.0f}s")
