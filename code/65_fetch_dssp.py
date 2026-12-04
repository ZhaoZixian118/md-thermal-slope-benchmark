#!/usr/bin/env python3
"""Fetch per-frame DSSP (and rmsd / gyrationRadius) for the 157 retained domains."""
import csv, glob, io, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import h5py
import numpy as np
import requests

OUT = "data/processed/dssp"
TEMPS = ("320", "348", "379", "413", "450")
URL = "https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom}.h5"

class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range, with a block cache.

    The `dssp` datasets are variable-length string arrays, so h5py reads them through
    the file's global heap in many tiny seeks.  Without a cache that becomes thousands
    of 512-byte HTTP requests per domain (measured 14.5 s for one replicate; 157
    domains would take most of a day).  Reading in 4 MB blocks and serving small
    reads from RAM turns that into a handful of requests.
    """
    BLOCK = 4 << 20
    MAX_BLOCKS = 24

    def __init__(self, url, session=None):
        self.url = url; self.pos = 0
        self.session = session or requests.Session(); self.downloaded = 0
        self.nreq = 0
        self._cache = {}
        self._order = []
        r = self.session.head(url, allow_redirects=True, timeout=60)
        self.size = int(r.headers["Content-Length"]); self.url = r.url
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def _block(self, bi):
        if bi in self._cache:
            self._order.remove(bi); self._order.append(bi)
            return self._cache[bi]
        start = bi * self.BLOCK
        end = min(start + self.BLOCK - 1, self.size - 1)
        r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=180)
        r.raise_for_status()
        self.downloaded += len(r.content); self.nreq += 1
        self._cache[bi] = r.content
        self._order.append(bi)
        if len(self._order) > self.MAX_BLOCKS:
            self._cache.pop(self._order.pop(0), None)
        return r.content
    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        want = min(len(b), self.size - self.pos)
        out = bytearray()
        while len(out) < want:
            bi, off = divmod(self.pos, self.BLOCK)
            blk = self._block(bi)
            take = min(want - len(out), len(blk) - off)
            if take <= 0:
                break
            out += blk[off:off + take]
            self.pos += take
        b[:len(out)] = out
        return len(out)

def one(dom):
    out = f"{OUT}/{dom}.npz"
    if os.path.exists(out): return dom, "skip"
    for attempt in range(3):
        try:
            fh = HTTPRangeFile(URL.format(dom=dom))
            arrs = {}
            with h5py.File(fh, "r") as h5:
                g = h5[dom]
                for t in TEMPS:
                    if t not in g: continue
                    for rep in g[t]:
                        r = g[t][rep]
                        arrs[f"ss_{t}_{rep}"] = np.array(r["dssp"][()], dtype="U1")
                        arrs[f"rmsd_{t}_{rep}"] = r["rmsd"][:].astype("float32")
                        arrs[f"rg_{t}_{rep}"] = r["gyrationRadius"][:].astype("float32")
            os.makedirs(OUT, exist_ok=True)
            np.savez_compressed(out, **arrs)
            return dom, "ok"
        except Exception:
            time.sleep(2 * (attempt + 1))
    return dom, "FAIL"

if __name__ == "__main__":
    KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
            if float(r["identity_fixed"]) >= 0.90}
    alloc = [d for d in (os.path.basename(p)[:-4] for p in sorted(glob.glob("data/processed/domains/*.pdb"))) if d in KEEP]
    order_file = "data/processed/dssp_order.txt"
    if os.path.exists(order_file):
        # labelled domains first, then a stratified sample, then the remainder; the
        # fetch is resumable, so an interrupted run still leaves a publishable subset
        pref = [l.strip() for l in open(order_file) if l.strip() in KEEP]
        doms = pref + [d for d in alloc if d not in set(pref)]
    else:
        doms = alloc
    import sys
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    print(f"{len(doms)} domains, {nw} workers", flush=True)
    t0 = time.time(); fails = []; done = 0
    with ProcessPoolExecutor(max_workers=nw) as ex:
        for f in as_completed([ex.submit(one, d) for d in doms]):
            dom, st = f.result(); done += 1
            if st == "FAIL": fails.append(dom)
            if done % 5 == 0:
                print(f"  {done}/{len(doms)}  {time.time()-t0:.0f}s  fails={len(fails)}", flush=True)
    print(f"DONE {time.time()-t0:.0f}s fails={len(fails)}", flush=True)
