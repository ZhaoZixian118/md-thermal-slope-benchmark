#!/usr/bin/env python3
"""Read mdCATH HDF5 arrays over HTTP Range without downloading the whole file.

fsspec's http backend needs aiohttp, which is not installed here, so this uses a
minimal seekable file object over `requests` with Range requests.
"""
import io
import sys
import time

import h5py
import requests


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block=65536, session=None):
        self.url = url
        self.block = block
        self.pos = 0
        self.session = session or requests.Session()
        self.downloaded = 0
        self.requests_made = 0
        r = self.session.head(url, allow_redirects=True, timeout=60)
        self.size = int(r.headers["Content-Length"])
        self.url = r.url

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def readinto(self, b):
        start = self.pos
        end = min(start + len(b) - 1, self.size - 1)
        if start > end:
            return 0
        r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
        self.requests_made += 1
        data = r.content
        self.downloaded += len(data)
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def main():
    dom = sys.argv[1] if len(sys.argv) > 1 else "1a0hA01"
    url = f"https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom}.h5"
    t0 = time.time()
    fh = HTTPRangeFile(url)
    print(f"remote size: {fh.size/1e6:.1f} MB")
    with h5py.File(fh, "r") as h5:
        top = list(h5.keys())
        g = h5[dom] if dom in h5 else h5[top[0]]
        print("top keys:", top[:6])
        print("domain groups:", list(g.keys())[:8])
        raw = g["pdbProteinAtoms"][()]
        pdb = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        print("pdb text chars:", len(pdb))
        temps = sorted([k for k in g.keys() if k[0].isdigit()])
        print("temperatures:", temps)
        if temps:
            t = temps[0]
            reps = sorted(list(g[t].keys()))
            print("replicates:", reps[:5])
            r = g[t][reps[0]]["rmsf"][:]
            print(f"rmsf[{t}][{reps[0]}] shape={r.shape} dtype={r.dtype} first={float(r.ravel()[0]):.4f}")
            # pull only three temperatures, all replicates
            got = {}
            for tt in ("320", "348", "379"):
                if tt in g:
                    got[tt] = [float(g[tt][rr]["rmsf"][:].mean()) for rr in reps if rr in g[tt]]
            print("mean rmsf per temp:", {k: [round(x, 3) for x in v] for k, v in got.items()})
    print(f"downloaded {fh.downloaded/1e6:.2f} MB in {fh.requests_made} range requests, {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
