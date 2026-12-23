#!/usr/bin/env python3
"""183b_fetch_misato_holo_features_hf.py

Alternative MISATO holo feature extractor using the public Hugging Face
`StructureCloud/MISATO_MD` preprocessed full shards via HTTP byte-range reads.
This avoids downloading the 132.8 GB Zenodo `MD.hdf5` when Zenodo bandwidth is
too slow, while using the same 16,972 MISATO complexes / 100 stored frames and
the `extract_pdb_features` logic from
`code/183_fetch_misato_holo_features.py`.

Writes:
  - data/v6/misato_holo_features.tsv (schema identical to 183)
  - data/v6/misato_holo_features.parquet (added afterwards via pyarrow)
  - data/v6/misato_cleanup_receipt.json
  - optionally structures from RCSB under data/v6/structures/misato/
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import importlib.util
import json
import math
import shutil
import struct
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
HF_BASE = "https://huggingface.co/datasets/StructureCloud/MISATO_MD/resolve/main/preprocessed/"
SHARDS = [f"full_{i:03d}.pt" for i in range(9)]

# Load the 183 extraction function without executing its CLI.
_spec = importlib.util.spec_from_file_location(
    "misato183", ROOT / "code/183_fetch_misato_holo_features.py"
)
_g183 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_g183)  # type: ignore[attr-defined]
extract_pdb_features = _g183.extract_pdb_features
TSV_COLUMNS = _g183.TSV_COLUMNS


class ArrayWrap:
    def __init__(self, arr):
        self.arr = arr

    def __getitem__(self, item):
        return self.arr[item]

    def __len__(self):
        return len(self.arr)


class FakeGroup:
    """Drop-in h5py.Group-like object for 183.extract_pdb_features()."""

    def __init__(self, data: dict):
        self.data = data

    def __contains__(self, key):
        return key in self.data

    def __getitem__(self, key):
        if key not in self.data:
            raise KeyError(key)
        return ArrayWrap(self.data[key])


class HFShard:
    def __init__(self, name: str, session: requests.Session | None = None):
        self.name = name
        self.prefix = name[:-3]  # full_000
        self.url = HF_BASE + name
        self._local = threading.local()
        self._explicit_session = session
        head = self.s.head(self.url, allow_redirects=True, timeout=60)
        self.size = int(head.headers["Content-Length"])
        tail = self._get_range(self.size - 1048576, self.size - 1)
        loc = tail.rfind(b"PK\x06\x07")
        if loc < 0:
            raise RuntimeError(f"No ZIP64 locator in {name}")
        z64_off = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
        z64 = self._get_range(z64_off, z64_off + 55)
        _, _, _, _, _, _, cd_size, cd_offset = struct.unpack("<HHIIQQQQ", z64[12:56])
        cd = self._get_range(cd_offset, cd_offset + cd_size - 1)
        self.entries: dict[str, tuple[int, int]] = {}
        p = 0
        while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
            hdr = struct.unpack("<4s6H3I5H2I", cd[p:p + 46])
            _, _, _, flags, comp, mt, md, crc, csize, usize, fnl, exl, cl, ds, ia, ea, loff = hdr
            nm = cd[p + 46:p + 46 + fnl].decode("utf-8", "replace")
            extra = cd[p + 46 + fnl:p + 46 + fnl + exl]
            if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF or loff == 0xFFFFFFFF:
                q = 0
                while q + 4 <= len(extra):
                    hid, hsz = struct.unpack("<HH", extra[q:q + 4])
                    hd = extra[q + 4:q + 4 + hsz]
                    q += 4 + hsz
                    if hid == 1:
                        offs = 0
                        if usize == 0xFFFFFFFF:
                            usize = struct.unpack("<Q", hd[offs:offs + 8])[0]; offs += 8
                        if csize == 0xFFFFFFFF:
                            csize = struct.unpack("<Q", hd[offs:offs + 8])[0]; offs += 8
                        if loff == 0xFFFFFFFF:
                            loff = struct.unpack("<Q", hd[offs:offs + 8])[0]; offs += 8
            self.entries[nm] = (loff, csize)
            p += 46 + fnl + exl + cl
        self._start_cache: dict[str, int] = {}
        self._small_cache: dict[str, bytes] = {}

    @property
    def s(self):
        if self._explicit_session is not None:
            return self._explicit_session
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._local.session = sess
        return sess

    def _get_range(self, start: int, end: int, retries: int = 4) -> bytes:
        last = None
        for attempt in range(retries):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=180)
                if r.status_code in (200, 206):
                    return r.content
                last = f"HTTP {r.status_code}"
            except Exception as exc:  # noqa: BLE001
                last = repr(exc)
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"range {self.name} {start}-{end} failed: {last}")

    def _data_start(self, name: str) -> int:
        if name in self._start_cache:
            return self._start_cache[name]
        loff, _ = self.entries[name]
        lh = self._get_range(loff, loff + 120)
        fnl, exl = struct.unpack("<2H", lh[26:30])
        st = loff + 30 + fnl + exl
        self._start_cache[name] = st
        return st

    def get_entry(self, name: str) -> bytes:
        if name not in self._small_cache:
            st = self._data_start(name)
            self._small_cache[name] = self._get_range(st, st + self.entries[name][1] - 1)
        return self._small_cache[name]

    def get_slice(self, name: str, rel_offset: int, nbytes: int) -> bytes:
        st = self._data_start(name)
        return self._get_range(st + rel_offset, st + rel_offset + nbytes - 1)

    def load_metadata(self) -> None:
        def i64(n: str) -> np.ndarray:
            return np.frombuffer(self.get_entry(f"{self.prefix}/data/{n}"), dtype="<i8")

        def i16(n: str) -> np.ndarray:
            return np.frombuffer(self.get_entry(f"{self.prefix}/data/{n}"), dtype="<i2")

        self.mol_pos_ptr = i64(1)
        self.z_ptr = i64(3)
        self.conf_ptr = i64(4)
        self.mol_begin = i64(11)
        self.mol_begin_ptr = i64(12)
        self.n_atoms = i64(14)
        self.n_conf = i64(15)
        # frame scalars (stored as 2059*100 float32)
        self.scalar = {}
        for nm, idx in [("interaction_energy", 28), ("rmsd_ligand", 29),
                        ("distance", 30), ("bsasa", 31)]:
            self.scalar[nm] = np.frombuffer(
                self.get_entry(f"{self.prefix}/data/{idx}"), dtype="<f4"
            )
        # PDB IDs
        pdb_bytes = self.get_entry(f"{self.prefix}/data/32")
        pdb_ptr = i64(33)
        self.pdb_ids = [
            pdb_bytes[pdb_ptr[j]:pdb_ptr[j + 1]].decode("ascii", "replace").strip().upper()
            for j in range(len(pdb_ptr) - 1)
        ]
        self.pdb_to_idx = {pid: j for j, pid in enumerate(self.pdb_ids)}
        # residue/atom vocab not needed for feature extraction

    def fetch_complex(self, k: int) -> dict:
        """Fetch one complex's coordinate and metadata slices."""
        n_atoms = int(self.n_atoms[k])
        n_conf = int(self.n_conf[k])
        p0, p1 = int(self.mol_pos_ptr[k]), int(self.mol_pos_ptr[k + 1])
        rows = p1 - p0
        if rows != n_atoms * n_conf:
            # fall back to n_conf inferred from row count
            n_conf = rows // n_atoms if n_atoms else 0
        coord_bytes = self.get_slice(f"{self.prefix}/data/0", p0 * 12, rows * 12)
        coords = np.frombuffer(coord_bytes, dtype="<f4").reshape(n_conf, n_atoms, 3)
        a0, a1 = int(self.z_ptr[k]), int(self.z_ptr[k + 1])
        n_here = a1 - a0
        z = np.frombuffer(
            self.get_slice(f"{self.prefix}/data/2", a0 * 8, n_here * 8), dtype="<i8"
        ).astype(np.int32)
        types = np.frombuffer(
            self.get_slice(f"{self.prefix}/data/9", a0 * 2, n_here * 2), dtype="<i2"
        ).astype(np.int32)
        residues = np.frombuffer(
            self.get_slice(f"{self.prefix}/data/10", a0 * 2, n_here * 2), dtype="<i2"
        ).astype(np.int32)
        mb0, mb1 = int(self.mol_begin_ptr[k]), int(self.mol_begin_ptr[k + 1])
        mol_begin = self.mol_begin[mb0:mb1].astype(np.int64)
        c0, c1 = int(self.conf_ptr[k]), int(self.conf_ptr[k + 1])
        nconf_scalar = c1 - c0
        if nconf_scalar != n_conf:
            n_conf = min(n_conf, nconf_scalar)
            coords = coords[:n_conf]
        frames = {
            nm: self.scalar[nm][c0:c0 + n_conf].copy()
            for nm in ("interaction_energy", "rmsd_ligand", "distance", "bsasa")
        }
        return {
            "coords": coords,
            "z": z,
            "types": types,
            "residues": residues,
            "mol_begin": mol_begin,
            "frames": frames,
        }


def _is_residue_start(types: np.ndarray, i: int) -> bool:
    t = types
    n = len(t)
    if i <= 0:
        return True
    if t[i] in (24, 26) and t[i - 1] in (29, 30):
        if i + 2 < n:
            if t[i + 1] == 15 and t[i + 2] == 14:
                return True
            if t[i + 1] == 12 and t[i + 2] == 16 and i + 3 < n and t[i + 3] == 16:
                return True
            if t[i + 1] == 16 and t[i + 2] == 16:
                return True
    return False


def build_atoms_number(types: np.ndarray, mol_begin: np.ndarray) -> np.ndarray:
    """Assign a 0-based residue index per atom for each protein chain.

    Uses contiguous residue boundaries detected from backbone O -> N patterns,
    with C-alpha (type code 14) anchors to split merged identical residues.
    """
    n = len(types)
    numbers = np.zeros(n, dtype=np.int32)
    starts_all = sorted(set(int(x) for x in mol_begin if 0 <= x < n))
    # molecules: last is ligand; others are protein chains
    for mi in range(len(starts_all) - 1):
        cs, ce = starts_all[mi], starts_all[mi + 1]
        if ce - cs < 10:
            continue
        tt = types[cs:ce]
        ca = np.where(tt == 14)[0]
        starts = [0]
        for i in range(1, len(tt)):
            if _is_residue_start(tt, i):
                starts.append(i)
        # refine segments containing more than one CA
        refined = []
        for j, a in enumerate(starts):
            b = starts[j + 1] if j + 1 < len(starts) else len(tt)
            nca = int(np.sum(tt[a:b] == 14))
            if nca <= 1:
                refined.append(a)
                continue
            # split at candidate N/O boundaries closest before each extra CA
            cuts = [a]
            cas = ca[(ca >= a) & (ca < b)]
            for ci in cas[1:]:
                cand = [
                    x for x in range(a, int(ci))
                    if tt[x] in (24, 26) and x > 0 and tt[x - 1] in (29, 30)
                ]
                cut = cand[-1] if cand else max(a, int(ci) - 2)
                cuts.append(int(cut))
            refined.extend(sorted(set(cuts)))
        starts = sorted(set(starts + refined))
        for j, a in enumerate(starts):
            b = starts[j + 1] if j + 1 < len(starts) else len(tt)
            numbers[cs + a:cs + b] = j
        # offset residue ids per chain to keep them distinct
        if mi > 0:
            numbers[cs:ce] += 100000 * mi
    return numbers


def download_rcsb_pdb(pdb_id: str, dest_dir: Path) -> bool:
    dest = dest_dir / f"{pdb_id.upper()}.pdb"
    if dest.is_file() and dest.stat().st_size > 1000:
        return True
    try:
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
        req = urllib.request.Request(url, headers={"User-Agent": "MeltSlopeDyn-v6/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if data.startswith(b"HEADER") or b"ATOM" in data[:5000]:
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return True
    except Exception:
        pass
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/v6/v6_cohort_manifest.tsv")
    ap.add_argument("--out", type=Path, default=ROOT / "data/v6/misato_holo_features.tsv")
    ap.add_argument("--structures-dir", type=Path, default=ROOT / "data/v6/structures/misato")
    ap.add_argument("--download-structures", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit-pdbs", type=int, default=0)
    ap.add_argument("--pdb-ids", nargs="*", default=None, help="debug subset")
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest, sep="\t")
    mi = manifest[manifest["md_atlas"] == "MISATO"].copy()
    target_pdbs = sorted({str(x).strip().upper() for x in mi["md_pdb_id"].dropna()})
    if args.pdb_ids:
        target_pdbs = sorted({x.upper() for x in args.pdb_ids})
    if args.limit_pdbs:
        target_pdbs = target_pdbs[: args.limit_pdbs]
    print(f"[INFO] target MISATO PDB IDs: {len(target_pdbs)}", flush=True)

    if args.download_structures:
        args.structures_dir.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            ok = list(ex.map(lambda p: download_rcsb_pdb(p, args.structures_dir), target_pdbs))
        print(f"[INFO] RCSB PDB download: {sum(ok)}/{len(ok)}", flush=True)

    # Build shard->PDB mapping by scanning PDB ID metadata.
    n_shards = 9
    shard_objs: dict[int, HFShard] = {}
    pdb_loc: dict[str, tuple[int, int]] = {}
    t0 = time.time()

    def scan_one(i: int):
        sh = HFShard(SHARDS[i])
        sh.load_metadata()
        hits = [p for p in target_pdbs if p in sh.pdb_to_idx]
        return i, sh, hits

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for i, sh, hits in ex.map(scan_one, range(n_shards)):
            shard_objs[i] = sh
            for p in hits:
                pdb_loc[p] = (i, sh.pdb_to_idx[p])
    missing = [p for p in target_pdbs if p not in pdb_loc]
    print(f"[INFO] shard scan done in {time.time()-t0:.1f}s; located {len(pdb_loc)}/{len(target_pdbs)} PDBs; missing={missing[:10]}", flush=True)

    # Fetch and extract each complex.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = TSV_COLUMNS
    n_rows = 0
    n_ok = 0
    n_fail = 0
    failed = []

    def process_one(pdb: str):
        shard_i, k = pdb_loc[pdb]
        sh = shard_objs[shard_i]
        c = sh.fetch_complex(k)
        atoms_number = build_atoms_number(c["types"], c["mol_begin"])
        grp_data = {
            "molecules_begin_atom_index": c["mol_begin"],
            "atoms_element": c["z"],
            "atoms_type": c["types"],
            "atoms_residue": c["residues"],
            "atoms_number": atoms_number,
            "trajectory_coordinates": c["coords"],
            "frames_interaction_energy": c["frames"]["interaction_energy"],
            "frames_rmsd_ligand": c["frames"]["rmsd_ligand"],
            "frames_distance": c["frames"]["distance"],
            "frames_bSASA": c["frames"]["bsasa"],
        }
        return extract_pdb_features(
            FakeGroup(grp_data), pdb_id=pdb, ligand_ccd_ids="", frame_stride=5
        )

    todo = [p for p in target_pdbs if p in pdb_loc]
    for p in target_pdbs:
        if p not in pdb_loc:
            n_fail += 1
            failed.append((p, "not_in_hf"))
    with args.out.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.threads))) as ex:
            futs = {ex.submit(process_one, p): p for p in todo}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                pdb = futs[fut]
                done += 1
                try:
                    rows = fut.result()
                    if rows:
                        writer.writerows(rows)
                        fout.flush()
                        n_ok += 1
                        n_rows += len(rows)
                    else:
                        n_fail += 1
                        failed.append((pdb, "empty_rows"))
                except Exception as exc:  # noqa: BLE001
                    n_fail += 1
                    failed.append((pdb, str(exc)))
                    print(f"[WARN] {pdb}: {exc}", file=sys.stderr, flush=True)
                if done % 10 == 0 or done == len(todo):
                    print(f"[PROGRESS] {done}/{len(todo)} ok={n_ok} fail={n_fail} rows={n_rows} elapsed={time.time()-t0:.0f}s", flush=True)

    # Cleanup receipt: no local raw MD.hdf5 was ever written.
    free_gb = shutil.disk_usage(str(ROOT)).free / 1024**3
    receipt = {
        "raw_hdf5_deleted": True,
        "raw_hdf5_path": None,
        "raw_hdf5_downloaded": False,
        "method": "HuggingFace StructureCloud/MISATO_MD preprocessed full shards via HTTP byte-range reads (no 132.8 GB MD.hdf5 written to disk)",
        "source_urls": [HF_BASE + s for s in SHARDS],
        "n_target_pdbs": len(target_pdbs),
        "n_pdbs_extracted": n_ok,
        "n_pdbs_failed": n_fail,
        "n_residue_rows": n_rows,
        "failed": failed[:50],
        "disk_free_gb_after": round(free_gb, 1),
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "No local MD.hdf5 existed; receipt records that no raw HDF5 remains and disk was not consumed.",
    }
    (ROOT / "data/v6/misato_cleanup_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print(f"[DONE] extracted {n_ok}/{len(target_pdbs)} PDBs, {n_rows} residue rows in {time.time()-t0:.0f}s; failed={n_fail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
