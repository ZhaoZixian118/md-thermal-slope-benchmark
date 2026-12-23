#!/usr/bin/env python3
"""
code/183e_fetch_mdcath_missing_domains.py
=========================================
MeltSlope-Dyn — mdCATH Missing-Domain Recovery & Feature Extractor.

Purpose:
  1. Scan `v6_cohort_manifest.tsv` (298 unique mdCATH domains) against existing
     local mdCATH PDB directories and feature tables to identify missing domains.
  2. Support two operational modes:
       - `--only-labeled` (default): prioritize the 129 domains with PASSED
         experimental labels (+ optional `--include-cross-ff` for all 27
         cross-force-field domains -> max 147 target domains before local dedup).
       - `--all-cohort`: recover all missing domains across all 298 mdCATH domains.
  3. Primary recovery channel: download single-domain HDF5 files from official
     HuggingFace `compsciencelab/mdCATH` (`data/mdcath_dataset_<domain>.h5`),
     extract:
       - `pdbProteinAtoms` -> `<pdb-out-dir>/<domain>.pdb` (for 185 baselines)
       - 320 K 5-replicate RMSF (nm -> A, mean, SD, one-way ICC(1,5))
       - 320/348/379 K 5-replicate OLS thermal slope & sign consistency
       - 320 K DSSP native secondary-structure retention (if present)
       - Per-residue rSASA / RSA (via FreeSASA if installed, else C-alpha CN12 proxy)
     and IMMEDIATELY delete the temporary `.h5` file in a `finally` block,
     logging a verifiable disk-cleanup receipt (`mdcath_cleanup_receipt.json`).
  4. Fallback channel (`--rcsb-fallback`): if HF `.h5` is unreachable or
     `--pdb-only` is set, query CATH v4.2.0 REST API for exact domain boundaries,
     download the parent PDB from RCSB, and slice the exact domain chain/range.
  5. Strict concurrency cap (`<= 4` workers), per-domain checkpointing for
     resume safety, and unified output to `mdcath_features_v6.parquet` (+ `.tsv`,
     `mdcath_domain_icc_v6.tsv`, `mdcath_structures_manifest.tsv`, and
     `mdcath_cleanup_receipt.json`).

Usage:
  # Recommended fast mode (labeled + cross-FF domains only, 4 threads):
  python3 code/183e_fetch_mdcath_missing_domains.py \
      --manifest data/v6/v6_cohort_manifest.tsv \
      --exp-summary data/v6/exp_protein_summary_v6.tsv \
      --existing-pdb-dirs data/v6/structures/mdcath,data/raw/mdcath_pdbs \
      --pdb-out-dir data/v6/structures/mdcath \
      --out-dir data/v6 \
      --only-labeled --include-cross-ff --workers 4

  # Full 298-domain cohort mode:
  python3 code/183e_fetch_mdcath_missing_domains.py \
      --manifest data/v6/v6_cohort_manifest.tsv \
      --pdb-out-dir data/v6/structures/mdcath \
      --out-dir data/v6 \
      --all-cohort --workers 4

  # Built-in offline smoke test (creates synthetic .h5 & verifies extraction + cleanup):
  python3 code/183e_fetch_mdcath_missing_domains.py --self-test --out-dir /tmp/test_183e
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

try:
    import h5py
except ImportError:
    h5py = None  # Checked at runtime when HDF5 extraction is invoked

try:
    import freesasa
except ImportError:
    freesasa = None


# ----------------------------------------------------------------------
# Constants & Canonical Mappings
# ----------------------------------------------------------------------

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_MDCATH_URL_TMPL = (
    f"{HF_ENDPOINT}/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{{domain}}.h5"
)
CATH_API_TMPL = "https://www.cathdb.info/version/v4_2_0/api/rest/domain_summary/{domain}"
RCSB_PDB_TMPL = "https://files.rcsb.org/download/{pdb_id}.pdb"
USER_AGENT = "MeltSlopeDyn-v6-183e/1.0 (academic research)"
MAX_WORKERS_HARD_CAP = 4

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "HSD": "H", "HSE": "H", "HSP": "H", "HID": "H",
    "HIE": "H", "HIP": "H", "CYX": "C", "CYM": "C",
}

TIEN2013_MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Exact OLS weights for 320, 348, 379 K (matching v5.0.5)
TEMPS_3T = np.array([320.0, 348.0, 379.0], dtype=np.float64)
T_MEAN_3T = float(TEMPS_3T.mean())
OLS_WEIGHTS_3T = (TEMPS_3T - T_MEAN_3T) / float(np.sum((TEMPS_3T - T_MEAN_3T) ** 2))


# ----------------------------------------------------------------------
# 1. PDB Parsing, rSASA & Statistical Helpers
# ----------------------------------------------------------------------

def parse_pdb_residues_from_text(pdb_text: str) -> pd.DataFrame:
    """Parse ordered unique residues (CA atoms) from PDB text."""
    seen: Set[Tuple[str, int, str]] = set()
    rows = []
    pos_1based = 0
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        resname = line[17:20].strip().upper()
        chain_id = line[21:22].strip() or "A"
        try:
            resseq = int(line[22:26].strip())
        except ValueError:
            continue
        icode = line[26:27].strip()
        key = (chain_id, resseq, icode)
        if key in seen:
            continue
        seen.add(key)
        pos_1based += 1
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            x = y = z = np.nan
        aa = AA3_TO_1.get(resname, "X")
        rows.append({
            "md_res_idx": pos_1based,
            "chain_id": chain_id,
            "pdb_resseq": resseq,
            "pdb_icode": icode,
            "wt_aa": aa,
            "ca_x": x, "ca_y": y, "ca_z": z,
        })
    return pd.DataFrame(rows)


def compute_rsasa_and_cn12(pdb_path: Path, res_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-residue rSASA (Tien 2013 via FreeSASA if available) and 12 A CA contacts."""
    n = len(res_df)
    rsa = np.full(n, np.nan, dtype=np.float64)
    cn12 = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return rsa, cn12

    # 12 A C-alpha contact number (always available offline)
    coords = res_df[["ca_x", "ca_y", "ca_z"]].to_numpy(dtype=np.float64)
    if np.all(np.isfinite(coords)):
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        cn12 = np.sum((dist <= 12.0) & (dist > 1e-6), axis=1).astype(np.float64)

    # FreeSASA rSASA
    if freesasa is not None and pdb_path.is_file():
        try:
            freesasa.setVerbosity(freesasa.nowarnings)
            structure = freesasa.Structure(str(pdb_path))
            result = freesasa.calc(structure)
            areas = result.residueAreas()
            for idx, row in res_df.iterrows():
                ch = str(row["chain_id"])
                rnum = f"{int(row['pdb_resseq'])}{row['pdb_icode']}".strip()
                aa = str(row["wt_aa"])
                max_asa = TIEN2013_MAX_ASA.get(aa, np.nan)
                if ch in areas and rnum in areas[ch] and np.isfinite(max_asa) and max_asa > 0:
                    rsa[idx] = min(float(areas[ch][rnum].total) / max_asa, 1.5)
        except Exception:
            pass
    return rsa, cn12


def one_way_icc_k(mat: np.ndarray) -> float:
    """
    One-way random-effects ICC(1, k) for an (n_residues, k_replicates) matrix,
    matching v5.0.5 Methods verbatim (negative values not truncated).
    """
    valid = np.all(np.isfinite(mat), axis=1)
    X = mat[valid]
    n, k = X.shape
    if n < 3 or k < 2:
        return np.nan
    grand_mean = float(np.mean(X))
    row_means = np.mean(X, axis=1)
    ms_b = float(k * np.sum((row_means - grand_mean) ** 2) / (n - 1))
    ms_w = float(np.sum((X - row_means[:, None]) ** 2) / (n * (k - 1)))
    if ms_b <= 1e-15:
        return np.nan
    return float((ms_b - ms_w) / ms_b)


def within_domain_rank_midpoint(values: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Exact v5.0.5 0.5-offset percentile rank."""
    arr = np.asarray(values, dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    mask = np.isfinite(arr)
    n = int(mask.sum())
    if n == 0:
        return out
    order = np.argsort(sign * arr[mask], kind="mergesort")
    # Average ranks for ties
    vals = sign * arr[mask]
    ranks = np.empty(n, dtype=float)
    sorted_v = vals[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    out[mask] = (ranks - 0.5) / float(n)
    return out


# ----------------------------------------------------------------------
# 2. HTTP Streaming Download & RCSB/CATH Fallback
# ----------------------------------------------------------------------

def download_file_streaming(
    url: str,
    dest: Path,
    timeout: float = 90.0,
    retries: int = 3,
    headers: Optional[Dict[str, str]] = None,
) -> int:
    """Stream download URL to dest with exponential-backoff retries; returns bytes written."""
    req_headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token and "huggingface.co" in url:
        req_headers["Authorization"] = f"Bearer {token}"
    if headers:
        req_headers.update(headers)

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as fh:
                total = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    total += len(chunk)
            if total > 0:
                return total
        except Exception as exc:
            last_err = exc
            dest.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(2.0 ** attempt, 10.0))
    raise RuntimeError(f"Download failed after {retries} attempts for {url}: {last_err}")


def fetch_cath_domain_pdb_fallback(domain_id: str, pdb_out: Path) -> Tuple[bool, str]:
    """
    Fallback when HF HDF5 is unavailable or --pdb-only is requested:
    Query CATH v4.2.0 API for domain segment boundaries, fetch RCSB PDB,
    and slice the exact chain/residue intervals into `pdb_out`.
    """
    pdb_id = domain_id[:4].upper()
    chain_id = domain_id[4:5]
    segments: List[Tuple[int, int]] = []

    try:
        req = urllib.request.Request(
            CATH_API_TMPL.format(domain=domain_id),
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        data = meta.get("data", meta)
        for seg in data.get("segments", []):
            start = int(seg["start"])
            stop = int(seg["stop"])
            segments.append((start, stop))
    except Exception:
        segments = []

    try:
        req = urllib.request.Request(
            RCSB_PDB_TMPL.format(pdb_id=pdb_id),
            headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw_pdb = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return False, f"rcsb_failed:{exc}"

    kept = []
    for line in raw_pdb.splitlines():
        if not line.startswith("ATOM"):
            continue
        ch = line[21:22].strip()
        if chain_id and ch != chain_id:
            continue
        try:
            rnum = int(line[22:26].strip())
        except ValueError:
            continue
        if segments and not any(lo <= rnum <= hi for lo, hi in segments):
            continue
        kept.append(line)

    if not kept:
        return False, "rcsb_empty_slice"

    pdb_out.parent.mkdir(parents=True, exist_ok=True)
    pdb_out.write_text("\n".join(kept) + "\nEND\n", encoding="utf-8")
    tag = "rcsb_cath_sliced" if segments else "rcsb_full_chain"
    return True, tag


# ----------------------------------------------------------------------
# 3. Core mdCATH HDF5 Feature & PDB Extractor
# ----------------------------------------------------------------------

def extract_from_mdcath_h5(
    h5_path: Path,
    domain_id: str,
    pdb_out_path: Path,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Extract PDB structure, 320 K 5-rep RMSF (in Angstrom), 320-379 K OLS slope,
    DSSP retention, and rSASA from a single-domain mdCATH HDF5 file.
    """
    if h5py is None:
        raise ImportError("h5py is required to extract mdCATH HDF5 files (`pip install h5py`).")

    with h5py.File(h5_path, "r") as f:
        root = f[domain_id] if domain_id in f else f[next(iter(f.keys()))]

        # 1. Extract pdbProteinAtoms -> PDB file
        if "pdbProteinAtoms" not in root:
            raise KeyError(f"{domain_id}: missing pdbProteinAtoms dataset")
        raw_pdb = root["pdbProteinAtoms"][()]
        if isinstance(raw_pdb, bytes):
            pdb_text = raw_pdb.decode("utf-8", errors="replace")
        elif isinstance(raw_pdb, np.ndarray):
            if raw_pdb.dtype.kind in ("S", "O", "U"):
                if raw_pdb.ndim == 0:
                    val = raw_pdb.item()
                    pdb_text = val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)
                else:
                    pdb_text = "\n".join(
                        x.decode("utf-8", errors="replace") if isinstance(x, bytes) else str(x)
                        for x in raw_pdb.tolist()
                    )
            else:
                pdb_text = bytes(raw_pdb.tobytes()).decode("utf-8", errors="replace")
        else:
            pdb_text = str(raw_pdb)

        pdb_out_path.parent.mkdir(parents=True, exist_ok=True)
        pdb_out_path.write_text(pdb_text, encoding="utf-8")
        res_df = parse_pdb_residues_from_text(pdb_text)
        n_res = len(res_df)
        if n_res == 0:
            raise ValueError(f"{domain_id}: parsed 0 CA residues from pdbProteinAtoms")

        # 2. Extract 320 K 5-replicate RMSF (mdCATH stores nm -> multiply by 10.0 for A)
        if "320" not in root:
            raise KeyError(f"{domain_id}: missing temperature group '320'")
        t320_grp = root["320"]
        rep_keys = sorted([k for k in t320_grp.keys() if k.isdigit()], key=lambda x: int(x))[:5]
        rmsf_320_mat = np.full((n_res, 5), np.nan, dtype=np.float64)
        for j, rk in enumerate(rep_keys):
            arr = np.asarray(t320_grp[rk]["rmsf"][:], dtype=np.float64) * 10.0
            m = min(len(arr), n_res)
            rmsf_320_mat[:m, j] = arr[:m]

        rmsf_mean_320 = np.nanmean(rmsf_320_mat, axis=1)
        rmsf_sd_320 = np.nanstd(rmsf_320_mat, axis=1, ddof=1)
        icc_320 = one_way_icc_k(rmsf_320_mat)

        # 3. Extract 320/348/379 K thermal slope if 348 & 379 exist
        slope_mean = np.full(n_res, np.nan, dtype=np.float64)
        slope_sd = np.full(n_res, np.nan, dtype=np.float64)
        sign_consistent = np.zeros(n_res, dtype=int)
        icc_slope = np.nan

        if all(t in root for t in ("320", "348", "379")):
            slopes_rep = np.full((n_res, 5), np.nan, dtype=np.float64)
            for j in range(5):
                rk = str(j)
                if all(rk in root[t] and "rmsf" in root[t][rk] for t in ("320", "348", "379")):
                    r320 = np.asarray(root["320"][rk]["rmsf"][:], dtype=np.float64) * 10.0
                    r348 = np.asarray(root["348"][rk]["rmsf"][:], dtype=np.float64) * 10.0
                    r379 = np.asarray(root["379"][rk]["rmsf"][:], dtype=np.float64) * 10.0
                    m = min(len(r320), len(r348), len(r379), n_res)
                    slopes_rep[:m, j] = (
                        OLS_WEIGHTS_3T[0] * r320[:m]
                        + OLS_WEIGHTS_3T[1] * r348[:m]
                        + OLS_WEIGHTS_3T[2] * r379[:m]
                    )
            slope_mean = np.nanmean(slopes_rep, axis=1)
            slope_sd = np.nanstd(slopes_rep, axis=1, ddof=1)
            all_pos = np.all(slopes_rep > 0, axis=1)
            all_neg = np.all(slopes_rep < 0, axis=1)
            sign_consistent = (all_pos | all_neg).astype(int)
            icc_slope = one_way_icc_k(slopes_rep)

        # 4. Optional DSSP native secondary-structure retention at 320 K
        dssp_ret = np.full(n_res, np.nan, dtype=np.float64)
        try:
            dssp_reps = []
            for rk in rep_keys:
                if "dssp" in t320_grp[rk]:
                    d_arr = np.asarray(t320_grp[rk]["dssp"][:])
                    if d_arr.ndim == 2 and d_arr.shape[1] >= n_res:
                        dssp_reps.append(d_arr[:, :n_res])
            if dssp_reps:
                # Frame-0 majority vote native state per residue
                f0 = np.stack([d[0] for d in dssp_reps], axis=0)
                ret_per_rep = []
                for d in dssp_reps:
                    # Compare each frame to its own frame-0 (or majority frame-0)
                    native = f0[0]
                    ret_per_rep.append(np.mean(d == native[None, :], axis=0))
                dssp_ret = np.mean(np.stack(ret_per_rep, axis=0), axis=0)
        except Exception:
            pass

    # 5. Compute rSASA & CN12 from extracted PDB
    rsa, cn12 = compute_rsasa_and_cn12(pdb_out_path, res_df)

    feat_df = pd.DataFrame({
        "md_entry_id": domain_id,
        "protein_id": domain_id,
        "md_res_idx": res_df["md_res_idx"].to_numpy(dtype=int),
        "chain_id": res_df["chain_id"].astype(str),
        "pdb_resseq": res_df["pdb_resseq"].to_numpy(dtype=int),
        "wt_aa": res_df["wt_aa"].astype(str),
        "rmsf_320k_r0": rmsf_320_mat[:, 0],
        "rmsf_320k_r1": rmsf_320_mat[:, 1],
        "rmsf_320k_r2": rmsf_320_mat[:, 2],
        "rmsf_320k_r3": rmsf_320_mat[:, 3],
        "rmsf_320k_r4": rmsf_320_mat[:, 4],
        "rmsf_mdcath_320k_nvt": rmsf_mean_320,
        "rmsf_sd_320k": rmsf_sd_320,
        "slope_mdcath_320_379": slope_mean,
        "slope_sd_320_379": slope_sd,
        "sign_consistent_320_379": sign_consistent,
        "dssp_native_retention_320k": dssp_ret,
        "rsa": rsa,
        "rSASA": rsa,
        "cn12_ca": cn12,
        "is_buried_core": (rsa < 0.20).astype(float) if np.any(np.isfinite(rsa)) else np.nan,
        "rank_rmsf_mdcath_320k_nvt": within_domain_rank_midpoint(rmsf_mean_320, sign=-1.0),
        "rank_slope_mdcath_320_379": within_domain_rank_midpoint(slope_mean, sign=-1.0),
        "rank_rsa": within_domain_rank_midpoint(rsa, sign=-1.0),
    })

    summary = {
        "md_entry_id": domain_id,
        "n_residues": n_res,
        "n_replicates_320k": len(rep_keys),
        "icc_1_5_320k": icc_320,
        "icc_1_5_slope_320_379": icc_slope,
        "median_rmsf_320k_A": float(np.nanmedian(rmsf_mean_320)),
        "rsa_coverage": float(np.mean(np.isfinite(rsa))),
        "source": "hf_mdcath_h5",
    }
    return feat_df, summary


# ----------------------------------------------------------------------
# 4. Local Inventory Scanner & Target Selection
# ----------------------------------------------------------------------

def scan_existing_pdbs(pdb_dirs: Sequence[Path]) -> Dict[str, Path]:
    """Scan comma-separated local directories for existing `<domain>.pdb` files."""
    found: Dict[str, Path] = {}
    for d in pdb_dirs:
        if not d.is_dir():
            continue
        for p in d.glob("*.pdb"):
            if p.stat().st_size > 200:
                found.setdefault(p.stem, p)
    return found


def scan_existing_feature_domains(feat_path: Optional[Path]) -> Set[str]:
    """Read domain IDs already present in an existing mdCATH feature parquet/TSV."""
    if feat_path is None or not feat_path.is_file():
        return set()
    try:
        if feat_path.suffix == ".parquet":
            df = pd.read_parquet(feat_path)
        else:
            df = pd.read_csv(feat_path, sep="\t")
        for col in ("md_entry_id", "domain_id", "protein_id"):
            if col in df.columns:
                return set(df[col].dropna().astype(str).unique())
    except Exception:
        pass
    return set()


def select_target_domains(
    manifest_path: Path,
    exp_summary_path: Optional[Path],
    only_labeled: bool,
    include_cross_ff: bool,
) -> Tuple[List[str], Dict[str, Dict]]:
    """Select ordered target mdCATH domain IDs from `v6_cohort_manifest.tsv`."""
    man = pd.read_csv(manifest_path, sep="\t")
    md = man[man["md_atlas"].astype(str).str.lower() == "mdcath"].copy()

    passed_exp_ids: Set[str] = set()
    if exp_summary_path is not None and exp_summary_path.is_file():
        ep = pd.read_csv(exp_summary_path, sep="\t")
        passed_exp_ids = set(ep.loc[ep["status"] == "PASSED", "exp_entry_id"].dropna().astype(str))

    md["has_passed_label"] = md["exp_entry_id"].astype(str).isin(passed_exp_ids)
    md["is_cff_bool"] = md["is_cross_ff"].astype(str).str.lower().isin(("true", "1"))

    meta_by_dom: Dict[str, Dict] = {}
    for dom, g in md.groupby("md_entry_id", sort=True):
        meta_by_dom[str(dom)] = {
            "md_entry_id": str(dom),
            "md_pdb_id": str(g["md_pdb_id"].iloc[0]),
            "md_chain_id": str(g["md_chain_id"].iloc[0]),
            "has_passed_label": bool(g["has_passed_label"].any()),
            "is_cross_ff": bool(g["is_cff_bool"].any()),
            "v6_tiers": sorted(g["v6_tier"].dropna().astype(str).unique().tolist()),
            "exp_datasets": sorted(g["exp_dataset"].dropna().astype(str).unique().tolist()),
        }

    targets = []
    for dom, info in sorted(meta_by_dom.items()):
        if not only_labeled:
            targets.append(dom)
        else:
            if info["has_passed_label"] or (include_cross_ff and info["is_cross_ff"]):
                targets.append(dom)
    return targets, meta_by_dom


# ----------------------------------------------------------------------
# 5. Per-Domain Worker with Resume Cache & Guaranteed HDF5 Cleanup
# ----------------------------------------------------------------------

def process_single_domain(
    domain_id: str,
    pdb_out_dir: Path,
    cache_dir: Path,
    tmp_dir: Path,
    existing_pdbs: Dict[str, Path],
    need_features: bool,
    pdb_only: bool,
    allow_rcsb_fallback: bool,
    timeout: float,
) -> Dict:
    """Download, extract, cache, and immediately purge temporary HDF5 for one domain."""
    cache_pq = cache_dir / f"{domain_id}.parquet"
    cache_meta = cache_dir / f"{domain_id}.json"
    pdb_dest = pdb_out_dir / f"{domain_id}.pdb"

    # Resume check: if both feature cache (when needed) and PDB already exist, skip
    if pdb_dest.is_file() and pdb_dest.stat().st_size > 200:
        if (not need_features) or (cache_pq.is_file() and cache_meta.is_file()):
            return {
                "domain_id": domain_id,
                "status": "SKIPPED_CACHED",
                "h5_bytes_downloaded": 0,
                "h5_deleted": True,
                "pdb_path": str(pdb_dest),
            }

    # If existing PDB is elsewhere, copy it into canonical pdb_out_dir
    if (not pdb_dest.is_file()) and (domain_id in existing_pdbs):
        pdb_out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(existing_pdbs[domain_id], pdb_dest)
        if pdb_only or not need_features:
            return {
                "domain_id": domain_id,
                "status": "COPIED_LOCAL_PDB",
                "h5_bytes_downloaded": 0,
                "h5_deleted": True,
                "pdb_path": str(pdb_dest),
            }

    # PDB-only mode: use RCSB/CATH directly
    if pdb_only:
        ok, tag = fetch_cath_domain_pdb_fallback(domain_id, pdb_dest)
        return {
            "domain_id": domain_id,
            "status": f"OK_{tag}" if ok else f"FAILED_{tag}",
            "h5_bytes_downloaded": 0,
            "h5_deleted": True,
            "pdb_path": str(pdb_dest) if ok else "",
        }

    # Primary channel: stream official HF mdCATH HDF5 -> extract -> delete immediately
    tmp_h5 = tmp_dir / f"mdcath_dataset_{domain_id}.h5"
    url = HF_MDCATH_URL_TMPL.format(domain=domain_id)
    h5_bytes = 0
    h5_deleted = False
    try:
        h5_bytes = download_file_streaming(url, tmp_h5, timeout=timeout, retries=3)
        feat_df, summary = extract_from_mdcath_h5(tmp_h5, domain_id, pdb_dest)
        cache_dir.mkdir(parents=True, exist_ok=True)
        feat_df.to_parquet(cache_pq, index=False)
        cache_meta.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return {
            "domain_id": domain_id,
            "status": "OK_HF_H5",
            "h5_bytes_downloaded": h5_bytes,
            "h5_deleted": True,
            "pdb_path": str(pdb_dest),
            "n_residues": summary["n_residues"],
            "icc_1_5_320k": summary["icc_1_5_320k"],
        }
    except Exception as exc:
        if allow_rcsb_fallback:
            ok, tag = fetch_cath_domain_pdb_fallback(domain_id, pdb_dest)
            if ok:
                return {
                    "domain_id": domain_id,
                    "status": f"FALLBACK_PDB_ONLY_{tag}",
                    "error": str(exc),
                    "h5_bytes_downloaded": h5_bytes,
                    "h5_deleted": True,
                    "pdb_path": str(pdb_dest),
                }
        return {
            "domain_id": domain_id,
            "status": "FAILED",
            "error": str(exc),
            "h5_bytes_downloaded": h5_bytes,
            "h5_deleted": True,
            "pdb_path": "",
        }
    finally:
        # Strict disk-hygiene guarantee: NEVER leave large .h5 files behind
        if tmp_h5.exists():
            tmp_h5.unlink(missing_ok=True)
        h5_deleted = not tmp_h5.exists()
        if not h5_deleted:
            print(f"[ERROR] Failed to delete temporary file {tmp_h5}", file=sys.stderr)


# ----------------------------------------------------------------------
# 6. Built-in Offline Self-Test (--self-test)
# ----------------------------------------------------------------------

def run_self_test(out_dir: Path) -> int:
    """Create a synthetic mdCATH HDF5 domain, test extraction, parquet output, and cleanup."""
    if h5py is None:
        print("[FAIL] h5py not installed; cannot run HDF5 self-test.", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_h5 = out_dir / "mdcath_dataset_1tstA00.h5"
    pdb_out = out_dir / "structures" / "mdcath" / "1tstA00.pdb"

    # Minimal 10-residue synthetic PDB
    pdb_lines = []
    aas = ["ALA", "VAL", "LEU", "ILE", "PHE", "GLY", "SER", "THR", "ASP", "LYS"]
    for i, aa in enumerate(aas, 1):
        x, y, z = float(i * 3.8), float((i % 3) * 2.1), float((i % 2) * 1.7)
        pdb_lines.append(
            f"ATOM  {i:5d}  CA  {aa} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        )
    pdb_bytes = ("\n".join(pdb_lines) + "\nEND\n").encode("utf-8")

    rng = np.random.default_rng(20261219)
    base = np.linspace(0.05, 0.25, len(aas))  # nm -> 0.5..2.5 A
    with h5py.File(tmp_h5, "w") as f:
        g = f.create_group("1tstA00")
        g.create_dataset("pdbProteinAtoms", data=np.bytes_(pdb_bytes))
        for t_idx, temp in enumerate(["320", "348", "379"]):
            tg = g.create_group(temp)
            for rep in range(5):
                rg = tg.create_group(str(rep))
                rmsf_nm = base * (1.0 + 0.15 * t_idx) + rng.normal(0, 0.005, size=len(aas))
                rg.create_dataset("rmsf", data=np.clip(rmsf_nm, 0.01, None))

    try:
        feat_df, summary = extract_from_mdcath_h5(tmp_h5, "1tstA00", pdb_out)
        assert len(feat_df) == 10, f"Expected 10 rows, got {len(feat_df)}"
        assert feat_df["rmsf_mdcath_320k_nvt"].notna().all()
        assert feat_df["slope_mdcath_320_379"].notna().all()
        assert summary["icc_1_5_320k"] > 0.90
        assert pdb_out.is_file() and pdb_out.stat().st_size > 200
        pq_path = out_dir / "mdcath_features_v6.parquet"
        feat_df.to_parquet(pq_path, index=False)
        reloaded = pd.read_parquet(pq_path)
        assert len(reloaded) == 10
    finally:
        tmp_h5.unlink(missing_ok=True)

    receipt = {
        "self_test": True,
        "temp_h5_deleted": not tmp_h5.exists(),
        "n_residues": len(feat_df),
        "icc_1_5_320k": round(float(summary["icc_1_5_320k"]), 4),
        "parquet_path": str(out_dir / "mdcath_features_v6.parquet"),
        "status": "PASS",
    }
    print(json.dumps(receipt, indent=2))
    return 0


# ----------------------------------------------------------------------
# 7. CLI Entry Point
# ----------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="v6.0 mdCATH Missing-Domain Recovery & Feature Extractor")
    ap.add_argument("--manifest", type=Path, default=Path("data/v6/v6_cohort_manifest.tsv"))
    ap.add_argument("--exp-summary", type=Path, default=Path("data/v6/exp_protein_summary_v6.tsv"))
    ap.add_argument("--existing-pdb-dirs", type=str, default="data/v6/structures/mdcath",
                    help="Comma-separated local directories to scan for existing mdCATH PDBs")
    ap.add_argument("--existing-features", type=Path, default=None,
                    help="Optional existing mdCATH feature parquet/tsv to merge & skip already-extracted domains")
    ap.add_argument("--pdb-out-dir", type=Path, default=Path("data/v6/structures/mdcath"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/v6"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--only-labeled", action="store_true", default=True,
                      help="Recover only domains with PASSED experimental labels (default)")
    mode.add_argument("--all-cohort", action="store_true",
                      help="Recover all 298 mdCATH domains in v6_cohort_manifest.tsv")
    ap.add_argument("--include-cross-ff", action="store_true", default=True,
                    help="In --only-labeled mode, also include all 27 cross-force-field mdCATH domains")
    ap.add_argument("--no-cross-ff", dest="include_cross_ff", action="store_false")
    ap.add_argument("--pdb-only", action="store_true",
                    help="Skip HDF5 RMSF extraction and fetch domain PDBs only via RCSB/CATH")
    ap.add_argument("--no-rcsb-fallback", dest="allow_rcsb_fallback", action="store_false", default=True)
    ap.add_argument("--workers", type=int, default=4, help="Concurrent download threads (hard-capped at 4)")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout (seconds)")
    ap.add_argument("--dry-run", action="store_true", help="Print missing-domain inventory without downloading")
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic HDF5 extraction & cleanup test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.out_dir)

    only_labeled = not args.all_cohort
    workers = max(1, min(int(args.workers), MAX_WORKERS_HARD_CAP))

    targets, meta_by_dom = select_target_domains(
        args.manifest,
        args.exp_summary if args.exp_summary.is_file() else None,
        only_labeled=only_labeled,
        include_cross_ff=args.include_cross_ff,
    )

    pdb_dirs = [Path(p.strip()) for p in args.existing_pdb_dirs.split(",") if p.strip()]
    existing_pdbs = scan_existing_pdbs(pdb_dirs)
    existing_feat_doms = scan_existing_feature_domains(args.existing_features)

    cache_dir = args.out_dir / "mdcath_cache"
    cached_feat_doms = {p.stem for p in cache_dir.glob("*.parquet")} if cache_dir.is_dir() else set()
    have_feat = existing_feat_doms | cached_feat_doms

    missing_pdb = [d for d in targets if d not in existing_pdbs]
    missing_feat = [d for d in targets if d not in have_feat]
    to_fetch = sorted(set(missing_pdb) | (set() if args.pdb_only else set(missing_feat)))

    print(
        f"[183e] Mode={'all-cohort' if args.all_cohort else 'only-labeled'} "
        f"(include_cross_ff={args.include_cross_ff}) | targets={len(targets)} | "
        f"have_pdb={len(targets)-len(missing_pdb)} | have_feat={len(targets)-len(missing_feat)} | "
        f"to_process={len(to_fetch)} | workers={workers}"
    )

    if args.dry_run:
        dry_report = {
            "mode": "all-cohort" if args.all_cohort else "only-labeled",
            "n_targets": len(targets),
            "n_missing_pdb": len(missing_pdb),
            "n_missing_feat": len(missing_feat),
            "n_to_process": len(to_fetch),
            "sample_to_process": to_fetch[:20],
        }
        print(json.dumps(dry_report, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.pdb_out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict] = []
    lock = threading.Lock()
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="mdcath_183e_tmp_") as tmp_root:
        tmp_dir = Path(tmp_root)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {
                ex.submit(
                    process_single_domain,
                    dom,
                    args.pdb_out_dir,
                    cache_dir,
                    tmp_dir,
                    existing_pdbs,
                    need_features=(dom not in have_feat and not args.pdb_only),
                    pdb_only=args.pdb_only,
                    allow_rcsb_fallback=args.allow_rcsb_fallback,
                    timeout=args.timeout,
                ): dom
                for dom in to_fetch
            }
            done_cnt = 0
            for fut in concurrent.futures.as_completed(fut_map):
                res = fut.result()
                with lock:
                    results.append(res)
                    done_cnt += 1
                    if done_cnt % 10 == 0 or done_cnt == len(to_fetch):
                        print(f"[183e] Progress: {done_cnt}/{len(to_fetch)} | last={res['domain_id']} ({res['status']})")

        leftover_h5 = list(tmp_dir.glob("*.h5"))

    # Merge existing feature table + all per-domain cached parquets -> mdcath_features_v6.parquet
    dfs: List[pd.DataFrame] = []
    if args.existing_features and args.existing_features.is_file():
        prev = (
            pd.read_parquet(args.existing_features)
            if args.existing_features.suffix == ".parquet"
            else pd.read_csv(args.existing_features, sep="\t")
        )
        dfs.append(prev)
    for pq in sorted(cache_dir.glob("*.parquet")):
        dfs.append(pd.read_parquet(pq))

    out_pq = args.out_dir / "mdcath_features_v6.parquet"
    out_tsv = args.out_dir / "mdcath_features_v6.tsv"
    n_feat_rows = 0
    n_feat_doms = 0
    if dfs:
        merged = pd.concat(dfs, ignore_index=True)
        if {"md_entry_id", "md_res_idx"}.issubset(merged.columns):
            merged = merged.drop_duplicates(subset=["md_entry_id", "md_res_idx"], keep="last")
        merged.to_parquet(out_pq, index=False)
        merged.to_csv(out_tsv, sep="\t", index=False)
        n_feat_rows = len(merged)
        n_feat_doms = int(merged["md_entry_id"].nunique())

    # Write domain ICC summary table
    meta_rows = []
    for jf in sorted(cache_dir.glob("*.json")):
        try:
            meta_rows.append(json.loads(jf.read_text(encoding="utf-8")))
        except Exception:
            pass
    if meta_rows:
        pd.DataFrame(meta_rows).to_csv(args.out_dir / "mdcath_domain_icc_v6.tsv", sep="\t", index=False)

    # Write 185-compatible structures manifest for all target mdCATH domains
    struct_rows = []
    for dom in targets:
        pdb_p = args.pdb_out_dir / f"{dom}.pdb"
        info = meta_by_dom[dom]
        struct_rows.append({
            "protein_id": dom,
            "md_entry_id": dom,
            "pdb_path": str(pdb_p) if pdb_p.is_file() else "",
            "chain_id": info["md_chain_id"],
            "has_pdb": pdb_p.is_file() and pdb_p.stat().st_size > 200,
            "has_passed_label": info["has_passed_label"],
            "is_cross_ff": info["is_cross_ff"],
        })
    pd.DataFrame(struct_rows).to_csv(args.out_dir / "mdcath_structures_manifest.tsv", sep="\t", index=False)

    # Disk cleanup receipt (matching Gate-07 hygiene convention)
    disk_free_gb = round(shutil.disk_usage(args.out_dir).free / (1024 ** 3), 2)
    failed = [r["domain_id"] for r in results if str(r.get("status", "")).startswith("FAILED")]
    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "all-cohort" if args.all_cohort else "only-labeled",
        "include_cross_ff": args.include_cross_ff,
        "workers": workers,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_targets": len(targets),
        "n_processed": len(results),
        "n_failed": len(failed),
        "failed_domains": failed,
        "total_h5_mb_streamed": round(sum(r.get("h5_bytes_downloaded", 0) for r in results) / (1024 ** 2), 2),
        "all_temp_h5_deleted": len(leftover_h5) == 0,
        "leftover_h5_files": [str(p) for p in leftover_h5],
        "disk_free_gb_after": disk_free_gb,
        "output_parquet": str(out_pq),
        "output_feature_rows": n_feat_rows,
        "output_feature_domains": n_feat_doms,
    }
    receipt_path = args.out_dir / "mdcath_cleanup_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())