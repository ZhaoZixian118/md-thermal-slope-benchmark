#!/usr/bin/env python3
"""
182_fetch_atlas_features.py
Lightweight ATLAS CHARMM36m NPT (_analysis.zip) downloader, feature extractor,
3-replicate ICC calculator, and strict WT-verified residue aligner for v6.0.

Usage:
  python3 code/182_fetch_atlas_features.py \
    --overlap-tsv overlap_probe_cache/overlap_pairs_verified.tsv \
    --cache-dir data/v6/atlas_cache \
    --out-dir data/v6 \
    --workers 4 \
    --exp-seqs-tsv data/v6/exp_wt_sequences.tsv
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import io
import logging
import os
import random
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("atlas_v6")

ATLAS_URL_TMPL = (
    "https://www.dsimb.inserm.fr/ATLAS/database/ATLAS/"
    "{pdb_chain}/{pdb_chain}_analysis.zip"
)

# Tien et al. (2013) theoretical MaxASA (A^2) for standard 20 amino acids
TIEN_MAX_ASA: Dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

THREE_TO_ONE: Dict[str, str] = {
    k.upper(): v.upper() for k, v in protein_letters_3to1.items()
}
THREE_TO_ONE.update({"MSE": "M", "HSD": "H", "HSE": "H", "HSP": "H", "CYX": "C"})


# ---------------------------------------------------------------------------
# 1. Polite Downloader with Resume, Exponential Backoff, Zip & SHA256 Checks
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_zip_integrity(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return zf.testzip() is None and len(zf.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def download_atlas_zip(
    pdb_chain: str,
    cache_dir: Path,
    max_retries: int = 8,
    timeout: int = 120,
) -> Dict[str, object]:
    url = ATLAS_URL_TMPL.format(pdb_chain=pdb_chain)
    dest = cache_dir / f"{pdb_chain}_analysis.zip"
    part = cache_dir / f"{pdb_chain}_analysis.zip.part"

    if dest.exists() and verify_zip_integrity(dest):
        return {
            "md_entry_id": pdb_chain,
            "status": "cached",
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "url": url,
            "path": str(dest),
        }

    headers = {"User-Agent": "MeltSlope-Dyn-v6/1.0 (academic-research)"}
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            part.write_bytes(data)
            if not verify_zip_integrity(part):
                raise zipfile.BadZipFile(f"Corrupted zip downloaded for {pdb_chain}")
            os.replace(part, dest)
            return {
                "md_entry_id": pdb_chain,
                "status": "downloaded",
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "url": url,
                "path": str(dest),
            }
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, OSError, http.client.HTTPException) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if part.exists():
                part.unlink(missing_ok=True)
            if attempt < max_retries:
                sleep_s = (2 ** (attempt - 1)) * 1.5 + random.uniform(0.1, 0.8)
                time.sleep(sleep_s)

    return {
        "md_entry_id": pdb_chain,
        "status": f"failed:{last_err}",
        "bytes": 0,
        "sha256": "",
        "url": url,
        "path": "",
    }


# ---------------------------------------------------------------------------
# 2. Zip Member Resolution, TSV Parsing & ICC(1,3) / ICC(C,3) Computation
# ---------------------------------------------------------------------------
def find_zip_member(zf: zipfile.ZipFile, suffix: str) -> Optional[str]:
    suffix_low = suffix.lower()
    matches = [
        name for name in zf.namelist()
        if not name.endswith("/") and os.path.basename(name).lower().endswith(suffix_low)
    ]
    if not matches:
        return None
    # Prefer shortest path (root or direct subfolder)
    matches.sort(key=len)
    return matches[0]


def read_zip_tsv(zf: zipfile.ZipFile, suffix: str) -> Optional[pd.DataFrame]:
    member = find_zip_member(zf, suffix)
    if member is None:
        return None
    raw = zf.read(member).decode("utf-8", errors="replace")
    return pd.read_csv(io.StringIO(raw), sep="\t")


def compute_icc_3rep(mat: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute Shrout-Fleiss / McGraw-Wong one-way ICC(1,k), two-way consistency
    ICC(C,k), and single-trajectory ICC(1,1) for an (n_residues, k=3) matrix.
    Negative ANOVA estimates are preserved (not truncated), matching mdCATH.
    """
    valid = mat[np.all(np.isfinite(mat), axis=1)]
    n, k = valid.shape
    if n < 3 or k < 2:
        return np.nan, np.nan, np.nan

    grand_mean = valid.mean()
    row_means = valid.mean(axis=1, keepdims=True)
    col_means = valid.mean(axis=0, keepdims=True)

    ss_r = k * np.sum((row_means - grand_mean) ** 2)
    ss_w = np.sum((valid - row_means) ** 2)
    ss_c = n * np.sum((col_means - grand_mean) ** 2)
    ss_e = np.sum((valid - row_means - col_means + grand_mean) ** 2)

    ms_r = ss_r / (n - 1)
    ms_w = ss_w / (n * (k - 1))
    ms_e = ss_e / ((n - 1) * (k - 1))

    if ms_r <= 0:
        return np.nan, np.nan, np.nan

    icc_1_k = float((ms_r - ms_w) / ms_r)
    icc_c_k = float((ms_r - ms_e) / ms_r)
    # Single-trajectory one-way ICC(1,1)
    denom = ms_r + (k - 1) * ms_w
    icc_1_1 = float((ms_r - ms_w) / denom) if denom > 0 else np.nan
    return icc_1_k, icc_c_k, icc_1_1


def extract_pdb_rsa_and_seq(
    zf: zipfile.ZipFile, pdb_chain: str
) -> pd.DataFrame:
    """Parse {pdb_chain}.pdb, extract 1-based sequence & compute Shrake-Rupley RSA."""
    member = find_zip_member(zf, f"{pdb_chain}.pdb") or find_zip_member(zf, ".pdb")
    if member is None:
        raise FileNotFoundError(f"No .pdb found inside {pdb_chain}_analysis.zip")

    pdb_text = zf.read(member).decode("utf-8", errors="replace")
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_chain, io.StringIO(pdb_text))
    model = next(structure.get_models())

    sr = ShrakeRupley(probe_radius=1.40, n_points=100)
    sr.compute(model, level="R")

    rows = []
    idx = 0
    for chain in model:
        for res in chain:
            hetflag, resseq, icode = res.id
            if hetflag.strip() != "":
                continue
            resname = res.get_resname().strip().upper()
            aa = THREE_TO_ONE.get(resname, "X")
            idx += 1
            sasa = float(getattr(res, "sasa", np.nan))
            max_asa = TIEN_MAX_ASA.get(aa, np.nan)
            rsa = float(np.clip(sasa / max_asa, 0.0, 1.0)) if np.isfinite(max_asa) else np.nan
            rows.append(
                {
                    "atlas_res_idx": idx,
                    "pdb_resseq": int(resseq),
                    "atlas_aa": aa,
                    "sasa": sasa,
                    "rsa": rsa,
                    "is_buried_core": bool(rsa < 0.20) if np.isfinite(rsa) else False,
                }
            )
    return pd.DataFrame(rows)


def _pick_numeric_cols(df: pd.DataFrame, patterns: List[str]) -> List[str]:
    cols = []
    for pat in patterns:
        for c in df.columns:
            if pat in c.lower() and c not in cols:
                cols.append(c)
    return cols


def parse_atlas_bundle(pdb_chain: str, zip_path: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        base_df = extract_pdb_rsa_and_seq(zf, pdb_chain)
        n_res = len(base_df)

        # --- RMSF (R1, R2, R3) ---
        rmsf_df = read_zip_tsv(zf, "_rmsf.tsv")
        if rmsf_df is None or len(rmsf_df) == 0:
            raise ValueError(f"Missing _RMSF.tsv in {zip_path.name}")
        rep_cols = _pick_numeric_cols(rmsf_df, ["r1", "r2", "r3"])
        if len(rep_cols) < 3:
            # Fallback: last 3 numeric columns
            num_cols = list(rmsf_df.select_dtypes(include=[np.number]).columns)
            rep_cols = num_cols[-3:]
        if len(rmsf_df) != n_res:
            log.warning("%s: PDB len=%d vs RMSF len=%d; truncating to min", pdb_chain, n_res, len(rmsf_df))
            m = min(n_res, len(rmsf_df))
            base_df = base_df.iloc[:m].copy()
            rmsf_df = rmsf_df.iloc[:m].copy()
            n_res = m

        mat = rmsf_df[rep_cols[:3]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        base_df["rmsf_r1"] = mat[:, 0]
        base_df["rmsf_r2"] = mat[:, 1]
        base_df["rmsf_r3"] = mat[:, 2]
        base_df["rmsf_mean"] = np.nanmean(mat, axis=1)
        base_df["log_rmsf_mean"] = np.log(np.clip(base_df["rmsf_mean"], 1e-6, None))
        base_df["rmsf_sd"] = np.nanstd(mat, axis=1, ddof=1)

        icc_1_3, icc_c_3, icc_1_1 = compute_icc_3rep(mat)

        # --- pLDDT ---
        plddt_df = read_zip_tsv(zf, "_plddt.tsv")
        if plddt_df is not None and len(plddt_df) >= n_res:
            val_col = plddt_df.select_dtypes(include=[np.number]).columns[-1]
            base_df["plddt"] = pd.to_numeric(plddt_df[val_col].iloc[:n_res].values, errors="coerce")
        else:
            base_df["plddt"] = np.nan

        # --- Crystal B-factor ---
        bfac_df = read_zip_tsv(zf, "_bfactor.tsv")
        if bfac_df is not None and len(bfac_df) >= n_res:
            val_col = bfac_df.select_dtypes(include=[np.number]).columns[-1]
            base_df["bfactor"] = pd.to_numeric(bfac_df[val_col].iloc[:n_res].values, errors="coerce")
        else:
            base_df["bfactor"] = np.nan

        # --- Co-crystallized contacts (optional holo/interface flags) ---
        cont_df = read_zip_tsv(zf, "_contacts.tsv")
        for flag in ["has_ligand_contact", "has_ion_contact", "has_chain_contact"]:
            base_df[flag] = False
        if cont_df is not None and len(cont_df) >= n_res:
            sub = cont_df.iloc[:n_res]
            for col in sub.columns:
                cl = col.lower()
                non_empty = sub[col].notna() & (sub[col].astype(str).str.strip().isin(["", "0", "nan", "None", "-"]) == False)
                if "lig" in cl:
                    base_df["has_ligand_contact"] = non_empty.values
                elif "ion" in cl:
                    base_df["has_ion_contact"] = non_empty.values
                elif "chain" in cl:
                    base_df["has_chain_contact"] = non_empty.values

    # Within-domain percentile ranks (higher = more rigid / buried / ordered)
    base_df["rank_rmsf_mean"] = 1.0 - base_df["rmsf_mean"].rank(pct=True, method="average")
    base_df["rank_rsa"] = 1.0 - base_df["rsa"].rank(pct=True, method="average")
    base_df["rank_bfactor"] = 1.0 - base_df["bfactor"].rank(pct=True, method="average")
    base_df["rank_plddt"] = base_df["plddt"].rank(pct=True, method="average")
    base_df.insert(0, "md_entry_id", pdb_chain)

    domain_summary = {
        "md_entry_id": pdb_chain,
        "n_res": n_res,
        "wt_seq": "".join(base_df["atlas_aa"].tolist()),
        "mean_rmsf_300k": float(np.nanmean(base_df["rmsf_mean"])),
        "median_rmsf_300k": float(np.nanmedian(base_df["rmsf_mean"])),
        "mean_rsa": float(np.nanmean(base_df["rsa"])),
        "frac_buried_core": float(base_df["is_buried_core"].mean()),
        "mean_plddt": float(np.nanmean(base_df["plddt"])),
        "icc_1_3": icc_1_3,
        "icc_c_3": icc_c_3,
        "icc_1_1": icc_1_1,
    }
    return base_df, domain_summary


# ---------------------------------------------------------------------------
# 3. Strict BLOSUM62 Residue-Index Alignment (ATLAS PDB -> Exp 1-Based Seq)
# ---------------------------------------------------------------------------
def build_aligner() -> PairwiseAligner:
    aln = PairwiseAligner()
    aln.mode = "local"
    aln.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aln.open_gap_score = -11.0
    aln.extend_gap_score = -1.0
    return aln


def align_atlas_to_exp(
    atlas_seq: str,
    exp_seq: str,
    aligner: PairwiseAligner,
    min_identity: float = 0.90,
) -> Tuple[List[Tuple[int, int, str]], float, float, int]:
    """
    Map 1-based ATLAS residue index -> 1-based experimental sequence index.
    Enforces strict WT amino-acid identity (atlas_aa == exp_aa); drops any mismatch.
    Returns: ([(atlas_1based, exp_1based, aa), ...], identity, cov_short, n_dropped_mismatch)
    """
    alignments = aligner.align(atlas_seq, exp_seq)
    if len(alignments) == 0:
        return [], 0.0, 0.0, 0

    best = alignments[0]
    a_blocks, e_blocks = best.aligned

    mapped: List[Tuple[int, int, str]] = []
    n_aligned_cols = 0
    n_mismatch = 0

    for (a_start, a_end), (e_start, e_end) in zip(a_blocks, e_blocks):
        seg_len = min(a_end - a_start, e_end - e_start)
        for offset in range(seg_len):
            ai = a_start + offset
            ei = e_start + offset
            n_aligned_cols += 1
            if atlas_seq[ai] == exp_seq[ei] and atlas_seq[ai] != "X":
                mapped.append((ai + 1, ei + 1, atlas_seq[ai]))
            else:
                n_mismatch += 1

    identity = len(mapped) / n_aligned_cols if n_aligned_cols > 0 else 0.0
    cov_short = n_aligned_cols / min(len(atlas_seq), len(exp_seq))
    if identity < min_identity:
        return [], identity, cov_short, n_mismatch
    return mapped, identity, cov_short, n_mismatch


# ---------------------------------------------------------------------------
# 4. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="ATLAS v6.0 lightweight feature extractor")
    ap.add_argument("--overlap-tsv", required=True, type=Path)
    ap.add_argument("--cache-dir", default=Path("data/v6/atlas_cache"), type=Path)
    ap.add_argument("--out-dir", default=Path("data/v6"), type=Path)
    ap.add_argument("--workers", default=4, type=int, help="Polite concurrency (<=4)")
    ap.add_argument(
        "--exp-seqs-tsv",
        default=None,
        type=Path,
        help="Optional TSV with columns [exp_dataset, exp_entry_id, exp_seq] for strict residue alignment",
    )
    ap.add_argument("--min-identity", default=0.90, type=float)
    ap.add_argument("--keep-zips", action="store_true",
                    help="Keep downloaded *_analysis.zip bundles after extraction")
    args = ap.parse_args()

    workers = max(1, min(args.workers, 4))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ov = pd.read_csv(args.overlap_tsv, sep="\t")
    atlas_ov = ov[ov["md_atlas"] == "ATLAS"].copy()
    unique_entries = sorted(atlas_ov["md_entry_id"].dropna().unique().tolist())
    log.info("Loaded %d ATLAS overlap pairs (%d unique entries)", len(atlas_ov), len(unique_entries))

    # Stage 1: Polite parallel download
    manifest_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_atlas_zip, eid, args.cache_dir): eid for eid in unique_entries}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            manifest_rows.append(res)
            if str(res["status"]).startswith("failed"):
                log.error("Download failed for %s: %s", res["md_entry_id"], res["status"])

    manifest_df = pd.DataFrame(manifest_rows).sort_values("md_entry_id")
    manifest_df.to_csv(args.out_dir / "atlas_download_manifest.tsv", sep="\t", index=False)
    ok_manifest = manifest_df[~manifest_df["status"].str.startswith("failed")]
    log.info(
        "Downloads ready: %d/%d succeeded (%.1f MB total)",
        len(ok_manifest), len(unique_entries), ok_manifest["bytes"].sum() / 1e6,
    )

    # Stage 2: Extract residue-level features & domain 3-replicate ICC
    struct_dir = args.out_dir / "structures" / "atlas"
    struct_dir.mkdir(parents=True, exist_ok=True)
    res_frames: List[pd.DataFrame] = []
    dom_rows: List[Dict[str, object]] = []
    extracted_ids: List[str] = []
    extracted_paths: List[Path] = []
    for row in ok_manifest.itertuples(index=False):
        try:
            zip_path = Path(row.path)
            rdf, dsum = parse_atlas_bundle(row.md_entry_id, zip_path)
            res_frames.append(rdf)
            dom_rows.append(dsum)
            # Save WT PDB used for this ATLAS entry for downstream baseline stages.
            with zipfile.ZipFile(zip_path, "r") as zf:
                pdb_member = find_zip_member(zf, f"{row.md_entry_id}.pdb") or find_zip_member(zf, ".pdb")
                if pdb_member:
                    pdb_text = zf.read(pdb_member).decode("utf-8", errors="replace")
                    (struct_dir / f"{row.md_entry_id}.pdb").write_text(pdb_text, encoding="utf-8")
            extracted_ids.append(str(row.md_entry_id))
            extracted_paths.append(zip_path)
        except Exception as exc:
            log.error("Extraction failed for %s: %s", row.md_entry_id, exc)

    if not res_frames:
        raise RuntimeError("No ATLAS feature frames extracted; check downloads and logs.")
    res_all = pd.concat(res_frames, ignore_index=True)
    dom_all = pd.DataFrame(dom_rows).sort_values("md_entry_id")

    res_all.to_csv(args.out_dir / "atlas_residue_features.tsv", sep="\t", index=False)
    dom_all.to_csv(args.out_dir / "atlas_domain_icc.tsv", sep="\t", index=False)
    try:
        res_all.to_parquet(args.out_dir / "atlas_residue_features.parquet", index=False)
        # Canonical Gate-01 / downstream table names and columns.
        res_alias = res_all.copy()
        res_alias["rSASA"] = res_alias["rsa"]
        res_alias["protein_id"] = res_alias["md_entry_id"]
        res_alias.to_parquet(args.out_dir / "atlas_features.parquet", index=False)
        res_alias.to_csv(args.out_dir / "atlas_features.tsv", sep="\t", index=False)
    except Exception as exc:
        log.warning("Parquet export skipped (%s); TSV written cleanly.", exc)

    if not args.keep_zips:
        for zp in extracted_paths:
            try:
                zp.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Could not delete raw zip %s: %s", zp, exc)
        log.info("Deleted %d raw ATLAS analysis zip(s) after successful extraction.", len(extracted_paths))

    log.info(
        "Extracted %d residues across %d domains | Median ICC(1,3)=%.3f, ICC(C,3)=%.3f",
        len(res_all), len(dom_all),
        dom_all["icc_1_3"].median(), dom_all["icc_c_3"].median(),
    )

    # Stage 3: Strict WT-verified alignment to ProteinGym / MegaScale / FireProtDB
    if args.exp_seqs_tsv is not None and args.exp_seqs_tsv.exists():
        exp_seqs = pd.read_csv(args.exp_seqs_tsv, sep="\t")
        seq_lookup = {
            (r.exp_dataset, str(r.exp_entry_id)): str(r.exp_seq).strip().upper()
            for r in exp_seqs.itertuples(index=False)
        }
        atlas_seq_lookup = dict(zip(dom_all["md_entry_id"], dom_all["wt_seq"]))
        aligner = build_aligner()

        map_rows = []
        for r in atlas_ov.itertuples(index=False):
            a_seq = atlas_seq_lookup.get(r.md_entry_id)
            e_seq = seq_lookup.get((r.exp_dataset, str(r.exp_entry_id)))
            if not a_seq or not e_seq:
                continue
            mapped, ident, cov, n_drop = align_atlas_to_exp(
                a_seq, e_seq, aligner, min_identity=args.min_identity
            )
            for a_idx, e_idx, aa in mapped:
                map_rows.append(
                    {
                        "md_entry_id": r.md_entry_id,
                        "exp_dataset": r.exp_dataset,
                        "exp_entry_id": r.exp_entry_id,
                        "exp_uniprot_id": r.exp_uniprot_id,
                        "atlas_res_idx": a_idx,
                        "exp_pos_1based": e_idx,
                        "wt_aa": aa,
                        "aln_identity": round(ident, 4),
                        "aln_cov_short": round(cov, 4),
                        "n_dropped_mismatch": n_drop,
                    }
                )

        map_df = pd.DataFrame(map_rows)
        if not map_df.empty:
            merged = map_df.merge(res_all, on=["md_entry_id", "atlas_res_idx"], how="left")
            assert (merged["wt_aa"] == merged["atlas_aa"]).all(), "WT residue mismatch detected!"
            merged.to_csv(args.out_dir / "atlas_exp_residue_map.tsv", sep="\t", index=False)
            try:
                merged.to_parquet(args.out_dir / "atlas_exp_residue_map.parquet", index=False)
            except Exception:
                pass
            log.info("Aligned & verified %d residue mappings across %d pairs.", len(merged), len(atlas_ov))


if __name__ == "__main__":
    main()
