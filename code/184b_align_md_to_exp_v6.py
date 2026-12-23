#!/usr/bin/env python3
"""
code/184b_align_md_to_exp_v6.py
===============================
Real MD-to-Experimental Residue Alignment Bridge for 【30·MeltSlope-Dyn】 v6.0.

Replaces the Phase-1 placeholder (`alignment_reference = "experimental_wt_sequence"`,
where `184a` copied `md_wt_aa = wt_aa` and `md_resseq = uniprot_pos`) with strict
structure-grounded residue mappings across all three MD atlases:
  1. ATLAS  : Reuses & audits `atlas_exp_residue_map.tsv` (100% WT match, identity >= 0.95).
  2. MISATO : Extracts true polymer chain sequences from downloaded RCSB PDBs
              (`data/v6/structures/misato/{PDB}.pdb`), resolves exact `chain_idx`
              in `misato_features_v6.tsv`, and performs semi-global Bio.Align
              alignment against experimental WT sequences (identity >= 0.95,
              100% WT aa match).
  3. mdCATH : Extracts true domain sequences from mdCATH PDBs (including 183e
              fetched structures) and aligns against experimental WT sequences
              under the identical strict gate.

Outputs:
  - data/v6/v6_exp_mutations_aligned.parquet   (`alignment_reference = "real_md_structure"`)
  - data/v6/v6_unified_md_exp_sites.parquet    (site-level wide table for 185 & 186)
  - data/v6/v6_md_to_exp_residue_bridge.parquet (exact (md_entry_id, md_pos_1based) <-> uniprot_pos)
  - data/v6/v6_manifest_for_185.tsv            (deduplicated PDB manifest for 185)
  - data/v6/v6_md_alignment_audit.json         (forensic alignment stats)
  - data/v6/v6_md_alignment_quarantine.tsv     (quarantined mismatches / unmapped entries)

Usage:
  python3 code/184b_align_md_to_exp_v6.py --data-dir data/v6 --dry-run
  python3 code/184b_align_md_to_exp_v6.py --data-dir data/v6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
try:
    from Bio.Align import PairwiseAligner
    from Bio.Data.PDBData import protein_letters_3to1_extended
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.PDB.Polypeptide import is_aa
    HAS_BIOPYTHON = True
except ImportError:
    PairwiseAligner = None  # type: ignore[assignment]
    HAS_BIOPYTHON = False
    protein_letters_3to1_extended = {
        "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
        "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
        "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
        "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
        "MSE": "M", "SEC": "C", "PYL": "K",
    }

AA20_SET = set("ACDEFGHIKLMNPQRSTVWY")
RES_VOCAB = ["MOL", "ACE", "ALA", "ARG", "ASN", "ASP", "CYS", "CYX", "GLN", "GLU", "GLY", "HIE",
             "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
RES_AA = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "CYX": "C", "GLN": "Q", "GLU": "E",
          "GLY": "G", "HIE": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
          "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


# ==============================================================================
# Sequence & Structure Helpers
# ==============================================================================

def parse_structure_chains(struct_path: Path) -> Dict[str, List[dict]]:
    """
    Parse all standard amino-acid polymer chains from a PDB or mmCIF file,
    preserving file chain order.
    Returns dict: chain_id -> list of {md_pos_1based, md_resseq, pdb_icode, md_wt_aa}.
    """
    if not struct_path.is_file():
        return {}
    if struct_path.suffix.lower() in {".cif", ".mmcif"}:
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("s", str(struct_path))
        model = next(structure.get_models())
    except Exception:
        return {}

    chains: Dict[str, List[dict]] = {}
    for chain in model.get_chains():
        res_list: List[dict] = []
        pos_1 = 0
        for res in chain.get_residues():
            if res.id[0] != " ":
                continue
            if not is_aa(res, standard=False):
                continue
            aa = protein_letters_3to1_extended.get(res.get_resname().strip(), "X")
            if aa not in AA20_SET:
                continue
            if "CA" not in res:
                continue
            pos_1 += 1
            _, resseq, icode = res.id
            res_list.append({
                "md_pos_1based": pos_1,
                "md_resseq": int(resseq),
                "pdb_icode": str(icode).strip(),
                "md_wt_aa": aa,
            })
        if res_list:
            chains[str(chain.id)] = res_list
    return chains


def make_semiglobal_aligner():
    """Semi-global aligner with free end gaps for domain <-> full-length UniProt."""
    if not HAS_BIOPYTHON:
        return None
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -6.0
    aligner.extend_gap_score = -0.5
    # Free end gaps allow crystallized domains to align cleanly inside full-length UniProt
    aligner.query_end_gap_score = 0.0
    aligner.target_end_gap_score = 0.0
    return aligner


def reconstruct_exp_sequences(
    exp_sites: pd.DataFrame,
    fasta_path: Optional[Path] = None,
) -> Dict[str, Tuple[str, Dict[int, str]]]:
    """
    Build lookup of experimental WT sequences keyed by exp_entry_id and uniprot_id.
    Uses optional full-length FASTA if provided; otherwise reconstructs sparse
    pos_1based -> wt_aa dictionary from exp_site_labels_v6.tsv.
    Returns: key -> (dense_seq_or_empty, {pos_1based: wt_aa}).
    """
    fasta_seqs: Dict[str, str] = {}
    if fasta_path and fasta_path.is_file():
        cur_id, buf = None, []
        with open(fasta_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if cur_id:
                        fasta_seqs[cur_id] = "".join(buf)
                    hdr = line[1:].split()[0]
                    # Handle sp|P0AG30|... or plain P0AG30
                    parts = hdr.split("|")
                    cur_id = parts[1] if len(parts) >= 2 else hdr
                    buf = []
                else:
                    buf.append(line.upper())
            if cur_id:
                fasta_seqs[cur_id] = "".join(buf)

    site_maps: Dict[str, Dict[int, str]] = {}
    for col in ["exp_entry_id", "uniprot_id"]:
        if col not in exp_sites.columns:
            continue
        sub = exp_sites.dropna(subset=[col, "pos_1based", "wt_aa"])
        for key, grp in sub.groupby(col):
            k = str(key).strip()
            if not k or k.lower() == "nan":
                continue
            d = site_maps.setdefault(k, {})
            for pos, aa in zip(grp["pos_1based"].astype(int), grp["wt_aa"].astype(str)):
                if aa in AA20_SET:
                    d[pos] = aa

    out: Dict[str, Tuple[str, Dict[int, str]]] = {}
    all_keys = set(site_maps.keys()) | set(fasta_seqs.keys())
    for k in all_keys:
        smap = site_maps.get(k, {})
        seq = fasta_seqs.get(k, "")
        if not seq and smap:
            max_p = max(smap.keys())
            # Build dense sequence with 'X' for unmeasured positions if contiguous enough
            seq_chars = ["X"] * max_p
            for p, aa in smap.items():
                if 1 <= p <= max_p:
                    seq_chars[p - 1] = aa
            seq = "".join(seq_chars)
        out[k] = (seq, smap)
    return out


def align_md_chain_to_exp(
    md_residues: List[dict],
    exp_seq: str,
    exp_site_map: Dict[int, str],
    aligner: PairwiseAligner,
    min_identity: float = 0.95,
    min_aligned_sites: int = 10,
) -> Tuple[List[dict], dict]:
    """
    Strictly align an MD PDB chain sequence against an experimental WT sequence.
    Handles both dense full-length sequences and sparse site-label sequences ('X' masked).
    Enforces identity >= min_identity and 100% WT amino-acid match at retained sites.
    """
    md_seq = "".join(r["md_wt_aa"] for r in md_residues)
    if not md_seq or not exp_seq:
        return [], {"status": "empty_sequence", "identity": 0.0, "n_matched": 0, "n_mismatch": 0}

    # Fast path 1: exact substring match in dense sequence (no 'X')
    if "X" not in exp_seq:
        idx = exp_seq.find(md_seq)
        if idx != -1:
            rows = []
            for i, r in enumerate(md_residues):
                ep = idx + i + 1
                rows.append({
                    "md_pos_1based": r["md_pos_1based"],
                    "md_resseq": r["md_resseq"],
                    "md_wt_aa": r["md_wt_aa"],
                    "exp_pos_1based": ep,
                    "exp_wt_aa": exp_seq[ep - 1],
                    "aln_identity": 1.0,
                })
            return rows, {"status": "ok_exact_substr", "identity": 1.0, "n_matched": len(rows), "n_mismatch": 0}

    # Fast path 2: sparse experimental site map -> exact constant-offset scan first
    if "X" in exp_seq and exp_site_map:
        best_offset = None
        best_hits = 0
        best_total = 0
        exp_positions = sorted(exp_site_map.keys())
        min_ep, max_ep = exp_positions[0], exp_positions[-1]
        # Candidate offsets: exp_pos = md_pos + offset
        lo_off = min_ep - len(md_seq)
        hi_off = max_ep - 1
        for off in range(lo_off, hi_off + 1):
            hits = 0
            total = 0
            for ep in exp_positions:
                mp = ep - off
                if 1 <= mp <= len(md_seq):
                    total += 1
                    if md_seq[mp - 1] == exp_site_map[ep]:
                        hits += 1
            if total >= min_aligned_sites and hits > best_hits:
                best_hits = hits
                best_total = total
                best_offset = off
        if best_offset is not None and best_total > 0:
            ident = best_hits / best_total
            if ident >= min_identity:
                rows = []
                n_mis = 0
                for i, r in enumerate(md_residues):
                    ep = (i + 1) + best_offset
                    if ep < 1:
                        continue
                    e_aa = exp_site_map.get(ep)
                    if e_aa is not None and e_aa != r["md_wt_aa"]:
                        n_mis += 1
                        continue  # Strict 100% WT aa match gate
                    rows.append({
                        "md_pos_1based": r["md_pos_1based"],
                        "md_resseq": r["md_resseq"],
                        "md_wt_aa": r["md_wt_aa"],
                        "exp_pos_1based": ep,
                        "exp_wt_aa": e_aa if e_aa is not None else r["md_wt_aa"],
                        "aln_identity": round(ident, 4),
                    })
                return rows, {
                    "status": "ok_sparse_offset",
                    "identity": round(ident, 4),
                    "n_matched": best_hits,
                    "n_mismatch": n_mis,
                    "offset": best_offset,
                }

    # General path: Bio.Align.PairwiseAligner semi-global alignment
    if aligner is None:
        return [], {"status": "biopython_required_for_gapped_aln", "identity": 0.0, "n_matched": 0, "n_mismatch": 0}
    aln = aligner.align(exp_seq, md_seq)[0]
    aligned_pairs: List[Tuple[int, int]] = []
    n_eq = 0
    n_compared = 0
    for (e0, e1), (m0, m1) in zip(*aln.aligned):
        seg_len = min(e1 - e0, m1 - m0)
        for k in range(seg_len):
            ep = e0 + k + 1
            mp = m0 + k + 1
            e_aa = exp_seq[ep - 1]
            m_aa = md_seq[mp - 1]
            aligned_pairs.append((ep, mp))
            if e_aa != "X":
                n_compared += 1
                if e_aa == m_aa:
                    n_eq += 1

    if n_compared < min_aligned_sites:
        return [], {"status": "too_few_aligned_sites", "identity": 0.0, "n_matched": n_eq, "n_mismatch": n_compared - n_eq}

    ident = n_eq / n_compared
    if ident < min_identity:
        return [], {"status": "low_identity", "identity": round(ident, 4), "n_matched": n_eq, "n_mismatch": n_compared - n_eq}

    rows = []
    n_mis = 0
    for ep, mp in aligned_pairs:
        r = md_residues[mp - 1]
        e_aa = exp_site_map.get(ep, exp_seq[ep - 1])
        if e_aa != "X" and e_aa != r["md_wt_aa"]:
            n_mis += 1
            continue  # Strict 100% WT aa match: drop mismatched positions
        rows.append({
            "md_pos_1based": r["md_pos_1based"],
            "md_resseq": r["md_resseq"],
            "md_wt_aa": r["md_wt_aa"],
            "exp_pos_1based": ep,
            "exp_wt_aa": e_aa if e_aa != "X" else r["md_wt_aa"],
            "aln_identity": round(ident, 4),
        })
    return rows, {"status": "ok_pairwise", "identity": round(ident, 4), "n_matched": n_eq, "n_mismatch": n_mis}


# ==============================================================================
# MISATO Chain-Index Resolver
# ==============================================================================

def resolve_misato_chain_idx(
    pdb_chains: Dict[str, List[dict]],
    target_chain_id: str,
    misato_pdb_df: pd.DataFrame,
) -> Tuple[Optional[int], str]:
    """
    Map target PDB chain letter (e.g. 'A', 'B') to the integer `chain_idx` in
    `misato_features_v6.tsv` using polymer order + exact residue-length verification.
    """
    if target_chain_id not in pdb_chains or misato_pdb_df.empty:
        return None, "missing_chain_or_features"

    target_len = len(pdb_chains[target_chain_id])
    chain_order = list(pdb_chains.keys())
    order_idx = chain_order.index(target_chain_id)

    mis_lens = misato_pdb_df.groupby("chain_idx")["res_pos_1based"].max().to_dict()

    # Tier 1: exact length match at PDB polymer order index
    if order_idx in mis_lens and int(mis_lens[order_idx]) == target_len:
        return int(order_idx), "exact_order_and_len"

    # Tier 2: unique exact length match among MISATO chains
    exact_matches = [int(ci) for ci, ln in mis_lens.items() if int(ln) == target_len]
    if len(exact_matches) == 1:
        return exact_matches[0], "unique_exact_len"
    if len(exact_matches) > 1 and order_idx in exact_matches:
        return int(order_idx), "order_tiebreak_exact_len"

    # Tier 3 (guarded): near-exact length match (<= 2 terminal residues difference)
    if order_idx in mis_lens and abs(int(mis_lens[order_idx]) - target_len) <= 2:
        return int(order_idx), f"near_len_order_diff_{int(mis_lens[order_idx]) - target_len}"

    return None, f"ambiguous_chain_len_pdb{target_len}_mis{mis_lens}"


# ==============================================================================
# Main Pipeline
# ==============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="184b: Real MD-to-Exp Residue Alignment Bridge (v6.0)")
    ap.add_argument("--data-dir", default="data/v6", help="Directory containing v6 Phase 1 tables")
    ap.add_argument("--atlas-map", default=None, help="Override path to atlas_exp_residue_map.tsv")
    ap.add_argument("--misato-features", default=None, help="Override path to misato_features_v6.tsv")
    ap.add_argument("--misato-pdb-dir", default=None, help="Directory of MISATO RCSB PDBs")
    ap.add_argument("--mdcath-pdb-dir", default=None, help="Directory of mdCATH domain PDBs (incl. 183e)")
    ap.add_argument("--mdcath-features", default=None, help="Optional mdcath_features_v6.tsv/parquet")
    ap.add_argument("--exp-fasta", default=None, help="Optional canonical WT FASTA (e.g. data/raw/uniprot_canonical.fasta)")
    ap.add_argument("--min-identity", type=float, default=0.95)
    ap.add_argument("--dry-run", action="store_true", help="Run alignment audit without overwriting parquet outputs")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    manifest_path = data_dir / "v6_cohort_manifest.tsv"
    exp_sites_path = data_dir / "exp_site_labels_v6.tsv"
    atlas_map_path = Path(args.atlas_map) if args.atlas_map else (data_dir / "atlas_exp_residue_map.tsv")
    misato_feat_path = Path(args.misato_features) if args.misato_features else (data_dir / "misato_features_v6.tsv")
    misato_pdb_dir = Path(args.misato_pdb_dir) if args.misato_pdb_dir else (data_dir / "structures/analysis/misato")
    if not misato_pdb_dir.is_dir():
        misato_pdb_dir = data_dir / "structures/misato"
    mdcath_pdb_dir = Path(args.mdcath_pdb_dir) if args.mdcath_pdb_dir else (data_dir / "structures/analysis/mdcath")
    if not mdcath_pdb_dir.is_dir():
        mdcath_pdb_dir = data_dir / "structures/mdcath"
    mdcath_features_arg = args.mdcath_features
    if mdcath_features_arg is None:
        for cand in [data_dir / "mdcath_features_v6.parquet", data_dir / "mdcath_features_v6.tsv"]:
            if cand.is_file():
                mdcath_features_arg = str(cand)
                break
    atlas_pdb_dir = data_dir / "structures/atlas"
    clusters_path = data_dir / "v6_cohort_clusters_30pct.tsv"

    for req in [manifest_path, exp_sites_path]:
        if not req.is_file():
            print(f"ERROR: required input missing: {req}", file=sys.stderr)
            return 1

    manifest = pd.read_csv(manifest_path, sep="\t", dtype=str)
    exp_sites = pd.read_csv(exp_sites_path, sep="\t", low_memory=False)
    exp_sites["pos_1based"] = pd.to_numeric(exp_sites["pos_1based"], errors="coerce").astype("Int64")
    exp_sites["uniprot_id"] = exp_sites["uniprot_id"].fillna(exp_sites["exp_entry_id"]).astype(str)

    exp_seq_lookup = reconstruct_exp_sequences(
        exp_sites,
        Path(args.exp_fasta) if args.exp_fasta else None,
    )
    aligner = make_semiglobal_aligner()

    bridge_rows: List[dict] = []
    quarantine_rows: List[dict] = []
    stats = {
        "ATLAS": {"pairs_total": 0, "pairs_aligned": 0, "sites_mapped": 0, "sites_offset_diff": 0, "wt_mismatches_dropped": 0},
        "MISATO": {"pairs_total": 0, "pairs_aligned": 0, "pairs_missing_pdb": 0, "pairs_chain_unresolved": 0, "sites_mapped": 0, "sites_offset_diff": 0, "wt_mismatches_dropped": 0},
        "mdCATH": {"pairs_total": 0, "pairs_aligned": 0, "pairs_missing_pdb": 0, "sites_mapped": 0, "sites_offset_diff": 0, "wt_mismatches_dropped": 0},
    }

    # ------------------------------------------------------------------
    # 1. ATLAS: Reuse & Verify atlas_exp_residue_map.tsv
    # ------------------------------------------------------------------
    if atlas_map_path.is_file():
        amap = pd.read_csv(atlas_map_path, sep="\t")
        atlas_manifest = manifest[manifest["md_atlas"] == "ATLAS"]
        stats["ATLAS"]["pairs_total"] = len(atlas_manifest)
        # Strict WT check
        wt_ok = amap["wt_aa"].astype(str) == amap["atlas_aa"].astype(str)
        n_bad_wt = int((~wt_ok).sum())
        stats["ATLAS"]["wt_mismatches_dropped"] = n_bad_wt
        amap_clean = amap[wt_ok & (pd.to_numeric(amap["aln_identity"], errors="coerce") >= args.min_identity)].copy()
        stats["ATLAS"]["pairs_aligned"] = int(amap_clean[["md_entry_id", "exp_entry_id"]].drop_duplicates().shape[0])
        stats["ATLAS"]["sites_mapped"] = len(amap_clean)
        stats["ATLAS"]["sites_offset_diff"] = int((amap_clean["pdb_resseq"] != amap_clean["exp_pos_1based"]).sum())

        for r in amap_clean.itertuples(index=False):
            chain_guess = str(r.md_entry_id).split("_")[-1] if "_" in str(r.md_entry_id) else "A"
            bridge_rows.append({
                "md_atlas": "ATLAS",
                "md_entry_id": str(r.md_entry_id),
                "md_chain": chain_guess,
                "md_chain_idx": 0,
                "md_pos_1based": int(r.atlas_res_idx),
                "md_resseq": int(r.pdb_resseq),
                "md_wt_aa": str(r.atlas_aa),
                "exp_dataset": str(r.exp_dataset),
                "exp_entry_id": str(r.exp_entry_id),
                "exp_uniprot_id": str(r.exp_uniprot_id),
                "exp_pos_1based": int(r.exp_pos_1based),
                "exp_wt_aa": str(r.wt_aa),
                "aln_identity": float(r.aln_identity),
                "alignment_reference": "real_md_structure",
            })

    # ------------------------------------------------------------------
    # 2. MISATO: Real RCSB PDB Chain + chain_idx Resolution + Alignment
    # ------------------------------------------------------------------
    misato_manifest = manifest[manifest["md_atlas"] == "MISATO"]
    stats["MISATO"]["pairs_total"] = len(misato_manifest)
    misato_feat = pd.read_csv(misato_feat_path, sep="\t") if misato_feat_path.is_file() else pd.DataFrame()
    misato_by_pdb = {str(k).upper(): g for k, g in misato_feat.groupby("pdb_id")} if not misato_feat.empty else {}
    pdb_cache: Dict[Path, Dict[str, List[dict]]] = {}

    for row in misato_manifest.itertuples(index=False):
        pdb_id = str(row.md_pdb_id).upper()
        chain_id = str(row.md_chain_id).strip()
        md_entry_id = str(row.md_entry_id)
        exp_entry = str(row.exp_entry_id).strip()
        exp_up = str(row.exp_uniprot_id).strip() if pd.notna(row.exp_uniprot_id) and str(row.exp_uniprot_id).strip() else exp_entry

        pdb_path = misato_pdb_dir / f"{pdb_id}.pdb"
        if not pdb_path.is_file():
            cif_path = misato_pdb_dir / f"{pdb_id}.cif"
            pdb_path = cif_path if cif_path.is_file() else pdb_path
        if not pdb_path.is_file():
            stats["MISATO"]["pairs_missing_pdb"] += 1
            quarantine_rows.append({"md_atlas": "MISATO", "md_entry_id": md_entry_id, "exp_entry_id": exp_entry, "reason": f"missing_pdb:{pdb_path}"})
            continue

        if pdb_path not in pdb_cache:
            pdb_cache[pdb_path] = parse_structure_chains(pdb_path)
        chains = pdb_cache[pdb_path]
        if chain_id not in chains:
            quarantine_rows.append({"md_atlas": "MISATO", "md_entry_id": md_entry_id, "exp_entry_id": exp_entry, "reason": f"missing_chain:{chain_id}"})
            continue

        exp_seq, exp_smap = exp_seq_lookup.get(exp_entry, exp_seq_lookup.get(exp_up, ("", {})))
        if not exp_seq:
            continue

        aligned, meta = align_md_chain_to_exp(chains[chain_id], exp_seq, exp_smap, aligner, min_identity=args.min_identity)
        stats["MISATO"]["wt_mismatches_dropped"] += int(meta.get("n_mismatch", 0))
        if not aligned:
            quarantine_rows.append({"md_atlas": "MISATO", "md_entry_id": md_entry_id, "exp_entry_id": exp_entry, "reason": f"aln_fail:{meta['status']}_id{meta['identity']}"})
            continue

        mdf = misato_by_pdb.get(pdb_id, pd.DataFrame())
        pdbpos_to_exp = {int(a["md_pos_1based"]): a for a in aligned}
        pair_rows = 0
        if not mdf.empty and "res_code_misato" in mdf.columns:
            local_res = chains[chain_id]
            local_seq = "".join(r["md_wt_aa"] for r in local_res)
            for cidx, gg in mdf.groupby("chain_idx", sort=True):
                gg = gg.sort_values("res_pos_1based")
                codes = pd.to_numeric(gg["res_code_misato"], errors="coerce").fillna(-1).astype(int).tolist()
                feat_seq = "".join(RES_AA.get(RES_VOCAB[c] if 0 <= c < len(RES_VOCAB) else "", "X") for c in codes)
                if not feat_seq:
                    continue
                # Align feature chain sequence to the local PDB target chain sequence
                # (handles MISATO molecule-segment splitting, e.g. 204+46 aa = 250 aa PDB chain).
                fmap_rows, fmeta = align_md_chain_to_exp(
                    local_res, feat_seq, {}, aligner, min_identity=0.80, min_aligned_sites=5
                )
                if not fmap_rows:
                    continue
                # rows: md_pos_1based = local PDB sequential index, exp_pos_1based = feature seq position
                featpos_to_local = {int(r["exp_pos_1based"]): int(r["md_pos_1based"]) for r in fmap_rows}
                for rr in gg.itertuples(index=False):
                    fpos = int(getattr(rr, "res_pos_1based"))
                    local_pos = featpos_to_local.get(fpos)
                    if local_pos is None:
                        continue
                    a = pdbpos_to_exp.get(local_pos)
                    if a is None:
                        continue
                    if a["md_resseq"] != a["exp_pos_1based"]:
                        stats["MISATO"]["sites_offset_diff"] += 1
                    bridge_rows.append({
                        "md_atlas": "MISATO",
                        "md_entry_id": md_entry_id,
                        "md_chain": chain_id,
                        "md_chain_idx": int(cidx),
                        "md_pos_1based": fpos,
                        "md_resseq": int(a["md_resseq"]),
                        "md_wt_aa": str(a["md_wt_aa"]),
                        "exp_dataset": str(row.exp_dataset),
                        "exp_entry_id": exp_entry,
                        "exp_uniprot_id": exp_up,
                        "exp_pos_1based": int(a["exp_pos_1based"]),
                        "exp_wt_aa": str(a["exp_wt_aa"]),
                        "aln_identity": float(a["aln_identity"]),
                        "alignment_reference": "real_md_structure",
                    })
                    pair_rows += 1
        if pair_rows > 0:
            stats["MISATO"]["pairs_aligned"] += 1
            stats["MISATO"]["sites_mapped"] += pair_rows
        else:
            stats["MISATO"]["pairs_chain_unresolved"] += 1
            quarantine_rows.append({"md_atlas": "MISATO", "md_entry_id": md_entry_id, "exp_entry_id": exp_entry, "reason": "feature_chain_unmapped_or_no_rows"})
            continue

    # ------------------------------------------------------------------
    # 3. mdCATH: Real Domain PDB Sequence Alignment (incl. 183e structures)
    # ------------------------------------------------------------------
    mdcath_manifest = manifest[manifest["md_atlas"] == "mdCATH"]
    stats["mdCATH"]["pairs_total"] = len(mdcath_manifest)

    for row in mdcath_manifest.itertuples(index=False):
        dom_id = str(row.md_entry_id)
        exp_entry = str(row.exp_entry_id).strip()
        exp_up = str(row.exp_uniprot_id).strip() if pd.notna(row.exp_uniprot_id) and str(row.exp_uniprot_id).strip() else exp_entry

        pdb_path = mdcath_pdb_dir / f"{dom_id}.pdb"
        if not pdb_path.is_file():
            cif_path = mdcath_pdb_dir / f"{dom_id}.cif"
            pdb_path = cif_path if cif_path.is_file() else pdb_path
        if not pdb_path.is_file():
            stats["mdCATH"]["pairs_missing_pdb"] += 1
            quarantine_rows.append({"md_atlas": "mdCATH", "md_entry_id": dom_id, "exp_entry_id": exp_entry, "reason": f"missing_pdb:{pdb_path}"})
            continue

        if pdb_path not in pdb_cache:
            pdb_cache[pdb_path] = parse_structure_chains(pdb_path)
        chains = pdb_cache[pdb_path]
        if not chains:
            quarantine_rows.append({"md_atlas": "mdCATH", "md_entry_id": dom_id, "exp_entry_id": exp_entry, "reason": "empty_pdb"})
            continue
        chain_id = str(row.md_chain_id) if str(row.md_chain_id) in chains else next(iter(chains.keys()))

        exp_seq, exp_smap = exp_seq_lookup.get(exp_entry, exp_seq_lookup.get(exp_up, ("", {})))
        if not exp_seq:
            continue

        aligned, meta = align_md_chain_to_exp(chains[chain_id], exp_seq, exp_smap, aligner, min_identity=args.min_identity)
        stats["mdCATH"]["wt_mismatches_dropped"] += int(meta.get("n_mismatch", 0))
        if not aligned:
            quarantine_rows.append({"md_atlas": "mdCATH", "md_entry_id": dom_id, "exp_entry_id": exp_entry, "reason": f"aln_fail:{meta['status']}_id{meta['identity']}"})
            continue

        stats["mdCATH"]["pairs_aligned"] += 1
        stats["mdCATH"]["sites_mapped"] += len(aligned)
        for a in aligned:
            if a["md_resseq"] != a["exp_pos_1based"]:
                stats["mdCATH"]["sites_offset_diff"] += 1
            bridge_rows.append({
                "md_atlas": "mdCATH",
                "md_entry_id": dom_id,
                "md_chain": chain_id,
                "md_chain_idx": 0,
                "md_pos_1based": a["md_pos_1based"],
                "md_resseq": a["md_resseq"],
                "md_wt_aa": a["md_wt_aa"],
                "exp_dataset": str(row.exp_dataset),
                "exp_entry_id": exp_entry,
                "exp_uniprot_id": exp_up,
                "exp_pos_1based": a["exp_pos_1based"],
                "exp_wt_aa": a["exp_wt_aa"],
                "aln_identity": a["aln_identity"],
                "alignment_reference": "real_md_structure",
            })

    bridge_df = pd.DataFrame(bridge_rows)
    if not bridge_df.empty:
        # Hard Gate-02 assertion: 100.0% real MD-to-Exp WT AA identity
        assert (bridge_df["md_wt_aa"] == bridge_df["exp_wt_aa"]).all(), "FATAL: WT AA mismatch leaked past gate!"

    print("=== 184b Real MD-to-Exp Alignment Summary ===")
    print(json.dumps(stats, indent=2))
    print(f"Total bridge residue rows: {len(bridge_df)} | Quarantined items: {len(quarantine_rows)}")

    if args.dry_run:
        print("[DRY-RUN] Skipping parquet/TSV writes.")
        return 0

    # ------------------------------------------------------------------
    # 4. Write Bridge Table & Update v6_exp_mutations_aligned.parquet
    # ------------------------------------------------------------------
    bridge_df.to_parquet(data_dir / "v6_md_to_exp_residue_bridge.parquet", index=False)
    pd.DataFrame(quarantine_rows).to_csv(data_dir / "v6_md_alignment_quarantine.tsv", sep="\t", index=False)

    mut_parquet = data_dir / "v6_exp_mutations_aligned.parquet"
    if mut_parquet.is_file() and not bridge_df.empty:
        muts = pd.read_parquet(mut_parquet)
        # Drop placeholder columns from 184a AND any prior real-alignment columns
        # so rerunning 184b is idempotent.
        for col in ["md_wt_aa", "md_resseq", "alignment_reference",
                    "md_atlas", "md_entry_id", "md_chain", "md_pos_1based", "aln_identity"]:
            if col in muts.columns:
                muts = muts.drop(columns=[col])
        # Collapse bridge to primary MD coordinate per (exp_uniprot_id, exp_pos_1based)
        # Priority: ATLAS > MISATO > mdCATH (or preserve multi-atlas mapping in unified site table)
        prio = {"ATLAS": 0, "MISATO": 1, "mdCATH": 2}
        b_primary = bridge_df.assign(_p=bridge_df["md_atlas"].map(prio)).sort_values(["_p", "aln_identity"], ascending=[True, False])
        b_primary = b_primary.drop_duplicates(subset=["exp_uniprot_id", "exp_pos_1based"]).drop(columns=["_p"])
        muts = muts.merge(
            b_primary[["exp_uniprot_id", "exp_pos_1based", "md_atlas", "md_entry_id", "md_chain", "md_pos_1based", "md_resseq", "md_wt_aa", "aln_identity", "alignment_reference"]],
            left_on=["uniprot_id", "uniprot_pos"],
            right_on=["exp_uniprot_id", "exp_pos_1based"],
            how="inner",
        ).drop(columns=["exp_uniprot_id", "exp_pos_1based"])
        assert (muts["md_wt_aa"] == muts["wt_aa"]).all(), "FATAL: mutation-level WT mismatch!"
        muts.to_parquet(mut_parquet, index=False)
        print(f"Updated {mut_parquet}: {len(muts)} real-MD-aligned mutation rows (alignment_reference=real_md_structure)")

    # ------------------------------------------------------------------
    # 5. Build Unified Wide Site Table (`v6_unified_md_exp_sites.parquet`)
    #    Directly consumable by 186_analyze_v6_benchmarks.py
    # ------------------------------------------------------------------
    unified = exp_sites.rename(columns={"pos_1based": "uniprot_pos"}).copy()
    unified["protein_id"] = unified["exp_entry_id"].astype(str)

    if clusters_path.is_file():
        cl = pd.read_csv(clusters_path, sep="\t", dtype=str)
        if {"prot_key", "cluster_30pct_id"}.issubset(cl.columns):
            cl_map = cl.drop_duplicates("prot_key").set_index("prot_key")["cluster_30pct_id"].to_dict()
            unified["cluster_id_30pct"] = unified["uniprot_id"].map(cl_map).fillna(unified["protein_id"].map(cl_map))

    # Merge ATLAS features via verified bridge
    if atlas_map_path.is_file() and not bridge_df.empty:
        amap_f = pd.read_csv(atlas_map_path, sep="\t")
        amap_f = amap_f.rename(columns={
            "exp_pos_1based": "uniprot_pos",
            "rmsf_mean": "rmsf_atlas_300k_npt",
            "rsa": "rsa_atlas",
            "plddt": "plddt_atlas",
            "bfactor": "bfactor_atlas",
        })
        a_cols = ["exp_entry_id", "uniprot_pos", "md_entry_id", "rmsf_atlas_300k_npt", "rsa_atlas", "plddt_atlas", "bfactor_atlas"]
        a_sub = amap_f[[c for c in a_cols if c in amap_f.columns]].drop_duplicates(["exp_entry_id", "uniprot_pos"])
        unified = unified.merge(a_sub.rename(columns={"md_entry_id": "atlas_md_entry_id"}), on=["exp_entry_id", "uniprot_pos"], how="left")

    # Merge MISATO holo features via verified (pdb_id, chain_idx, md_pos_1based) bridge
    if not misato_feat.empty and not bridge_df.empty:
        b_mis = bridge_df[bridge_df["md_atlas"] == "MISATO"].copy()
        if not b_mis.empty:
            b_mis["pdb_id"] = b_mis["md_entry_id"].str.split("_").str[0].str.upper()
            m_join = b_mis.merge(
                misato_feat,
                left_on=["pdb_id", "md_chain_idx", "md_pos_1based"],
                right_on=["pdb_id", "chain_idx", "res_pos_1based"],
                how="inner",
            )
            m_cols = [
                "exp_entry_id", "exp_pos_1based", "md_entry_id", "md_chain", "md_resseq",
                "rmsf_misato_amber_holo", "min_dist_ligand_A", "is_holo_pocket",
                "is_true_holo", "ligand_ccd_ids", "rsa_frame0", "spatial_zone",
                "pocket_contact_freq_6A", "ligand_stable_qc",
            ]
            m_sub = m_join[[c for c in m_cols if c in m_join.columns]].rename(
                columns={"exp_pos_1based": "uniprot_pos", "md_entry_id": "misato_md_entry_id", "md_chain": "misato_chain", "md_resseq": "misato_resseq"}
            ).drop_duplicates(["exp_entry_id", "uniprot_pos"])
            unified = unified.merge(m_sub, on=["exp_entry_id", "uniprot_pos"], how="left")

    # Optional mdCATH features merge
    if mdcath_features_arg and Path(mdcath_features_arg).is_file() and not bridge_df.empty:
        mc_path = Path(mdcath_features_arg)
        mc_feat = pd.read_parquet(mc_path) if mc_path.suffix == ".parquet" else pd.read_csv(mc_path, sep="\t")
        b_mc = bridge_df[bridge_df["md_atlas"] == "mdCATH"].copy()
        if not b_mc.empty and "md_entry_id" in mc_feat.columns:
            res_col = "md_resseq" if "md_resseq" in mc_feat.columns else "resseq"
            if res_col in mc_feat.columns:
                mc_join = b_mc.merge(mc_feat, left_on=["md_entry_id", "md_resseq"], right_on=["md_entry_id", res_col], how="inner")
                mc_sub = mc_join.rename(columns={"exp_pos_1based": "uniprot_pos"}).drop_duplicates(["exp_entry_id", "uniprot_pos"])
                keep = [c for c in ["exp_entry_id", "uniprot_pos", "rmsf_mdcath_320k_nvt", "slope_mdcath_320_379", "eb_tstat_mdcath"] if c in mc_sub.columns]
                if len(keep) > 2:
                    unified = unified.merge(mc_sub[keep], on=["exp_entry_id", "uniprot_pos"], how="left")

    unified["alignment_reference"] = "real_md_structure"
    unified.to_parquet(data_dir / "v6_unified_md_exp_sites.parquet", index=False)
    unified.to_csv(data_dir / "v6_unified_md_exp_sites.tsv.gz", sep="\t", index=False, compression="gzip")

    # ------------------------------------------------------------------
    # 6. Emit Clean Deduplicated Manifest for 185_run_modern_baselines_v6.py
    # ------------------------------------------------------------------
    m185_rows = []
    for row in manifest.drop_duplicates(subset=["md_atlas", "md_entry_id"]).itertuples(index=False):
        atlas = str(row.md_atlas)
        mid = str(row.md_entry_id)
        pdb_id = str(row.md_pdb_id).upper()
        ch = str(row.md_chain_id).strip()
        if atlas == "ATLAS":
            p = atlas_pdb_dir / f"{mid}.pdb"
        elif atlas == "MISATO":
            p = misato_pdb_dir / f"{pdb_id}.pdb"
        else:
            p = mdcath_pdb_dir / f"{mid}.pdb"
        if not p.is_file() or p.stat().st_size < 100:
            continue  # skip missing structures rather than emit invalid manifest rows
        # Prefer analysis-ready first-frame PDBs (modified AA converted to ATOM; ligands skipped)
        sf_sub = "atlas" if atlas == "ATLAS" else ("misato" if atlas == "MISATO" else "mdcath")
        p_ana = data_dir / "structures" / "analysis" / sf_sub / p.name
        p_sf = data_dir / "structures" / "singleframe" / sf_sub / p.name
        if p_ana.is_file():
            p = p_ana
        elif p_sf.is_file():
            p = p_sf
        m185_rows.append({
            "protein_id": mid,
            "uniprot_id": str(row.exp_uniprot_id) if pd.notna(row.exp_uniprot_id) else str(row.exp_entry_id),
            "pdb_path": str(p),
            "chain_id": ch,
            "md_atlas": atlas,
            "atlas_zip_path": "",
        })
    pd.DataFrame(m185_rows).to_csv(data_dir / "v6_manifest_for_185.tsv", sep="\t", index=False)

    (data_dir / "v6_md_alignment_audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Wrote v6_unified_md_exp_sites.parquet ({unified.shape}) and v6_manifest_for_185.tsv ({len(m185_rows)} rows).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())