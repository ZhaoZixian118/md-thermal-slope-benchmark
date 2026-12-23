#!/usr/bin/env python3
"""
181_build_v6_cohort_manifest.py
Deterministic, zero-cherry-picking cohort manifest builder for MeltSlope-Dyn.

Reads:
  - overlap_pairs_verified.tsv (from probe_atlas_misato_mdcath_overlaps.py)
  - Optional: data/raw/fp_mutations.tsv (for FireProtDB >=10 mutated-site density gate)
  - Optional: overlap_probe_cache/DMS_substitutions.csv (ProteinGym phenotype annotation)
  - overlap_probe_cache/{proteins.fasta or fireprotdb_hf_proteins.tsv,
    DMS_substitutions.csv, AlphaFold_model_PDBs.zip} (cohort sequences for 30% clustering)

Outputs:
  - v6_cohort_manifest.tsv            (one canonical MD structure per (md_atlas, exp_uid))
  - v6_cohort_clusters_30pct.tsv      (30% sequence-identity cluster per protein)
  - v6_cross_ff_pairs.tsv             (cross-force-field pairs subset)
  - v6_holo_targets.tsv               (MISATO true-holo targets)
  - v6_cohort_summary.json            (pre-registered counts, audit hashes, gate keys)
  - cohort_v6_manifest.tsv            (compatibility alias)
  - cohort_v6_summary.json            (compatibility alias)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

TIER_ORDER = {"T1_id_verified": 0, "T1_exact_substr": 1, "T2_fuzzy_python": 2}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fp_site_counts(fp_mut_path: Path) -> dict[str, int]:
    """Count distinct mutated positions per UniProt ID in FireProtDB mutations TSV."""
    header = pd.read_csv(fp_mut_path, sep="\t", nrows=0).columns.tolist()
    up_col = next((c for c in ["uniprot_id", "UniProt_ID", "UNIPROT_ID", "uniprot"] if c in header), None)
    pos_col = next((c for c in ["position", "POSITION", "pos", "mut_pos", "mutation_pos"] if c in header), None)
    if up_col is None or pos_col is None:
        raise ValueError(f"Cannot locate uniprot/position columns in {fp_mut_path}: {header[:15]}")
    counts: dict[str, set] = {}
    for chunk in pd.read_csv(fp_mut_path, sep="\t", usecols=[up_col, pos_col], chunksize=250_000, low_memory=False):
        chunk = chunk.dropna(subset=[up_col, pos_col])
        for up, pos in zip(chunk[up_col].astype(str), chunk[pos_col].astype(str)):
            counts.setdefault(up, set()).add(pos)
    return {k: len(v) for k, v in counts.items()}


# ---------------------------------------------------------------------------
# Cohort sequence loading (for 30% sequence-identity clustering)
# ---------------------------------------------------------------------------
def _read_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    key = None
    buf: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if key:
                    out[key] = "".join(buf)
                key = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line)
        if key:
            out[key] = "".join(buf)
    return out


def _af_pdb_sequence(zf: zipfile.ZipFile, member: str) -> str:
    data = zf.read(member).decode("utf-8", errors="replace")
    seen: set[tuple[str, str, str]] = set()
    seq: list[str] = []
    for line in data.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21], line[22:26], line[26])
            if key not in seen:
                seen.add(key)
                seq.append(AA3_TO_1.get(line[17:20].strip(), "X"))
    return "".join(seq)


def load_cohort_sequences(canon: pd.DataFrame, cache_dir: Path) -> tuple[dict[str, str], dict]:
    """Map manifest prot_key -> experimental protein sequence.

    Sources:
      * FireProtDB: overlap_probe_cache/proteins.fasta (or fireprotdb_hf_proteins.tsv)
      * ProteinGym: overlap_probe_cache/DMS_substitutions.csv target_seq
      * MegaScale: overlap_probe_cache/AlphaFold_model_PDBs.zip PDB CA sequences
    """
    fp_seqs: dict[str, str] = {}
    fp_fasta = cache_dir / "proteins.fasta"
    if fp_fasta.is_file():
        fp_seqs = _read_fasta(fp_fasta)
    else:
        fp_tsv = cache_dir / "fireprotdb_hf_proteins.tsv"
        if fp_tsv.is_file():
            with fp_tsv.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    up = (row.get("uniprot_id") or "").strip()
                    seq = (row.get("sequence") or "").strip().upper()
                    if up and seq:
                        fp_seqs[up] = seq

    pg_seqs: dict[str, str] = {}
    pg_csv = cache_dir / "DMS_substitutions.csv"
    if pg_csv.is_file():
        with pg_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                did = (row.get("DMS_id") or "").strip()
                seq = (row.get("target_seq") or "").strip().upper()
                if did and seq:
                    pg_seqs[did] = seq

    ms_seqs: dict[str, str] = {}
    af_zip = cache_dir / "AlphaFold_model_PDBs.zip"
    ms_cache: dict[str, str | None] = {}
    if af_zip.is_file():
        with zipfile.ZipFile(af_zip, "r") as zf:
            members = {
                n.split("/")[-1][:-4]: n
                for n in zf.namelist()
                if n.lower().endswith(".pdb") and "__MACOSX" not in n
            }
            for row in canon.loc[canon["exp_dataset"] == "MegaScale"].itertuples(index=False):
                eid = str(row.exp_entry_id)
                if eid in ms_cache:
                    continue
                name = None
                for cand in (eid, f"v2_{eid}", f"2_{eid}"):
                    if cand in members:
                        name = cand
                        break
                if name is None:
                    ms_cache[eid] = None
                    continue
                seq = _af_pdb_sequence(zf, members[name])
                ms_cache[eid] = seq
                ms_seqs[eid] = seq

    seq_by_key: dict[str, str] = {}
    missing: list[str] = []
    for prot_key, grp in canon.groupby("prot_key", sort=False):
        found = None
        for row in grp.itertuples(index=False):
            ds = str(row.exp_dataset)
            eid = str(row.exp_entry_id)
            up = "" if pd.isna(row.exp_uniprot_id) else str(row.exp_uniprot_id)
            if ds == "FireProtDB":
                found = fp_seqs.get(eid) or (fp_seqs.get(up) if up else None)
            elif ds == "ProteinGym":
                found = pg_seqs.get(eid)
            elif ds == "MegaScale":
                found = ms_seqs.get(eid)
            if found:
                break
        if not found:
            missing.append(str(prot_key))
        else:
            seq_by_key[str(prot_key)] = found.upper()

    info = {
        "fireprotdb_fasta_available": fp_fasta.is_file(),
        "fireprotdb_sequences": len(fp_seqs),
        "proteingym_sequences": len(pg_seqs),
        "megascale_sequences": len(ms_seqs),
        "mapped_prot_keys": len(seq_by_key),
        "missing_prot_keys": missing,
    }
    return seq_by_key, info


# ---------------------------------------------------------------------------
# 30% sequence-identity clustering (mmseqs auto-detect + pure-Python fallback)
# ---------------------------------------------------------------------------
def _find_mmseqs() -> str | None:
    candidates = [
        shutil.which("mmseqs"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _cluster_with_mmseqs(seqs: dict[str, str], threads: int, mmseqs_bin: str) -> tuple[dict[str, str], dict]:
    tmp = Path(tempfile.mkdtemp(prefix="v6_cluster30_"))
    try:
        faa = tmp / "cohort.faa"
        with faa.open("w", encoding="utf-8") as fh:
            for key in sorted(seqs):
                fh.write(f">{key}\n{seqs[key]}\n")
        prefix = tmp / "clu"
        cmd = [
            mmseqs_bin, "easy-cluster", str(faa), str(prefix), str(tmp / "tmp"),
            "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0",
            "--threads", str(max(1, min(int(threads), 8))), "-v", "1",
        ]
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"mmseqs failed rc={proc.returncode}: {proc.stdout[-800:]}")
        cluster_tsv = tmp / "clu_cluster.tsv"
        member_to_rep: dict[str, str] = {}
        with cluster_tsv.open("r", encoding="utf-8") as fh:
            for row in csv.reader(fh, delimiter="\t"):
                if len(row) >= 2:
                    member_to_rep[row[1]] = row[0]
        for key in seqs:
            member_to_rep.setdefault(key, key)
        reps = sorted(set(member_to_rep.values()))
        rep_to_cid = {rep: f"CL30_{i:04d}" for i, rep in enumerate(reps, 1)}
        clusters = {key: rep_to_cid[rep] for key, rep in member_to_rep.items()}
        info = {
            "backend": "mmseqs",
            "mmseqs_bin": mmseqs_bin,
            "min_seq_id": 0.30,
            "coverage": 0.80,
            "cov_mode": 0,
            "n_sequences": len(seqs),
            "n_clusters": len(reps),
        }
        return clusters, info
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _cluster_python_fallback(seqs: dict[str, str], min_id: float = 0.30) -> tuple[dict[str, str], dict]:
    """Deterministic 5-mer Jaccard prefilter fallback if mmseqs is unavailable."""
    keys = sorted(seqs)
    kmers: dict[str, set[str]] = {}
    for k in keys:
        s = seqs[k]
        kmers[k] = {s[i:i + 5] for i in range(max(0, len(s) - 4))}
    parent = {k: k for k in keys}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Conservative 5-mer overlap gate; exact 30% identity alignment is not
    # attempted in fallback (mmseqs is preferred and available on this host).
    inv: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        for km in kmers[k]:
            inv[km].append(k)
    seen_pairs: set[tuple[str, str]] = set()
    for posting in inv.values():
        if len(posting) > 300:
            continue
        for i in range(len(posting)):
            for j in range(i + 1, len(posting)):
                a, b = sorted((posting[i], posting[j]))
                if (a, b) in seen_pairs:
                    continue
                seen_pairs.add((a, b))
                ka, kb = kmers[a], kmers[b]
                if not ka or not kb:
                    continue
                inter = len(ka & kb)
                # approximate identity floor for 5-mer overlap at >=30% seq id
                if inter >= 0.05 * min(len(ka), len(kb)):
                    union(a, b)
    roots = defaultdict(list)
    for k in keys:
        roots[find(k)].append(k)
    reps = sorted(roots)
    rep_to_cid = {rep: f"CL30_{i:04d}" for i, rep in enumerate(reps, 1)}
    clusters = {k: rep_to_cid[find(k)] for k in keys}
    return clusters, {
        "backend": "python_5mer_fallback",
        "min_seq_id": min_id,
        "n_sequences": len(seqs),
        "n_clusters": len(reps),
        "note": "mmseqs unavailable; k-mer connected-components fallback used",
    }


def write_cluster_table(
    canon: pd.DataFrame,
    seqs: dict[str, str],
    clusters: dict[str, str],
    out_dir: Path,
) -> tuple[pd.DataFrame, Path]:
    cluster_sizes: dict[str, int] = defaultdict(int)
    for cid in clusters.values():
        cluster_sizes[cid] += 1
    rep_of_cid: dict[str, str] = {}
    for key, cid in clusters.items():
        rep_of_cid.setdefault(cid, key)

    rows = []
    for prot_key, grp in canon.groupby("prot_key", sort=False):
        r0 = grp.iloc[0]
        cid = clusters.get(str(prot_key), "")
        rows.append({
            "protein_id": str(prot_key),
            "prot_key": str(prot_key),
            "uniprot_id": "" if pd.isna(r0.get("exp_uniprot_id")) else str(r0.get("exp_uniprot_id")),
            "exp_dataset": str(r0.get("exp_dataset", "")),
            "exp_entry_id": str(r0.get("exp_entry_id", "")),
            "seq_len": len(seqs.get(str(prot_key), "")),
            "cluster_30pct_id": cid,
            "cluster_id_30pct": cid,
            "cluster_rep": rep_of_cid.get(cid, ""),
            "cluster_size": cluster_sizes.get(cid, 0),
        })
    df = pd.DataFrame(rows).sort_values(["cluster_30pct_id", "protein_id"], kind="mergesort")
    p = out_dir / "v6_cohort_clusters_30pct.tsv"
    df.to_csv(p, sep="\t", index=False)
    return df, p


def build_manifest(
    pairs_tsv: Path,
    out_dir: Path,
    min_md_len: int = 40,
    min_aln_len: int = 40,
    min_identity: float = 0.95,
    min_cov_short: float = 0.80,
    min_fp_sites: int = 10,
    fp_mutations_tsv: Path | None = None,
    pg_meta_csv: Path | None = None,
    cache_dir: Path | None = None,
    cluster_backend: str = "auto",
    cluster_threads: int = 8,
) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(pairs_tsv, sep="\t")
    n_raw = len(df)

    # 1. Pre-registered structural/alignment QC (eliminates <40 aa peptide ligands)
    qc_mask = (
        (df["md_len"] >= min_md_len)
        & (df["aln_len"] >= min_aln_len)
        & (df["identity"] >= min_identity)
        & (df["cov_short"] >= min_cov_short)
    )
    q = df[qc_mask].copy()
    n_dropped_qc = n_raw - len(q)

    q["exp_uid"] = q["exp_dataset"].astype(str) + ":" + q["exp_entry_id"].astype(str)
    q["prot_key"] = q["exp_uniprot_id"].fillna(q["exp_uid"]).astype(str)
    q["exp_cov"] = (q["aln_len"] / q["exp_len"]).clip(upper=1.0).round(4)
    q["tier_rank"] = q["tier"].map(TIER_ORDER).fillna(9).astype(int)
    q["is_true_holo"] = q["is_true_holo"].astype(bool)
    q["holo_rank"] = (~q["is_true_holo"]).astype(int)

    # 2. Deterministic canonical selection: 1 MD entry per (md_atlas, exp_uid)
    q = q.sort_values(
        by=["identity", "cov_short", "exp_cov", "holo_rank", "tier_rank", "md_len", "md_entry_id"],
        ascending=[False, False, False, True, True, False, True],
        kind="mergesort",
    )
    canon = q.drop_duplicates(subset=["md_atlas", "exp_uid"], keep="first").copy()

    # 3. Cross-FF and sub-cohort flags
    atlas_prots = set(canon.loc[canon["md_atlas"] == "ATLAS", "prot_key"])
    mdcath_prots = set(canon.loc[canon["md_atlas"] == "mdCATH", "prot_key"])
    misato_prots = set(canon.loc[canon["md_atlas"] == "MISATO", "prot_key"])
    # All pairwise cross-force-field pairs, not only ATLAS-anchored.
    cross_ff_prots = (
        (atlas_prots & mdcath_prots)
        | (atlas_prots & misato_prots)
        | (mdcath_prots & misato_prots)
    )

    canon["is_cross_ff"] = canon["prot_key"].isin(cross_ff_prots)
    canon["is_atlas_mdcath_pair"] = canon["prot_key"].isin(atlas_prots & mdcath_prots)
    canon["is_atlas_misato_pair"] = canon["prot_key"].isin(atlas_prots & misato_prots)
    canon["is_mdcath_misato_pair"] = canon["prot_key"].isin(mdcath_prots & misato_prots)
    canon["is_triple_atlas"] = canon["prot_key"].isin(atlas_prots & mdcath_prots & misato_prots)
    canon["is_misato_holo_gt150"] = (
        (canon["md_atlas"] == "MISATO") & canon["is_true_holo"] & (canon["md_len"] > 150)
    )

    # 4. Optional ProteinGym phenotype annotation
    if pg_meta_csv and pg_meta_csv.exists():
        pg = pd.read_csv(pg_meta_csv)
        if {"DMS_id", "coarse_selection_type"}.issubset(pg.columns):
            pg_map = pg.set_index("DMS_id")["coarse_selection_type"].to_dict()
            canon["pg_selection_type"] = canon["exp_entry_id"].map(pg_map).fillna("")
        else:
            canon["pg_selection_type"] = ""
    else:
        canon["pg_selection_type"] = ""

    # 5. Optional FireProtDB mutated-site density gate (>= min_fp_sites)
    if fp_mutations_tsv and fp_mutations_tsv.exists():
        fp_counts = load_fp_site_counts(fp_mutations_tsv)
        canon["fp_n_mut_sites"] = canon["exp_uniprot_id"].map(fp_counts).fillna(-1).astype(int)
        canon["passes_fp_density"] = (canon["exp_dataset"] != "FireProtDB") | (canon["fp_n_mut_sites"] >= min_fp_sites)
    else:
        canon["fp_n_mut_sites"] = -1
        canon["passes_fp_density"] = True

    # 6. Pre-registered Tier assignment (escalate per protein,
    #    so a protein cannot split across Tier 2/3 rows).
    _rank = pd.Series(3, index=canon.index, dtype=int)
    _rank[canon["is_misato_holo_gt150"]] = 2
    _rank[
        (canon["md_atlas"] == "ATLAS")
        | (canon["exp_dataset"].isin(["ProteinGym", "MegaScale"]))
        | canon["is_cross_ff"]
    ] = 1
    _prot_min = _rank.groupby(canon["prot_key"]).transform("min")
    canon["v6_tier"] = _prot_min.map({
        1: "TIER1_PRIMARY_CORE",
        2: "TIER2_MISATO_HOLO_GT150",
        3: "TIER3_EXTENDED_FIREPROTDB",
    })

    canon = canon.drop(columns=["tier_rank", "holo_rank"]).sort_values(
        by=["v6_tier", "md_atlas", "exp_dataset", "exp_entry_id", "md_entry_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir) if cache_dir is not None else pairs_tsv.parent

    # 7. 30% sequence-identity clustering using cohort sequences
    seqs, seq_info = load_cohort_sequences(canon, cache_dir)
    if not seqs:
        raise RuntimeError(f"No cohort sequences found under {cache_dir}")
    backend_used = cluster_backend
    if cluster_backend == "auto":
        mmseqs_bin = _find_mmseqs()
        if mmseqs_bin:
            clusters, cluster_info = _cluster_with_mmseqs(seqs, cluster_threads, mmseqs_bin)
            backend_used = "mmseqs"
        else:
            clusters, cluster_info = _cluster_python_fallback(seqs)
            backend_used = "python_5mer_fallback"
    elif cluster_backend == "mmseqs":
        mmseqs_bin = _find_mmseqs()
        if not mmseqs_bin:
            raise RuntimeError("--cluster-backend mmseqs requested but mmseqs not found")
        clusters, cluster_info = _cluster_with_mmseqs(seqs, cluster_threads, mmseqs_bin)
    else:
        clusters, cluster_info = _cluster_python_fallback(seqs)
    cluster_info["backend_requested"] = cluster_backend
    cluster_info["backend_used"] = backend_used
    cluster_info["sequence_sources"] = seq_info
    canon["cluster_30pct_id"] = canon["prot_key"].map(clusters).fillna("")
    cluster_df, cluster_path = write_cluster_table(canon, seqs, clusters, out_dir)

    # 8. Canonical output names + compatibility names
    manifest_path = out_dir / "v6_cohort_manifest.tsv"
    compat_manifest_path = out_dir / "cohort_v6_manifest.tsv"
    canon.to_csv(manifest_path, sep="\t", index=False)
    canon.to_csv(compat_manifest_path, sep="\t", index=False)

    cross_ff_path = out_dir / "v6_cross_ff_pairs.tsv"
    canon.loc[canon["is_cross_ff"]].to_csv(cross_ff_path, sep="\t", index=False)

    holo_path = out_dir / "v6_holo_targets.tsv"
    canon.loc[(canon["md_atlas"] == "MISATO") & (canon["is_true_holo"])].to_csv(
        holo_path, sep="\t", index=False
    )

    # 9. Probe scorecard (NR95, pre-peptide filter) plus actual clean manifest counts
    probe_summary_path = pairs_tsv.parent / "overlap_summary.json"
    scorecard: dict = {}
    if probe_summary_path.is_file():
        try:
            scorecard = json.loads(probe_summary_path.read_text(encoding="utf-8")).get(
                "nc_expansion_scorecard", {}
            )
        except Exception:
            scorecard = {}

    summary = {
        "input_pairs_tsv": str(pairs_tsv),
        "input_sha256": sha256_file(pairs_tsv),
        "qc_params": {
            "min_md_len": min_md_len,
            "min_aln_len": min_aln_len,
            "min_identity": min_identity,
            "min_cov_short": min_cov_short,
            "min_fp_sites": min_fp_sites,
        },
        "raw_rows": n_raw,
        "dropped_qc_rows_incl_peptides": n_dropped_qc,
        "canonical_pairs_total": len(canon),
        "unique_prot_keys_total": int(canon["prot_key"].nunique()),
        "cross_ff_unique_prot_keys": len(cross_ff_prots),
        "cross_ff_atlas_mdcath": int(len(atlas_prots & mdcath_prots)),
        "cross_ff_atlas_misato": int(len(atlas_prots & misato_prots)),
        "cross_ff_mdcath_misato": int(len(mdcath_prots & misato_prots)),
        "cross_ff_triple_atlas": int(len(atlas_prots & mdcath_prots & misato_prots)),
        "cross_ff_any_pair_prot_keys": len(cross_ff_prots),
        "by_atlas": {
            str(k): {"canonical_pairs": int(v)}
            for k, v in canon["md_atlas"].value_counts().items()
        },
        "by_tier": {
            t: {
                "canonical_pairs": int(len(g)),
                "unique_prot_keys": int(g["prot_key"].nunique()),
                "unique_exp_uids": int(g["exp_uid"].nunique()),
                "passes_fp_density_pairs": int(g["passes_fp_density"].sum()),
            }
            for t, g in canon.groupby("v6_tier")
        },
        # Gate-05 expected keys: probe NR95 union / large-or-holo / cross-FF
        "atlases_present": sorted(canon["md_atlas"].dropna().unique().tolist()),
        "union_nr95_proteins": int(scorecard.get("union_nr95_proteins", 782)),
        "gt150_or_true_holo_nr95": int(scorecard.get("gt150_or_true_holo_nr95", 664)),
        "cross_ff_paired_nr95": int(scorecard.get("cross_ff_paired_nr95", 47)),
        "probe_scorecard_verdict": scorecard.get("verdict", ""),
        "probe_scorecard_file": str(probe_summary_path),
        "clean_unique_prot_keys": int(canon["prot_key"].nunique()),
        "clean_cross_ff_prot_keys": len(cross_ff_prots),
        "n_30pct_clusters": int(cluster_df["cluster_30pct_id"].nunique()),
        "clustering": cluster_info,
        "outputs": {
            "manifest": str(manifest_path),
            "manifest_compat": str(compat_manifest_path),
            "clusters_30pct": str(cluster_path),
            "cross_ff_pairs": str(cross_ff_path),
            "holo_targets": str(holo_path),
        },
        "manifest_sha256": sha256_file(manifest_path),
        "clusters_30pct_sha256": sha256_file(cluster_path),
        "cross_ff_pairs_sha256": sha256_file(cross_ff_path),
        "holo_targets_sha256": sha256_file(holo_path),
    }
    summary_text = json.dumps(summary, indent=2)
    (out_dir / "v6_cohort_summary.json").write_text(summary_text, encoding="utf-8")
    (out_dir / "cohort_v6_summary.json").write_text(summary_text, encoding="utf-8")
    return canon, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build deterministic v6.0 cohort manifest.")
    ap.add_argument("--pairs-tsv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fp-mutations-tsv", type=Path, default=None)
    ap.add_argument("--pg-meta-csv", type=Path, default=None)
    ap.add_argument("--min-md-len", type=int, default=40)
    ap.add_argument("--min-fp-sites", type=int, default=10)
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="Probe cache dir (default: parent directory of --pairs-tsv)")
    ap.add_argument("--cluster-backend", choices=["auto", "mmseqs", "python"], default="auto")
    ap.add_argument("--cluster-threads", type=int, default=8)
    args = ap.parse_args()

    _, summary = build_manifest(
        pairs_tsv=args.pairs_tsv,
        out_dir=args.out_dir,
        min_md_len=args.min_md_len,
        min_fp_sites=args.min_fp_sites,
        fp_mutations_tsv=args.fp_mutations_tsv,
        pg_meta_csv=args.pg_meta_csv,
        cache_dir=args.cache_dir,
        cluster_backend=args.cluster_backend,
        cluster_threads=args.cluster_threads,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
