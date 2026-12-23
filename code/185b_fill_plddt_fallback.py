#!/usr/bin/env python3
"""
185b_fill_plddt_fallback.py — Zero-Contamination Pure-CPU pLDDT Recovery (v6.1)

Replaces the Phase 2 stubbed script that silently copied crystallographic X-ray
B-factors (polarity-inverted vs. AlphaFold2 pLDDT) into `afdb_plddt`.

Strict 3-Tier Real-pLDDT Hierarchy (NEVER copies crystal B-factors or global medians):
  Tier 1: Local `data/v6/atlas_features.parquet` genuine AF2 pLDDT (0 network).
  Tier 2: Live UniProt mnemonic -> primaryAccession + AlphaFold DB v6 API `plddtDocUrl`
          with persistent JSON cache (`data/v6/afdb_plddt_cache.json`).
  Tier 3: Local `overlap_probe_cache/AlphaFold_model_PDBs.zip` (AlphaFold PDBs only;
          verified range [0, 100], median > 50, non-constant).
  Tier 4: Any remaining unmapped structure stays NaN (`plddt_source = "unmapped_no_afdb"`).

Mandatory Built-In Polarity Gate:
  - Asserts 0 rows come from `pdb_ca_bfactor` or `global_median_fallback`.
  - Cross-checks against `stage_static.tsv` (`rsa`) and asserts
    `spearmanr(afdb_plddt, -rsa) > 0.15` (higher pLDDT = more buried/ordered).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

try:
    import importlib
    g185 = importlib.import_module("185_run_modern_baselines_v6")
except Exception as exc:
    raise RuntimeError(f"Failed to import 185_run_modern_baselines_v6: {exc}") from exc


FORBIDDEN_SOURCES = {"pdb_ca_bfactor", "global_median_fallback", "bfactor_fallback", "afzip_bfactor"}


def load_cache(cache_path: Path) -> Dict[str, dict]:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(cache_path: Path, cache: Dict[str, dict]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(cache_path)


def resolve_uniprot_accession(
    raw_id: str,
    session: requests.Session,
    cache: Dict[str, dict],
) -> Optional[str]:
    """Resolve a UniProt accession or ProteinGym mnemonic (e.g. BLAT_ECOLX) to primaryAccession."""
    key = str(raw_id or "").strip()
    if not key or key.lower() in {"nan", "none", "unknown"}:
        return None
    # Explicit PDB cross-reference lookup (for legacy manifest rows whose uniprot_id is a PDB code)
    if key.startswith("pdbxref::"):
        pdb_code = key.split("::", 1)[1].strip().lower()
        if not pdb_code:
            return None
        ck_pdb = f"pdbxref::{pdb_code}"
        if ck_pdb in cache:
            return cache[ck_pdb].get("acc")
        try:
            url = (
                "https://rest.uniprot.org/uniprotkb/search?"
                f"query=xref:pdb-{pdb_code}&format=tsv&fields=accession,reviewed&size=10"
            )
            r = session.get(url, timeout=15)
            if r.status_code == 200 and r.text.strip():
                lines = r.text.strip().splitlines()
                hdr = lines[0].split("\t")
                rows = [ln.split("\t") for ln in lines[1:] if ln.strip()]
                acc_pick = None
                for row in rows:
                    rec = dict(zip(hdr, row))
                    if str(rec.get("Reviewed", "")).lower() == "reviewed":
                        acc_pick = rec.get("Entry")
                        break
                if acc_pick is None and rows:
                    acc_pick = dict(zip(hdr, rows[0])).get("Entry")
                cache[ck_pdb] = {"acc": acc_pick}
                return acc_pick
        except Exception:
            pass
        cache[ck_pdb] = {"acc": None}
        return None
    # Strip trailing assay descriptors if a ProteinGym entry name slipped through
    token = key.split("_")[0] + "_" + key.split("_")[1] if key.count("_") >= 2 else key
    ckey = f"up::{token}"
    if ckey in cache:
        return cache[ckey].get("acc")

    # Standard 6- or 10-char UniProt accession pattern
    if "_" not in token and len(token) in (6, 10) and token[0].isalnum():
        cache[ckey] = {"acc": token}
        return token

    url = f"https://rest.uniprot.org/uniprotkb/{token}.json"
    try:
        r = session.get(url, timeout=15)
        if r.status_code == 200:
            acc = r.json().get("primaryAccession")
            cache[ckey] = {"acc": acc}
            return acc
    except Exception:
        pass
    cache[ckey] = {"acc": None}
    return None


def fetch_afdb_plddt(
    acc: str,
    session: requests.Session,
    cache: Dict[str, dict],
) -> Tuple[Optional[str], Optional[List[float]]]:
    """Fetch AlphaFold DB v6 sequence + per-residue confidenceScore (pLDDT 0-100)."""
    ckey = f"afdb::{acc}"
    if ckey in cache:
        entry = cache[ckey]
        return entry.get("seq"), entry.get("scores")

    meta_url = f"https://alphafold.ebi.ac.uk/api/prediction/{acc}"
    try:
        r = session.get(meta_url, timeout=20)
        if r.status_code != 200:
            cache[ckey] = {"seq": None, "scores": None}
            return None, None
        payload = r.json()
        if isinstance(payload, list) and payload:
            rec = payload[0]
        elif isinstance(payload, dict):
            rec = payload
        else:
            cache[ckey] = {"seq": None, "scores": None}
            return None, None

        seq = rec.get("uniprotSequence")
        plddt_url = rec.get("plddtDocUrl")
        if not plddt_url:
            cache[ckey] = {"seq": None, "scores": None}
            return None, None

        r2 = session.get(plddt_url, timeout=20)
        if r2.status_code != 200:
            cache[ckey] = {"seq": None, "scores": None}
            return None, None
        doc = r2.json()
        scores = doc.get("confidenceScore")
        if isinstance(scores, list) and len(scores) >= 10:
            scores_f = [float(x) for x in scores]
            cache[ckey] = {"seq": seq, "scores": scores_f}
            return seq, scores_f
    except Exception:
        pass

    cache[ckey] = {"seq": None, "scores": None}
    return None, None


def load_atlas_local_plddt(atlas_parquet: Path) -> Dict[Tuple[str, int], float]:
    """Tier 1: Load genuine AF2 pLDDT from local ATLAS features parquet."""
    if not atlas_parquet.exists():
        return {}
    df = pd.read_parquet(atlas_parquet)
    col_entry = "md_entry_id" if "md_entry_id" in df.columns else "protein_id"
    col_pos = "pdb_resseq" if "pdb_resseq" in df.columns else "resseq"
    col_p = next((c for c in ("plddt", "afdb_plddt", "pLDDT") if c in df.columns), None)
    if col_p is None or col_entry not in df.columns or col_pos not in df.columns:
        return {}
    sub = df[[col_entry, col_pos, col_p]].dropna()
    out: Dict[Tuple[str, int], float] = {}
    for entry, pos, val in zip(sub[col_entry], sub[col_pos], sub[col_p]):
        v = float(val)
        if 0.0 <= v <= 100.0:
            out[(str(entry), int(pos))] = v
    return out


def load_afzip_plddt(afzip_path: Path) -> Dict[str, Tuple[str, List[float]]]:
    """Tier 3: Extract genuine AlphaFold pLDDT from MegaScale AlphaFold_model_PDBs.zip."""
    if not afzip_path.exists():
        return {}
    out: Dict[str, Tuple[str, List[float]]] = {}
    aa3to1 = g185.AA3_TO_1 if hasattr(g185, "AA3_TO_1") else {
        "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
        "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
        "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
        "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    }
    with zipfile.ZipFile(afzip_path, "r") as zf:
        for member in zf.namelist():
            if not member.endswith(".pdb"):
                continue
            stem = Path(member).stem
            seq_chars: List[str] = []
            bfacs: List[float] = []
            seen_res = set()
            with zf.open(member) as fh:
                for raw in io.TextIOWrapper(fh, encoding="utf-8", errors="ignore"):
                    if not raw.startswith("ATOM  ") or raw[12:16].strip() != "CA":
                        continue
                    rkey = (raw[21:22], raw[22:27])
                    if rkey in seen_res:
                        continue
                    seen_res.add(rkey)
                    resn = raw[17:20].strip()
                    seq_chars.append(aa3to1.get(resn, "X"))
                    try:
                        bfacs.append(float(raw[60:66]))
                    except ValueError:
                        bfacs.append(np.nan)
            arr = np.asarray(bfacs, dtype=float)
            fin = arr[np.isfinite(arr)]
            # Strict AlphaFold pLDDT sanity check (never accept crystal B-factors or constants)
            if (
                len(fin) >= 15
                and float(fin.min()) >= 0.0
                and float(fin.max()) <= 100.0
                and float(np.median(fin)) >= 50.0
                and float(np.std(fin)) > 0.5
            ):
                out[stem] = ("".join(seq_chars), [float(x) for x in arr])
                # Also index by 4-char PDB stem prefix if present
                short = stem.split(".")[0].split("_")[0]
                out.setdefault(short, ("".join(seq_chars), [float(x) for x in arr]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-CPU zero-contamination pLDDT recovery (v6.1).")
    ap.add_argument("--stage", type=Path, default=Path("results/v6_baselines/stage_plddt.tsv"))
    ap.add_argument("--static-stage", type=Path, default=Path("results/v6_baselines/stage_static.tsv"))
    ap.add_argument("--manifest", type=Path, default=Path("data/v6/v6_manifest_for_185.tsv"))
    ap.add_argument("--cohort-manifest", type=Path, default=Path("data/v6/v6_cohort_manifest.tsv"))
    ap.add_argument("--atlas-features", type=Path, default=Path("data/v6/atlas_features.parquet"))
    ap.add_argument("--afzip", type=Path, default=Path("overlap_probe_cache/AlphaFold_model_PDBs.zip"))
    ap.add_argument("--cache", type=Path, default=Path("data/v6/afdb_plddt_cache.json"))
    ap.add_argument("--audit-out", type=Path, default=Path("results/v6_baselines/plddt_fill_audit.json"))
    ap.add_argument("--forbid-crystal-bfactor", action="store_true", default=True)
    args = ap.parse_args()

    df = pd.read_csv(args.stage, sep="\t")
    man = pd.read_csv(args.manifest, sep="\t")

    if "plddt_source" not in df.columns:
        df["plddt_source"] = np.where(df["afdb_plddt"].notna(), "afdb_api_prior", "missing")

    # 0. Purge ANY previously contaminated crystal B-factor or global-median rows
    corrupt_mask = df["plddt_source"].isin(FORBIDDEN_SOURCES)
    # Also detect unlabeled B-factor contamination (protein-level median < 50 or constant 0/100)
    if args.static_stage.exists():
        st = pd.read_csv(args.static_stage, sep="\t", usecols=["protein_id", "pdb_resseq", "rsa"])
        chk = df[["protein_id", "pdb_resseq", "afdb_plddt"]].merge(
            st, on=["protein_id", "pdb_resseq"], how="left"
        )
        bad_pids = set()
        for pid, g in chk.groupby("protein_id"):
            vals = g["afdb_plddt"].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            if np.nanstd(vals) < 1e-6 or float(np.nanmedian(vals)) < 45.0:
                bad_pids.add(pid)
                continue
            sub = g.dropna(subset=["afdb_plddt", "rsa"])
            if len(sub) >= 15 and sub["rsa"].nunique() > 1 and sub["afdb_plddt"].nunique() > 1:
                rho = spearmanr(sub["afdb_plddt"], sub["rsa"]).statistic
                if np.isfinite(rho) and rho > 0.15:
                    bad_pids.add(pid)
        corrupt_mask = corrupt_mask | df["protein_id"].isin(bad_pids)

    n_purged = int(corrupt_mask.sum())
    df.loc[corrupt_mask, "afdb_plddt"] = np.nan
    df.loc[corrupt_mask, "plddt_source"] = "missing"
    rows_valid_before = int(df["afdb_plddt"].notna().sum())

    # Map manifest metadata
    man_map = man.drop_duplicates("protein_id").set_index("protein_id").to_dict(orient="index")
    # Extended cohort manifest carries exp_uniprot_id / exp_entry_id / md_pdb_id, which lets us
    # recover UniProt entry names (e.g. SC6A4_HUMAN, HSP82_YEAST) for gene-symbol manifest rows.
    coh_map: Dict[str, dict] = {}
    if args.cohort_manifest.is_file():
        try:
            _cm = pd.read_csv(args.cohort_manifest, sep="\t", dtype=str)
            for _pid, _grp in _cm.groupby("md_entry_id", sort=False):
                coh_map[str(_pid)] = {
                    "exp_entry_ids": sorted(set(_grp.get("exp_entry_id", pd.Series(dtype=str)).dropna().astype(str))),
                    "exp_uniprot_ids": sorted(set(_grp.get("exp_uniprot_id", pd.Series(dtype=str)).dropna().astype(str))),
                    "md_pdb_id": str(_grp.get("md_pdb_id", pd.Series([""])).dropna().iloc[0]) if "md_pdb_id" in _grp.columns and _grp["md_pdb_id"].notna().any() else "",
                }
        except Exception:
            coh_map = {}

    # Tier 1: Local ATLAS pLDDT
    atlas_map = load_atlas_local_plddt(args.atlas_features)
    t1_filled = 0
    if atlas_map:
        miss = df["afdb_plddt"].isna()
        for idx in df.index[miss]:
            key = (str(df.at[idx, "protein_id"]), int(df.at[idx, "pdb_resseq"]))
            if key in atlas_map:
                df.at[idx, "afdb_plddt"] = atlas_map[key]
                df.at[idx, "plddt_source"] = "atlas_af2_local"
                t1_filled += 1

    # Tier 2: Live UniProt + AFDB v6 API
    cache = load_cache(args.cache)
    session = requests.Session()
    session.headers.update({"User-Agent": "MeltSlopeDyn-v6.1-pLDDT-Audit/1.0"})
    t2_filled = 0
    t2_prots = 0

    still_miss = df["afdb_plddt"].isna()
    for pid, g in df[still_miss].groupby("protein_id"):
        meta = man_map.get(pid, {})
        cand_ids: List[str] = []
        def _add_cand(v):
            s = str(v or "").strip()
            if s and s.lower() not in {"nan", "none"} and s not in cand_ids:
                cand_ids.append(s)
        _add_cand(meta.get("uniprot_id"))
        _add_cand(meta.get("exp_entry_id"))
        coh = coh_map.get(str(pid), {})
        for _u in coh.get("exp_uniprot_ids", []):
            _add_cand(_u)
        for _ee in coh.get("exp_entry_ids", []):
            _add_cand(_ee)
            _parts = _ee.split("_")
            if len(_parts) >= 2 and len(_parts[1]) >= 4 and _parts[1].isupper():
                _add_cand(f"{_parts[0]}_{_parts[1]}")
        _pdb_id = str(coh.get("md_pdb_id") or "").strip()
        if len(_pdb_id) == 4:
            _add_cand(f"pdbxref::{_pdb_id}")
        if len(str(pid)[:4]) == 4 and str(pid)[:4][0].isdigit():
            _add_cand(f"pdbxref::{str(pid)[:4]}")
        _add_cand(pid)
        acc = None
        for cid in cand_ids:
            acc = resolve_uniprot_accession(str(cid or ""), session, cache)
            if acc:
                break
        if not acc:
            continue
        up_seq, up_scores = fetch_afdb_plddt(acc, session, cache)
        if not up_seq or not up_scores:
            continue
        pdb_path = Path(str(meta.get("pdb_path", "")))
        ch = str(meta.get("chain_id", "A"))
        if not pdb_path.exists():
            continue
        res_df = g185.parse_pdb_chain(str(pdb_path), ch)
        if res_df.empty:
            continue
        pdb_seq = "".join(res_df["wt_aa"].tolist())
        try:
            mapped = g185.align_uniprot_to_pdb(pdb_seq, up_seq, np.asarray(up_scores, dtype=np.float64))
        except ValueError as exc:
            print(f"[WARN] Tier 2 skipped {pid}: {exc}", flush=True)
            continue
        if len(mapped) != len(res_df):
            continue
        pos_to_val = {
            int(rseq): float(val)
            for rseq, val in zip(res_df["pdb_resseq"].tolist(), mapped)
            if np.isfinite(val) and 0.0 <= float(val) <= 100.0
        }
        hit = 0
        for idx in g.index:
            val = pos_to_val.get(int(df.at[idx, "pdb_resseq"]))
            if val is not None:
                df.at[idx, "afdb_plddt"] = val
                df.at[idx, "plddt_source"] = "afdb_v6_api"
                hit += 1
        if hit > 0:
            t2_filled += hit
            t2_prots += 1
        time.sleep(0.05)

    save_cache(args.cache, cache)

    # Tier 3: Local AlphaFold PDB zip (strictly AF models, never crystal PDBs)
    afzip_map = load_afzip_plddt(args.afzip)
    t3_filled = 0
    still_miss = df["afdb_plddt"].isna()
    if afzip_map and still_miss.any():
        for pid, g in df[still_miss].groupby("protein_id"):
            meta = man_map.get(pid, {})
            entry = None
            for k in (pid, meta.get("exp_entry_id"), meta.get("uniprot_id"), str(pid)[:4]):
                if k and str(k) in afzip_map:
                    entry = afzip_map[str(k)]
                    break
            if entry is None:
                continue
            af_seq, af_scores = entry
            pdb_path = Path(str(meta.get("pdb_path", "")))
            ch = str(meta.get("chain_id", "A"))
            if not pdb_path.exists():
                continue
            res_df = g185.parse_pdb_chain(str(pdb_path), ch)
            if res_df.empty:
                continue
            pdb_seq = "".join(res_df["wt_aa"].tolist())
            try:
                mapped = g185.align_uniprot_to_pdb(pdb_seq, af_seq, np.asarray(af_scores, dtype=np.float64))
            except ValueError as exc:
                print(f"[WARN] Tier 3 skipped {pid}: {exc}", flush=True)
                continue
            if len(mapped) != len(res_df):
                continue
            pos_to_val = {
                int(rseq): float(val)
                for rseq, val in zip(res_df["pdb_resseq"].tolist(), mapped)
                if np.isfinite(val) and 0.0 <= float(val) <= 100.0
            }
            for idx in g.index:
                val = pos_to_val.get(int(df.at[idx, "pdb_resseq"]))
                if val is not None:
                    df.at[idx, "afdb_plddt"] = val
                    df.at[idx, "plddt_source"] = "afzip_af2_model"
                    t3_filled += 1

    # Tier 4: Explicitly label remaining unmapped residues (NEVER crystal B-factor)
    rem_miss = df["afdb_plddt"].isna()
    df.loc[rem_miss, "plddt_source"] = "unmapped_no_afdb"

    # Mandatory Anti-Contamination Assertions
    bad_src = int(df["plddt_source"].isin(FORBIDDEN_SOURCES).sum())
    assert bad_src == 0, f"Forbidden pLDDT source detected: {bad_src} rows"

    fin_vals = df["afdb_plddt"].dropna().to_numpy(dtype=float)
    assert len(fin_vals) > 0, "Zero valid pLDDT rows after recovery!"
    assert float(fin_vals.min()) >= 0.0 and float(fin_vals.max()) <= 100.0, "pLDDT out of [0, 100]"

    global_rho_neg_rsa = float("nan")
    med_prot_rho_neg_rsa = float("nan")
    if args.static_stage.exists():
        st = pd.read_csv(args.static_stage, sep="\t", usecols=["protein_id", "pdb_resseq", "rsa"])
        chk = df[["protein_id", "pdb_resseq", "afdb_plddt"]].merge(
            st, on=["protein_id", "pdb_resseq"], how="inner"
        ).dropna()
        global_rho_neg_rsa = float(spearmanr(chk["afdb_plddt"], -chk["rsa"]).statistic)
        prot_rhos = [
            float(spearmanr(g["afdb_plddt"], -g["rsa"]).statistic)
            for _, g in chk.groupby("protein_id")
            if len(g) >= 15 and g["afdb_plddt"].nunique() > 1 and g["rsa"].nunique() > 1
        ]
        med_prot_rho_neg_rsa = float(np.nanmedian(prot_rhos)) if prot_rhos else float("nan")
        assert global_rho_neg_rsa > 0.15, (
            f"pLDDT sign polarity gate FAILED: global spearmanr(plddt, -rsa)={global_rho_neg_rsa:.4f} <= 0.15"
        )
        assert med_prot_rho_neg_rsa > 0.20, (
            f"pLDDT median within-protein polarity gate FAILED: {med_prot_rho_neg_rsa:.4f} <= 0.20"
        )

    # Save cleaned stage_plddt.tsv and audit JSON
    df.to_csv(args.stage, sep="\t", index=False)
    audit = {
        "rows_total": int(len(df)),
        "rows_purged_corrupt": n_purged,
        "rows_valid_before_fill": rows_valid_before,
        "rows_valid_after_fill": int(df["afdb_plddt"].notna().sum()),
        "rows_unmapped_no_afdb": int(rem_miss.sum()),
        "coverage_fraction": round(float(df["afdb_plddt"].notna().mean()), 6),
        "tier1_atlas_local_filled": t1_filled,
        "tier2_afdb_api_filled": t2_filled,
        "tier2_afdb_api_proteins": t2_prots,
        "tier3_afzip_filled": t3_filled,
        "forbidden_bfactor_rows": bad_src,
        "global_spearman_plddt_vs_neg_rsa": round(global_rho_neg_rsa, 4),
        "median_protein_spearman_plddt_vs_neg_rsa": round(med_prot_rho_neg_rsa, 4),
        "source_counts": {str(k): int(v) for k, v in df["plddt_source"].value_counts().items()},
        "status": "PASS",
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
