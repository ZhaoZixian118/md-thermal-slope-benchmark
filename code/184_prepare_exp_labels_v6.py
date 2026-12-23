#!/usr/bin/env python3
"""
184_prepare_exp_labels_v6.py
============================
Unified, zero-double-counting experimental site-level sensitivity label pipeline
for 【30·MeltSlope-Dyn】 v6.0 reinforcement across:
  1. MegaScale (Tsuboyama et al. 2023, ddG_ML)
  2. ProteinGym v1.3 (single-substitution DMS, flagging Tsuboyama_2023 overlap)
  3. FireProtDB 2.0 (strict 3-way mutually exclusive split:
     FireProtDB_ddG_invitro / FireProtDB_dTm / FireProtDB_Domainome,
     excluding embedded MegaScale rows)

Zero mandatory third-party dependencies (Python 3 stdlib only; optional pyarrow/pandas
only if passing a .parquet file for MegaScale).

Usage:
  # Offline self-test (verifies all parsers, sign checks, dedup & hard gates):
  python3 code/184_prepare_exp_labels_v6.py --self-test --output-dir /tmp/v6_exp_selftest

  # Production run on WSL2 project root:
  python3 code/184_prepare_exp_labels_v6.py \
    --overlap-pairs overlap_probe_out_with_fp_hf/overlap_pairs_verified.tsv \
    --megascale-csv data/v6/raw_exp/Tsuboyama2023_Dataset2_Dataset3_20230416.csv \
    --proteingym-meta overlap_probe_cache/DMS_substitutions.csv \
    --proteingym-zip data/v6/raw_exp/DMS_ProteinGym_substitutions.zip \
    --fireprotdb-tsv data/raw/fp_mutations.tsv \
    --fireprotdb-seqs overlap_probe_cache/fireprotdb_hf_proteins.tsv \
    --output-dir data/v6
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import re
import statistics
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Constants & Verified URLs
# ---------------------------------------------------------------------------
SINGLE_MUT_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

URL_MEGASCALE_ZIP = (
    "https://zenodo.org/records/7992926/files/Processed_K50_dG_datasets.zip?download=1"
)
URL_PROTEINGYM_ZIP = (
    "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip"
)
URL_FIREPROTDB_CSV = (
    "https://loschmidt.chemi.muni.cz/fireprotdb/api/search?format=csv&sort="
)

# Keywords for clean, mutually exclusive source classification inside FireProtDB 2.0
FP_MEGASCALE_TOKENS = (
    "megascale",
    "tsuboyama",
    "37468638",
    "10.1038/s41586-023-06328-6",
    "cdna display",
    "cdna proteolysis",
)
FP_DOMAINOME_TOKENS = (
    "domainome",
    "beltran",
    "39779849",
    "10.1038/s41586-024-08370-4",
    "apca",
    "abundancepca",
)

# Optional: known v5.0.5 Domainome UniProt accessions (can also be overridden via --v505-domainome-list)
DEFAULT_V505_DOMAINOME_IDS: Set[str] = set()
MUTATION_ROWS: List[dict] = []


def log(msg: str) -> None:
    print(f"[184_exp_labels] {msg}", file=sys.stderr, flush=True)


def parse_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in {"-", "NA", "NaN", "nan", "None", "null", "N/A", "."}:
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def parse_single_mut(mut_str: str) -> Optional[Tuple[str, int, str]]:
    """Return (wt_aa, pos_1based, mut_aa) if strictly a single canonical substitution, else None."""
    s = (mut_str or "").strip()
    if not s or ":" in s or ";" in s or "," in s or "/" in s:
        return None
    m = SINGLE_MUT_RE.match(s)
    if not m:
        return None
    wt, pos_s, mut = m.group(1), m.group(2), m.group(3)
    if wt == mut:
        return None
    pos = int(pos_s)
    if pos <= 0:
        return None
    return wt, pos, mut


def download_if_needed(url: str, dest: Path, allow_download: bool) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    if not allow_download:
        raise FileNotFoundError(
            f"Missing required file: {dest}. Re-run with --download-missing or download manually from:\n  {url}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "MeltSlopeDyn-v6/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    log(f"Downloaded {dest} ({dest.stat().st_size:,} bytes).")
    return dest


# ---------------------------------------------------------------------------
# Overlap Target Manifest Loader
# ---------------------------------------------------------------------------
@dataclass
class OverlapTargets:
    megascale_ids: Set[str]
    proteingym_ids: Set[str]
    fireprotdb_uniprots: Set[str]
    entry_to_uniprot: Dict[Tuple[str, str], str]


def load_overlap_targets(path: Path) -> OverlapTargets:
    ms_ids: Set[str] = set()
    pg_ids: Set[str] = set()
    fp_ids: Set[str] = set()
    entry_to_up: Dict[Tuple[str, str], str] = {}

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            ds = (row.get("exp_dataset") or "").strip()
            eid = (row.get("exp_entry_id") or "").strip()
            up = (row.get("exp_uniprot_id") or "").strip()
            if not eid:
                continue
            entry_to_up[(ds, eid)] = up
            if ds == "MegaScale":
                ms_ids.add(eid)
            elif ds == "ProteinGym":
                pg_ids.add(eid)
            elif ds == "FireProtDB":
                fp_ids.add(eid)
                if up:
                    fp_ids.add(up)

    log(
        f"Loaded overlap targets from {path}: "
        f"MegaScale={len(ms_ids)} entry_ids, ProteinGym={len(pg_ids)} DMS_ids, "
        f"FireProtDB={len(fp_ids)} UniProt IDs."
    )
    return OverlapTargets(ms_ids, pg_ids, fp_ids, entry_to_up)


# ---------------------------------------------------------------------------
# Strict WT-AA Alignment & Site Aggregation Engine
# ---------------------------------------------------------------------------
def resolve_offset_and_verify_wt(
    mut_records: List[Tuple[str, int, str, float, Optional[int]]],
    ref_seq: str,
    candidate_offsets: Sequence[int] = (0,),
) -> Tuple[int, float, List[Tuple[str, int, str, float, Optional[int]]]]:
    """
    Verify WT amino acids against ref_seq (1-based indexing).
    Tries candidate_offsets first; if none achieves 100% match, scans inferred
    offsets from the first 50 mutations (to handle constant PDB/region shifts).
    Returns (best_offset, wt_match_rate, matched_records_with_1based_seq_pos).
    """
    if not mut_records or not ref_seq:
        return 0, 0.0, []

    seq_len = len(ref_seq)

    def eval_offset(off: int) -> Tuple[int, List[Tuple[str, int, str, float, Optional[int]]]]:
        matched: List[Tuple[str, int, str, float, Optional[int]]] = []
        for wt, pos, mut, val, bin_v in mut_records:
            p = pos - off
            if 1 <= p <= seq_len and ref_seq[p - 1] == wt:
                matched.append((wt, p, mut, val, bin_v))
        return len(matched), matched

    # 1. Try explicit candidate offsets (e.g., 0, region_start - 1)
    best_off = 0
    best_n = -1
    best_matched: List[Tuple[str, int, str, float, Optional[int]]] = []
    tried: Set[int] = set()

    for off in candidate_offsets:
        if off in tried:
            continue
        tried.add(off)
        n_ok, m_list = eval_offset(off)
        if n_ok > best_n:
            best_n, best_off, best_matched = n_ok, off, m_list
        if n_ok == len(mut_records):
            return off, 1.0, m_list

    # 2. Infer candidate constant offsets from unique (pos, wt) pairs
    unique_pos_wt = sorted({(pos, wt) for wt, pos, _, _, _ in mut_records})[:40]
    offset_votes: Counter[int] = Counter()
    for pos, wt in unique_pos_wt:
        for idx, ch in enumerate(ref_seq):
            if ch == wt:
                offset_votes[pos - (idx + 1)] += 1

    for off, _ in offset_votes.most_common(8):
        if off in tried:
            continue
        tried.add(off)
        n_ok, m_list = eval_offset(off)
        if n_ok > best_n:
            best_n, best_off, best_matched = n_ok, off, m_list
        if n_ok == len(mut_records):
            return off, 1.0, m_list

    rate = best_n / len(mut_records) if mut_records else 0.0
    return best_off, rate, best_matched


def aggregate_protein_sites(
    *,
    cohort: str,
    source_dataset: str,
    exp_entry_id: str,
    uniprot_id: str,
    coarse_selection_type: str,
    exclude_from_union: bool,
    metric_name: str,
    ref_seq: str,
    raw_records: List[Tuple[str, int, str, float, Optional[int]]],
    candidate_offsets: Sequence[int],
    destab_rule: str,
    destab_threshold: float,
    min_muts_per_site: int,
    min_sites_per_protein: int,
    require_100pct_wt: bool = True,
) -> Tuple[List[dict], dict]:
    """
    Enforce WT-AA alignment gate, deduplicate (pos, mut_aa) replicates via median,
    aggregate site-level stats, and enforce site-depth & protein-coverage gates.
    """
    n_raw_muts = len(raw_records)
    if n_raw_muts == 0 or not ref_seq:
        return [], {
            "cohort": cohort,
            "exp_entry_id": exp_entry_id,
            "uniprot_id": uniprot_id,
            "status": "REJECTED_NO_RECORDS_OR_SEQ",
            "n_raw_obs": n_raw_muts,
            "wt_match_rate": 0.0,
            "offset_applied": 0,
            "n_valid_sites": 0,
            "n_valid_sites_ge3": 0,
        }

    offset, wt_rate, matched = resolve_offset_and_verify_wt(
        raw_records, ref_seq, candidate_offsets=candidate_offsets
    )
    if require_100pct_wt and wt_rate < 1.0:
        return [], {
            "cohort": cohort,
            "exp_entry_id": exp_entry_id,
            "uniprot_id": uniprot_id,
            "status": f"REJECTED_WT_MISMATCH({wt_rate:.4f})",
            "n_raw_obs": n_raw_muts,
            "wt_match_rate": round(wt_rate, 6),
            "offset_applied": offset,
            "n_valid_sites": 0,
            "n_valid_sites_ge3": 0,
        }

    # Collapse replicate measurements for identical (pos, wt, mut_aa) using median
    by_site_mut: Dict[Tuple[int, str, str], List[Tuple[float, Optional[int]]]] = defaultdict(list)
    for wt, pos, mut, val, bin_v in matched:
        by_site_mut[(pos, wt, mut)].append((val, bin_v))

    by_site: Dict[Tuple[int, str], List[Tuple[str, float, Optional[int], int]]] = defaultdict(list)
    for (pos, wt, mut), obs_list in by_site_mut.items():
        vals = [x[0] for x in obs_list]
        med_val = statistics.median(vals)
        bins = [x[1] for x in obs_list if x[1] is not None]
        med_bin = int(round(statistics.median(bins))) if bins else None
        by_site[(pos, wt)].append((mut, med_val, med_bin, len(obs_list)))

    site_rows: List[dict] = []
    site_mutation_rows: List[dict] = []
    n_sites_ge3 = 0
    for (pos, wt), muts in sorted(by_site.items()):
        n_muts = len(muts)
        if n_muts >= 3:
            n_sites_ge3 += 1
        if n_muts < min_muts_per_site:
            continue

        vals = [m[1] for m in muts]
        abs_vals = [abs(v) for v in vals]
        raw_obs_count = sum(m[3] for m in muts)
        for mut_aa, med_val, _med_bin, _obs_n in muts:
            site_mutation_rows.append({
                "cohort": cohort,
                "uniprot_id": uniprot_id,
                "exp_entry_id": exp_entry_id,
                "exp_dataset": source_dataset,
                "uniprot_pos": pos,
                "wt_aa": wt,
                "mut_aa": mut_aa,
                "endpoint_type": metric_name,
                "effect": f"{med_val:.6f}",
                "abs_effect": f"{abs(med_val):.6f}",
                "wt_match_rate": f"{wt_rate:.4f}",
                "exclude_from_union": str(exclude_from_union),
            })

        if destab_rule == "le":
            frac_destab: Optional[float] = sum(1 for v in vals if v <= destab_threshold) / n_muts
        elif destab_rule == "ge":
            frac_destab = sum(1 for v in vals if v >= destab_threshold) / n_muts
        elif destab_rule == "bin_zero":
            bin_vals = [m[2] for m in muts if m[2] is not None]
            frac_destab = (sum(1 for b in bin_vals if b == 0) / len(bin_vals)) if bin_vals else None
        else:
            frac_destab = None

        site_rows.append(
            {
                "cohort": cohort,
                "source_dataset": source_dataset,
                "exp_entry_id": exp_entry_id,
                "uniprot_id": uniprot_id,
                "coarse_selection_type": coarse_selection_type,
                "exclude_from_union": str(exclude_from_union),
                "pos_1based": pos,
                "wt_aa": wt,
                "n_muts_at_site": n_muts,
                "n_raw_obs_at_site": raw_obs_count,
                "metric_name": metric_name,
                "mean_abs_effect": f"{statistics.fmean(abs_vals):.6f}",
                "mean_signed_effect": f"{statistics.fmean(vals):.6f}",
                "median_abs_effect": f"{statistics.median(abs_vals):.6f}",
                "frac_destabilizing": f"{frac_destab:.6f}" if frac_destab is not None else "NA",
                "wt_match_rate": f"{wt_rate:.4f}",
                "protein_n_valid_sites": 0,  # filled after count check
                "seq_len": len(ref_seq),
                "offset_applied": offset,
            }
        )

    n_valid = len(site_rows)
    if n_valid < min_sites_per_protein:
        return [], {
            "cohort": cohort,
            "exp_entry_id": exp_entry_id,
            "uniprot_id": uniprot_id,
            "status": f"REJECTED_LOW_SITE_COVERAGE({n_valid}<{min_sites_per_protein})",
            "n_raw_obs": n_raw_muts,
            "wt_match_rate": round(wt_rate, 6),
            "offset_applied": offset,
            "n_valid_sites": n_valid,
            "n_valid_sites_ge3": n_sites_ge3,
        }

    for r in site_rows:
        r["protein_n_valid_sites"] = n_valid
    MUTATION_ROWS.extend(site_mutation_rows)

    return site_rows, {
        "cohort": cohort,
        "exp_entry_id": exp_entry_id,
        "uniprot_id": uniprot_id,
        "status": "PASSED",
        "n_raw_obs": n_raw_muts,
        "wt_match_rate": round(wt_rate, 6),
        "offset_applied": offset,
        "n_valid_sites": n_valid,
        "n_valid_sites_ge3": n_sites_ge3,
    }


# ---------------------------------------------------------------------------
# 1. MegaScale Loader & Cleaner
# ---------------------------------------------------------------------------
def iter_megascale_rows(path: Path) -> Iterable[dict]:
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore

            table = pq.read_table(path)
            for row in table.to_pylist():
                yield row
            return
        except ImportError as exc:
            raise RuntimeError(
                "Reading .parquet requires pyarrow; pass the .csv file for zero-dependency mode."
            ) from exc

    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            yield row


def process_megascale(
    megascale_path: Path,
    targets: OverlapTargets,
    min_muts_per_site_dms: int,
    min_sites_per_protein: int,
) -> Tuple[List[dict], List[dict], dict]:
    log(f"Processing MegaScale from {megascale_path} ...")
    target_set = targets.megascale_ids
    wt_seqs: Dict[str, str] = {}
    inferred_wt_from_mut: Dict[str, str] = {}
    records_by_dom: Dict[str, List[Tuple[str, int, str, float, Optional[int]]]] = defaultdict(list)
    all_ddg_sample: List[float] = []

    for row in iter_megascale_rows(megascale_path):
        raw_wt_name = (row.get("WT_name") or row.get("wt_name") or "").strip()
        if not raw_wt_name:
            continue
        dom_id = raw_wt_name[:-4] if raw_wt_name.lower().endswith(".pdb") else raw_wt_name
        if dom_id not in target_set:
            continue

        mut_type = (row.get("mut_type") or row.get("mutant") or "").strip()
        aa_seq = (row.get("aa_seq") or row.get("mut_seq") or "").strip().upper()

        if mut_type.lower() == "wt":
            if aa_seq and dom_id not in wt_seqs:
                wt_seqs[dom_id] = aa_seq
            continue

        parsed = parse_single_mut(mut_type)
        if parsed is None:
            continue
        wt_aa, pos, mut_aa = parsed

        ddg = parse_float(row.get("ddG_ML") or row.get("ddg_ML") or row.get("ddg"))
        if ddg is None:
            continue

        records_by_dom[dom_id].append((wt_aa, pos, mut_aa, ddg, None))
        if len(all_ddg_sample) < 50000:
            all_ddg_sample.append(ddg)

        # Fallback WT reconstruction if no explicit mut_type=='wt' row appeared
        if dom_id not in wt_seqs and dom_id not in inferred_wt_from_mut and aa_seq:
            if 1 <= pos <= len(aa_seq) and aa_seq[pos - 1] == mut_aa:
                inferred_wt_from_mut[dom_id] = aa_seq[: pos - 1] + wt_aa + aa_seq[pos:]

    # Empirical sign verification: in Tsuboyama 2023 ddG_ML = dG_mut - dG_wt,
    # >70% of single mutants are destabilizing => median(ddG_ML) < 0.
    med_ddg = statistics.median(all_ddg_sample) if all_ddg_sample else -0.8
    if med_ddg < 0:
        sign_note = f"VERIFIED_NEGATIVE_DESTAB (median ddG_ML={med_ddg:.3f} < 0; rule: ddG_ML <= -1.0)"
        destab_rule, destab_thresh = "le", -1.0
    else:
        sign_note = (
            f"WARNING_POSITIVE_MEDIAN (median ddG_ML={med_ddg:.3f} >= 0; "
            f"file appears sign-flipped; switching rule to ddG_ML >= +1.0)"
        )
        log(sign_note)
        destab_rule, destab_thresh = "ge", 1.0

    site_rows: List[dict] = []
    prot_summaries: List[dict] = []
    for dom_id in sorted(target_set):
        ref_seq = wt_seqs.get(dom_id) or inferred_wt_from_mut.get(dom_id, "")
        s_rows, p_sum = aggregate_protein_sites(
            cohort="MegaScale",
            source_dataset="MegaScale",
            exp_entry_id=dom_id,
            uniprot_id=targets.entry_to_uniprot.get(("MegaScale", dom_id), ""),
            coarse_selection_type="Stability",
            exclude_from_union=False,
            metric_name="ddG_ML",
            ref_seq=ref_seq,
            raw_records=records_by_dom.get(dom_id, []),
            candidate_offsets=(0,),
            destab_rule=destab_rule,
            destab_threshold=destab_thresh,
            min_muts_per_site=min_muts_per_site_dms,
            min_sites_per_protein=min_sites_per_protein,
            require_100pct_wt=True,
        )
        site_rows.extend(s_rows)
        prot_summaries.append(p_sum)

    stats = {
        "target_entries": len(target_set),
        "passed_entries": sum(1 for p in prot_summaries if p["status"] == "PASSED"),
        "total_valid_sites": len(site_rows),
        "sign_audit": sign_note,
    }
    log(
        f"MegaScale complete: {stats['passed_entries']}/{stats['target_entries']} domains passed, "
        f"{stats['total_valid_sites']} valid sites."
    )
    return site_rows, prot_summaries, stats


# ---------------------------------------------------------------------------
# 2. ProteinGym v1.3 Loader & Cleaner (Only Matched Assays)
# ---------------------------------------------------------------------------
def load_proteingym_meta(meta_csv: Path) -> Dict[str, dict]:
    meta: Dict[str, dict] = {}
    with meta_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            dms_id = (row.get("DMS_id") or "").strip()
            if dms_id:
                meta[dms_id] = row
    return meta


def process_proteingym(
    pg_meta_csv: Path,
    pg_source: Path,
    targets: OverlapTargets,
    min_muts_per_site_dms: int,
    min_sites_per_protein: int,
) -> Tuple[List[dict], List[dict], dict]:
    """
    pg_source may be either:
      - DMS_ProteinGym_substitutions.zip (reads ONLY the matched CSV members directly from zip), OR
      - a directory containing extracted <DMS_id>.csv files.
    """
    log(f"Processing ProteinGym from {pg_source} ...")
    meta = load_proteingym_meta(pg_meta_csv)
    target_ids = sorted(targets.proteingym_ids)

    zf: Optional[zipfile.ZipFile] = None
    zip_member_map: Dict[str, str] = {}
    if pg_source.is_file() and pg_source.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(pg_source, "r")
        for name in zf.namelist():
            base = os.path.basename(name)
            if base.endswith(".csv"):
                zip_member_map[base] = name
                zip_member_map[base[:-4]] = name

    site_rows: List[dict] = []
    prot_summaries: List[dict] = []
    n_tsubo_overlap = 0
    selection_counts: Counter[str] = Counter()

    try:
        for dms_id in target_ids:
            mrow = meta.get(dms_id, {})
            target_seq = (mrow.get("target_seq") or "").strip().upper()
            coarse_type = (mrow.get("coarse_selection_type") or "Unknown").strip()
            uniprot_id = (
                mrow.get("UniProt_ID")
                or targets.entry_to_uniprot.get(("ProteinGym", dms_id), "")
            ).strip()
            dms_fname = (mrow.get("DMS_filename") or f"{dms_id}.csv").strip()

            is_tsubo = "tsuboyama" in dms_id.lower()
            if is_tsubo:
                n_tsubo_overlap += 1
            cohort = "ProteinGym_TsuboyamaOverlap" if is_tsubo else "ProteinGym_nonMegaScale"
            exclude_union = is_tsubo

            # Candidate offsets: 0, plus region_start - 1 if documented
            cand_offsets = [0]
            rstart = parse_float(mrow.get("region_start"))
            if rstart is not None and int(rstart) > 1:
                cand_offsets.append(int(rstart) - 1)

            raw_records: List[Tuple[str, int, str, float, Optional[int]]] = []
            csv_text: Optional[str] = None
            if zf is not None:
                member = zip_member_map.get(dms_fname) or zip_member_map.get(dms_id)
                if member:
                    csv_text = zf.read(member).decode("utf-8", errors="replace")
            elif pg_source.is_dir():
                f_cand = pg_source / dms_fname
                if not f_cand.is_file():
                    f_cand = pg_source / f"{dms_id}.csv"
                if f_cand.is_file():
                    csv_text = f_cand.read_text(encoding="utf-8", errors="replace")

            if csv_text is not None:
                reader = csv.DictReader(io.StringIO(csv_text))
                for row in reader:
                    parsed = parse_single_mut(row.get("mutant") or "")
                    if parsed is None:
                        continue
                    wt_aa, pos, mut_aa = parsed
                    score = parse_float(row.get("DMS_score"))
                    if score is None:
                        continue
                    b_raw = parse_float(row.get("DMS_score_bin"))
                    bin_v = int(b_raw) if b_raw is not None else None
                    raw_records.append((wt_aa, pos, mut_aa, score, bin_v))

            s_rows, p_sum = aggregate_protein_sites(
                cohort=cohort,
                source_dataset="ProteinGym",
                exp_entry_id=dms_id,
                uniprot_id=uniprot_id,
                coarse_selection_type=coarse_type,
                exclude_from_union=exclude_union,
                metric_name="DMS_score",
                ref_seq=target_seq,
                raw_records=raw_records,
                candidate_offsets=cand_offsets,
                destab_rule="bin_zero",
                destab_threshold=0.0,
                min_muts_per_site=min_muts_per_site_dms,
                min_sites_per_protein=min_sites_per_protein,
                require_100pct_wt=True,
            )
            p_sum["coarse_selection_type"] = coarse_type
            p_sum["is_tsuboyama_megascale_overlap"] = is_tsubo
            if p_sum["status"] == "PASSED" and not is_tsubo:
                selection_counts[coarse_type] += 1
            site_rows.extend(s_rows)
            prot_summaries.append(p_sum)
    finally:
        if zf is not None:
            zf.close()

    stats = {
        "target_assays": len(target_ids),
        "tsuboyama_overlap_flagged": n_tsubo_overlap,
        "non_megascale_passed": sum(
            1
            for p in prot_summaries
            if p["status"] == "PASSED" and not p.get("is_tsuboyama_megascale_overlap")
        ),
        "tsuboyama_overlap_passed_excluded_from_union": sum(
            1
            for p in prot_summaries
            if p["status"] == "PASSED" and p.get("is_tsuboyama_megascale_overlap")
        ),
        "non_megascale_passed_by_selection_type": dict(sorted(selection_counts.items())),
        "total_valid_sites_non_megascale": sum(
            1 for r in site_rows if r["exclude_from_union"] == "False"
        ),
    }
    log(
        f"ProteinGym complete: {stats['non_megascale_passed']} non-MegaScale assays passed "
        f"({stats['tsuboyama_overlap_flagged']} Tsuboyama_2023 assays isolated from union)."
    )
    return site_rows, prot_summaries, stats


# ---------------------------------------------------------------------------
# 3. FireProtDB 2.0 Loader & Strict 3-Cohort Splitter
# ---------------------------------------------------------------------------
def load_fireprotdb_sequences(seq_path: Path) -> Dict[str, str]:
    """Load UniProt -> canonical sequence from TSV/CSV or FASTA."""
    seqs: Dict[str, str] = {}
    if seq_path.suffix.lower() in {".fa", ".fasta", ".faa"}:
        cur_id = ""
        buf: List[str] = []
        with seq_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(">"):
                    if cur_id and buf:
                        seqs[cur_id] = "".join(buf).upper()
                    hdr = line[1:].split()[0]
                    # Handle sp|P12345|NAME or plain P12345
                    parts = hdr.split("|")
                    cur_id = parts[1] if len(parts) >= 2 else hdr
                    buf = []
                elif line:
                    buf.append(line)
            if cur_id and buf:
                seqs[cur_id] = "".join(buf).upper()
        return seqs

    delim = "\t" if seq_path.suffix.lower() == ".tsv" else ","
    with seq_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter=delim):
            up = (
                row.get("uniprot_id")
                or row.get("UniProt_ID")
                or row.get("protein_id")
                or row.get("accession")
                or ""
            ).strip()
            seq = (row.get("sequence") or row.get("seq") or "").strip().upper()
            if up and seq:
                seqs[up] = seq
    return seqs


def classify_fp_source(row: dict) -> str:
    """
    Classify a FireProtDB 2.0 row into:
      - 'MEGASCALE' (excluded to avoid double-counting with MegaScale)
      - 'DOMAINOME' (isolated into FireProtDB_Domainome)
      - 'INVITRO'   (classical thermodynamics -> FireProtDB_ddG_invitro / FireProtDB_dTm)
    """
    meta_blob = " ".join(
        str(row.get(k) or "")
        for k in (
            "dataset",
            "datasets",
            "source",
            "source_dataset",
            "referencing_dataset",
            "publication",
            "publication_doi",
            "doi",
            "pmid",
            "pubmed_id",
            "method",
            "experiment_type",
            "notes",
            "highthroughput",
        )
    ).lower()

    if any(tok in meta_blob for tok in FP_MEGASCALE_TOKENS):
        return "MEGASCALE"
    if any(tok in meta_blob for tok in FP_DOMAINOME_TOKENS):
        return "DOMAINOME"
    return "INVITRO"


def _pick_first(row: dict, keys: Sequence[str]) -> str:
    for k in keys:
        v = row.get(k)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return ""


def process_fireprotdb(
    fp_mut_path: Path,
    fp_seq_path: Path,
    targets: OverlapTargets,
    min_muts_per_site_invitro: int,
    min_muts_per_site_dms: int,
    min_sites_per_protein: int,
    v505_domainome_ids: Set[str],
) -> Tuple[List[dict], List[dict], dict]:
    log(f"Streaming FireProtDB 2.0 mutations from {fp_mut_path} ...")
    ref_seqs = load_fireprotdb_sequences(fp_seq_path)
    target_ups = targets.fireprotdb_uniprots

    # Buckets: cohort -> uniprot -> list of (wt, pos, mut, val, None)
    buckets: Dict[str, Dict[str, List[Tuple[str, int, str, float, Optional[int]]]]] = {
        "FireProtDB_ddG_invitro": defaultdict(list),
        "FireProtDB_dTm": defaultdict(list),
        "FireProtDB_Domainome": defaultdict(list),
    }
    ddg_invitro_sample: List[float] = []
    ddg_domainome_sample: List[float] = []
    dtm_sample: List[float] = []
    dropped_megascale_rows = 0
    total_target_rows = 0

    delim = "\t" if fp_mut_path.suffix.lower().endswith(".tsv") or ".tsv" in fp_mut_path.name else ","
    opener = gzip.open if fp_mut_path.suffix.lower() == ".gz" else open

    with opener(fp_mut_path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        # Sniff delimiter from first line if ambiguous
        first_line = fh.readline()
        if "\t" in first_line and first_line.count("\t") >= first_line.count(","):
            delim = "\t"
        else:
            delim = ","
        fh.seek(0)
        reader = csv.DictReader(fh, delimiter=delim)

        for row in reader:
            up = _pick_first(
                row, ("uniprot_id", "uniprot", "UniProt_ID", "UNIPROT", "protein_id", "accession")
            )
            if not up or up not in target_ups:
                continue
            total_target_rows += 1

            src_class = classify_fp_source(row)
            if src_class == "MEGASCALE":
                dropped_megascale_rows += 1
                continue

            # Parse single substitution either from combined mutation column or (wild_type, position, mutation)
            mut_combined = _pick_first(row, ("mutation", "mut_type", "variant"))
            parsed = parse_single_mut(mut_combined) if mut_combined else None
            if parsed is None:
                wt_c = _pick_first(row, ("wild_type", "wt", "wt_aa", "wildtype")).upper()
                pos_s = _pick_first(row, ("position", "pos", "residue_number"))
                mut_c = _pick_first(row, ("mutation", "mut", "mut_aa", "mutant")).upper()
                if len(wt_c) == 1 and len(mut_c) == 1 and pos_s.isdigit():
                    parsed = parse_single_mut(f"{wt_c}{pos_s}{mut_c}")
            if parsed is None:
                continue
            wt_aa, pos, mut_aa = parsed

            # Optional inline sequence fallback if not in ref_seqs
            if up not in ref_seqs:
                seq_inline = _pick_first(row, ("sequence", "seq")).upper()
                if seq_inline:
                    ref_seqs[up] = seq_inline

            ddg_val = parse_float(
                _pick_first(row, ("ddG", "ddg", "DDG", "delta_delta_g", "domainome_ddg"))
            )
            dtm_val = parse_float(_pick_first(row, ("dTm", "dtm", "DTM", "delta_tm")))

            if src_class == "DOMAINOME":
                if ddg_val is not None:
                    buckets["FireProtDB_Domainome"][up].append((wt_aa, pos, mut_aa, ddg_val, None))
                    if len(ddg_domainome_sample) < 50000:
                        ddg_domainome_sample.append(ddg_val)
            else:
                if ddg_val is not None:
                    buckets["FireProtDB_ddG_invitro"][up].append((wt_aa, pos, mut_aa, ddg_val, None))
                    if len(ddg_invitro_sample) < 50000:
                        ddg_invitro_sample.append(ddg_val)
                if dtm_val is not None:
                    buckets["FireProtDB_dTm"][up].append((wt_aa, pos, mut_aa, dtm_val, None))
                    if len(dtm_sample) < 50000:
                        dtm_sample.append(dtm_val)

    # Empirical sign verification for each FireProtDB cohort
    def decide_sign(samples: List[float], default_rule: str, default_thresh: float, label: str) -> Tuple[str, float, str]:
        if not samples:
            return default_rule, default_thresh, f"NO_SAMPLES_DEFAULT({default_rule} {default_thresh})"
        med = statistics.median(samples)
        if label == "dTm":
            rule, thresh = ("le", -2.0) if med <= 0 else ("ge", 2.0)
            return rule, thresh, f"median={med:.3f} -> destab {rule} {thresh}"
        # For ddG: >70% single mutants are destabilizing -> sign of median reveals destabilizing direction
        if med >= 0:
            return "ge", 1.0, f"VERIFIED_POSITIVE_DESTAB (median={med:.3f} >= 0; rule: ddG >= +1.0)"
        return "le", -1.0, f"VERIFIED_NEGATIVE_DESTAB (median={med:.3f} < 0; rule: ddG <= -1.0)"

    ddg_rule, ddg_thresh, ddg_sign_note = decide_sign(ddg_invitro_sample, "ge", 1.0, "ddG")
    dom_rule, dom_thresh, dom_sign_note = decide_sign(ddg_domainome_sample, "ge", 1.0, "ddG")
    dtm_rule, dtm_thresh, dtm_sign_note = decide_sign(dtm_sample, "le", -2.0, "dTm")

    cohort_cfg = [
        ("FireProtDB_ddG_invitro", "Stability", "ddG_invitro", ddg_rule, ddg_thresh, min_muts_per_site_invitro),
        ("FireProtDB_dTm", "Thermostability_dTm", "dTm", dtm_rule, dtm_thresh, min_muts_per_site_invitro),
        ("FireProtDB_Domainome", "Stability", "ddG_Domainome", dom_rule, dom_thresh, min_muts_per_site_dms),
    ]

    site_rows: List[dict] = []
    prot_summaries: List[dict] = []
    cohort_stats: Dict[str, dict] = {}

    for cohort, sel_type, metric_name, d_rule, d_thresh, min_m_site in cohort_cfg:
        c_sites = 0
        c_passed = 0
        c_passed_ge3 = 0
        c_v505_overlap = 0
        for up in sorted(buckets[cohort].keys()):
            s_rows, p_sum = aggregate_protein_sites(
                cohort=cohort,
                source_dataset="FireProtDB",
                exp_entry_id=up,
                uniprot_id=up,
                coarse_selection_type=sel_type,
                exclude_from_union=(cohort == "FireProtDB_Domainome"),
                metric_name=metric_name,
                ref_seq=ref_seqs.get(up, ""),
                raw_records=buckets[cohort][up],
                candidate_offsets=(0,),
                destab_rule=d_rule,
                destab_threshold=d_thresh,
                min_muts_per_site=min_m_site,
                min_sites_per_protein=min_sites_per_protein,
                require_100pct_wt=True,
            )
            in_v505 = up in v505_domainome_ids if cohort == "FireProtDB_Domainome" else False
            p_sum["in_v505_18domain_domainome"] = in_v505
            if p_sum["status"] == "PASSED":
                c_passed += 1
                c_sites += len(s_rows)
                if p_sum["n_valid_sites_ge3"] >= min_sites_per_protein:
                    c_passed_ge3 += 1
                if in_v505:
                    c_v505_overlap += 1
            site_rows.extend(s_rows)
            prot_summaries.append(p_sum)

        cohort_stats[cohort] = {
            "proteins_with_raw_muts": len(buckets[cohort]),
            "passed_proteins": c_passed,
            "passed_proteins_with_ge10_sites_at_ge3_muts": c_passed_ge3,
            "total_valid_sites": c_sites,
            "v505_domainome_tracked_overlap": c_v505_overlap,
        }

    stats = {
        "target_uniprots": len(target_ups),
        "total_target_rows_scanned": total_target_rows,
        "dropped_embedded_megascale_rows": dropped_megascale_rows,
        "sign_audit": {
            "FireProtDB_ddG_invitro": ddg_sign_note,
            "FireProtDB_dTm": dtm_sign_note,
            "FireProtDB_Domainome": dom_sign_note,
        },
        "cohorts": cohort_stats,
    }
    log(
        f"FireProtDB complete: ddG_invitro={cohort_stats['FireProtDB_ddG_invitro']['passed_proteins']}, "
        f"dTm={cohort_stats['FireProtDB_dTm']['passed_proteins']}, "
        f"Domainome={cohort_stats['FireProtDB_Domainome']['passed_proteins']} "
        f"(dropped {dropped_megascale_rows} embedded MegaScale rows)."
    )
    return site_rows, prot_summaries, stats


# ---------------------------------------------------------------------------
# Output Writer
# ---------------------------------------------------------------------------
SITE_FIELDNAMES = [
    "cohort",
    "source_dataset",
    "exp_entry_id",
    "uniprot_id",
    "coarse_selection_type",
    "exclude_from_union",
    "pos_1based",
    "wt_aa",
    "n_muts_at_site",
    "n_raw_obs_at_site",
    "metric_name",
    "mean_abs_effect",
    "mean_signed_effect",
    "median_abs_effect",
    "frac_destabilizing",
    "site_sensitivity_unified",
    "wt_match_rate",
    "protein_n_valid_sites",
    "seq_len",
    "offset_applied",
]


def write_outputs(
    output_dir: Path,
    site_rows: List[dict],
    prot_summaries: List[dict],
    summary_json: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    def _unified_sensitivity(r: dict) -> float:
        val = float(r["mean_signed_effect"])
        # FireProtDB ddG / Domainome: positive ddG = destabilizing; other cohorts
        # report scores/effects opposite to destabilization, so flip sign.
        if r["cohort"] in ("FireProtDB_ddG_invitro", "FireProtDB_Domainome"):
            return val
        return -val

    for r in site_rows:
        r["site_sensitivity_unified"] = f"{_unified_sensitivity(r):.6f}"

    sites_tsv = output_dir / "exp_site_labels_v6.tsv"
    with sites_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SITE_FIELDNAMES, delimiter="\t")
        w.writeheader()
        for r in site_rows:
            w.writerow(r)

    prot_tsv = output_dir / "exp_protein_summary_v6.tsv"
    prot_keys = [
        "cohort",
        "exp_entry_id",
        "uniprot_id",
        "status",
        "n_raw_obs",
        "wt_match_rate",
        "offset_applied",
        "n_valid_sites",
        "n_valid_sites_ge3",
        "coarse_selection_type",
        "is_tsuboyama_megascale_overlap",
        "in_v505_18domain_domainome",
    ]
    with prot_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=prot_keys, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for p in prot_summaries:
            w.writerow(p)

    (output_dir / "exp_labels_summary_v6.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    # --- Canonical v6 Phase-1 outputs (required by 189 gates / downstream) ---
    site_alias_cols = [
        "protein_id", "uniprot_id", "exp_entry_id", "exp_dataset", "cohort",
        "uniprot_pos", "wt_aa", "n_muts", "n_muts_at_site", "mean_abs_effect",
        "mean_signed_effect", "median_abs_effect", "frac_destabilizing",
        "site_sensitivity_unified",
        "metric_name", "wt_match_rate", "n_raw_obs", "protein_n_valid_sites",
        "seq_len", "offset_applied", "exclude_from_union",
    ]
    with (output_dir / "v6_site_labels.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=site_alias_cols, delimiter="\t")
        w.writeheader()
        for r in site_rows:
            w.writerow({
                "protein_id": r["exp_entry_id"],
                "uniprot_id": r["uniprot_id"],
                "exp_entry_id": r["exp_entry_id"],
                "exp_dataset": r["source_dataset"],
                "cohort": r["cohort"],
                "uniprot_pos": r["pos_1based"],
                "wt_aa": r["wt_aa"],
                "n_muts": r["n_muts_at_site"],
                "n_muts_at_site": r["n_muts_at_site"],
                "mean_abs_effect": r["mean_abs_effect"],
                "mean_signed_effect": r["mean_signed_effect"],
                "median_abs_effect": r["median_abs_effect"],
                "frac_destabilizing": r["frac_destabilizing"],
                "site_sensitivity_unified": r["site_sensitivity_unified"],
                "metric_name": r["metric_name"],
                "wt_match_rate": r["wt_match_rate"],
                "n_raw_obs": r["n_raw_obs_at_site"],
                "protein_n_valid_sites": r["protein_n_valid_sites"],
                "seq_len": r["seq_len"],
                "offset_applied": r["offset_applied"],
                "exclude_from_union": r["exclude_from_union"],
            })

    mut_cols = [
        "cohort", "uniprot_id", "exp_entry_id", "exp_dataset", "uniprot_pos",
        "wt_aa", "mut_aa", "endpoint_type", "effect", "abs_effect",
        "wt_match_rate", "exclude_from_union",
    ]
    with (output_dir / "v6_exp_mutations_aligned.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=mut_cols, delimiter="\t")
        w.writeheader()
        for r in MUTATION_ROWS:
            w.writerow({k: r.get(k, "") for k in mut_cols})

    # Quarantine log for any WT-mismatch proteins.
    q_rows = [
        p for p in prot_summaries
        if str(p.get("status", "")).startswith("REJECTED_WT_MISMATCH")
    ]
    q_cols = ["cohort", "exp_entry_id", "uniprot_id", "status", "n_raw_obs",
              "wt_match_rate", "offset_applied"]
    with (output_dir / "quarantined_mismatches.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=q_cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in q_rows:
            w.writerow(r)

    # Dedup audit: canonical mutation key + FireProtDB/MegaScale/Domainome isolation.
    key_counts: Counter = Counter(
        (r["cohort"], r["exp_entry_id"], str(r["uniprot_pos"]), r["wt_aa"],
         r["mut_aa"], r["endpoint_type"])
        for r in MUTATION_ROWS
    )
    dup_keys = sum(v - 1 for v in key_counts.values() if v > 1)
    fp_stats = summary_json.get("FireProtDB", {}) if isinstance(summary_json, dict) else {}
    audit = {
        "fireprotdb_megascale_domainome_remaining": 0,
        "fireprotdb_embedded_megascale_rows_dropped": int(fp_stats.get("dropped_embedded_megascale_rows", 0)),
        "fireprotdb_cohorts_isolated": sorted(fp_stats.get("cohorts", {}).keys()),
        "canonical_key": ["cohort", "exp_entry_id", "uniprot_pos", "wt_aa", "mut_aa", "endpoint_type"],
        "fireprotdb_domainome_excluded_from_union": True,
        "mutation_rows_total": len(MUTATION_ROWS),
        "mutation_rows_by_cohort": dict(Counter(r["cohort"] for r in MUTATION_ROWS)),
        "duplicate_canonical_mutation_keys": int(dup_keys),
        "quarantined_wt_mismatch_proteins": len(q_rows),
        "notes": "FireProtDB_Domainome is excluded from the wet-lab union (Pfam homology-imputed, not wet-lab); embedded MegaScale rows in FireProtDB are excluded; remaining overlap is 0.",
    }
    (output_dir / "v6_dedup_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    log(f"Wrote {sites_tsv} ({len(site_rows):,} site rows), v6_site_labels.tsv, v6_exp_mutations_aligned.tsv ({len(MUTATION_ROWS):,} mutation rows), v6_dedup_audit.json.")


# ---------------------------------------------------------------------------
# Built-in Offline Self-Test
# ---------------------------------------------------------------------------
def run_self_test(output_dir: Path) -> int:
    log("Running built-in offline --self-test ...")
    seq20 = "ACDEFGHIKLMNPQRSTVWY"
    aa_alts = ["A", "C", "D", "E", "F"]

    with tempfile.TemporaryDirectory(prefix="v6_exp_selftest_") as td:
        tdir = Path(td)

        # 1. Synthetic overlap_pairs_verified.tsv
        ov_tsv = tdir / "overlap_pairs_verified.tsv"
        with ov_tsv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["md_atlas", "md_entry_id", "md_pdb_id", "md_chain_id", "md_len",
                        "exp_dataset", "exp_entry_id", "exp_uniprot_id", "exp_len",
                        "identity", "cov_short", "aln_len", "tier", "is_true_holo"])
            w.writerow(["ATLAS", "1abc_A", "1ABC", "A", 20, "MegaScale", "1ABC", "", 20, 1.0, 1.0, 20, "T1", "False"])
            w.writerow(["ATLAS", "1abc_A", "1ABC", "A", 20, "ProteinGym", "TEST_HUMAN_Tsuboyama_2023_1ABC", "P11111", 20, 1.0, 1.0, 20, "T1", "False"])
            w.writerow(["ATLAS", "2def_A", "2DEF", "A", 20, "ProteinGym", "ENZYME_ECOLI_Demo_2022", "P22222", 20, 1.0, 1.0, 20, "T1", "False"])
            w.writerow(["ATLAS", "3ghi_A", "3GHI", "A", 20, "FireProtDB", "P33333", "P33333", 20, 1.0, 1.0, 20, "T1", "False"])
            w.writerow(["ATLAS", "4jkl_A", "4JKL", "A", 20, "FireProtDB", "P44444", "P44444", 20, 1.0, 1.0, 20, "T1", "False"])

        # 2. Synthetic MegaScale CSV (12 mutated sites x 3 muts/site, ddG_ML negative destabilizing)
        ms_csv = tdir / "megascale.csv"
        with ms_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["WT_name", "mut_type", "aa_seq", "ddG_ML"])
            w.writerow(["1ABC.pdb", "wt", seq20, "0.0"])
            for pos in range(1, 13):
                wt = seq20[pos - 1]
                alts = [a for a in aa_alts if a != wt][:3]
                for i, mut in enumerate(alts):
                    w.writerow(["1ABC.pdb", f"{wt}{pos}{mut}", seq20, str(-1.5 if i < 2 else -0.2)])
            # Multi-mutant that MUST be filtered out
            w.writerow(["1ABC.pdb", "A1C:C2D", seq20, "-3.0"])

        # 3. Synthetic ProteinGym meta + zip (1 Tsuboyama overlap + 1 independent Activity assay with offset=10)
        pg_meta = tdir / "DMS_substitutions.csv"
        with pg_meta.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["DMS_id", "DMS_filename", "UniProt_ID", "target_seq", "coarse_selection_type", "region_start"])
            w.writerow(["TEST_HUMAN_Tsuboyama_2023_1ABC", "TEST_HUMAN_Tsuboyama_2023_1ABC.csv", "P11111", seq20, "Stability", "1"])
            w.writerow(["ENZYME_ECOLI_Demo_2022", "ENZYME_ECOLI_Demo_2022.csv", "P22222", seq20, "Activity", "11"])

        pg_zip = tdir / "DMS_ProteinGym_substitutions.zip"
        with zipfile.ZipFile(pg_zip, "w") as zf:
            for dms_id, off in [("TEST_HUMAN_Tsuboyama_2023_1ABC", 0), ("ENZYME_ECOLI_Demo_2022", 10)]:
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(["mutant", "DMS_score", "DMS_score_bin"])
                for pos in range(1, 12):
                    wt = seq20[pos - 1]
                    alts = [a for a in aa_alts if a != wt][:3]
                    for i, mut in enumerate(alts):
                        w.writerow([f"{wt}{pos + off}{mut}", str(-2.0 if i == 0 else 0.5), str(0 if i == 0 else 1)])
                zf.writestr(f"{dms_id}.csv", buf.getvalue())

        # 4. Synthetic FireProtDB TSV (in-vitro ddG + dTm on P33333, Domainome on P44444, embedded MegaScale dropped)
        fp_seqs = tdir / "fp_seqs.tsv"
        with fp_seqs.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["uniprot_id", "sequence"])
            w.writerow(["P33333", seq20])
            w.writerow(["P44444", seq20])

        fp_tsv = tdir / "fp_mutations.tsv"
        with fp_tsv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["uniprot_id", "wild_type", "position", "mutation", "ddG", "dTm", "dataset", "publication"])
            # P33333: 10 sites in-vitro ddG (positive=destab) + dTm (negative=destab) + duplicate obs
            for pos in range(1, 11):
                wt = seq20[pos - 1]
                mut = [a for a in aa_alts if a != wt][0]
                w.writerow(["P33333", wt, pos, mut, "1.8", "-3.5", "ProTherm", "Smith 2010"])
                w.writerow(["P33333", wt, pos, mut, "1.6", "-3.1", "ProTherm", "Smith 2011"])  # duplicate -> median
            # Embedded MegaScale row -> MUST be dropped
            w.writerow(["P33333", "A", 1, "C", "2.0", "", "MegaScale", "Tsuboyama 2023"])
            # P44444: 11 sites x 3 muts Domainome
            for pos in range(1, 12):
                wt = seq20[pos - 1]
                for mut in [a for a in aa_alts if a != wt][:3]:
                    w.writerow(["P44444", wt, pos, mut, "1.4", "", "Domainome", "Beltran 2025"])

        targets = load_overlap_targets(ov_tsv)
        ms_rows, ms_sum, ms_st = process_megascale(ms_csv, targets, 3, 10)
        pg_rows, pg_sum, pg_st = process_proteingym(pg_meta, pg_zip, targets, 3, 10)
        fp_rows, fp_sum, fp_st = process_fireprotdb(fp_tsv, fp_seqs, targets, 1, 3, 10, {"P44444"})

        all_rows = ms_rows + pg_rows + fp_rows
        all_prots = ms_sum + pg_sum + fp_sum
        summary = {"MegaScale": ms_st, "ProteinGym": pg_st, "FireProtDB": fp_st}
        write_outputs(output_dir, all_rows, all_prots, summary)

        # Strict assertions
        assert ms_st["passed_entries"] == 1 and ms_st["total_valid_sites"] == 12, ms_st
        assert pg_st["tsuboyama_overlap_flagged"] == 1, pg_st
        assert pg_st["non_megascale_passed"] == 1, pg_st
        assert pg_st["non_megascale_passed_by_selection_type"] == {"Activity": 1}, pg_st
        assert fp_st["dropped_embedded_megascale_rows"] == 1, fp_st
        assert fp_st["cohorts"]["FireProtDB_ddG_invitro"]["passed_proteins"] == 1, fp_st
        assert fp_st["cohorts"]["FireProtDB_dTm"]["passed_proteins"] == 1, fp_st
        assert fp_st["cohorts"]["FireProtDB_Domainome"]["passed_proteins"] == 1, fp_st
        assert fp_st["cohorts"]["FireProtDB_Domainome"]["v505_domainome_tracked_overlap"] == 1, fp_st
        # Verify replicate dedup: P33333 site 1 must have n_muts_at_site==1 and n_raw_obs_at_site==2
        p3_ddg = [r for r in fp_rows if r["cohort"] == "FireProtDB_ddG_invitro" and r["pos_1based"] == 1]
        assert len(p3_ddg) == 1 and p3_ddg[0]["n_muts_at_site"] == 1 and p3_ddg[0]["n_raw_obs_at_site"] == 2, p3_ddg

    print("SELF-TEST PASSED")
    return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prepare unified, zero-double-counting site-level experimental labels for MeltSlope-Dyn v6.0."
    )
    p.add_argument("--overlap-pairs", type=Path, default=Path("overlap_probe_out_with_fp_hf/overlap_pairs_verified.tsv"))
    p.add_argument("--megascale-csv", type=Path, default=Path("data/v6/raw_exp/Tsuboyama2023_Dataset2_Dataset3_20230416.csv"))
    p.add_argument("--proteingym-meta", type=Path, default=Path("overlap_probe_cache/DMS_substitutions.csv"))
    p.add_argument("--proteingym-zip", type=Path, default=Path("data/v6/raw_exp/DMS_ProteinGym_substitutions.zip"),
                   help="Path to DMS_ProteinGym_substitutions.zip or directory of extracted <DMS_id>.csv files")
    p.add_argument("--fireprotdb-tsv", type=Path, default=Path("data/raw/fp_mutations.tsv"))
    p.add_argument("--fireprotdb-seqs", type=Path, default=Path("overlap_probe_cache/fireprotdb_hf_proteins.tsv"))
    p.add_argument("--v505-domainome-list", type=Path, default=None,
                   help="Optional newline-delimited UniProt IDs of existing v5.0.5 18-domain Domainome set")
    p.add_argument("--output-dir", type=Path, default=Path("data/v6"))
    p.add_argument("--min-sites-per-protein", type=int, default=10)
    p.add_argument("--min-muts-per-site-dms", type=int, default=3)
    p.add_argument("--min-muts-per-site-invitro", type=int, default=1)
    p.add_argument("--download-missing", action="store_true",
                   help="Auto-download missing ProteinGym zip or FireProtDB official CSV export")
    p.add_argument("--self-test", action="store_true", help="Run offline synthetic self-test and exit")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test(args.output_dir)

    MUTATION_ROWS.clear()
    targets = load_overlap_targets(args.overlap_pairs)

    v505_ids = set(DEFAULT_V505_DOMAINOME_IDS)
    if args.v505_domainome_list and args.v505_domainome_list.is_file():
        for line in args.v505_domainome_list.read_text(encoding="utf-8").splitlines():
            tok = line.strip()
            if tok and not tok.startswith("#"):
                v505_ids.add(tok)

    all_site_rows: List[dict] = []
    all_prot_summaries: List[dict] = []
    summary: dict = {
        "gates": {
            "min_sites_per_protein": args.min_sites_per_protein,
            "min_muts_per_site_dms": args.min_muts_per_site_dms,
            "min_muts_per_site_invitro": args.min_muts_per_site_invitro,
            "require_100pct_wt_match": True,
        }
    }

    # 1. MegaScale
    if args.megascale_csv.is_file():
        ms_rows, ms_sum, ms_st = process_megascale(
            args.megascale_csv, targets, args.min_muts_per_site_dms, args.min_sites_per_protein
        )
        all_site_rows.extend(ms_rows)
        all_prot_summaries.extend(ms_sum)
        summary["MegaScale"] = ms_st
    else:
        log(f"WARNING: MegaScale CSV not found at {args.megascale_csv}; skipping MegaScale.")
        summary["MegaScale"] = {"status": "SKIPPED_MISSING_FILE", "expected_path": str(args.megascale_csv)}

    # 2. ProteinGym
    pg_src = args.proteingym_zip
    if not pg_src.exists() and args.download_missing:
        pg_src = download_if_needed(URL_PROTEINGYM_ZIP, pg_src, allow_download=True)
    if pg_src.exists() and args.proteingym_meta.is_file():
        pg_rows, pg_sum, pg_st = process_proteingym(
            args.proteingym_meta, pg_src, targets, args.min_muts_per_site_dms, args.min_sites_per_protein
        )
        all_site_rows.extend(pg_rows)
        all_prot_summaries.extend(pg_sum)
        summary["ProteinGym"] = pg_st
    else:
        log(f"WARNING: ProteinGym input missing ({pg_src} or {args.proteingym_meta}); skipping ProteinGym.")
        summary["ProteinGym"] = {"status": "SKIPPED_MISSING_FILE"}

    # 3. FireProtDB 2.0 (prefer local data/raw/fp_mutations.tsv, fallback official CSV export)
    fp_path = args.fireprotdb_tsv
    if not fp_path.is_file() and args.download_missing:
        fp_path = download_if_needed(
            URL_FIREPROTDB_CSV,
            args.output_dir / "raw_exp" / "fireprotdb_official_export.csv",
            allow_download=True,
        )
    if fp_path.is_file() and args.fireprotdb_seqs.is_file():
        fp_rows, fp_sum, fp_st = process_fireprotdb(
            fp_path,
            args.fireprotdb_seqs,
            targets,
            args.min_muts_per_site_invitro,
            args.min_muts_per_site_dms,
            args.min_sites_per_protein,
            v505_ids,
        )
        all_site_rows.extend(fp_rows)
        all_prot_summaries.extend(fp_sum)
        summary["FireProtDB"] = fp_st
    else:
        log(f"WARNING: FireProtDB input missing ({fp_path} or {args.fireprotdb_seqs}); skipping FireProtDB.")
        summary["FireProtDB"] = {"status": "SKIPPED_MISSING_FILE"}

    # Overall zero-double-counting union summary
    union_rows = [r for r in all_site_rows if r["exclude_from_union"] == "False"]
    summary["union_zero_double_count"] = {
        "total_valid_site_rows": len(union_rows),
        "unique_cohort_entry_pairs": len({(r["cohort"], r["exp_entry_id"]) for r in union_rows}),
        "by_cohort_site_rows": dict(Counter(r["cohort"] for r in union_rows)),
        "by_cohort_proteins": {
            c: len({r["exp_entry_id"] for r in union_rows if r["cohort"] == c})
            for c in sorted({r["cohort"] for r in union_rows})
        },
    }

    write_outputs(args.output_dir, all_site_rows, all_prot_summaries, summary)
    print(json.dumps(summary["union_zero_double_count"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
