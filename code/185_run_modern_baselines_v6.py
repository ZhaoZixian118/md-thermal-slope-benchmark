#!/usr/bin/env python3
"""
code/185_run_modern_baselines_v6.py
===================================
MeltSlope-Dyn Modern 2024–2026 Baselines & Anchor Suite.

Runs strictly ONE model at a time on a single GPU with peak VRAM <= 6.5 GB
(safe on RTX 5070 8 GB and RTX 4070 12 GB), logging exact per-protein wall-clock
time and peak GPU memory for the Accuracy–Cost Pareto Frontier.

Stages (run sequentially via --stages all, or individually):
  1. plddt      : AlphaFoldDB API v6 plddtDocUrl (+ ATLAS _analysis.zip fallback) [0-GPU]
  2. static     : FreeSASA RSA (Tien 2013), CN10, CN12, WCN_ca, WCN_cb             [0-GPU]
  3. thermompnn : Kuhlman-Lab ThermoMPNN SSM ddG (in-process GPU, < 2.0 GB VRAM)   [GPU]
  4. saprot     : Foldseek 3Di + SaProt_650M_AF2 fp16 masked-marginal (< 4.5 GB)   [GPU]
  5. esm2       : ESM-2 650M fp16/fp32 masked-marginal (v5.0.5 anchor, < 4.5 GB)   [GPU]
  6. pmpnn      : ProteinMPNN v_48_020 backbone-only entropy/LLR (v5.0.5 anchor)   [GPU]
  7. fuse       : Merge all stages + within-domain percentile ranks + M3' fusions  [0-GPU]

Usage:
  WANDB_MODE=disabled python3 code/185_run_modern_baselines_v6.py \
      --manifest results/v6_baselines/v6_manifest.tsv \
      --out-dir results/v6_baselines \
      --stages all
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.Data.PDBData import protein_letters_3to1_extended
from tqdm import tqdm

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA20_SET = set(AA20)

# Tien et al. (2013) theoretical maxASA (A^2) — matches v5.0.5 RSA convention
TIEN2013_MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}


# ==============================================================================
# Shared Utilities: PDB Parsing, Timing, GPU Cleanup, Checkpointing
# ==============================================================================

def gpu_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def parse_pdb_chain(pdb_path: str, chain_id: str) -> pd.DataFrame:
    """Extract ordered standard amino-acid residues with CA/CB coordinates."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("prot", pdb_path)
    model = next(structure.get_models())
    if chain_id in model:
        chain = model[chain_id]
    else:
        chain = next(model.get_chains())
        chain_id = chain.id

    rows = []
    pos_idx = 0
    for res in chain.get_residues():
        # Analysis PDBs convert polymer-modified AA HETATM to ATOM; skip free HETATM ligands.
        if res.id[0] != " ":
            continue
        if not is_aa(res, standard=False):
            continue
        resname = res.get_resname().strip()
        aa = protein_letters_3to1_extended.get(resname, "X")
        if aa not in AA20_SET:
            continue
        if "CA" not in res:
            continue
        pos_idx += 1
        ca = res["CA"].get_coord().astype(np.float64)
        cb = res["CB"].get_coord().astype(np.float64) if "CB" in res else ca
        bfac = float(res["CA"].get_bfactor())
        hetflag, resseq, icode = res.id
        rows.append({
            "pos_idx": pos_idx,          # 1-based contiguous index in MD PDB chain
            "chain_id": chain_id,
            "pdb_resseq": int(resseq),
            "pdb_icode": str(icode).strip(),
            "wt_aa": aa,
            "ca_x": ca[0], "ca_y": ca[1], "ca_z": ca[2],
            "cb_x": cb[0], "cb_y": cb[1], "cb_z": cb[2],
            "pdb_bfactor": bfac,
        })
    return pd.DataFrame(rows)


def load_done_ids(stage_tsv: Path) -> set:
    if stage_tsv.exists() and stage_tsv.stat().st_size > 0:
        try:
            df = pd.read_csv(stage_tsv, sep="\t", usecols=["protein_id"])
            return set(df["protein_id"].astype(str).unique())
        except Exception:
            return set()
    return set()


def append_tsv(df: pd.DataFrame, path: Path) -> None:
    header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, sep="\t", mode="a", header=header, index=False)


def align_uniprot_to_pdb(pdb_seq: str, up_seq: str, up_vals: np.ndarray) -> np.ndarray:
    """Map full-length UniProt per-residue array onto PDB chain positions."""
    out = np.full(len(pdb_seq), np.nan, dtype=np.float64)
    if not pdb_seq or not up_seq or len(up_seq) != len(up_vals):
        return out
    # Fast path: exact substring match
    idx = up_seq.find(pdb_seq)
    if idx != -1:
        return up_vals[idx: idx + len(pdb_seq)].astype(np.float64)
    # Fallback: local/global pairwise alignment
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(up_seq, pdb_seq)[0]
    n_aligned = 0
    n_identical = 0
    for (u_start, u_end), (p_start, p_end) in zip(*aln.aligned):
        length = min(u_end - u_start, p_end - p_start)
        out[p_start: p_start + length] = up_vals[u_start: u_start + length]
        n_aligned += length
        n_identical += sum(1 for k in range(length) if up_seq[u_start + k] == pdb_seq[p_start + k])
    if n_aligned > 0 and (n_identical / n_aligned) < 0.85:
        raise ValueError(f"UniProt-PDB alignment identity {n_identical}/{n_aligned} < 0.85; refusing WT mismatch")
    return out


# ==============================================================================
# Stage 1: AlphaFoldDB pLDDT (0-GPU, ~0.2 s/protein)
# ==============================================================================


def map_parser_seq_to_res(res_df: pd.DataFrame, parser_seq: str) -> dict[int, int]:
    """Map sequence positions from ProteinMPNN/ThermoMPNN parsers (which insert '-'
    for missing residue numbers) to 0-based rows of parse_pdb_chain(res_df).
    Returns {parser_index: res_row_index}.
    """
    res_seq = "".join(res_df["wt_aa"].astype(str).tolist())
    valid_pos = [i for i, c in enumerate(parser_seq) if c in AA20_SET]
    valid_seq = "".join(parser_seq[i] for i in valid_pos)
    if valid_seq == res_seq:
        return {int(p): j for j, p in enumerate(valid_pos)}
    # Alignment fallback for rare non-standard/mismatched residues
    out: dict[int, int] = {}
    if not valid_seq or not res_seq:
        return out
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(res_seq, valid_seq)[0]
    for (r0, r1), (v0, v1) in zip(*aln.aligned):
        length = min(r1 - r0, v1 - v0)
        for k in range(length):
            if res_seq[r0 + k] == valid_seq[v0 + k]:
                out[int(valid_pos[v0 + k])] = int(r0 + k)
    return out

def fetch_afdb_plddt(uniprot_id: str, session: requests.Session, timeout: float = 15.0) -> Tuple[Optional[str], Optional[np.ndarray], str]:
    """
    Fetch per-residue pLDDT from AlphaFold DB REST API (dynamically resolves v6 plddtDocUrl).
    Returns (uniprot_seq, plddt_array, source_tag).
    """
    if not uniprot_id or pd.isna(uniprot_id):
        return None, None, "no_uniprot"
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
    try:
        r = session.get(api_url, timeout=timeout)
        if r.status_code != 200:
            return None, None, f"http_{r.status_code}"
        preds = r.json()
        if not preds:
            return None, None, "empty_pred"
        # Pick F1 fragment (or fragment covering canonical sequence)
        entry = preds[0]
        up_seq = entry.get("uniprotSequence", "")
        plddt_url = entry.get("plddtDocUrl")
        if plddt_url:
            r2 = session.get(plddt_url, timeout=timeout)
            if r2.status_code == 200:
                conf = r2.json()
                scores = np.asarray(conf["confidenceScore"], dtype=np.float64)
                return up_seq, scores, f"afdb_{entry.get('latestVersion', 'v6')}"
    except Exception as exc:
        return None, None, f"err_{type(exc).__name__}"
    return None, None, "missing_plddtDocUrl"


def fallback_atlas_zip_plddt(atlas_zip_path: str, n_res: int) -> Optional[np.ndarray]:
    """Extract precomputed pLDDT from ATLAS *_analysis.zip if present."""
    if not atlas_zip_path or pd.isna(atlas_zip_path) or not os.path.exists(str(atlas_zip_path)):
        return None
    try:
        with zipfile.ZipFile(atlas_zip_path, "r") as zf:
            for name in zf.namelist():
                if "plddt" in name.lower() and name.endswith((".tsv", ".txt", ".csv")):
                    with zf.open(name) as fh:
                        df = pd.read_csv(fh, sep=None, engine="python")
                        for col in df.columns:
                            if "plddt" in col.lower():
                                vals = df[col].to_numpy(dtype=np.float64)
                                if len(vals) == n_res:
                                    return vals
    except Exception:
        return None
    return None


def write_renumbered_chain_pdb(pdb_path: str, chain_id: str, out_path: str) -> None:
    """Write selected chain ATOM records with contiguous residue numbering and no
    gaps/free ligands. Used for ProteinMPNN/ThermoMPNN parsers whose residue indices
    otherwise include '-' placeholder gaps and zero-coordinate gap artefacts."""
    lines = Path(pdb_path).read_text(errors="replace").splitlines()
    key_to_new = {}
    out = []
    serial = 0
    for l in lines:
        if not l.startswith("ATOM"):
            continue
        if len(l) < 54 or l[21:22] != str(chain_id):
            continue
        rkey = (l[21:22], l[22:27])
        if rkey not in key_to_new:
            key_to_new[rkey] = len(key_to_new) + 1
        new_res = key_to_new[rkey]
        serial += 1
        if l.startswith("ANISOU"):
            continue
        nl = l[:6] + f"{serial:5d}" + l[11:22] + f"{new_res:4d}" + " " + l[27:]
        out.append(nl)
    out.append("END")
    Path(out_path).write_text("\n".join(out) + "\n", encoding="utf-8")


def run_stage_plddt(manifest: pd.DataFrame, out_dir: Path, overwrite: bool) -> None:
    stage_tsv = out_dir / "stage_plddt.tsv"
    time_tsv = out_dir / "timings_plddt.tsv"
    if overwrite:
        stage_tsv.unlink(missing_ok=True)
        time_tsv.unlink(missing_ok=True)
    done = load_done_ids(stage_tsv)

    session = requests.Session()
    afdb_cache: Dict[str, Tuple[Optional[str], Optional[np.ndarray], str]] = {}

    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="[Stage 1] AFDB pLDDT"):
        pid = str(row.protein_id)
        if pid in done:
            continue
        t0 = time.perf_counter()
        res_df = parse_pdb_chain(row.pdb_path, str(row.chain_id))
        pdb_seq = "".join(res_df["wt_aa"].tolist())
        up_id = str(getattr(row, "uniprot_id", "") or "").strip()

        if up_id in afdb_cache:
            up_seq, up_scores, src = afdb_cache[up_id]
        else:
            up_seq, up_scores, src = fetch_afdb_plddt(up_id, session)
            afdb_cache[up_id] = (up_seq, up_scores, src)

        if up_scores is not None and up_seq:
            plddt = align_uniprot_to_pdb(pdb_seq, up_seq, up_scores)
        else:
            atlas_zip = getattr(row, "atlas_zip_path", "")
            fb = fallback_atlas_zip_plddt(atlas_zip, len(res_df))
            if fb is not None:
                plddt = fb
                src = "atlas_zip_plddt"
            else:
                plddt = np.full(len(res_df), np.nan)

        wall = time.perf_counter() - t0
        out_df = pd.DataFrame({
            "protein_id": pid,
            "pos_idx": res_df["pos_idx"],
            "pdb_resseq": res_df["pdb_resseq"],
            "wt_aa": res_df["wt_aa"],
            "afdb_plddt": plddt,
            "plddt_source": src,
        })
        append_tsv(out_df, stage_tsv)
        done.add(pid)
        append_tsv(pd.DataFrame([{
            "protein_id": pid, "stage": "plddt", "n_residues": len(res_df),
            "wall_sec": round(wall, 4), "gpu_peak_mb": 0.0, "status": src,
        }]), time_tsv)


# ==============================================================================
# Stage 2: 1-Second Static Geometry — RSA, CN10, CN12, WCN (0-GPU, ~0.5–1 s)
# ==============================================================================

def compute_rsa_freesasa(pdb_path: str, res_df: pd.DataFrame) -> np.ndarray:
    """Compute per-residue RSA (Tien 2013 maxASA) via FreeSASA (Biopython fallback)."""
    try:
        import freesasa
        freesasa.setVerbosity(freesasa.nowarnings)
        struct = freesasa.Structure(pdb_path)
        result = freesasa.calc(struct)
        res_areas = result.residueAreas()
        chain_id = str(res_df["chain_id"].iloc[0])
        chain_map = res_areas.get(chain_id, next(iter(res_areas.values())))
        rsa = np.full(len(res_df), np.nan, dtype=np.float64)
        for i, row in enumerate(res_df.itertuples(index=False)):
            key = f"{row.pdb_resseq}{row.pdb_icode}".strip()
            area_obj = chain_map.get(key) or chain_map.get(str(row.pdb_resseq))
            if area_obj is not None:
                max_asa = TIEN2013_MAX_ASA.get(row.wt_aa, 200.0)
                rsa[i] = min(1.5, float(area_obj.total) / max_asa)
        return rsa
    except Exception:
        # Pure Biopython ShrakeRupley fallback
        from Bio.PDB.SASA import ShrakeRupley
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("p", pdb_path)
        # Strip HETATM (ligands/ions) before Shrake-Rupley fallback so RSA is protein-only
        for _ch in structure[0].get_chains():
            for _res in list(_ch.get_residues()):
                if _res.id[0] != " ":
                    _ch.detach_child(_res.id)
        sr = ShrakeRupley()
        sr.compute(structure[0], level="R")
        chain_id = str(res_df["chain_id"].iloc[0])
        chain = structure[0][chain_id] if chain_id in structure[0] else next(structure[0].get_chains())
        sasa_map = {}
        for r in chain.get_residues():
            if is_aa(r, standard=False):
                sasa_map[(int(r.id[1]), str(r.id[2]).strip())] = float(getattr(r, "sasa", np.nan))
        rsa = np.full(len(res_df), np.nan, dtype=np.float64)
        for i, row in enumerate(res_df.itertuples(index=False)):
            val = sasa_map.get((int(row.pdb_resseq), str(row.pdb_icode).strip()), np.nan)
            rsa[i] = min(1.5, val / TIEN2013_MAX_ASA.get(row.wt_aa, 200.0))
        return rsa


def run_stage_static(manifest: pd.DataFrame, out_dir: Path, overwrite: bool) -> None:
    stage_tsv = out_dir / "stage_static.tsv"
    time_tsv = out_dir / "timings_static.tsv"
    if overwrite:
        stage_tsv.unlink(missing_ok=True)
        time_tsv.unlink(missing_ok=True)
    done = load_done_ids(stage_tsv)

    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="[Stage 2] Static Geo"):
        pid = str(row.protein_id)
        if pid in done:
            continue
        t0 = time.perf_counter()
        res_df = parse_pdb_chain(row.pdb_path, str(row.chain_id))
        rsa = compute_rsa_freesasa(row.pdb_path, res_df)

        ca = res_df[["ca_x", "ca_y", "ca_z"]].to_numpy(dtype=np.float64)
        cb = res_df[["cb_x", "cb_y", "cb_z"]].to_numpy(dtype=np.float64)
        # Pairwise squared distance matrices (fast vectorized BLAS)
        d2_ca = np.sum((ca[:, None, :] - ca[None, :, :]) ** 2, axis=-1)
        d2_cb = np.sum((cb[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        np.fill_diagonal(d2_ca, np.inf)
        np.fill_diagonal(d2_cb, np.inf)

        cn10_ca = np.sum(d2_ca <= 100.0, axis=1)
        cn10_cb = np.sum(d2_cb <= 100.0, axis=1)
        cn12_ca = np.sum(d2_ca <= 144.0, axis=1)  # v5.0.5 12 A C-alpha anchor
        wcn_ca = np.sum(1.0 / np.maximum(d2_ca, 1e-6), axis=1)
        wcn_cb = np.sum(1.0 / np.maximum(d2_cb, 1e-6), axis=1)

        wall = time.perf_counter() - t0
        out_df = pd.DataFrame({
            "protein_id": pid,
            "pos_idx": res_df["pos_idx"],
            "pdb_resseq": res_df["pdb_resseq"],
            "wt_aa": res_df["wt_aa"],
            "rsa": rsa,
            "cn10_ca": cn10_ca,
            "cn10_cb": cn10_cb,
            "cn12_ca": cn12_ca,
            "wcn_ca": wcn_ca,
            "wcn_cb": wcn_cb,
        })
        append_tsv(out_df, stage_tsv)
        done.add(pid)
        append_tsv(pd.DataFrame([{
            "protein_id": pid, "stage": "static", "n_residues": len(res_df),
            "wall_sec": round(wall, 4), "gpu_peak_mb": 0.0, "status": "ok",
        }]), time_tsv)


# ==============================================================================
# Stage 3: ThermoMPNN (2024 Stability Specialist, < 2.0 GB VRAM, ~1 s/protein)
# ==============================================================================

def run_stage_thermompnn(
    manifest: pd.DataFrame,
    out_dir: Path,
    thermompnn_dir: Path,
    overwrite: bool,
    use_subprocess: bool = False,
) -> None:
    stage_tsv = out_dir / "stage_thermompnn.tsv"
    time_tsv = out_dir / "timings_thermompnn.tsv"
    if overwrite:
        stage_tsv.unlink(missing_ok=True)
        time_tsv.unlink(missing_ok=True)
    done = load_done_ids(stage_tsv)

    ckpt_path = thermompnn_dir / "models" / "thermoMPNN_default.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"ThermoMPNN checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    parse_pdb_fn = None

    if not use_subprocess:
        sys.path.insert(0, str(thermompnn_dir))
        import omegaconf
        from omegaconf import OmegaConf
        from train_thermompnn import TransferModelPL
        from protein_mpnn_utils import alt_parse_PDB
        from datasets import Mutation

        t_load0 = time.perf_counter()
        cfg = OmegaConf.create({
            "platform": {"thermompnn_dir": str(thermompnn_dir)},
            "model": {
                "hidden_dims": [64, 32],
                "subtract_mut": True,
                "num_final_layers": 2,
                "freeze_weights": True,
                "load_pretrained": True,
                "lightattn": True,
                "lr_schedule": True,
                "protein_mpnn": str(thermompnn_dir / "vanilla_model_weights" / "v_48_020.pt"),
            },
            "training": {"learn_rate": 1e-3, "epochs": 1, "num_workers": 0},
        })
        torch.serialization.add_safe_globals([
            omegaconf.dictconfig.DictConfig, omegaconf.listconfig.ListConfig
        ])
        model = TransferModelPL.load_from_checkpoint(
            str(ckpt_path), cfg=cfg, map_location=device, weights_only=False
        )
        model.eval().to(device)
        parse_pdb_fn = alt_parse_PDB
        load_sec = time.perf_counter() - t_load0
        print(f"[ThermoMPNN] Loaded once in {load_sec:.2f} s on {device}")

    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="[Stage 3] ThermoMPNN"):
        pid = str(row.protein_id)
        if pid in done:
            continue
        res_df = parse_pdb_chain(row.pdb_path, str(row.chain_id))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        if use_subprocess:
            with tempfile.TemporaryDirectory() as tmpd:
                cmd = [
                    sys.executable, str(thermompnn_dir / "analysis" / "custom_inference.py"),
                    "--pdb", str(row.pdb_path),
                    "--chain", str(row.chain_id),
                    "--model_path", str(ckpt_path),
                    "--out_dir", tmpd,
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                csvs = list(Path(tmpd).glob("ThermoMPNN_inference_*.csv"))
                pred_df = pd.read_csv(csvs[0])
                # Columns: ddG (kcal/mol), wild-type, position (0-based), mutation
                pos_col = "position" if "position" in pred_df.columns else "pos"
                ddg_col = [c for c in pred_df.columns if "ddg" in c.lower()][0]
                wt_col = [c for c in pred_df.columns if "wild" in c.lower() or c == "wt"][0]
                mut_col = [c for c in pred_df.columns if "mut" in c.lower()][0]
                pred_df = pred_df[pred_df[wt_col] != pred_df[mut_col]]
                grp = pred_df.groupby(pos_col)[ddg_col]
                mean_ddg = np.full(len(res_df), np.nan)
                mean_abs = np.full(len(res_df), np.nan)
                max_ddg = np.full(len(res_df), np.nan)
                frac_d1 = np.full(len(res_df), np.nan)
                for p0, vals in grp:
                    idx = int(p0)
                    if 0 <= idx < len(res_df):
                        v = vals.to_numpy(dtype=np.float64)
                        mean_ddg[idx] = np.mean(v)
                        mean_abs[idx] = np.mean(np.abs(v))
                        max_ddg[idx] = np.max(v)
                        frac_d1[idx] = np.mean(v >= 1.0)
        else:
            from datasets import Mutation
            with tempfile.TemporaryDirectory() as _tmpd_mpnn:
                _tmp_pdb = str(Path(_tmpd_mpnn) / "chain.pdb")
                write_renumbered_chain_pdb(str(row.pdb_path), str(row.chain_id), _tmp_pdb)
                pdb_parsed = parse_pdb_fn(_tmp_pdb, input_chain_list=[str(row.chain_id)])
            seq_key = f"seq_chain_{row.chain_id}"
            seq = pdb_parsed[0][seq_key]
            mut_list = []
            pos_map = []
            for i, wt in enumerate(seq):
                if wt not in AA20_SET:
                    continue
                for mut in AA20:
                    if mut == wt:
                        continue
                    mut_list.append(Mutation(position=i, wildtype=wt, mutation=mut, ddG=None, pdb=pid))
                    pos_map.append(i)
            CHUNK_MUTS = 2048
            preds_all = []
            with torch.no_grad():
                for s0 in range(0, len(mut_list), CHUNK_MUTS):
                    sub_preds, _ = model.model(pdb_parsed, mut_list[s0: s0 + CHUNK_MUTS])
                    preds_all.extend(sub_preds)
            ddgs = np.array([float(p["ddG"].squeeze().item()) if hasattr(p["ddG"], "squeeze") else float(p["ddG"]) for p in preds_all], dtype=np.float32)

            # Aggregate 19 non-WT mutations per parser residue position, then map
            # parser positions (with '-' gap placeholders) back to res_df rows.
            df_tmp = pd.DataFrame({"pos0": pos_map, "ddg": ddgs})
            mean_ddg = np.full(len(res_df), np.nan)
            mean_abs = np.full(len(res_df), np.nan)
            max_ddg = np.full(len(res_df), np.nan)
            frac_d1 = np.full(len(res_df), np.nan)
            seq_to_res = map_parser_seq_to_res(res_df, seq)
            for p0, grp_vals in df_tmp.groupby("pos0")["ddg"]:
                row_idx = seq_to_res.get(int(p0))
                if row_idx is None:
                    continue
                v = grp_vals.to_numpy(dtype=np.float64)
                mean_ddg[row_idx] = np.mean(v)
                mean_abs[row_idx] = np.mean(np.abs(v))
                max_ddg[row_idx] = np.max(v)
                frac_d1[row_idx] = np.mean(v >= 1.0)
            n_unmapped = int(np.isnan(mean_abs).sum())
            if n_unmapped:
                print(f"[ThermoMPNN] WARN {pid}: {n_unmapped}/{len(res_df)} residues unmapped")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / 1e6
        else:
            peak_mb = 0.0
        wall = time.perf_counter() - t0

        out_df = pd.DataFrame({
            "protein_id": pid,
            "pos_idx": res_df["pos_idx"],
            "pdb_resseq": res_df["pdb_resseq"],
            "wt_aa": res_df["wt_aa"],
            "thermompnn_mean_ddg": mean_ddg,
            "thermompnn_mean_abs_ddg": mean_abs,
            "thermompnn_max_ddg": max_ddg,
            "thermompnn_frac_destab_1kcal": frac_d1,
        })
        append_tsv(out_df, stage_tsv)
        done.add(pid)
        append_tsv(pd.DataFrame([{
            "protein_id": pid, "stage": "thermompnn", "n_residues": len(res_df),
            "wall_sec": round(wall, 4), "gpu_peak_mb": round(peak_mb, 1), "status": "ok",
        }]), time_tsv)

    del model
    gpu_cleanup()


# ==============================================================================
# Stage 4: SaProt 650M AF2 (Foldseek 3Di + fp16 Masked-Marginal, < 4.5 GB VRAM)
# ==============================================================================

def extract_foldseek_3di(pdb_path: str, chain_id: str) -> Tuple[str, str]:
    """
    Run Foldseek `structureto3didescriptor` to extract (aa_seq, 3di_seq) for target chain.
    """
    with tempfile.TemporaryDirectory() as tmpd:
        out_tsv = Path(tmpd) / "3di.tsv"
        cmd = [
            "foldseek", "structureto3didescriptor",
            str(pdb_path), str(out_tsv),
            "--chain-name-mode", "1",
            "-v", "0",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        best_aa, best_3di = "", ""
        with open(out_tsv, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                name, aa_seq, di_seq = parts[0], parts[1], parts[2]
                # --chain-name-mode 1 appends _{chain_id}; the name column may also
                # carry the PDB title after a space (e.g. "6RNI.pdb_B DPP1 IN ...").
                name_token = name.split()[0] if name.split() else name
                if name_token.endswith(f"_{chain_id}") or name_token.endswith(f"_{chain_id}.pdb"):
                    return aa_seq, di_seq.lower()
                if not best_aa:
                    best_aa, best_3di = aa_seq, di_seq.lower()
        return best_aa, best_3di


def adaptive_chunk_size(seq_len: int, fp16: bool = True) -> int:
    """Guarantee peak VRAM <= 5.5 GB on 8 GB RTX 5070 across all sequence lengths."""
    if fp16:
        if seq_len <= 300:
            return 16
        if seq_len <= 600:
            return 8
        return 4
    else:
        if seq_len <= 250:
            return 8
        if seq_len <= 500:
            return 4
        return 2


def score_saprot_protein(
    model,
    tokenizer,
    aa_seq: str,
    di_seq: str,
    device: torch.device,
    max_ctx: int = 1022,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute SaProt masked-marginal site scores:
      - mean_llr: mean_{mut != wt} [log P(mut + 3di_i | mask_i) - log P(wt + 3di_i | mask_i)]
      - entropy : Shannon entropy H over normalized 20-AA distribution at 3di_i
      - wt_nll  : -log P_norm(wt | mask_i)
    Uses chunked batching + automatic 1,022-aa windowing for long proteins.
    """
    L = len(aa_seq)
    tokens = [f"{a}{d}" for a, d in zip(aa_seq, di_seq)]
    mask_id = tokenizer.mask_token_id
    vocab = tokenizer.get_vocab()

    mean_llr = np.full(L, np.nan, dtype=np.float64)
    entropy = np.full(L, np.nan, dtype=np.float64)
    wt_nll = np.full(L, np.nan, dtype=np.float64)

    # Pre-encode full token list -> IDs (without BOS/EOS)
    full_ids = tokenizer.convert_tokens_to_ids(tokens)
    bos_id = tokenizer.cls_token_id
    eos_id = tokenizer.eos_token_id

    chunk_sz = adaptive_chunk_size(min(L, max_ctx), fp16=True)

    # Group positions by window (single window if L <= max_ctx)
    if L <= max_ctx:
        windows = [(0, L, list(range(L)))]
    else:
        windows = []
        half = max_ctx // 2
        for i in range(L):
            w_start = max(0, min(i - half, L - max_ctx))
            w_end = w_start + max_ctx
            if windows and windows[-1][0] == w_start:
                windows[-1][2].append(i)
            else:
                windows.append((w_start, w_end, [i]))

    with torch.no_grad():
        for w_start, w_end, positions in windows:
            win_ids = [bos_id] + full_ids[w_start:w_end] + [eos_id]
            base_tensor = torch.tensor(win_ids, dtype=torch.long, device=device)

            for c0 in range(0, len(positions), chunk_sz):
                batch_pos = positions[c0: c0 + chunk_sz]
                B = len(batch_pos)
                batch = base_tensor.unsqueeze(0).repeat(B, 1)
                local_cols = [p - w_start + 1 for p in batch_pos]  # +1 for BOS
                for b_idx, col in enumerate(local_cols):
                    batch[b_idx, col] = mask_id

                logits = model(input_ids=batch).logits  # [B, W+2, V]
                log_probs = torch.log_softmax(logits.float(), dim=-1)

                for b_idx, (g_pos, col) in enumerate(zip(batch_pos, local_cols)):
                    di_tok = di_seq[g_pos]
                    wt_aa = aa_seq[g_pos]
                    aa_token_ids = [vocab.get(f"{a}{di_tok}", vocab.get(f"{a}#")) for a in AA20]
                    aa_lps = log_probs[b_idx, col, aa_token_ids].cpu().numpy()  # [20]
                    # Normalize over the 20 amino acids at this structural state
                    aa_lps_norm = aa_lps - np.logaddexp.reduce(aa_lps)
                    probs = np.exp(aa_lps_norm)
                    wt_idx = AA20.index(wt_aa)
                    wt_lp = aa_lps_norm[wt_idx]
                    llrs = np.delete(aa_lps_norm - wt_lp, wt_idx)  # 19 mutants
                    mean_llr[g_pos] = float(np.mean(llrs))
                    entropy[g_pos] = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
                    wt_nll[g_pos] = float(-wt_lp)

    return mean_llr, entropy, wt_nll


def run_stage_saprot(
    manifest: pd.DataFrame,
    out_dir: Path,
    model_path: str,
    overwrite: bool,
) -> None:
    stage_tsv = out_dir / "stage_saprot.tsv"
    time_tsv = out_dir / "timings_saprot.tsv"
    if overwrite:
        stage_tsv.unlink(missing_ok=True)
        time_tsv.unlink(missing_ok=True)
    done = load_done_ids(stage_tsv)

    from transformers import EsmForMaskedLM, EsmTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_load0 = time.perf_counter()
    tokenizer = EsmTokenizer.from_pretrained(model_path)
    model = EsmForMaskedLM.from_pretrained(model_path, torch_dtype=torch.float16).to(device).eval()
    print(f"[SaProt 650M AF2] Loaded fp16 in {time.perf_counter() - t_load0:.2f} s on {device}")

    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="[Stage 4] SaProt 650M"):
        pid = str(row.protein_id)
        if pid in done:
            continue
        res_df = parse_pdb_chain(row.pdb_path, str(row.chain_id))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        aa_seq, di_seq = extract_foldseek_3di(row.pdb_path, str(row.chain_id))
        # Sanitize any non-standard AA to 'A' only if needed; align back to PDB positions
        pdb_seq = "".join(res_df["wt_aa"].tolist())
        # Drop any non-standard positions (e.g. UNK -> 'X' from foldseek) consistently
        # from both sequences; the remaining sequence is aligned to parse_pdb_chain.
        pairs = [(a, d) for a, d in zip(aa_seq, di_seq) if a in AA20_SET]
        clean_aa = "".join(a for a, _ in pairs)
        clean_di = "".join(d for _, d in pairs)
        m_llr, ent, nll = score_saprot_protein(model, tokenizer, clean_aa, clean_di, device)

        if clean_aa == pdb_seq:
            a_llr, a_ent, a_nll = m_llr, ent, nll
        else:
            # Sequence alignment fallback (e.g. non-standard residue or length difference)
            a_llr = align_uniprot_to_pdb(pdb_seq, clean_aa, m_llr)
            a_ent = align_uniprot_to_pdb(pdb_seq, clean_aa, ent)
            a_nll = align_uniprot_to_pdb(pdb_seq, clean_aa, nll)
            n_unmapped = int(np.isnan(a_llr).sum())
            if n_unmapped:
                print(f"[SaProt] WARN {pid}: {n_unmapped}/{len(pdb_seq)} residues unmapped (foldseek_len={len(clean_aa)})")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / 1e6
        else:
            peak_mb = 0.0
        wall = time.perf_counter() - t0

        out_df = pd.DataFrame({
            "protein_id": pid,
            "pos_idx": res_df["pos_idx"],
            "pdb_resseq": res_df["pdb_resseq"],
            "wt_aa": res_df["wt_aa"],
            "saprot_mean_llr": a_llr,
            "saprot_entropy": a_ent,
            "saprot_wt_nll": a_nll,
        })
        append_tsv(out_df, stage_tsv)
        done.add(pid)
        append_tsv(pd.DataFrame([{
            "protein_id": pid, "stage": "saprot", "n_residues": len(res_df),
            "wall_sec": round(wall, 4), "gpu_peak_mb": round(peak_mb, 1), "status": "ok",
        }]), time_tsv)

    del model, tokenizer
    gpu_cleanup()


# ==============================================================================
# Stage 5: ESM-2 650M Masked-Marginal (v5.0.5 Anchor, < 4.5 GB VRAM in fp16)
# ==============================================================================

def run_stage_esm2(
    manifest: pd.DataFrame,
    out_dir: Path,
    model_path: str,
    overwrite: bool,
    fp32: bool = False,
) -> None:
    stage_tsv = out_dir / "stage_esm2_650m.tsv"
    time_tsv = out_dir / "timings_esm2_650m.tsv"
    if overwrite:
        stage_tsv.unlink(missing_ok=True)
        time_tsv.unlink(missing_ok=True)
    done = load_done_ids(stage_tsv)

    from transformers import AutoTokenizer, EsmForMaskedLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if fp32 else torch.float16
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = EsmForMaskedLM.from_pretrained(model_path, torch_dtype=dtype).to(device).eval()
    print(f"[ESM-2 650M] Loaded ({dtype}) in {time.perf_counter() - t_load0:.2f} s on {device}")

    aa_ids = [tokenizer.convert_tokens_to_ids(a) for a in AA20]
    mask_id = tokenizer.mask_token_id
    bos_id = tokenizer.cls_token_id
    eos_id = tokenizer.eos_token_id
    max_ctx = 1022

    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="[Stage 5] ESM-2 650M"):
        pid = str(row.protein_id)
        if pid in done:
            continue
        res_df = parse_pdb_chain(row.pdb_path, str(row.chain_id))
        seq = "".join(res_df["wt_aa"].tolist())
        L = len(seq)
        full_ids = [tokenizer.convert_tokens_to_ids(a) for a in seq]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        mean_llr = np.full(L, np.nan, dtype=np.float64)
        entropy = np.full(L, np.nan, dtype=np.float64)
        wt_nll = np.full(L, np.nan, dtype=np.float64)
        chunk_sz = adaptive_chunk_size(min(L, max_ctx), fp16=not fp32)

        if L <= max_ctx:
            windows = [(0, L, list(range(L)))]
        else:
            windows = []
            half = max_ctx // 2
            for i in range(L):
                w_start = max(0, min(i - half, L - max_ctx))
                if windows and windows[-1][0] == w_start:
                    windows[-1][2].append(i)
                else:
                    windows.append((w_start, w_start + max_ctx, [i]))

        with torch.no_grad():
            for w_start, w_end, positions in windows:
                base_tensor = torch.tensor(
                    [bos_id] + full_ids[w_start:w_end] + [eos_id],
                    dtype=torch.long, device=device,
                )
                for c0 in range(0, len(positions), chunk_sz):
                    batch_pos = positions[c0: c0 + chunk_sz]
                    B = len(batch_pos)
                    batch = base_tensor.unsqueeze(0).repeat(B, 1)
                    local_cols = [p - w_start + 1 for p in batch_pos]
                    for b_idx, col in enumerate(local_cols):
                        batch[b_idx, col] = mask_id

                    logits = model(input_ids=batch).logits
                    log_probs = torch.log_softmax(logits.float(), dim=-1)

                    for b_idx, (g_pos, col) in enumerate(zip(batch_pos, local_cols)):
                        aa_lps = log_probs[b_idx, col, aa_ids].cpu().numpy()
                        aa_lps_norm = aa_lps - np.logaddexp.reduce(aa_lps)
                        probs = np.exp(aa_lps_norm)
                        wt_idx = AA20.index(seq[g_pos])
                        wt_lp = aa_lps_norm[wt_idx]
                        llrs = np.delete(aa_lps_norm - wt_lp, wt_idx)
                        mean_llr[g_pos] = float(np.mean(llrs))
                        entropy[g_pos] = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
                        wt_nll[g_pos] = float(-wt_lp)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / 1e6
        else:
            peak_mb = 0.0
        wall = time.perf_counter() - t0

        out_df = pd.DataFrame({
            "protein_id": pid,
            "pos_idx": res_df["pos_idx"],
            "pdb_resseq": res_df["pdb_resseq"],
            "wt_aa": res_df["wt_aa"],
            "esm2_650m_mean_llr": mean_llr,
            "esm2_650m_entropy": entropy,
            "esm2_650m_wt_nll": wt_nll,
        })
        append_tsv(out_df, stage_tsv)
        done.add(pid)
        append_tsv(pd.DataFrame([{
            "protein_id": pid, "stage": "esm2_650m", "n_residues": L,
            "wall_sec": round(wall, 4), "gpu_peak_mb": round(peak_mb, 1), "status": "ok",
        }]), time_tsv)

    del model, tokenizer
    gpu_cleanup()


# ==============================================================================
# Stage 6: ProteinMPNN Backbone-Only Anchor (v_48_020, < 1.5 GB VRAM, ~0.8 s)
# ==============================================================================

def run_stage_pmpnn(
    manifest: pd.DataFrame,
    out_dir: Path,
    pmpnn_dir: Path,
    overwrite: bool,
) -> None:
    stage_tsv = out_dir / "stage_pmpnn_bb.tsv"
    time_tsv = out_dir / "timings_pmpnn_bb.tsv"
    if overwrite:
        stage_tsv.unlink(missing_ok=True)
        time_tsv.unlink(missing_ok=True)
    done = load_done_ids(stage_tsv)

    sys.path.insert(0, str(pmpnn_dir))
    from protein_mpnn_utils import ProteinMPNN, parse_PDB, tied_featurize

    ckpt_path = pmpnn_dir / "vanilla_model_weights" / "v_48_020.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"ProteinMPNN weights not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model = ProteinMPNN(
        ca_only=False, num_letters=21, node_features=128, edge_features=128,
        hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
        augment_eps=0.0, k_neighbors=ckpt["num_edges"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    mpnn_alphabet = "ACDEFGHIKLMNPQRSTVWYX"

    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="[Stage 6] ProteinMPNN bb"):
        pid = str(row.protein_id)
        if pid in done:
            continue
        res_df = parse_pdb_chain(row.pdb_path, str(row.chain_id))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with tempfile.TemporaryDirectory() as _tmpd_pmpnn:
            _tmp_pdb_pmpnn = str(Path(_tmpd_pmpnn) / "chain.pdb")
            write_renumbered_chain_pdb(str(row.pdb_path), str(row.chain_id), _tmp_pdb_pmpnn)
            batch_clones = parse_PDB(_tmp_pdb_pmpnn, input_chain_list=[str(row.chain_id)])
        parser_seq = str(batch_clones[0].get(f"seq_chain_{row.chain_id}", ""))
        out = tied_featurize(
            batch_clones, device, None, None, None, None, None, None,
        )
        X, S, mask, lengths, chain_M, chain_encoding_all = (
            out[0], out[1], out[2], out[3], out[4], out[5],
        )
        residue_idx = out[12]
        with torch.no_grad():
            # Backbone-only unconditional sequence probabilities
            log_probs = model.unconditional_probs(X, mask, residue_idx, chain_encoding_all)[0]  # [L, 21]
            lp20 = log_probs[:, :20].float().cpu().numpy()
            lp20 = lp20 - np.logaddexp.reduce(lp20, axis=1, keepdims=True)
            probs = np.exp(lp20)

        entropy = np.full(len(res_df), np.nan)
        mean_llr = np.full(len(res_df), np.nan)
        wt_nll = np.full(len(res_df), np.nan)
        # Map parser sequence positions (includes '-' gaps) to res_df rows.
        seq_to_res = map_parser_seq_to_res(res_df, parser_seq)
        for i_parser, row_idx in seq_to_res.items():
            if i_parser < 0 or i_parser >= len(lp20):
                continue
            wt = parser_seq[i_parser]
            if wt not in mpnn_alphabet[:20]:
                continue
            wt_i = mpnn_alphabet.index(wt)
            p_row = probs[i_parser]
            entropy[row_idx] = float(-np.sum(p_row * np.log(np.clip(p_row, 1e-12, 1.0))))
            wt_lp = lp20[i_parser, wt_i]
            wt_nll[row_idx] = float(-wt_lp)
            mean_llr[row_idx] = float(np.mean(np.delete(lp20[i_parser] - wt_lp, wt_i)))
        n_unmapped = int(np.isnan(entropy).sum())
        if n_unmapped:
            print(f"[ProteinMPNN] WARN {pid}: {n_unmapped}/{len(res_df)} residues unmapped")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_mb = torch.cuda.max_memory_allocated() / 1e6
        else:
            peak_mb = 0.0
        wall = time.perf_counter() - t0

        out_df = pd.DataFrame({
            "protein_id": pid,
            "pos_idx": res_df["pos_idx"],
            "pdb_resseq": res_df["pdb_resseq"],
            "wt_aa": res_df["wt_aa"],
            "pmpnn_bb_entropy": entropy,
            "pmpnn_bb_mean_llr": mean_llr,
            "pmpnn_bb_wt_nll": wt_nll,
        })
        append_tsv(out_df, stage_tsv)
        done.add(pid)
        append_tsv(pd.DataFrame([{
            "protein_id": pid, "stage": "pmpnn_bb", "n_residues": len(res_df),
            "wall_sec": round(wall, 4), "gpu_peak_mb": round(peak_mb, 1), "status": "ok",
        }]), time_tsv)

    del model
    gpu_cleanup()


# ==============================================================================
# Stage 7: Merge, Within-Domain Percentile Ranks & M3' Rank Fusions
# ==============================================================================

def within_protein_rank(df: pd.DataFrame, col: str, higher_is_more_sensitive: bool) -> pd.Series:
    vals = df[col] if higher_is_more_sensitive else -df[col]
    return vals.groupby(df["protein_id"]).rank(pct=True, method="average")


def run_stage_fuse(out_dir: Path) -> None:
    stage_files = [
        out_dir / "stage_static.tsv",
        out_dir / "stage_plddt.tsv",
        out_dir / "stage_thermompnn.tsv",
        out_dir / "stage_saprot.tsv",
        out_dir / "stage_esm2_650m.tsv",
        out_dir / "stage_pmpnn_bb.tsv",
    ]
    dfs = [pd.read_csv(p, sep="\t") for p in stage_files if p.exists()]
    if not dfs:
        raise RuntimeError("No stage TSV outputs found to merge.")

    merged = dfs[0]
    key_cols = ["protein_id", "pos_idx", "pdb_resseq", "wt_aa"]
    for d in dfs[1:]:
        extra_cols = [c for c in d.columns if c not in merged.columns]
        merged = merged.merge(d[key_cols + extra_cols], on=key_cols, how="left")

    # Oriented within-domain percentile ranks (exact v5.0.5 convention: higher = more damaging/sensitive)
    orientation_spec = {
        "rsa": False,
        "cn10_ca": True,
        "cn12_ca": True,
        "wcn_ca": True,
        "afdb_plddt": True,
        "thermompnn_mean_abs_ddg": True,
        "thermompnn_mean_ddg": True,
        "saprot_mean_llr": False,
        "saprot_entropy": False,
        "esm2_650m_entropy": False,
        "esm2_650m_mean_llr": False,
        "pmpnn_bb_entropy": False,
        "pmpnn_bb_mean_llr": False,
    }
    for col, higher_sens in orientation_spec.items():
        if col in merged.columns:
            merged[f"rank_{col}"] = within_protein_rank(merged, col, higher_sens)

    # Explicit SaProt direction (larger = more sensitive) and aliases
    if "saprot_mean_llr" in merged.columns:
        merged["saprot"] = -merged["saprot_mean_llr"]
        merged["rank_saprot"] = within_protein_rank(merged, "saprot", True)
    if "esm2_650m_mean_llr" in merged.columns:
        merged["esm2_650m"] = merged["esm2_650m_mean_llr"]
    if "pmpnn_bb_entropy" in merged.columns:
        merged["proteinmpnn_bb"] = merged["pmpnn_bb_entropy"]
    if "thermompnn_mean_abs_ddg" in merged.columns:
        merged["thermompnn"] = merged["thermompnn_mean_abs_ddg"]
    if "afdb_plddt" in merged.columns:
        merged["plddt"] = merged["afdb_plddt"]
    if "cn12_ca" in merged.columns:
        merged["contacts_12A"] = merged["cn12_ca"]

    # v5.0.5 Anchor M3' rank fusion (RSA + ESM-2 650M + ProteinMPNN bb)
    v5_cols = [c for c in ["rank_rsa", "rank_esm2_650m_entropy", "rank_pmpnn_bb_entropy"] if c in merged.columns]
    if len(v5_cols) == 3:
        merged["m3prime_v5_rank"] = merged[v5_cols].mean(axis=1)

    # v6.0 Modern M3' rank fusion (RSA + SaProt 650M + ThermoMPNN)
    v6_cols = [c for c in ["rank_rsa", "rank_saprot_mean_llr", "rank_thermompnn_mean_abs_ddg"] if c in merged.columns]
    if len(v6_cols) == 3:
        merged["m3prime_v6_modern_rank"] = merged[v6_cols].mean(axis=1)

    merged_path = out_dir / "modern_baselines_v6_merged.parquet"
    merged.to_parquet(merged_path, index=False)
    merged.to_csv(out_dir / "modern_baselines_v6_merged.tsv.gz", sep="\t", index=False, compression="gzip")

    # Export canonical baseline table and 186 table.
    if {"saprot", "esm2_650m"}.issubset(merged.columns):
        from scipy.stats import spearmanr
        v = merged[["rank_saprot", "rank_esm2_650m_entropy"]].dropna()
        if len(v) > 3:
            rho = float(spearmanr(v["rank_saprot"], v["rank_esm2_650m_entropy"]).correlation)
            print(f"[fuse] spearmanr(rank_saprot, rank_esm2_650m_entropy) = {rho:.3f}")
            if rho <= 0.30:
                raise RuntimeError(f"SaProt direction check failed: rho={rho:.3f} <= 0.30")
    data_v6 = Path("data/v6")
    if data_v6.is_dir():
        bcols = {
            "protein_id": "protein_id", "pos_idx": "pos_idx", "pdb_resseq": "pdb_resseq",
            "wt_aa": "wt_aa", "pLDDT": "plddt", "RSA": "rsa",
            "ThermoMPNN": "thermompnn", "ProteinMPNN": "proteinmpnn_bb",
            "ESM2": "esm2_650m", "SaProt": "saprot",
        }
        base_out = merged[[c for c in bcols.values() if c in merged.columns]].rename(
            columns={v: k for k, v in bcols.items() if v in merged.columns}
        )
        base_out.to_parquet(data_v6 / "v6_baseline_scores.parquet", index=False)
    tbl_dir = Path("results/v6_tables")
    tbl_dir.mkdir(parents=True, exist_ok=True)
    export_cols = ["protein_id", "pos_idx", "pdb_resseq", "wt_aa", "rsa", "plddt",
                   "plddt_source",
                   "contacts_12A", "esm2_650m", "proteinmpnn_bb", "thermompnn",
                   "saprot", "thermompnn_mean_ddg", "saprot_entropy", "esm2_650m_entropy",
                   "pmpnn_bb_entropy"]
    # Raw MD-keyed table (protein_id=md_entry_id, pdb_resseq). 186a maps it to exp sites
    # and writes results/v6_tables/modern_baselines_v6.tsv; keep separate to avoid overwrite.
    merged[[c for c in export_cols if c in merged.columns]].to_csv(
        out_dir / "modern_baselines_v6_mdkeys.tsv", sep="\t", index=False
    )

    # Aggregate Pareto-frontier wall-clock & VRAM summary
    t_files = sorted(x for x in out_dir.glob("timings_*.tsv")
                     if x.name not in {"timings_v6_all.tsv", "timings_v6_summary.tsv"})
    if t_files:
        tdf = pd.concat([pd.read_csv(f, sep="\t") for f in t_files], ignore_index=True)
        tdf.to_csv(out_dir / "timings_v6_all.tsv", sep="\t", index=False)
        summary = tdf.groupby("stage").agg(
            n_proteins=("protein_id", "nunique"),
            median_wall_sec=("wall_sec", "median"),
            total_wall_min=("wall_sec", lambda s: round(s.sum() / 60.0, 2)),
            max_gpu_peak_mb=("gpu_peak_mb", "max"),
        ).reset_index()
        summary.to_csv(out_dir / "timings_v6_summary.tsv", sep="\t", index=False)
        print("\n=== v6.0 Pareto Timing & VRAM Summary ===")
        print(summary.to_string(index=False))


# ==============================================================================
# CLI Entrypoint
# ==============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="MeltSlope-Dyn v6.0 Modern Baselines Pipeline")
    ap.add_argument("--manifest", required=True, help="Path to v6_manifest.tsv")
    ap.add_argument("--out-dir", default="results/v6_baselines", help="Output directory")
    ap.add_argument("--stages", default="all", help="Comma list or 'all': plddt,static,thermompnn,saprot,esm2,pmpnn,fuse")
    ap.add_argument("--thermompnn-dir", default="external/ThermoMPNN")
    ap.add_argument("--thermompnn-subprocess", action="store_true", help="Fallback to analysis/custom_inference.py")
    ap.add_argument("--saprot-path", default="checkpoints_v6/SaProt_650M_AF2")
    ap.add_argument("--esm2-path", default="checkpoints_v6/esm2_t33_650M_UR50D")
    ap.add_argument("--esm2-fp32", action="store_true", help="Run ESM-2 650M in fp32 (exact v5.0.5 Table S12 match)")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16", help="ESM-2 precision; script default FP16, FP32 parity rho=0.999985")
    ap.add_argument("--pmpnn-dir", default=os.environ.get("PROTEINMPNN_DIR", "external/ProteinMPNN"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest, sep="\t")
    manifest = manifest.drop_duplicates(subset=["protein_id"], keep="first").reset_index(drop=True)

    all_stages = ["plddt", "static", "thermompnn", "saprot", "esm2", "pmpnn", "fuse"]
    stages = all_stages if args.stages == "all" else [s.strip() for s in args.stages.split(",")]

    if "plddt" in stages:
        run_stage_plddt(manifest, out_dir, args.overwrite)
    if "static" in stages:
        run_stage_static(manifest, out_dir, args.overwrite)
    if "thermompnn" in stages:
        run_stage_thermompnn(manifest, out_dir, Path(args.thermompnn_dir), args.overwrite, args.thermompnn_subprocess)
    if "saprot" in stages:
        run_stage_saprot(manifest, out_dir, args.saprot_path, args.overwrite)
    if "esm2" in stages:
        run_stage_esm2(manifest, out_dir, args.esm2_path, args.overwrite, fp32=(args.esm2_fp32 or args.precision == "fp32"))
    if "pmpnn" in stages:
        run_stage_pmpnn(manifest, out_dir, Path(args.pmpnn_dir), args.overwrite)
    if "fuse" in stages:
        run_stage_fuse(out_dir)


if __name__ == "__main__":
    main()
