#!/usr/bin/env python3
"""
code/183_fetch_misato_holo_features.py

Memory-safe (<2 GB RAM) extractor for per-residue holo protein dynamics
and active-site ligand-pocket geometry from MISATO MD.hdf5 (Zenodo 7711953).

Supports:
  1. Local HDF5 lazy key-level indexing (--hdf5) with optional --delete-raw-after-extract
  2. Remote HTTP byte-range streaming (--remote-url) via fsspec + h5py
  3. Checkpoint/resume (--resume) and RCSB nonpolymer buffer-ligand QC (--verify-rcsb-ligands)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import h5py
import numpy as np

try:
    from scipy.spatial import cKDTree  # optional fast path
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# Crystallization/buffer/solvent artifacts excluded from true-holo classification
BUFFER_LIGANDS: Set[str] = {
    "HOH", "WAT", "DOD", "GOL", "SO4", "PO4", "EDO", "PEG", "PGE", "PG4",
    "CL", "NA", "K", "ACT", "DMS", "MPD", "BME", "TRS", "FMT", "CIT",
    "MES", "EPE", "HEP", "IMD", "ACE", "NME", "BR", "IOD", "NO3", "SCN",
    "ACY", "NH4", "BCT", "UNX", "UNL",
}

# Van der Waals radii (Angstrom) by atomic number for Shrake-Rupley SASA
VDW_RADII: Dict[int, float] = {
    1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    15: 1.80, 16: 1.80, 17: 1.75, 34: 1.90,
}
DEFAULT_VDW = 1.75
PROBE_RADIUS = 1.40

# Generic mean MaxASA (Tien et al. 2013 empirical average ~180 A^2) used when
# raw MISATO integer residue code mapping is not needed for exact AA identity
DEFAULT_MAX_ASA = 180.0

TSV_COLUMNS = [
    "pdb_id", "chain_idx", "res_pos_1based", "res_code_misato",
    "ca_rmsf_A", "heavy_rmsf_mean_A", "heavy_rmsf_max_A", "adaptability_h5_mean_A",
    "dist_to_ligand_frame0_A", "dist_to_ligand_mean_A", "dist_to_ligand_min_A",
    "pocket_contact_freq_6A", "rsa_frame0", "cn10_ca", "spatial_zone",
    "is_catalytic_4p5A", "ligand_n_heavy", "ligand_ccd_ids",
    "ligand_rmsd_median_A", "frames_bsasa_mean", "frames_ie_mean",
    "ligand_stable_qc",
]


def fibonacci_sphere(n_points: int = 92) -> np.ndarray:
    """Return unit vectors uniformly distributed on the unit sphere."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


UNIT_SPHERE_92 = fibonacci_sphere(92)


def load_target_pdbs(
    overlap_tsv: Path,
    mode: str = "representative",
    holo_only: bool = True,
) -> Tuple[List[str], Dict[str, dict]]:
    """
    Parse overlap_pairs_verified.tsv and select target MISATO PDB IDs.
    mode='representative': 1 highest-ranked PDB per (exp_dataset, exp_entry_id)
    mode='all': all matched MISATO PDB IDs
    """
    by_exp: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    all_rows: List[dict] = []
    with overlap_tsv.open("r", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("md_atlas") != "MISATO":
                continue
            is_holo = str(row.get("is_true_holo", "")).strip().lower() == "true"
            if holo_only and not is_holo:
                continue
            row["_is_holo"] = is_holo
            all_rows.append(row)
            by_exp[(row["exp_dataset"], row["exp_entry_id"])].append(row)

    selected_pdbs: Dict[str, dict] = {}
    if mode == "representative":
        for _, lst in by_exp.items():
            lst.sort(
                key=lambda r: (
                    r["_is_holo"],
                    float(r.get("identity", 0.0)),
                    float(r.get("cov_short", 0.0)),
                    int(r.get("md_len", 0)),
                ),
                reverse=True,
            )
            best = lst[0]
            pdb = best["md_pdb_id"].strip().upper()
            if pdb not in selected_pdbs:
                selected_pdbs[pdb] = best
    elif mode == "all":
        for r in all_rows:
            pdb = r["md_pdb_id"].strip().upper()
            if pdb not in selected_pdbs:
                selected_pdbs[pdb] = r
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return sorted(selected_pdbs.keys()), selected_pdbs


def fetch_rcsb_true_holo_ligands(
    pdb_ids: List[str], batch_size: int = 250
) -> Dict[str, List[str]]:
    """
    Query RCSB GraphQL API in batches to get non-buffer ligand CCD IDs per PDB.
    """
    url = "https://data.rcsb.org/graphql"
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        nonpolymer_entities {
          nonpolymer_comp {
            chem_comp { id }
          }
        }
      }
    }
    """
    result: Dict[str, List[str]] = {}
    for i in range(0, len(pdb_ids), batch_size):
        batch = pdb_ids[i : i + batch_size]
        payload = json.dumps({"query": query, "variables": {"ids": batch}}).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for entry in data.get("data", {}).get("entries") or []:
                pid = entry["rcsb_id"].upper()
                ligs = []
                for npe in entry.get("nonpolymer_entities") or []:
                    cid = (
                        npe.get("nonpolymer_comp", {})
                        .get("chem_comp", {})
                        .get("id", "")
                        .upper()
                    )
                    if cid and cid not in BUFFER_LIGANDS:
                        ligs.append(cid)
                result[pid] = sorted(set(ligs))
        except Exception as exc:
            print(f"[WARN] RCSB GraphQL batch {i} failed: {exc}", file=sys.stderr)
    return result


def kabsch_align_trajectory(
    traj: np.ndarray, fit_indices: np.ndarray
) -> np.ndarray:
    """
    Align all frames (T, N, 3) onto frame 0 using Kabsch SVD on fit_indices (e.g. CA).
    Operates in float64 for rotation matrices, returns float32 array of shape (T, N, 3).
    """
    T, N, _ = traj.shape
    if len(fit_indices) < 3:
        return traj.astype(np.float32, copy=True)

    ref_fit = traj[0, fit_indices, :].astype(np.float64)
    ref_center = ref_fit.mean(axis=0)
    Q = ref_fit - ref_center

    aligned = np.empty((T, N, 3), dtype=np.float32)
    aligned[0] = (traj[0].astype(np.float64) - ref_center).astype(np.float32)

    for t in range(1, T):
        mob_fit = traj[t, fit_indices, :].astype(np.float64)
        mob_center = mob_fit.mean(axis=0)
        P = mob_fit - mob_center
        H = P.T @ Q
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
        R = Vt.T @ D @ U.T
        aligned[t] = ((traj[t].astype(np.float64) - mob_center) @ R.T).astype(np.float32)
    return aligned


def compute_atom_rmsf(aligned_traj: np.ndarray) -> np.ndarray:
    """Compute per-atom RMSF (Angstrom) over frames axis=0."""
    mean_xyz = aligned_traj.mean(axis=0, keepdims=True)
    diff = aligned_traj - mean_xyz
    sq_disp = np.sum(diff * diff, axis=-1)  # (T, N)
    return np.sqrt(np.mean(sq_disp, axis=0)).astype(np.float32)


def compute_shrake_rupley_sasa(
    heavy_xyz: np.ndarray, heavy_elem: np.ndarray
) -> np.ndarray:
    """
    Fast pure-NumPy (or cKDTree-accelerated) Shrake-Rupley SASA per heavy atom.
    """
    n_atoms = len(heavy_xyz)
    if n_atoms == 0:
        return np.zeros(0, dtype=np.float32)

    radii = np.array(
        [VDW_RADII.get(int(z), DEFAULT_VDW) + PROBE_RADIUS for z in heavy_elem],
        dtype=np.float32,
    )
    max_r = float(radii.max())
    sasa = np.zeros(n_atoms, dtype=np.float32)

    if HAS_SCIPY:
        tree = cKDTree(heavy_xyz)
        neighbors_list = tree.query_ball_point(heavy_xyz, r=2.0 * max_r)
    else:
        neighbors_list = None

    for i in range(n_atoms):
        ri = radii[i]
        ci = heavy_xyz[i]
        if neighbors_list is not None:
            nbrs = [j for j in neighbors_list[i] if j != i]
        else:
            d2 = np.sum((heavy_xyz - ci) ** 2, axis=-1)
            cutoff = (ri + max_r) ** 2
            nbrs = np.where((d2 > 0.0) & (d2 < cutoff))[0]

        if len(nbrs) == 0:
            sasa[i] = 4.0 * math.pi * (ri * ri)
            continue

        pts = ci + ri * UNIT_SPHERE_92  # (92, 3)
        nbr_xyz = heavy_xyz[nbrs]       # (K, 3)
        nbr_r2 = (radii[nbrs] ** 2)[None, :]  # (1, K)
        # Squared distance from 92 sphere points to K neighbor centers
        d2_pts = np.sum((pts[:, None, :] - nbr_xyz[None, :, :]) ** 2, axis=-1)
        exposed = ~np.any(d2_pts < nbr_r2, axis=-1)
        sasa[i] = 4.0 * math.pi * (ri * ri) * (float(exposed.sum()) / len(UNIT_SPHERE_92))
    return sasa


def segment_chain_residues(
    chain_atoms_type: np.ndarray,
    chain_atoms_residue: np.ndarray,
    chain_atoms_number: np.ndarray,
    chain_atoms_element: np.ndarray,
) -> List[Tuple[int, int, np.ndarray]]:
    """
    Identify per-residue (ca_local_idx, misato_res_code, heavy_local_indices)
    within a single protein chain.

    Uses CA atoms (atoms_type == 14) as anchors and groups surrounding heavy atoms
    by atoms_number (when monotonic residue index) or nearest-CA assignment fallback.
    """
    ca_indices = np.where(chain_atoms_type == 14)[0]
    n_res = len(ca_indices)
    if n_res == 0:
        return []

    heavy_mask = chain_atoms_element != 1
    # Check if atoms_number behaves like a residue index (n_unique ~ n_res)
    uniq_num = np.unique(chain_atoms_number)
    use_atoms_number = (
        abs(len(uniq_num) - n_res) <= max(3, int(0.05 * n_res))
        and len(uniq_num) < 0.5 * len(chain_atoms_number)
    )

    residues: List[Tuple[int, int, np.ndarray]] = []
    if use_atoms_number:
        for ca_i in ca_indices:
            res_num = chain_atoms_number[ca_i]
            res_heavy = np.where((chain_atoms_number == res_num) & heavy_mask)[0]
            if len(res_heavy) == 0:
                res_heavy = np.array([ca_i], dtype=np.int64)
            residues.append((int(ca_i), int(chain_atoms_residue[ca_i]), res_heavy))
    else:
        # Fallback: partition atom spans at midpoints between consecutive CA indices
        bounds = np.empty(n_res + 1, dtype=np.int64)
        bounds[0] = 0
        bounds[-1] = len(chain_atoms_type)
        if n_res > 1:
            # Residue N atom is typically 1-2 atoms before CA
            bounds[1:-1] = np.maximum(ca_indices[:-1] + 1, ca_indices[1:] - 2)
        for r_i, ca_i in enumerate(ca_indices):
            lo, hi = int(bounds[r_i]), int(bounds[r_i + 1])
            span = np.arange(lo, hi, dtype=np.int64)
            res_heavy = span[heavy_mask[lo:hi]]
            if len(res_heavy) == 0:
                res_heavy = np.array([ca_i], dtype=np.int64)
            residues.append((int(ca_i), int(chain_atoms_residue[ca_i]), res_heavy))
    return residues


def extract_pdb_features(
    grp: h5py.Group,
    pdb_id: str,
    ligand_ccd_ids: str = "",
    frame_stride: int = 5,
) -> List[dict]:
    """Extract per-residue holo dynamics & pocket geometry for one MISATO PDB group."""
    mol_starts = np.asarray(grp["molecules_begin_atom_index"][:], dtype=np.int64)
    atoms_elem = np.asarray(grp["atoms_element"][:], dtype=np.int32)
    atoms_type = np.asarray(grp["atoms_type"][:], dtype=np.int32)
    atoms_res = np.asarray(grp["atoms_residue"][:], dtype=np.int32)
    atoms_num = np.asarray(grp["atoms_number"][:], dtype=np.int32)
    traj = np.asarray(grp["trajectory_coordinates"][:], dtype=np.float32)  # (T, N, 3)

    n_frames, n_atoms, _ = traj.shape
    if len(mol_starts) < 2:
        return []

    lig_start = int(mol_starts[-1])
    lig_elem = atoms_elem[lig_start:n_atoms]
    lig_heavy_global = lig_start + np.where(lig_elem != 1)[0]
    ligand_n_heavy = int(len(lig_heavy_global))
    if ligand_n_heavy == 0:
        return []

    # Optional precomputed adaptability (only present in preprocessed HDF5)
    has_h5_adapt = "feature_atoms_adaptability" in grp
    h5_adapt = (
        np.asarray(grp["feature_atoms_adaptability"][:], dtype=np.float32)
        if has_h5_adapt and len(grp["feature_atoms_adaptability"]) == n_atoms
        else None
    )

    # Complex-level trajectory observables
    lig_rmsd_med = (
        float(np.median(grp["frames_rmsd_ligand"][:]))
        if "frames_rmsd_ligand" in grp
        else float("nan")
    )
    bsasa_mean = (
        float(np.mean(grp["frames_bSASA"][:])) if "frames_bSASA" in grp else float("nan")
    )
    ie_mean = (
        float(np.mean(grp["frames_interaction_energy"][:]))
        if "frames_interaction_energy" in grp
        else float("nan")
    )

    # Protein heavy-atom SASA at frame 0 (entire receptor together so inter-chain
    # interfaces are properly buried)
    prot_heavy_global = np.where(atoms_elem[:lig_start] != 1)[0]
    prot_sasa_heavy = compute_shrake_rupley_sasa(
        traj[0, prot_heavy_global, :], atoms_elem[prot_heavy_global]
    )
    global_to_sasa = np.zeros(lig_start, dtype=np.float32)
    global_to_sasa[prot_heavy_global] = prot_sasa_heavy

    # Sampled frames for protein-ligand heavy-atom distance calculation
    sample_frames = np.arange(0, n_frames, max(1, frame_stride), dtype=np.int64)
    lig_traj_sample = traj[sample_frames][:, lig_heavy_global, :]  # (Ts, N_lig, 3)

    # Precompute min distance from every protein heavy atom to ligand per sampled frame
    # Chunked over protein heavy atoms (512 at a time) for minimal RAM footprint
    n_ts = len(sample_frames)
    prot_heavy_to_lig = np.empty((n_ts, len(prot_heavy_global)), dtype=np.float32)
    chunk_sz = 512
    for c0 in range(0, len(prot_heavy_global), chunk_sz):
        c1 = min(len(prot_heavy_global), c0 + chunk_sz)
        idx_chunk = prot_heavy_global[c0:c1]
        p_xyz = traj[sample_frames][:, idx_chunk, :]  # (Ts, C, 3)
        # (Ts, C, 1, 3) - (Ts, 1, N_lig, 3) -> min over N_lig
        d2 = np.sum(
            (p_xyz[:, :, None, :] - lig_traj_sample[:, None, :, :]) ** 2, axis=-1
        )
        prot_heavy_to_lig[:, c0:c1] = np.sqrt(np.min(d2, axis=-1))

    # Map global protein atom index -> column in prot_heavy_to_lig
    global_to_pcol = np.full(lig_start, -1, dtype=np.int32)
    global_to_pcol[prot_heavy_global] = np.arange(len(prot_heavy_global), dtype=np.int32)

    complex_min_dist_mean = float(np.mean(np.min(prot_heavy_to_lig, axis=1)))
    ligand_stable_qc = (
        ligand_n_heavy >= 5
        and (math.isnan(lig_rmsd_med) or lig_rmsd_med < 6.0)
        and complex_min_dist_mean < 5.0
    )

    # Global receptor CA coordinates at frame 0 for 10 A coordination number
    all_prot_ca = np.where(atoms_type[:lig_start] == 14)[0]
    all_ca_xyz0 = traj[0, all_prot_ca, :]

    rows_out: List[dict] = []
    n_prot_chains = len(mol_starts) - 1
    for chain_idx in range(n_prot_chains):
        c_start = int(mol_starts[chain_idx])
        c_end = int(mol_starts[chain_idx + 1])
        if c_end <= c_start:
            continue

        residues = segment_chain_residues(
            atoms_type[c_start:c_end],
            atoms_res[c_start:c_end],
            atoms_num[c_start:c_end],
            atoms_elem[c_start:c_end],
        )
        if len(residues) < 5:
            continue

        # Kabsch-align this chain onto frame 0 using its CA atoms
        chain_traj = traj[:, c_start:c_end, :]
        ca_local = np.array([r[0] for r in residues], dtype=np.int64)
        aligned_chain = kabsch_align_trajectory(chain_traj, ca_local)
        atom_rmsf = compute_atom_rmsf(aligned_chain)

        for res_pos, (ca_loc, res_code, heavy_loc) in enumerate(residues, start=1):
            ca_rmsf = float(atom_rmsf[ca_loc])
            heavy_rmsfs = atom_rmsf[heavy_loc]
            heavy_rmsf_mean = float(np.mean(heavy_rmsfs))
            heavy_rmsf_max = float(np.max(heavy_rmsfs))

            heavy_glob = c_start + heavy_loc
            if h5_adapt is not None:
                adapt_val = float(np.mean(h5_adapt[heavy_glob]))
            else:
                adapt_val = float("nan")

            # Residue minimum heavy-atom distance to ligand across sampled frames
            pcols = global_to_pcol[heavy_glob]
            pcols = pcols[pcols >= 0]
            if len(pcols) > 0:
                res_d_per_frame = np.min(prot_heavy_to_lig[:, pcols], axis=1)
                d_f0 = float(res_d_per_frame[0])
                d_mean = float(np.mean(res_d_per_frame))
                d_min = float(np.min(res_d_per_frame))
                contact_6a = float(np.mean(res_d_per_frame <= 6.0))
            else:
                d_f0 = d_mean = d_min = float("nan")
                contact_6a = 0.0

            # Residue SASA -> RSA proxy
            res_sasa = float(np.sum(global_to_sasa[heavy_glob]))
            rsa = min(1.0, res_sasa / DEFAULT_MAX_ASA)

            # 10 A CA coordination number
            ca_xyz = traj[0, c_start + ca_loc, :]
            d2_ca = np.sum((all_ca_xyz0 - ca_xyz) ** 2, axis=-1)
            cn10 = int(np.sum((d2_ca > 0.0) & (d2_ca <= 100.0)))

            # 3-zone spatial stratification
            if d_mean <= 6.0:
                zone = "active_pocket"
            elif rsa < 0.20:
                zone = "distal_buried_core"
            else:
                zone = "distal_surface"

            rows_out.append({
                "pdb_id": pdb_id,
                "chain_idx": chain_idx,
                "res_pos_1based": res_pos,
                "res_code_misato": res_code,
                "ca_rmsf_A": f"{ca_rmsf:.4f}",
                "heavy_rmsf_mean_A": f"{heavy_rmsf_mean:.4f}",
                "heavy_rmsf_max_A": f"{heavy_rmsf_max:.4f}",
                "adaptability_h5_mean_A": "" if math.isnan(adapt_val) else f"{adapt_val:.4f}",
                "dist_to_ligand_frame0_A": f"{d_f0:.3f}",
                "dist_to_ligand_mean_A": f"{d_mean:.3f}",
                "dist_to_ligand_min_A": f"{d_min:.3f}",
                "pocket_contact_freq_6A": f"{contact_6a:.3f}",
                "rsa_frame0": f"{rsa:.4f}",
                "cn10_ca": cn10,
                "spatial_zone": zone,
                "is_catalytic_4p5A": str(d_mean <= 4.5),
                "ligand_n_heavy": ligand_n_heavy,
                "ligand_ccd_ids": ligand_ccd_ids,
                "ligand_rmsd_median_A": "" if math.isnan(lig_rmsd_med) else f"{lig_rmsd_med:.3f}",
                "frames_bsasa_mean": "" if math.isnan(bsasa_mean) else f"{bsasa_mean:.2f}",
                "frames_ie_mean": "" if math.isnan(ie_mean) else f"{ie_mean:.2f}",
                "ligand_stable_qc": str(ligand_stable_qc),
            })

        del aligned_chain, atom_rmsf
    return rows_out


def load_completed_pdbs(out_tsv: Path) -> Set[str]:
    done: Set[str] = set()
    if not out_tsv.exists() or out_tsv.stat().st_size == 0:
        return done
    with out_tsv.open("r", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("pdb_id"):
                done.add(row["pdb_id"].upper())
    return done


def open_hdf5_source(hdf5_path: Optional[Path], remote_url: Optional[str]):
    """Return (h5py.File, optional_underlying_file_handle) with bounded chunk cache."""
    if hdf5_path is not None:
        h5f = h5py.File(str(hdf5_path), "r", rdcc_nbytes=64 * 1024 * 1024)
        return h5f, None
    if remote_url is not None:
        import fsspec  # pip install fsspec aiohttp requests
        fh = fsspec.open(remote_url, "rb", block_size=4 * 1024 * 1024).open()
        h5f = h5py.File(fh, "r", rdcc_nbytes=64 * 1024 * 1024)
        return h5f, fh
    raise ValueError("Provide either --hdf5 or --remote-url")


def main() -> None:
    ap = argparse.ArgumentParser(description="Memory-safe MISATO holo residue feature extractor")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hdf5", type=Path, help="Path to local MISATO MD.hdf5")
    src.add_argument("--remote-url", type=str, help="Remote Zenodo URL for HTTP range-read")
    ap.add_argument("--overlap", type=Path, required=True, help="Path to overlap_pairs_verified.tsv")
    ap.add_argument("--mode", choices=["representative", "all"], default="representative")
    ap.add_argument("--holo-only", action="store_true", help="Restrict to is_true_holo == True")
    ap.add_argument("--frame-stride", type=int, default=5, help="Stride over 100 frames for ligand dist (default 5 -> 20 frames)")
    ap.add_argument("--verify-rcsb-ligands", action="store_true", help="Fetch non-buffer CCD IDs via RCSB GraphQL")
    ap.add_argument("--out", type=Path, required=True, help="Output TSV path")
    ap.add_argument("--parquet", type=Path, default=None, help="Optional Parquet output path")
    ap.add_argument("--resume", action="store_true", help="Skip PDB IDs already written to --out")
    ap.add_argument("--delete-raw-after-extract", action="store_true", help="Delete local --hdf5 after verified extraction")
    args = ap.parse_args()

    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    target_pdbs, _ = load_target_pdbs(args.overlap, mode=args.mode, holo_only=args.holo_only)
    print(f"[INFO] Selected {len(target_pdbs)} target MISATO PDBs (mode={args.mode}, holo_only={args.holo_only})")

    done_pdbs = load_completed_pdbs(args.out) if args.resume else set()
    todo_pdbs = [p for p in target_pdbs if p not in done_pdbs]
    if done_pdbs:
        print(f"[INFO] Resuming: {len(done_pdbs)} already done, {len(todo_pdbs)} remaining")

    rcsb_ligs: Dict[str, List[str]] = {}
    if args.verify_rcsb_ligands and todo_pdbs:
        print(f"[INFO] Querying RCSB GraphQL for true-holo CCD IDs ({len(todo_pdbs)} PDBs)...")
        rcsb_ligs = fetch_rcsb_true_holo_ligands(todo_pdbs)

    write_header = not (args.resume and args.out.exists() and args.out.stat().st_size > 0)
    mode_open = "a" if (args.resume and not write_header) else "w"

    h5f, remote_fh = open_hdf5_source(args.hdf5, args.remote_url)
    n_ok, n_missing, n_rows = 0, 0, 0
    try:
        available_keys = set(h5f.keys())
        with args.out.open(mode_open, newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=TSV_COLUMNS, delimiter="\t")
            if write_header:
                writer.writeheader()
                fout.flush()

            for idx, pdb_id in enumerate(todo_pdbs, start=1):
                if pdb_id not in available_keys:
                    n_missing += 1
                    continue
                try:
                    lig_str = ",".join(rcsb_ligs.get(pdb_id, []))
                    rows = extract_pdb_features(
                        h5f[pdb_id],
                        pdb_id=pdb_id,
                        ligand_ccd_ids=lig_str,
                        frame_stride=args.frame_stride,
                    )
                    if rows:
                        writer.writerows(rows)
                        fout.flush()
                        n_ok += 1
                        n_rows += len(rows)
                except Exception as exc:
                    print(f"[WARN] Failed {pdb_id}: {exc}", file=sys.stderr)
                finally:
                    if idx % 25 == 0:
                        gc.collect()
                        elapsed = time.time() - t0
                        print(f"[PROGRESS] {idx}/{len(todo_pdbs)} PDBs | ok={n_ok} miss={n_missing} rows={n_rows} | {elapsed:.1f}s")
    finally:
        h5f.close()
        if remote_fh is not None:
            remote_fh.close()

    print(f"[DONE] Extracted {n_ok} PDBs ({n_rows} residues, {n_missing} not in HDF5) in {time.time() - t0:.1f}s -> {args.out}")

    if args.parquet is not None and args.out.exists() and args.out.stat().st_size > 0:
        try:
            import pandas as pd
            df = pd.read_csv(args.out, sep="\t")
            args.parquet.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(args.parquet, index=False)
            print(f"[DONE] Wrote Parquet ({len(df)} rows) -> {args.parquet}")
        except ImportError:
            print("[WARN] pandas/pyarrow not installed; skipped Parquet export.", file=sys.stderr)

    if args.delete_raw_after_extract and args.hdf5 is not None:
        if (n_ok + len(done_pdbs)) > 0 and args.out.exists() and args.out.stat().st_size > 1024:
            print(f"[CLEANUP] Removing raw HDF5 {args.hdf5} to reclaim disk space...")
            args.hdf5.unlink()
            print("[CLEANUP] Deleted raw MD.hdf5 successfully.")
        else:
            print("[WARN] Refusing to delete raw HDF5 because output verification failed.", file=sys.stderr)


if __name__ == "__main__":
    main()
