#!/usr/bin/env python3
"""Create analysis-ready single-frame PDBs for all v6 structures.

Preflight fixes:
1. Some PDBs contain modified amino-acid residues as HETATM (MSE, SEP, PTR,
   MTY, NEP, ...). FreeSASA (default hetatm=False) and ProteinMPNN / ThermoMPNN
   parsers skip them, causing RSA NaN (72 rows) and sequence misalignment.
2. Some MISATO PDBs contain free amino-acid ligands as HETATM (e.g. TRP, GLN,
   PRO, TYR) on the same chain; Bio.PDB-based parse_pdb_chain previously
   counted them as protein residues.

This script converts peptide-bonded modified amino-acid HETATM residues to
ATOM records with their standard parent residue name (MSE->MET, MTY->TYR, ...)
and leaves genuine free ligands as HETATM (ignored by parsers/freesasa).
It writes first-frame PDBs to data/v6/structures/analysis/<atlas>/ and repoints
v6_manifest_for_185.tsv. Audit: results/v6_baselines/pdb_aa_conversion_audit.json.
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path
from collections import defaultdict

import pandas as pd
from Bio.Data.PDBData import protein_letters_3to1_extended, protein_letters_1to3

ROOT = Path(__file__).resolve().parent.parent
V6 = ROOT / "data/v6"
MANIFEST = V6 / "v6_manifest_for_185.tsv"
BACKUP = V6 / "v6_manifest_for_185.presanitize_aa.tsv"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def single_frame_lines(lines: list[str]) -> list[str]:
    model_idx = [i for i, l in enumerate(lines) if l.startswith("MODEL")]
    if model_idx:
        s = model_idx[0]
        e = next((i for i in range(s + 1, len(lines)) if lines[i].startswith("ENDMDL")), None)
        block = [l for l in lines[s:(e + 1 if e is not None else len(lines))]
                 if not l.startswith(("MODEL", "ENDMDL"))]
        return block
    seen_atoms = 0
    cut = None
    first_one = None
    for i, l in enumerate(lines):
        if l.startswith(("ATOM", "HETATM")):
            if l[6:11].strip() == "1":
                if seen_atoms == 0:
                    first_one = i
                elif first_one is not None:
                    cut = i
                    break
            seen_atoms += 1
    return lines[:cut] if cut is not None else lines


def parse_xyz(line: str):
    try:
        return (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    except ValueError:
        return None


def dist(a, b) -> float:
    if a is None or b is None:
        return 1e9
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5


def process_pdb(src: Path):
    raw = src.read_text(errors="replace").splitlines()
    lines = single_frame_lines(raw)
    # residue key = (chain, resseq_icode_field) from columns 21 and 22:27
    residues = {}  # key -> dict
    order_by_chain = defaultdict(list)
    for l in lines:
        if not l.startswith(("ATOM", "HETATM")):
            continue
        rec = l[:6].strip()
        ch = l[21:22]
        rkey = l[22:27].strip()
        key = (ch, rkey)
        atom = l[12:16].strip()
        resname = l[17:20].strip().upper()
        d = residues.get(key)
        if d is None:
            d = {"key": key, "chain": ch, "resseq": rkey, "resname": resname,
                 "has_atom": False, "has_het": False, "N": None, "C": None}
            residues[key] = d
            order_by_chain[ch].append(key)
        if rec == "ATOM":
            d["has_atom"] = True
        else:
            d["has_het"] = True
        if atom == "N":
            d["N"] = parse_xyz(l)
        elif atom == "C":
            d["C"] = parse_xyz(l)
    # Candidate modified AA HETATM residues that map to standard 20 AA
    candidates = {}
    for key, d in residues.items():
        if d["has_atom"]:
            continue
        rn = d["resname"]
        one = protein_letters_3to1_extended.get(rn)
        if one in AA20:
            candidates[key] = one
    # Anchor propagation along peptide bonds (N of candidate / C of neighbor or C of candidate / N of neighbor)
    anchors = {k for k, d in residues.items() if d["has_atom"]}
    polymer = set()
    changed = True
    while changed:
        changed = False
        for key, one in candidates.items():
            if key in polymer:
                continue
            ch, _ = key
            seq = order_by_chain[ch]
            try:
                idx = seq.index(key)
            except ValueError:
                continue
            bonded = False
            for j in (idx - 1, idx + 1):
                if 0 <= j < len(seq):
                    nb = seq[j]
                    nd = residues[nb]
                    if nb in anchors or nb in polymer:
                        # candidate N to neighbor C or candidate C to neighbor N
                        if dist(residues[key]["N"], nd["C"]) < 2.2 or dist(residues[key]["C"], nd["N"]) < 2.2:
                            bonded = True
                            break
            if bonded:
                polymer.add(key)
                changed = True
    # Rewrite lines: convert polymer modified residues to ATOM + standard parent resname
    out_lines = []
    n_his_variant = 0
    for l in lines:
        if l.startswith(("MODEL", "ENDMDL")):
            continue
        if l.startswith("HETATM"):
            ch = l[21:22]
            rkey = l[22:27].strip()
            key = (ch, rkey)
            if key in polymer:
                rn = l[17:20].strip().upper()
                one = candidates[key]
                std3 = protein_letters_1to3[one]
                l = "ATOM  " + l[6:17] + f"{std3:>3s}" + l[20:]
                l = l.ljust(80)
        elif l.startswith("ATOM"):
            rn = l[17:20].strip().upper()
            if rn in {"HSD", "HSE", "HSP"}:
                # CHARMM protonation-state histidine names -> standard HIS
                l = l[:17] + "HIS" + l[20:]
                n_his_variant += 1
        out_lines.append(l)
    if not out_lines or not out_lines[-1].startswith("END"):
        out_lines.append("END")
    free_aa_ligands = sorted({residues[k]["resname"] for k in candidates if k not in polymer})
    return out_lines, {
        "n_his_variant_atoms": n_his_variant,
        "n_modified_polymer_residues": len(polymer),
        "modified_resnames": sorted({residues[k]["resname"] for k in polymer}),
        "n_free_aa_ligand_residues": len([k for k in candidates if k not in polymer]),
        "free_aa_ligand_resnames": free_aa_ligands,
    }


def main() -> int:
    if not BACKUP.exists():
        shutil.copy2(MANIFEST, BACKUP)
    man = pd.read_csv(MANIFEST, sep="\t")
    audit_rows = []
    path_map = {}
    for atlas_dir in ["atlas", "mdcath", "misato"]:
        d = V6 / "structures" / atlas_dir
        if not d.is_dir():
            continue
        odir = V6 / "structures" / "analysis" / atlas_dir
        odir.mkdir(parents=True, exist_ok=True)
        for p in sorted(d.glob("*.pdb")):
            src = p
            # prefer already first-frame-sanitized source if present
            sf = V6 / "structures" / "singleframe" / atlas_dir / p.name
            if sf.is_file():
                src = sf
            out_lines, info = process_pdb(src)
            outp = odir / p.name
            outp.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            path_map[str(p.resolve())] = str(outp.relative_to(ROOT))
            if info["n_modified_polymer_residues"] or info["n_free_aa_ligand_residues"] or info["n_his_variant_atoms"]:
                audit_rows.append({"atlas": atlas_dir, "file": p.name, **info,
                                   "src": str(src.relative_to(ROOT)), "out": str(outp.relative_to(ROOT))})
    # Repoint manifest to analysis PDBs (match by basename + atlas inferred from current path)
    if "pdb_path_raw" not in man.columns:
        man["pdb_path_raw"] = man["pdb_path"]
    changed = 0
    for i, row in man.iterrows():
        cur = Path(str(row["pdb_path"]))
        # find atlas by path components
        parts = set(cur.parts)
        atlas_dir = "atlas" if "atlas" in parts else ("mdcath" if "mdcath" in parts else ("misato" if "misato" in parts else None))
        if atlas_dir is None:
            continue
        cand = V6 / "structures" / "analysis" / atlas_dir / cur.name
        if cand.is_file():
            man.at[i, "pdb_path"] = str(cand.relative_to(ROOT))
            changed += 1
    man.to_csv(MANIFEST, sep="\t", index=False)
    audit = {
        "n_pdb_files_written": len(path_map),
        "n_manifest_rows_repointed": int(changed),
        "n_files_with_modified_aa": len(audit_rows),
        "total_modified_polymer_residues": int(sum(r["n_modified_polymer_residues"] for r in audit_rows)),
        "total_free_aa_ligand_residues": int(sum(r["n_free_aa_ligand_residues"] for r in audit_rows)),
        "total_his_variant_atoms": int(sum(r.get("n_his_variant_atoms", 0) for r in audit_rows)),
        "by_atlas_modified": pd.Series([r["atlas"] for r in audit_rows if r["n_modified_polymer_residues"]]).value_counts().to_dict(),
        "files": audit_rows,
    }
    outj = ROOT / "results/v6_baselines/pdb_aa_conversion_audit.json"
    outj.parent.mkdir(parents=True, exist_ok=True)
    outj.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "files"}, indent=2))
    print("sample files:", json.dumps(audit_rows[:8], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
