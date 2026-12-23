#!/usr/bin/env python3
"""Detect multi-frame PDBs (NMR MODEL ensembles or concatenated mdCATH frames)
and write first-frame-only sanitized copies for RSA / structure baselines.

Why: FreeSASA reads all ATOM/HETATM records in a file and treats concatenated
frames as one giant superimposed molecule (wrong RSA, extremely slow). Some
MISATO structures are NMR ensembles (MODEL/ENDMDL) and 27 local mdCATH PDBs
are 20-50 trajectory frames concatenated without MODEL headers. Bio.PDB and
first-frame parsers already pick frame 0; sanitized files make every tool
(FreeSASA, ProteinMPNN, ThermoMPNN, Foldseek) see the same single frame.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
V6 = ROOT / "data/v6"
OUT = V6 / "structures/singleframe"
MANIFEST = V6 / "v6_manifest_for_185.tsv"
BACKUP = V6 / "v6_manifest_for_185.preframe.tsv"


def first_frame_lines(lines: list[str]) -> tuple[list[str], str, int]:
    """Return (lines, mode, n_frames_detected)."""
    model_idx = [i for i, l in enumerate(lines) if l.startswith("MODEL")]
    if model_idx:
        n_frames = len(model_idx)
        s = model_idx[0]
        e = next((i for i in range(s + 1, len(lines)) if lines[i].startswith("ENDMDL")), None)
        block = lines[s:(e + 1 if e is not None else len(lines))]
        # Strip MODEL/ENDMDL headers to make a plain single-frame PDB.
        block = [l for l in block if not l.startswith(("MODEL", "ENDMDL"))]
        return block + ["END"], "model_first", n_frames
    # No MODEL records: detect repeated serial-1 atom resets (concatenated frames).
    seen_atoms = 0
    cut = None
    first_serial_one = None
    for i, l in enumerate(lines):
        if l.startswith(("ATOM", "HETATM")):
            ser = l[6:11].strip()
            if ser == "1":
                if seen_atoms == 0:
                    first_serial_one = i
                elif first_serial_one is not None:
                    cut = i
                    break
            seen_atoms += 1
    if cut is not None:
        # Count total resets for audit
        n_frames = sum(1 for l in lines if l.startswith(("ATOM", "HETATM")) and l[6:11].strip() == "1")
        return lines[:cut] + ["END"], "serial_reset_concat", n_frames
    return lines, "single", 1


def main() -> int:
    if not BACKUP.exists():
        BACKUP.write_text(MANIFEST.read_text(encoding="utf-8"), encoding="utf-8")
    man = pd.read_csv(MANIFEST, sep="\t")
    # Map original path -> sanitized path for every multi-frame file present in data/v6/structures.
    candidates = {}
    for atlas_dir in ["atlas", "mdcath", "misato"]:
        d = V6 / "structures" / atlas_dir
        if d.is_dir():
            for p in sorted(d.glob("*.pdb")):
                candidates[str(p.resolve())] = (atlas_dir, p)
    # Also map manifest paths (may be relative) to absolute
    audit = []
    mapping = {}
    for key, (atlas_dir, p) in candidates.items():
        text = p.read_text(errors="replace")
        lines = text.splitlines()
        block, mode, n_frames = first_frame_lines(lines)
        if mode == "single":
            continue
        odir = OUT / atlas_dir
        odir.mkdir(parents=True, exist_ok=True)
        outp = odir / p.name
        outp.write_text("\n".join(block) + "\n", encoding="utf-8")
        mapping[key] = str(outp.relative_to(ROOT))
        audit.append({
            "atlas": atlas_dir, "file": p.name, "mode": mode, "n_frames": int(n_frames),
            "orig_atom_lines": sum(l.startswith("ATOM") for l in lines),
            "kept_atom_lines": sum(l.startswith("ATOM") for l in block),
            "orig_hetatm_lines": sum(l.startswith("HETATM") for l in lines),
            "kept_hetatm_lines": sum(l.startswith("HETATM") for l in block),
            "sanitized_path": str(outp.relative_to(ROOT)),
        })
    # Point manifest at sanitized first-frame PDBs where available.
    if "pdb_path_raw" not in man.columns:
        man["pdb_path_raw"] = man["pdb_path"]
    changed = 0
    for i, row in man.iterrows():
        try:
            ap = str((ROOT / str(row["pdb_path_raw"])).resolve())
        except Exception:
            continue
        if ap in mapping:
            man.at[i, "pdb_path"] = mapping[ap]
            changed += 1
    man.to_csv(MANIFEST, sep="\t", index=False)
    # Also sanitize any multi-frame files in data/processed/domains? (not used when mdcath has PDB)
    audit_obj = {
        "n_multiframe_files": len(audit),
        "n_manifest_rows_repointed": int(changed),
        "manifest_original_backup": str(BACKUP.relative_to(ROOT)),
        "mode_counts": pd.Series([a["mode"] for a in audit]).value_counts().to_dict() if audit else {},
        "atlas_counts": pd.Series([a["atlas"] for a in audit]).value_counts().to_dict() if audit else {},
        "files": audit,
    }
    (ROOT / "results/v6_baselines").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/v6_baselines/pdb_sanitize_audit.json").write_text(json.dumps(audit_obj, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit_obj.items() if k != "files"}, indent=2))
    print("first 8 files:", json.dumps(audit[:8], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
