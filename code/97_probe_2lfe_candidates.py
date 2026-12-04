"""Scratch probe: extract and render 2lfeA00 candidate frames for Fig. 1A.

Writes candidate PDBs/PNGs under figures/concept/candidates_2lfe/ and prints
CA-RMSD / Rg so an opened-but-folded 450 K frame and a mildly loosened 379 K
frame can be chosen.  Not used by the final figure scripts.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "concept" / "candidates_2lfe"
OUT.mkdir(parents=True, exist_ok=True)
DOMAIN = "2lfeA00"
REF_PDB = ROOT / "data" / "processed" / "domains" / f"{DOMAIN}.pdb"
REMOTE = (
    "https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/"
    f"data/mdcath_dataset_{DOMAIN}.h5"
)

# (temperature, replicate, quantile) candidates; quantile selects the frame
# from that replicate's Rg trace.  A quantile of 1.0 means the Rg maximum.
SPECS = [
    ("379", "3", 1.00),
    ("379", "3", 0.95),
    ("379", "3", 0.90),
    ("379", "1", 1.00),
    ("450", "0", 1.00),
    ("450", "0", 0.99),
    ("450", "0", 0.95),
    ("450", "4", 1.00),
    ("450", "4", 0.99),
    ("450", "4", 0.95),
    ("450", "1", 0.99),
    ("450", "2", 1.00),
]


def read_template():
    lines = REF_PDB.read_text().splitlines()
    atom_idx = [
        i for i, line in enumerate(lines) if line.startswith(("ATOM", "HETATM"))
    ]
    coords = np.array(
        [
            [float(lines[i][30:38]), float(lines[i][38:46]), float(lines[i][46:54])]
            for i in atom_idx
        ],
        dtype=float,
    )
    ca = [j for j, i in enumerate(atom_idx) if lines[i][12:16].strip() == "CA"]
    return lines, atom_idx, coords, ca


def write_pdb(template_lines, atom_idx, coords, path):
    out = []
    k = 0
    atom_set = set(atom_idx)
    for i, line in enumerate(template_lines):
        if i in atom_set:
            x, y, z = coords[k]
            k += 1
            line = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
        out.append(line)
    path.write_text("\n".join(out) + "\n")


def kabsch_fit(mobile, target):
    pc = mobile - mobile.mean(axis=0)
    qc = target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, target.mean(axis=0) - rot @ mobile.mean(axis=0)


def main():
    lines, atom_idx, ref_coords, ca = read_template()
    ref_ca = ref_coords[ca]
    from mdcath_remote import HTTPRangeFile

    pdbs = {}
    template_path = OUT / f"{DOMAIN}_320K.pdb"
    write_pdb(lines, atom_idx, ref_coords, template_path)
    pdbs[("320", "template", 0)] = template_path

    with h5py.File(HTTPRangeFile(REMOTE), "r") as h5:
        d = h5[DOMAIN]
        for temperature, replicate, q in SPECS:
            rg_trace = d[temperature][replicate]["gyrationRadius"][:]
            if q >= 1.0:
                frame = int(np.argmax(rg_trace))
            else:
                target_rg = float(np.quantile(rg_trace, q))
                frame = int(np.argmin(np.abs(rg_trace - target_rg)))
            coords = d[temperature][replicate]["coords"][frame].astype(float)
            rot, trans = kabsch_fit(coords[ca], ref_ca)
            aligned = (rot @ coords.T).T + trans
            rmsd = float(
                np.sqrt(np.mean(np.sum((aligned[ca] - ref_ca) ** 2, axis=1)))
            )
            rg = float(rg_trace[frame])
            path = OUT / f"cand_{temperature}_rep{replicate}_f{frame:03d}.pdb"
            write_pdb(lines, atom_idx, aligned, path)
            pdbs[(temperature, replicate, frame)] = path
            print(
                f"{temperature} K rep {replicate} f{frame:03d}: "
                f"RMSD {rmsd:6.2f} A  Rg {rg:.3f} nm  (q={q})"
            )

    pymol = shutil.which("pymol") or "pymol"
    script = []
    for key, path in pdbs.items():
        T, rep, f = key
        obj = f"c{T}_{rep}_{f}"
        script += [
            f"load {path}, {obj}",
            f"color orange, {obj}",
        ]
    script += [
        "hide everything",
        "show cartoon, all",
        "set ray_opaque_background, 1",
        "bg_color white",
        "set ray_shadows, 0",
        "set ray_trace_mode, 1",
        "set antialias, 2",
        "set cartoon_fancy_helices, 0",
        "set cartoon_smooth_loops, 1",
        "orient c320_template_0",
        "turn z, 25",
    ]
    for key in pdbs:
        T, rep, f = key
        obj = f"c{T}_{rep}_{f}"
        script += [
            "disable all",
            f"enable {obj}",
            f"zoom {obj}, 1.05",
        ]
        if T == "450":
            script += ["turn z, 70"]
        script += [
            "ray 900, 675",
            f"png {OUT / (obj + '.png')}, dpi=300",
        ]
        if T == "450":
            script += ["turn z, -70"]
    script += ["quit"]
    pml = OUT / "_render_candidates.pml"
    pml.write_text("\n".join(script) + "\n")
    log = subprocess.run(
        [pymol, "-cq", str(pml)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    (OUT / "_render_candidates.log").write_text(log.stdout + "\n" + log.stderr)
    if log.returncode != 0:
        raise RuntimeError(f"PyMOL failed ({log.returncode})")


if __name__ == "__main__":
    main()
