"""Build the three PyMOL cartoons used in Figure 1 / the TOC graphic.

The 320 K structure is the static domain template.  The 379 K and 450 K
structures are real mdCATH trajectory frames, Kabsch-aligned on CA atoms to
the static template so that all three share one view.  Each object is then
zoomed independently in PyMOL (orientation unchanged) so that the open
high-temperature conformations remain legible at figure size.

2lfeA00 is used because its five 450 K replicate mean-RMSF values spread
from 2.46 to 8.29 A (max/min 3.4) with no single outlier, which gives the
RMSF fan in panel A its spread.

Outputs (under figures/concept/):
    2lfeA00_320K.pdb / .png
    2lfeA00_379K_rep<r>_f<frame>.pdb / .png
    2lfeA00_450K_rep<r>_f<frame>.pdb / .png

Run from anywhere:  python code/98_fig1_assets.py
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "concept"
OUT.mkdir(parents=True, exist_ok=True)

DOMAIN = "2lfeA00"
REF_PDB = ROOT / "data" / "processed" / "domains" / f"{DOMAIN}.pdb"
REMOTE = (
    "https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/"
    f"data/mdcath_dataset_{DOMAIN}.h5"
)

# visually selected after inspecting several opened 450 K frames
FRAMES = {
    "379K": ("379", "3", 309),
    "450K": ("450", "0", 423),
}

COLORS = {
    "320K": (0.30588, 0.47451, 0.65490),  # #4E79A7
    "379K": (0.34902, 0.59608, 0.55294),  # #59988D
    "450K": (0.87843, 0.42745, 0.26667),  # #E06D44
}


def read_template():
    lines = REF_PDB.read_text().splitlines()
    atom_idx = [
        i for i, line in enumerate(lines) if line.startswith(("ATOM", "HETATM"))
    ]
    coords = np.array(
        [
            [
                float(lines[i][30:38]),
                float(lines[i][38:46]),
                float(lines[i][46:54]),
            ]
            for i in atom_idx
        ],
        dtype=float,
    )
    ca = [
        j
        for j, i in enumerate(atom_idx)
        if lines[i][12:16].strip() == "CA"
    ]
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
    """Return rotation R and translation t mapping mobile onto target."""
    pc = mobile - mobile.mean(axis=0)
    qc = target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, target.mean(axis=0) - rot @ mobile.mean(axis=0)


def extract_frame(h5, temperature, replicate, frame, ca, ref_ca):
    coords = h5[DOMAIN][temperature][replicate]["coords"][frame].astype(float)
    rot, trans = kabsch_fit(coords[ca], ref_ca)
    aligned = (rot @ coords.T).T + trans
    rmsd = float(np.sqrt(np.mean(np.sum((aligned[ca] - ref_ca) ** 2, axis=1))))
    rg = float(h5[DOMAIN][temperature][replicate]["gyrationRadius"][frame])
    return aligned, rmsd, rg


def pymol_block(pdb, obj, color_name, rgb):
    r, g, b = rgb
    return (
        f"load {pdb}, {obj}\n"
        f"set_color {color_name}, [{r:.5f}, {g:.5f}, {b:.5f}]\n"
        f"color {color_name}, {obj}\n"
    )


def render(pdbs, pngs):
    pymol = shutil.which("pymol")
    if pymol is None:
        for candidate in (
            "pymol",
            "/usr/bin/pymol",
        ):
            if Path(candidate).exists():
                pymol = candidate
                break
    if pymol is None:
        raise RuntimeError("PyMOL executable not found")

    lines = []
    for key, pdb in pdbs.items():
        lines.append(pymol_block(pdb, "t" + key, "c" + key, COLORS[key]))
    lines += [
        "hide everything",
        "show cartoon, all",
        "set ray_opaque_background, 1",
        "bg_color white",
        "set ray_shadows, 0",
        "set ray_trace_mode, 1",
        "set antialias, 2",
        "set cartoon_fancy_helices, 0",
        "set cartoon_smooth_loops, 1",
        "disable t379K",
        "disable t450K",
        "orient t320K",
        "turn z, 25",
        "zoom t320K, 1.02",
        "ray 1600, 1200",
        f"png {pngs['320K']}, dpi=600",
        "disable t320K",
        "enable t379K",
        "zoom t379K, 1.02",
        "ray 1600, 1200",
        f"png {pngs['379K']}, dpi=600",
        "disable t379K",
        "enable t450K",
        "zoom t450K, 1.02",
        "turn z, 70",
        "ray 1600, 1200",
        f"png {pngs['450K']}, dpi=600",
        "quit",
    ]
    script = ROOT / "figures" / "concept" / "_render_fig1.pml"
    script.write_text("\n".join(lines) + "\n")
    log = subprocess.run(
        [pymol, "-cq", str(script)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    (ROOT / "figures" / "concept" / "_render_fig1.log").write_text(
        log.stdout + "\n" + log.stderr
    )
    if log.returncode != 0:
        raise RuntimeError(f"PyMOL failed ({log.returncode}); see _render_fig1.log")


def main():
    lines, atom_idx, ref_coords, ca = read_template()
    ref_ca = ref_coords[ca]

    pdbs = {"320K": OUT / f"{DOMAIN}_320K.pdb"}
    write_pdb(lines, atom_idx, ref_coords, pdbs["320K"])

    from mdcath_remote import HTTPRangeFile  # local code/ helper

    with h5py.File(HTTPRangeFile(REMOTE), "r") as h5:
        for key, (temperature, replicate, frame) in FRAMES.items():
            aligned, rmsd, rg = extract_frame(
                h5, temperature, replicate, frame, ca, ref_ca
            )
            path = OUT / f"{DOMAIN}_{key}_rep{replicate}_f{frame:03d}.pdb"
            write_pdb(lines, atom_idx, aligned, path)
            pdbs[key] = path
            print(
                f"{key}: T={temperature} K rep={replicate} frame={frame} "
                f"Rg={rg:.3f} nm CA-RMSD={rmsd:.2f} A"
            )

    pngs = {key: OUT / f"{DOMAIN}_{key}.png" for key in pdbs}
    render(pdbs, pngs)

    # Trim the uniform white margin so each cartoon can fill its small panel
    # without changing the individual zoom used above.
    from PIL import Image, ImageChops

    for path in pngs.values():
        im = Image.open(path).convert("RGB")
        diff = ImageChops.difference(
            im, Image.new("RGB", im.size, (255, 255, 255))
        )
        bbox = diff.getbbox()
        if bbox is not None:
            pad = int(0.025 * max(im.size))
            box = (
                max(0, bbox[0] - pad),
                max(0, bbox[1] - pad),
                min(im.width, bbox[2] + pad),
                min(im.height, bbox[3] + pad),
            )
            im.crop(box).save(path)
        print("wrote", path)


if __name__ == "__main__":
    main()
