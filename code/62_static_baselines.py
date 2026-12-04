#!/usr/bin/env python3
"""Zero-MD static structural features for the 157 retained domains.

Pure numpy + Biopython (no extra packages, so the user environment is untouched):
  rsa   : residue SASA by Shrake-Rupley, divided by a per-residue maximum (Tien et al. 2013)
  n8    : number of C-alpha neighbours within 8 A
  n12   : number of C-alpha neighbours within 12 A
  gnm   : Gaussian-network-model mean-square fluctuation, (Gamma^-1)_ii at 10 A cutoff
"""
import csv, glob, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

MAX_ASA = {'A':129,'R':274,'N':195,'D':193,'C':167,'Q':225,'E':223,'G':104,'H':224,
           'I':197,'L':201,'K':236,'M':224,'F':228,'P':159,'S':155,'T':172,'W':285,
           'Y':263,'V':174}
AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H',
       'ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W',
       'TYR':'Y','VAL':'V','MSE':'M','HSD':'H','HSE':'H','HSP':'H','HID':'H','HIE':'H','HIP':'H',
       'CYX':'C','CYM':'C','ASH':'D','GLH':'E','LYN':'K','SEC':'U','PYL':'O'}

def shrake_rupley(xyz, radii, n_points=256):
    """Return per-atom SASA. xyz (n,3) in Angstrom, radii (n,)."""
    # Golden-spiral points on the unit sphere
    i = np.arange(n_points) + 0.5
    phi = np.arccos(1 - 2 * i / n_points)
    theta = np.pi * (1 + 5 ** 0.5) * i
    pts = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    n = len(xyz)
    sasa = np.zeros(n)
    # neighbour list
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    for a in range(n):
        r_a = radii[a]
        neigh = np.where((d[a] < r_a + radii.max()) & (np.arange(n) != a))[0]
        if len(neigh) == 0:
            sasa[a] = 4 * np.pi * r_a ** 2
            continue
        test = xyz[a] + pts * r_a                      # (n_points,3)
        covered = np.zeros(n_points, bool)
        for b in neigh:
            db = np.linalg.norm(test - xyz[b], axis=1)
            covered |= db < radii[b]
        sasa[a] = 4 * np.pi * r_a ** 2 * (1 - covered.mean())
    return sasa


def one(dom):
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley
    path = f"data/processed/domains/{dom}.pdb"
    model = next(iter(PDBParser(QUIET=True).get_structure("x", path)))
    ShrakeRupley(n_points=100).compute(model, level="R")
    rsa = {}
    ca = []
    for ch in model:
        for r in ch:
            if r.id[0] != " ":
                continue
            rsa[str(r.id[1])] = r.sasa / MAX_ASA.get(AA3.get(r.get_resname(), "A"), 200)
            if "CA" in r:
                ca.append((str(r.id[1]), r["CA"].coord))
    keys = [k for k, _ in ca]
    xyz = np.array([c for _, c in ca])
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    n8 = dict(zip(keys, (d < 8.0).sum(1).astype(float)))
    n12 = dict(zip(keys, (d < 12.0).sum(1).astype(float)))
    A = (d < 10.0).astype(float)
    G = np.diag(A.sum(1)) - A
    Gp = np.linalg.pinv(G, rcond=1e-8)
    gnm = dict(zip(keys, np.diag(Gp)))
    return dom, {"rsa": rsa, "n8": n8, "n12": n12, "gnm": gnm}


if __name__ == "__main__":
    KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"), delimiter="\t")
            if float(r["identity_fixed"]) >= 0.90}
    doms = [os.path.basename(p)[:-4] for p in sorted(glob.glob("data/processed/domains/*.pdb"))]
    doms = [d for d in doms if d in KEEP]
    print(f"{len(doms)} domains", flush=True)
    feats = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for f in as_completed([ex.submit(one, d) for d in doms]):
            dom, o = f.result(); feats[dom] = o
    import pickle
    pickle.dump(feats, open("results/static_features.pkl", "wb"))
    lens = [len(v["rsa"]) for v in feats.values()]
    print(f"saved {len(feats)} domains; residues(rsa) median {np.median(lens)}")
