#!/usr/bin/env python3
"""Map each mdCATH domain's residues (author numbering) onto UniProt positions by sequence alignment.

Output: results/domain_residue_map.tsv  (domain, chain, resseq, icode, aa, uniprot_pos, identity)
"""
import csv, glob, os, sys
from collections import defaultdict

from Bio import Align
from Bio.Align import substitution_matrices

AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
       'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
       'THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M','SEC':'U','PYL':'O',
       # protonation / disulfide variants that appear in MD topologies
       'HSD':'H','HSE':'H','HSP':'H','HID':'H','HIE':'H','HIP':'H',
       'CYX':'C','CYM':'C','ASH':'D','GLH':'E','LYN':'K','AR0':'R'}


def read_pdb_residues(path):
    """Ordered [(chain, resseq, icode, aa)] of protein residues."""
    seen, out = set(), []
    for line in open(path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        resn = line[17:20].strip()
        aa = AA3.get(resn)
        if aa is None:
            continue
        ch = line[21]
        try:
            seq = int(line[22:26])
        except ValueError:
            continue
        ic = line[26].strip()
        key = (ch, seq, ic)
        if key in seen:
            continue
        seen.add(key)
        out.append((ch, seq, ic, aa))
    return out


def build_aligner():
    a = Align.PairwiseAligner()
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score = -11
    a.extend_gap_score = -1
    a.mode = "local"
    return a


def main():
    # uniprot -> canonical sequence (UniProt REST FASTA)
    seqs = defaultdict(list)
    acc, chunks = None, []
    for line in open("data/raw/uniprot_canonical.fasta"):
        line = line.rstrip()
        if line.startswith(">"):
            if acc:
                seqs[acc].append((0, 0, "canonical", "".join(chunks)))
            acc = line[1:].split("|")[1] if "|" in line else line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if acc:
        seqs[acc].append((0, 0, "canonical", "".join(chunks)))
    # domain -> uniprot (from candidate list)
    dom2uni = defaultdict(set)
    for row in csv.DictReader(open("results/candidate_domains.tsv"), delimiter="\t"):
        for d in row["domains"].split(","):
            if d:
                dom2uni[d].add(row["uniprot"])

    aligner = build_aligner()
    out = open("results/domain_residue_map.tsv", "w")
    out.write("domain\tuniprot\tchain\tresseq\ticode\taa\tuniprot_pos\tidentity\tcoverage\n")
    summary = []
    for pdb in sorted(glob.glob("data/processed/domains/*.pdb")):
        dom = os.path.basename(pdb)[:-4]
        if dom not in dom2uni:
            continue
        residues = read_pdb_residues(pdb)
        if not residues:
            print(f"{dom}: no residues", file=sys.stderr); continue
        dchain = residues[0][0]
        dseq = "".join(r[3] for r in residues)
        best = None
        for acc in sorted(dom2uni[dom]):
            for pid, sid, iso, pseq in seqs.get(acc, ()):
                aln = aligner.align(pseq, dseq)[0]
                idx = aln.indices
                # aligned blocks: protein (row0) and domain (row1)
                npairs = sum(1 for a, b in zip(idx[0], idx[1]) if a >= 0 and b >= 0 and pseq[a] == dseq[b])
                ident = npairs / len(dseq)
                cov = sum(1 for b in idx[1] if b >= 0) / len(dseq)
                score = ident * cov
                if best is None or score > best[0]:
                    best = (score, acc, pid, iso, aln, ident, cov)
        if best is None:
            print(f"{dom}: no sequence to align", file=sys.stderr); continue
        _, acc, pid, iso, aln, ident, cov = best
        idx = aln.indices
        # indices: one column per alignment column -> direct residue mapping
        pos = {}
        for k in range(idx.shape[1]):
            p0, q0 = idx[0][k], idx[1][k]
            if p0 >= 0 and q0 >= 0:
                pos[q0] = p0 + 1                      # 1-based UniProt position
        for i, (ch, seq, ic, aa) in enumerate(residues):
            out.write(f"{dom}\t{acc}\t{ch}\t{seq}\t{ic or '-'}\t{aa}\t{pos.get(i, 'NA')}\t{ident:.3f}\t{cov:.3f}\n")
        summary.append((dom, acc, dseq, len(dseq), ident, cov, sum(1 for v in pos.values() if v)))
        print(f"{dom}\t{acc}\tlen={len(dseq)}\tident={ident:.3f}\tmapcov={cov:.3f}", file=sys.stderr)
    out.close()
    print(f"mapped {len(summary)} domains", file=sys.stderr)


if __name__ == "__main__":
    main()
