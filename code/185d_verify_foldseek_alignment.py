#!/usr/bin/env python3
"""Preflight: verify Foldseek 3Di sequence equals parse_pdb_chain sequence for all manifest PDBs
and all 3Di characters exist in SaProt vocab."""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
spec = importlib.util.spec_from_file_location("g185", ROOT / "code/185_run_modern_baselines_v6.py")
g185 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g185)

def main():
    man = pd.read_csv(ROOT / "data/v6/v6_manifest_for_185.tsv", sep="\t")
    vocab = set((ROOT / "checkpoints_v6/SaProt_650M_AF2/vocab.txt").read_text().splitlines())
    rows = []
    mismatches = []
    bad_di = {}
    for i, r in enumerate(man.itertuples(index=False), 1):
        pid = str(r.protein_id); ch = str(r.chain_id); pdb = str(ROOT / r.pdb_path)
        res = g185.parse_pdb_chain(pdb, ch)
        rseq = "".join(res["wt_aa"].tolist())
        aa_raw, di_raw = g185.extract_foldseek_3di(pdb, ch)
        pairs = [(a, d) for a, d in zip(aa_raw, di_raw) if a in g185.AA20_SET]
        aa = "".join(a for a, _ in pairs); di = "".join(d for _, d in pairs)
        ok = (aa == rseq)
        bad = sorted(set(di) - set("acdefghiklmnpqrstvwy")) if di else []
        missing_tokens = sorted({f"{a}{d}" for a, d in zip(aa, di) if f"{a}{d}" not in vocab}) if aa and di else []
        rows.append({"protein_id": pid, "res_len": len(rseq), "foldseek_len_raw": len(aa_raw),
                     "foldseek_len": len(aa), "n_nonstd_filtered": len(aa_raw) - len(aa), "match": ok,
                     "bad_3di_chars": ",".join(bad), "missing_vocab_tokens": ",".join(missing_tokens[:10])})
        if not ok:
            mismatches.append((pid, len(rseq), len(aa)))
        if bad:
            bad_di[pid] = bad
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/v6_baselines/foldseek_alignment_check.tsv", sep="\t", index=False)
    summary = {"n_proteins": len(rows), "n_match": int(out["match"].sum()),
               "n_mismatch": len(mismatches), "mismatches": mismatches[:30],
               "n_bad_3di": len(bad_di), "bad_3di": dict(list(bad_di.items())[:10]),
               "n_missing_vocab_tokens": int((out["missing_vocab_tokens"].str.len() > 0).sum())}
    (ROOT / "results/v6_baselines/foldseek_alignment_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
