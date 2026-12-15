#!/usr/bin/env python3
"""ESM-2 650M zero-shot masked marginal entropy on the 157 retained domains.

Inputs:
  data/processed/domain_sequences.tsv
  results/domain_assignment_fixed.tsv
  results/residue_slopes.tsv
  data/models/esm2_t33_650M_UR50D.pt (or the path in ESM650_PATH)
Outputs:
  results/esm2_650m_zeroshot.tsv
  results/esm2_650m_zeroshot.meta.json

Run with:
  ESM650_PATH=... ~/miniconda3/envs/esmfold_env/bin/python -I code/117_esm2_650m_zeroshot.py
"""
import argparse, csv, hashlib, json, os, sys, time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(ROOT, "code/_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

CKPT = os.environ.get("ESM650_PATH",
    "data/models/esm2_t33_650M_UR50D.pt")
SEQ = "data/processed/domain_sequences.tsv"
KEEP = "results/domain_assignment_fixed.tsv"
SLOPES = "results/residue_slopes.tsv"
OUT = "results/esm2_650m_zeroshot.tsv"
META = "results/esm2_650m_zeroshot.meta.json"
B = 2000
MAX_TOKENS = 8192
MAX_BATCH = 32
AA = "ACDEFGHIKLMNPQRSTVWY"


def kept_domains():
    return {r["domain"] for r in csv.DictReader(open(KEEP), delimiter="\t")
            if float(r["identity_fixed"]) >= 0.90}


def load_map():
    out = {}
    for r in csv.DictReader(open(SLOPES), delimiter="\t"):
        if r["uniprot_pos"] != "NA":
            out[(r["domain"], int(r["res_index"]))] = (
                r["uniprot"], int(r["uniprot_pos"]), r["aa"])
    return out


def rank01(x):
    x = np.asarray(x, float)
    return (x.argsort().argsort() + 0.5) / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="debug: first N domains")
    ap.add_argument("--chunk", type=int, default=0, help="override batch size")
    ap.add_argument("--dtype", choices=["half", "bf16", "fp32"], default="fp32")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--meta", default=META)
    args = ap.parse_args()

    import argparse as _argparse
    torch.serialization.add_safe_globals([_argparse.Namespace])
    import esm
    model, alphabet = esm.pretrained.load_model_and_alphabet(CKPT)
    model = model.eval()
    if args.dtype == "half":
        model = model.half().cuda()
    elif args.dtype == "bf16":
        model = model.to(torch.bfloat16).cuda()
    else:
        model = model.float().cuda()
    aa_idx = torch.tensor([alphabet.get_idx(a) for a in AA], device="cuda")
    seqs = {r["domain"]: r["sequence"] for r in csv.DictReader(open(SEQ), delimiter="\t")}
    keep = kept_domains()
    doms = sorted(d for d in keep if d in seqs)
    if args.limit:
        doms = doms[:args.limit]
    mp = load_map()

    rows = []
    t0 = time.time()
    for j, dom in enumerate(doms, 1):
        seq = seqs[dom]
        L = len(seq)
        base = [alphabet.cls_idx] + [alphabet.get_idx(a) for a in seq] + [alphabet.eos_idx]
        H = np.full(L, np.nan); NLL = np.full(L, np.nan)
        bs = args.chunk or max(1, min(MAX_BATCH, MAX_TOKENS // (L + 2)))
        s = 0
        while s < L:
            pos = list(range(s, min(s + bs, L)))
            ids = torch.tensor([base] * len(pos), device="cuda")
            for k, i in enumerate(pos):
                ids[k, i + 1] = alphabet.mask_idx
            try:
                with torch.inference_mode():
                    if args.dtype == "bf16":
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(ids)["logits"]
                    else:
                        logits = model(ids)["logits"]
                # (B, L+2, 33) -> (B, 20)
                sel = logits[torch.arange(len(pos), device="cuda"),
                              torch.tensor([i + 1 for i in pos], device="cuda"), :]
                sel = sel.index_select(1, aa_idx).float()
                lp = torch.log_softmax(sel, dim=-1)
                p = lp.exp()
                H[pos] = (-(p * lp).sum(-1)).cpu().numpy()
                wt = torch.tensor([AA.index(seq[i]) for i in pos], device="cuda")
                NLL[pos] = (-lp[torch.arange(len(pos), device="cuda"), wt]).cpu().numpy()
                s += len(pos)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, len(pos) // 2)
                if bs == len(pos):
                    raise
                # retry this same s with a smaller batch
                continue
        assert np.isfinite(H).all() and np.isfinite(NLL).all(), dom
        hr, nr = rank01(H), rank01(NLL)
        for i in range(L):
            u, p, aa = mp.get((dom, i), ("NA", 0, seq[i]))
            rows.append((dom, i, u, p, aa, float(H[i]), float(NLL[i]), float(hr[i]), float(nr[i])))
        print(f"[{j}/{len(doms)}] {dom} L={L} bs={bs} {time.time()-t0:.1f}s", flush=True)

    assert len(rows) == 18363, len(rows)
    assert all(np.isfinite([x[5] for x in rows])) and all(np.isfinite([x[6] for x in rows]))
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["domain", "res_index", "uniprot", "uniprot_pos", "aa",
                    "esm2_650m_entropy", "esm2_650m_wt_nll",
                    "entropy_rank", "wt_nll_rank"])
        w.writerows(rows)

    # coverage on the two evaluation pools
    keys661 = {(r["uniprot"], int(r["pos"])) for r in csv.DictReader(
        open("results/figure_data/site_table_661.tsv"), delimiter="\t")}
    # Table S12 pool: all stable labels with abs(mean ddG)>=1 used as the
    # binary endpoint; proteins must contain both classes.
    import pickle
    S = pickle.load(open("results/positions_features.pkl", "rb"))
    raw = defaultdict(list)
    for r in csv.DictReader(open("data/raw/fp_labels.tsv"), delimiter="\t"):
        if r["type"] == "DDG":
            raw[(r["uniprot"], int(r["position"]))].append(float(r["mean"]))
    prots = defaultdict(list)
    for k, v in raw.items():
        if k not in S or not S[k]["stable"]:
            continue
        vals = {f: S[k][("rank", f)] for f in
                ("rsa", "n12", "n8", "gnm", "rmsf320", "slope", "zdiff",
                 "kd", "resid", "rel", "t_rank")}
        if any(x != x for x in vals.values()):
            continue
        prots[k[0]].append((k[1], abs(float(np.mean(v))) >= 1.0))
    prots = {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}
    keys374 = {(u, p) for u, v in prots.items() for p, _ in v}
    got = {(r[2], r[3]) for r in rows}
    assert not (keys661 - got), f"661 missing {len(keys661-got)}"
    assert not (keys374 - got), f"374 missing {len(keys374-got)}"

    # rank agreement with the 35M model
    old = {}
    for r in csv.DictReader(open("results/esm2_zeroshot_raw.tsv"), delimiter="\t"):
        if r["uniprot_pos"] != "NA":
            old[(r["uniprot"], int(r["uniprot_pos"]))] = float(r["entropy"])
    rhos = []
    bydom = defaultdict(list)
    for r in rows:
        if (r[2], r[3]) in old:
            bydom[r[0]].append((r[5], old[(r[2], r[3])]))
    for d, v in bydom.items():
        if len(v) > 5:
            x = np.array([a for a, _ in v]); y = np.array([b for _, b in v])
            rx, ry = rank01(x), rank01(y)
            rhos.append(float(np.corrcoef(rx, ry)[0, 1]))
    med = float(np.median(rhos))
    meta = {"checkpoint": CKPT, "sha256": hashlib.sha256(open(CKPT, "rb").read()).hexdigest(),
            "dtype": args.dtype, "agreement_threshold_met": bool(med >= 0.70),
            "domains": len(doms), "residues": len(rows), "seconds": round(time.time() - t0, 1),
            "max_tokens": MAX_TOKENS, "max_batch": MAX_BATCH,
            "median_spearman_with_35M": med, "n_domains_rho": len(rhos)}
    json.dump(meta, open(args.meta, "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
