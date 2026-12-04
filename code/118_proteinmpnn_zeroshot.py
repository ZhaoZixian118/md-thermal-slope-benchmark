#!/usr/bin/env python3
"""ProteinMPNN zero-shot sequence entropy on the 157 retained domains.

P0 fix (2026-12-04): the official v_48_020 checkpoint uses the alphabet
ACDEFGHIKLMNPQRSTVWYX, not the BLOSUM/LigandMPNN order.  The previous code
encoded S in the wrong order, so 17/20 wild-type side chains were fed to the
teacher-forcing decoder incorrectly.  Both scores now use the checkpoint order.

Primary score: conditional_probs(..., backbone_only=True), i.e. the per-position
20-AA distribution given the backbone alone.  Sensitivity: K=10 teacher-forced
orders with the corrected S.  Run with ligandmpnn env:
  ~/miniconda3/envs/ligandmpnn/bin/python -I code/118_proteinmpnn_zeroshot.py
"""
import csv, hashlib, json, os, sys, time
from collections import OrderedDict, defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, "external/ProteinMPNN")
from protein_mpnn_utils import ProteinMPNN  # noqa: E402
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(ROOT, "code/_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

WEIGHTS = "external/ProteinMPNN/vanilla_model_weights/v_48_020.pt"
KEEP = "results/domain_assignment_fixed.tsv"
SEQ = "data/processed/domain_sequences.tsv"
SLOPES = "results/residue_slopes.tsv"
OUT = "results/proteinmpnn_zeroshot.tsv"
META = "results/proteinmpnn_zeroshot.meta.json"
K = 10
ALPHA = "ACDEFGHIKLMNPQRSTVWYX"
AA20 = ALPHA[:20]
RESMAP = {"HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
          "CYX": "CYS", "CYM": "CYS", "ASH": "ASP", "GLH": "GLU",
          "LYN": "LYS", "ARN": "ARG"}
ONE = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
       "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
       "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}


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


def parse_domain(dom):
    groups = OrderedDict()
    for line in open(f"data/processed/domains/{dom}.pdb"):
        if not line.startswith("ATOM"):
            continue
        key = line[21:27]
        rec = groups.setdefault(key, {"resn": line[17:20].strip(), "atoms": {}})
        rec["atoms"][line[12:16].strip()] = (
            float(line[30:38]), float(line[38:46]), float(line[46:54]))
    seq, xyz = [], []
    for rec in groups.values():
        a = rec["atoms"]
        if not {"N", "CA", "C", "O"} <= set(a):
            raise ValueError(f"{dom}: missing backbone atom in {rec['resn']}")
        resn = RESMAP.get(rec["resn"], rec["resn"])
        seq.append(ONE[resn])
        xyz.append([a["N"], a["CA"], a["C"], a["O"]])
    return "".join(seq), np.array(xyz, np.float32)


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model = ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128,
                        hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                        augment_eps=0.0, k_neighbors=ckpt["num_edges"])
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.eval().cuda()
    seqs = {r["domain"]: r["sequence"] for r in csv.DictReader(open(SEQ), delimiter="\t")}
    keep = kept_domains(); doms = sorted(d for d in keep if d in seqs)
    if args.limit: doms = doms[:args.limit]
    mp = load_map()
    rows = []; nll_sd_all = []; t0 = time.time()
    for j, dom in enumerate(doms, 1):
        pdbseq, xyz = parse_domain(dom)
        assert pdbseq == seqs[dom], (dom, len(pdbseq), len(seqs[dom]))
        L = len(pdbseq)
        S = torch.tensor([[ALPHA.index(a) for a in pdbseq]], device="cuda")
        X = torch.tensor(xyz, device="cuda").unsqueeze(0)
        mask = torch.ones((1, L), device="cuda")
        chain_M = torch.ones((1, L), device="cuda")
        residue_idx = torch.arange(L, device="cuda")[None, :]
        chain_encoding = torch.zeros((1, L), device="cuda")
        seed = int(hashlib.sha256(f"42:{dom}".encode()).hexdigest()[:16], 16)
        g = torch.Generator(device="cuda"); g.manual_seed(seed)
        randn = torch.randn((1, L), generator=g, device="cuda")

        # primary: backbone-only marginal
        with torch.inference_mode():
            bb_lp = model.conditional_probs(X, S, mask, chain_M, residue_idx,
                                           chain_encoding, randn, backbone_only=True)[0]
        bb_lp20 = torch.log_softmax(bb_lp[:, :20], dim=-1)
        bb_p = bb_lp20.exp()
        bb_H = (-(bb_p * bb_lp20).sum(-1)).cpu().numpy()
        bb_wt = S[0]
        bb_nll = (-bb_lp20[torch.arange(L, device="cuda"), bb_wt]).cpu().numpy()

        # sensitivity: corrected teacher-forced K=10
        probs_sum = torch.zeros((L, 20), device="cuda")
        ent_orders, nll_orders = [], []
        for k in range(K):
            g = torch.Generator(device="cuda"); g.manual_seed(seed + k)
            randn = torch.randn((1, L), generator=g, device="cuda")
            with torch.inference_mode():
                lp = model(X, S, mask, chain_M, residue_idx, chain_encoding, randn)[0]
            lp20 = torch.log_softmax(lp[:, :20], dim=-1)
            p = lp20.exp()
            probs_sum += p
            ent_orders.append((-(p * lp20).sum(-1)).cpu().numpy())
            nll_orders.append((-lp20[torch.arange(L, device="cuda"), bb_wt]).cpu().numpy())
        pbar = probs_sum / K
        tf_H = (-(pbar * torch.log(pbar.clamp_min(1e-12))).sum(-1)).cpu().numpy()
        tf_Hm = np.mean(np.stack(ent_orders, 0), 0)
        tf_nll = (-torch.log(pbar[torch.arange(L, device="cuda"), bb_wt])).cpu().numpy()
        tf_nll_sd = np.std(np.stack(nll_orders, 0), 0)
        assert all(np.isfinite(x).all() for x in (bb_H, bb_nll, tf_H, tf_nll, tf_nll_sd)), dom
        nll_sd_all.extend(tf_nll_sd.tolist())
        bhr, bnr = rank01(bb_H), rank01(bb_nll)
        thr, tnr = rank01(tf_H), rank01(tf_nll)
        for i in range(L):
            u, p, aa = mp.get((dom, i), ("NA", 0, pdbseq[i]))
            rows.append((dom, i, u, p, aa,
                         float(bb_H[i]), float(bb_nll[i]), float(bhr[i]), float(bnr[i]),
                         float(tf_H[i]), float(tf_Hm[i]), float(tf_nll[i]),
                         float(tf_nll_sd[i]), float(thr[i]), float(tnr[i])))
        print(f"[{j}/{len(doms)}] {dom} L={L} {time.time()-t0:.1f}s", flush=True)

    if not args.limit:
        assert len(rows) == 18363, len(rows)
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["domain", "res_index", "uniprot", "uniprot_pos", "aa",
                    "mpnn_bb_entropy", "mpnn_bb_wt_nll", "bb_entropy_rank", "bb_wt_nll_rank",
                    "mpnn_tf_entropy", "mpnn_tf_entropy_mean_order", "mpnn_tf_wt_nll",
                    "mpnn_tf_wt_nll_sd", "tf_entropy_rank", "tf_wt_nll_rank"])
        w.writerows(rows)

    import pickle
    Sdat = pickle.load(open("results/positions_features.pkl", "rb"))
    rho_bb, rho_tf = [], []
    bydom = defaultdict(list)
    for r in rows:
        rec = Sdat.get((r[2], r[3]))
        if rec is not None and np.isfinite(rec[("raw", "rsa")]):
            bydom[r[0]].append((r[5], r[9], rec[("raw", "rsa")]))
    for d, v in bydom.items():
        if len(v) > 5:
            rsa = rank01([x[2] for x in v])
            rho_bb.append(float(np.corrcoef(rank01([x[0] for x in v]), rsa)[0, 1]))
            rho_tf.append(float(np.corrcoef(rank01([x[1] for x in v]), rsa)[0, 1]))
    meta = {"weights": WEIGHTS, "sha256": hashlib.sha256(open(WEIGHTS, "rb").read()).hexdigest(),
            "domains": len(doms), "residues": len(rows), "K": K,
            "seconds": round(time.time() - t0, 1),
            "alphabet": ALPHA,
            "median_spearman_with_rsa_bb": float(np.median(rho_bb)),
            "median_spearman_with_rsa_tf": float(np.median(rho_tf)),
            "n_domains_rho": len(rho_bb),
            "tf_nll_sd_median": float(np.median(nll_sd_all)),
            "tf_nll_sd_max": float(np.max(nll_sd_all)),
            "num_edges": int(ckpt["num_edges"]),
            "note": "corrected checkpoint alphabet; bb entropy is primary"}
    json.dump(meta, open(META, "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
