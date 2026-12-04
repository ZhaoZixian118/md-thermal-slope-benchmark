#!/usr/bin/env python3
"""Attribute the model comparison: is any of it coming from the dynamics head, or only
from the ESM2 backbone?

Three arms sharing one target (per-residue normalised RMSF) and one scoring pipeline:

  ESM2 PC1      frozen ESM2-35M embeddings, first principal component across residues
                (no dynamics training at all; sign fixed by correlation with MD RMSF)
  ESM2 + head   ESMDance: the same frozen backbone with the dynamics prediction head
  random + head SeqDance: the head trained from a randomly initialised backbone

If ESMDance beats SeqDance by roughly as much as ESM2 PC1 beats chance, the gain is
evolutionary information, not dynamics distillation. If ESM2 PC1 alone already matches
ESMDance, the dynamics head is adding nothing beyond what the backbone encodes.

Outputs: results/model_comparison.tsv, results/model_raw/*.tsv
"""
import csv, os, sys
import numpy as np
import torch
from transformers import EsmConfig, EsmModel
try:
    from scipy.stats import spearmanr
except ModuleNotFoundError:
    def spearmanr(a, b):
        ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
        return type('R', (), {'statistic': float(np.corrcoef(ra, rb)[0, 1])})()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("F", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_features.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

ALPHABET = list("LAGVSERTIDPKQNFYMHWCXBUZO.-")
TOK = {"<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3}
for i, aa in enumerate(ALPHABET, start=4):
    TOK[aa] = i

ESMDANCE = "data/raw/seqdance/esmdance_update_60000.pt"
seqs = {r["domain"]: r["sequence"] for r in csv.DictReader(open("data/processed/domain_sequences.tsv"), delimiter="\t")}


def build_backbone():
    import torch.nn as nn
    cfg = EsmConfig(vocab_size=33, hidden_size=480, num_hidden_layers=12, num_attention_heads=20,
                    intermediate_size=1920, max_position_embeddings=1026, token_dropout=False,
                    position_embedding_type="rotary", pad_token_id=1, bos_token_id=0, eos_token_id=2,
                    attn_implementation="eager")
    return EsmModel(cfg)


def esm2_pc1():
    """Per-residue first principal component of the frozen ESM2 embeddings."""
    model = build_backbone()
    state = torch.load(ESMDANCE, map_location="cpu", weights_only=True)
    own = model.state_dict()
    model.load_state_dict({k: v for k, v in state.items() if k in own}, strict=False)
    model.eval()
    embs = {}
    for dom, seq in sorted(seqs.items()):
        ids = torch.tensor([[TOK["<cls>"]] + [TOK.get(a, TOK["<unk>"]) for a in seq] + [TOK["<eos>"]]])
        with torch.no_grad():
            h = model(input_ids=ids).last_hidden_state.squeeze(0).numpy()
        embs[dom] = h[1:1 + len(seq)]
    A = np.vstack(list(embs.values()))
    A = A - A.mean(0)
    # first component via SVD on a subsample of rows for speed
    idx = np.random.default_rng(0).choice(len(A), min(20000, len(A)), replace=False)
    U, S, Vt = np.linalg.svd(A[idx], full_matrices=False)
    pc = Vt[0]
    return {dom: {i: float(v) for i, v in enumerate(embs[dom] @ pc)} for dom in embs}


def load_raw(path, col):
    out = {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        out.setdefault(r["domain"], {})[int(r["res_index"])] = float(r[col])
    return out


models = {"SeqDance (random-init backbone + head)": load_raw("results/seqdance_raw.tsv", "seqdance_rmsf"),
          "ESMDance (frozen ESM2 + head)": load_raw("results/esmdance_raw.tsv", "esmdance_rmsf"),
          "ESM2 embeddings, PC1": esm2_pc1()}

# ---- attach to positions and sanity-check each arm before scoring
base = F.build()
resmap = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["uniprot_pos"] != "NA":
        resmap[(r["domain"], int(r["res_index"]))] = (r["uniprot"], int(r["uniprot_pos"]))

lab = F.labels()
rows = []
print(f"{'model':46s} {'rho(MD RMSF)':>12s} {'rho(rASA)':>10s} {'AUROC':>7s}")
for name, pred in models.items():
    S = {k: dict(v) for k, v in base.items()}
    for dom, d in pred.items():
        for i, v in d.items():
            k = resmap.get((dom, i))
            if k and k in S:
                S[k]["pred"] = v
    # per-domain rank of the prediction
    from collections import defaultdict
    byd = defaultdict(list)
    for k, rec in S.items():
        if "pred" in rec:
            byd[rec["dom"]].append(k)
    for dom, keys in byd.items():
        vals = np.array([S[k]["pred"] for k in keys])
        r = F.rp(vals)
        for k, rv in zip(keys, r):
            S[k]["pred_rank"] = float(rv)
    # orientation: the pre-registered direction is "high flexibility -> damaging",
    # so a prediction of flexibility enters with a minus sign; PC1's sign is fixed by
    # its correlation with MD RMSF so that all three arms are oriented the same way.
    rho_md, rho_rsa = [], []
    for dom, keys in byd.items():
        md = [S[k][("raw", "rmsf320")] for k in keys]
        pr = [S[k]["pred"] for k in keys]
        if len(keys) > 15 and np.std(pr) > 0 and np.std(md) > 0:
            rho_md.append(spearmanr(pr, md).statistic)
    sign = 1.0 if np.median(rho_md) >= 0 else -1.0
    prots = defaultdict(list)
    for k, v in lab.items():
        rec = S.get(k)
        if rec is None or "pred_rank" not in rec or not rec["stable"]:
            continue
        prots[k[0]].append((k[1], v >= 0.5, rec))
    prots = {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}
    # "higher = more flexible" after sign alignment; the pre-registered hypothesis
    # is "more rigid -> more damaging", so the score enters with a minus sign
    xs = [-sign * t[2]["pred_rank"] for u in sorted(prots) for t in prots[u]]
    ys = [t[1] for u in sorted(prots) for t in prots[u]]
    a = F.auroc(ys, xs)
    print(f"{name:46s} {np.median(rho_md):+12.3f} {np.median(rho_rsa) if rho_rsa else float('nan'):>10} {a:7.3f}")
    rows.append((name, round(float(np.median(rho_md)), 3), round(float(a), 4), len(xs), int(sum(ys))))

with open("results/model_comparison.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["model", "median_within_domain_spearman_with_MD_RMSF", "oriented_auroc", "n_positions", "n_positives"])
    w.writerows(rows)
print("\nwrote results/model_comparison.tsv")
