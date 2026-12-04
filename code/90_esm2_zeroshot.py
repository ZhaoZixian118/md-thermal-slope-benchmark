#!/usr/bin/env python3
"""ESM2-35M zero-shot (and probe) controls for the per-residue mutation benchmark.

Motivation (reviewer objection).  The paper's unsupervised control was the first
principal component (PC1) of frozen ESM2 embeddings scored at AUROC 0.489, which was
read as "the language-model backbone carries no per-residue flexibility information".
PC1 has no intrinsic direction: its sign is arbitrary and was fixed post hoc by
correlation with MD RMSF.  That makes the control a straw man.  Three directional,
pre-registered alternatives are computed here on exactly the same positions and in
exactly the same direction as every other feature in the paper ("more rigid -> more
damaging"; a flexibility score therefore enters with a minus sign):

  entropy   masked marginal entropy H_i of the ESM2 MLM at position i
            (mask residue i, renormalise the 33-token head over the 20 canonical
            amino acids, H = -sum p log p).  High H = unconstrained / flexible.
  wt_nll    -log P(wt_i | sequence with position i masked), same 20-AA
            renormalisation.  High NLL = wild type surprising = poorly conserved.
  probe     L2-regularised linear probe (ridge regression on y in {0,1}) on the
            480-d frozen ESM2 last_hidden_state, trained on Domainome ddG >= 0.5
            labels with leave-one-protein-out CV.  Supervised but never sees the
            held-out protein; its direction is the label direction itself.
  pc1       the paper's PC1 (recomputed here with the validated ESM2 model and the
            identical code path, for a like-for-like CI).

Model.  The frozen ESM2-35M backbone is read from
`data/raw/seqdance/esmdance_update_60000.pt` (esm2.* tensors; verified bit-identical
to facebook/esm2_t12_35M_UR50D).  That checkpoint has no MLM head (it is a backbone
checkpoint), so the head (`lm_head.dense`, `lm_head.layer_norm`, `lm_head.bias`, with
the decoder tied to the word embeddings) is read from the locally cached official
`facebook/esm2_t12_35M_UR50D` safetensors.  Construction flags matter and are the
ones that were already burned once in this project:
    position_embedding_type="rotary", pad_token_id=1, token_dropout=False,
    attn_implementation="eager"
In addition we set layer_norm_eps=1e-5 (the official ESM2 value; transformers'
EsmConfig default is 1e-12 and this changes ESM2 logits by ~1).  The rebuilt model
reproduces the official checkpoint's logits to <7e-3 (float round-off).  With
token_dropout=True ESM2 zeroes masked embeddings and rescales the rest by
(1-0.12) -- a silent factor of 0.88 on every embedding -- which is exactly why the
flag must be set at construction time.

Stages (run with the read-only env interpreter):
    ~/miniconda3/envs/esmfold_env/bin/python code/90_esm2_zeroshot.py --stage entropy
    ~/miniconda3/envs/esmfold_env/bin/python code/90_esm2_zeroshot.py --stage embed
    ~/miniconda3/envs/esmfold_env/bin/python code/90_esm2_zeroshot.py --stage score
`--stage entropy` also accepts `--shard k --nshards n` so several processes can split
the 157 domains; parts are merged by `--stage score`.

Outputs:
  results/esm2_zeroshot_raw.tsv          per-residue entropy / wt_nll / probe / pc1
  results/esm2_zeroshot.tsv              score, auroc, ci_lo, ci_hi, n_positions, n_positives
  results/esm2_zeroshot.json             timing, model provenance, probe settings
  results/esm2_zeroshot_parts/*.tsv      intermediate shards (kept for audit)
"""
import argparse, csv, glob, json, os, pickle, sys, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as Fn
from transformers import EsmConfig, EsmForMaskedLM

# ---------------------------------------------------------------- paths / constants
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
CKPT = "data/raw/seqdance/esmdance_update_60000.pt"
SEQFILE = "data/processed/domain_sequences.tsv"
PARTDIR = "results/esm2_zeroshot_parts"
ALPHABET = list("LAGVSERTIDPKQNFYMHWC")
TOK = {"<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3}
for _i, _aa in enumerate(ALPHABET, start=4):
    TOK[_aa] = _i
MASK = 32
AA_SLICE = slice(4, 24)          # ids 4..23 are the 20 canonical amino acids
B = 2000                          # protein-level bootstrap replicates (as code/70)
RNG_SEED = 20261126

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = _ilu.module_from_spec(_spec); _spec.loader.exec_module(F)


def auroc(y, x):
    """Tie-aware Mann-Whitney AUROC with average ranks (no scipy dependency).

    Matches the corrected definition in code/_features.py (rankdata(method='average'))
    without importing scipy, which is not installed in the read-only esmfold env.
    """
    y = np.asarray(y, int); x = np.asarray(x, float)
    npos, nneg = int(y.sum()), len(y) - int(y.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), float)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0     # average of 1-based ranks
        i = j + 1
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


# ---------------------------------------------------------------- model
def _hf_snapshot():
    pats = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/snapshots/*/model.safetensors")))
    if not pats:
        raise FileNotFoundError("official ESM2-35M safetensors not found in the HF cache")
    return os.path.dirname(pats[0])


def build_esm(layer_norm_eps=1e-5):
    """Frozen ESM2-35M MLM: backbone from the ESMDance checkpoint, official MLM head."""
    from safetensors.torch import load_file
    snap = _hf_snapshot()
    hf = load_file(os.path.join(snap, "model.safetensors"))
    cfg = EsmConfig(vocab_size=33, hidden_size=480, num_hidden_layers=12,
                    num_attention_heads=20, intermediate_size=1920,
                    max_position_embeddings=1026, token_dropout=False,
                    position_embedding_type="rotary", pad_token_id=1,
                    bos_token_id=0, eos_token_id=2, attn_implementation="eager",
                    mask_token_id=32, layer_norm_eps=layer_norm_eps)
    model = EsmForMaskedLM(cfg)
    own = model.state_dict()
    state = torch.load(CKPT, map_location="cpu", weights_only=True)
    adapted, n_bb = {}, 0
    for k, v in state.items():
        if k.startswith("esm2."):
            hk = "esm." + k[len("esm2."):]
            if hk in own and tuple(own[hk].shape) == tuple(v.shape):
                adapted[hk] = v; n_bb += 1
    n_head = 0
    for k, v in hf.items():
        if k.startswith("lm_head.") and k in own and tuple(own[k].shape) == tuple(v.shape):
            adapted[k] = v; n_head += 1
    model.load_state_dict(adapted, strict=False)
    # the official checkpoint stores the RoPE inverse frequencies explicitly; the
    # freshly built module computes them from config (same to 5e-5, but copy anyway)
    model.esm.rotary_embeddings.inv_freq.copy_(
        hf["esm.encoder.layer.0.attention.self.rotary_embeddings.inv_freq"])
    model.eval()
    provenance = {"backbone_tensors_from_esmdance_ckpt": n_bb,
                  "mlm_head_tensors_from_official_cache": n_head,
                  "hf_snapshot": snap,
                  "layer_norm_eps": layer_norm_eps,
                  "position_embedding_type": "rotary", "pad_token_id": 1,
                  "token_dropout": False, "attn_implementation": "eager"}
    return model, provenance


def domain_sequences():
    return {r["domain"]: r["sequence"]
            for r in csv.DictReader(open(SEQFILE), delimiter="\t")}


def keep_domains():
    return {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                                delimiter="\t")
            if float(r["identity_fixed"]) >= 0.90}


def encode(seq):
    return [TOK["<cls>"]] + [TOK[a] for a in seq] + [TOK["<eos>"]]


# ---------------------------------------------------------------- masked marginal
def chunk_for(L):
    """Batch size for the L masked copies of one domain (all same length, no padding)."""
    if L <= 64:
        return 64
    if L <= 128:
        return 32
    if L <= 200:
        return 16
    if L <= 300:
        return 8
    return 6


def masked_marginal(model, seq, chunk=None):
    """Per-position masked marginal entropy (nats) and wild-type NLL over 20 AAs."""
    L = len(seq)
    H = np.empty(L, np.float64)
    NLL = np.empty(L, np.float64)
    base = encode(seq)
    aa_idx = np.array([ALPHABET.index(a) for a in seq])
    chunk = chunk or chunk_for(L)
    for s in range(0, L, chunk):
        pos = list(range(s, min(s + chunk, L)))
        batch = []
        for i in pos:
            x = base.copy(); x[i + 1] = MASK; batch.append(x)
        ids = torch.tensor(batch)
        with torch.inference_mode():
            logits = model(input_ids=ids).logits
        rows = torch.arange(len(pos))
        pl = logits[rows, torch.tensor([i + 1 for i in pos]), AA_SLICE]
        p = Fn.softmax(pl, dim=-1)
        H[pos] = (-(p * torch.log(p.clamp_min(1e-12))).sum(-1)).numpy()
        NLL[pos] = (-torch.log(p[rows, torch.tensor(aa_idx[pos])].clamp_min(1e-12))).numpy()
    return H, NLL


def stage_entropy(args):
    os.makedirs(PARTDIR, exist_ok=True)
    seqs = domain_sequences()
    doms = sorted(d for d in keep_domains() if d in seqs)
    if args.limit:
        doms = doms[:args.limit]
    if args.nshards > 1:
        doms = [d for k, d in enumerate(doms) if k % args.nshards == args.shard]
    torch.set_num_threads(args.threads)
    model, prov = build_esm()
    out = os.path.join(PARTDIR, f"entropy_shard{args.shard}of{args.nshards}.tsv")
    t0 = time.time()
    nres, per_dom = 0, []
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["domain", "res_index", "aa", "entropy", "wt_nll"])
        for j, dom in enumerate(doms, 1):
            seq = seqs[dom]
            td = time.time()
            H, NLL = masked_marginal(model, seq, args.chunk)
            dt = time.time() - td
            per_dom.append({"domain": dom, "length": len(seq), "seconds": round(dt, 3),
                            "ms_per_position": round(1000 * dt / len(seq), 2),
                            "chunk": args.chunk or chunk_for(len(seq))})
            for i in range(len(seq)):
                w.writerow([dom, i, seq[i], round(float(H[i]), 6), round(float(NLL[i]), 6)])
            nres += len(seq)
            print(f"[{j}/{len(doms)}] {dom} L={len(seq)} {dt:.2f}s "
                  f"({1000*dt/len(seq):.1f} ms/res)", flush=True)
    meta = {"stage": "entropy", "shard": args.shard, "nshards": args.nshards,
            "domains": len(doms), "residues": nres, "seconds": round(time.time() - t0, 1),
            "threads": args.threads, "provenance": prov, "per_domain": per_dom,
            "output": out}
    with open(os.path.join(PARTDIR, f"entropy_shard{args.shard}of{args.nshards}.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"wrote {out}: {len(doms)} domains / {nres} residues in {time.time()-t0:.1f}s",
          flush=True)


def piloted_domains(n, seed):
    seqs = domain_sequences()
    doms = sorted(d for d in keep_domains() if d in seqs)
    import random
    rng = random.Random(seed)
    return rng.sample(doms, n), seqs


def stage_pilot(args):
    """Timing pilot: n random domains, same code path as the full entropy run."""
    torch.set_num_threads(args.threads)
    doms, seqs = piloted_domains(args.pilot_n, args.seed)
    model, prov = build_esm()
    with torch.inference_mode():
        model(input_ids=torch.tensor([[0, 4, 5, 2]]))      # warm-up
    t_all = time.time(); rows = []
    for dom in sorted(doms, key=lambda d: len(seqs[d])):
        t0 = time.time()
        masked_marginal(model, seqs[dom], args.chunk)
        dt = time.time() - t0
        rows.append({"domain": dom, "length": len(seqs[dom]), "seconds": round(dt, 3),
                     "ms_per_position": round(1000 * dt / len(seqs[dom]), 2)})
        print(f"{dom} L={len(seqs[dom])} {dt:.2f}s {1000*dt/len(seqs[dom]):.1f} ms/res",
              flush=True)
    pilot_res = sum(r["length"] for r in rows)
    all_res = sum(len(seqs[d]) for d in keep_domains() if d in seqs)
    total_s = time.time() - t_all
    xs = np.array([r["length"] for r in rows], float)
    ys = np.array([r["ms_per_position"] for r in rows], float)
    o = np.argsort(xs)
    allL = [len(seqs[d]) for d in keep_domains() if d in seqs]
    pred = sum(float(np.interp(L, xs[o], ys[o])) * L / 1000 for L in allL)
    meta = {"stage": "pilot", "seed": args.seed, "domains": rows, "pilot_residues": pilot_res,
            "total_residues": all_res, "seconds": round(total_s, 1),
            "predicted_full_seconds_interp": round(pred, 1), "provenance": prov}
    os.makedirs(PARTDIR, exist_ok=True)
    with open(os.path.join(PARTDIR, "pilot.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"PILOT: {len(rows)} domains / {pilot_res} residues in {total_s:.1f}s; "
          f"predicted full {pred/60:.1f} min", flush=True)


# ---------------------------------------------------------------- embeddings / PC1 / probe
def stage_embed(args):
    """Last hidden states for all 185 sequences; PC1; ridge probe with LOOCV by protein."""
    torch.set_num_threads(args.threads)
    seqs = domain_sequences()
    KEEP = keep_domains()
    model, prov = build_esm()
    t0 = time.time()
    emb = {}
    with torch.inference_mode():
        for j, dom in enumerate(sorted(seqs), 1):
            seq = seqs[dom]
            h = model.esm(input_ids=torch.tensor([encode(seq)])).last_hidden_state
            emb[dom] = h[0, 1:1 + len(seq)].numpy().astype(np.float32)
            if j % 40 == 0:
                print(f"  embeddings {j}/{len(seqs)}", flush=True)
    print(f"embeddings done in {time.time()-t0:.1f}s", flush=True)

    # ---- PC1 exactly as code/88: centre all residues of all 185 domains, SVD on a
    # 20k-row subsample (seed 0), project, sign by median within-domain rho with RMSF.
    A = np.vstack([emb[d] for d in sorted(emb)])
    A = A - A.mean(0)
    idx = np.random.default_rng(0).choice(len(A), min(20000, len(A)), replace=False)
    _, _, Vt = np.linalg.svd(A[idx], full_matrices=False)
    pc = Vt[0]
    pc1 = {d: (emb[d] @ pc) for d in emb}

    # ---- attach domain/residue positions from the paper's feature table
    S = F.build()
    pos_of = {}   # (domain, uniprot_pos) -> res_index
    for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
        if r["uniprot_pos"] != "NA":
            pos_of[(r["domain"], int(r["uniprot_pos"]))] = int(r["res_index"])
    # S keys -> (domain,res_index) via the kept domain
    key_ri = {}
    for uk, rec in S.items():
        ri = pos_of.get((rec["dom"], uk[1]))
        if ri is not None:
            key_ri[uk] = (rec["dom"], ri)
    assert len(key_ri) == len(S), (len(key_ri), len(S))
    # sanity: sequence letter at res_index must match the record's wild-type letter
    bad = [(k, rec["aa"], seqs[rec["dom"]][ri]) for k, rec in S.items()
           if k in key_ri and seqs[rec["dom"]][key_ri[k][1]] != rec["aa"]]
    print(f"sequence/res_index letter mismatches: {len(bad)}", flush=True)
    assert not bad, bad[:5]

    # ---- PC1 sign (code/88): median of within-domain Spearman with MD RMSF, |keys|>15
    def rank01(x):
        return (x.argsort().argsort() + 0.5) / len(x)
    doms_by = defaultdict(list)
    for k, (dom, ri) in key_ri.items():
        doms_by[dom].append(k)
    rhos = []
    for dom, keys in doms_by.items():
        if len(keys) > 15:
            p = np.array([pc1[dom][key_ri[k][1]] for k in keys])
            md = np.array([S[k][("raw", "rmsf320")] for k in keys])
            if np.std(p) > 0 and np.std(md) > 0:
                rhos.append(float(np.corrcoef(rank01(p), rank01(md))[0, 1]))
    sign = 1.0 if np.median(rhos) >= 0 else -1.0
    print(f"PC1 sign: median rho with MD RMSF = {np.median(rhos):+.3f} -> sign {sign:+.0f}",
          flush=True)

    # ---- ridge probe, LOOCV by protein -----------------------------------------
    lab = F.labels()
    X, y, prot, key = [], [], [], []
    for k, rec in S.items():
        if k not in lab or k not in key_ri:
            continue
        dom, ri = key_ri[k]
        X.append(emb[dom][ri]); y.append(1.0 if lab[k] >= 0.5 else 0.0); prot.append(k[0]); key.append(k)
    X = np.asarray(X, np.float64); y = np.asarray(y, np.float64)
    prot = np.asarray(prot); key = list(key)
    print(f"probe training rows: {len(y)} (positives {int(y.sum())}) "
          f"across {len(set(prot))} proteins", flush=True)

    ALPHAS = [1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]

    def ridge_solve(Ztr, ytr, Zte, alpha):
        mu = ytr.mean()
        G = Ztr.T @ Ztr
        b = Ztr.T @ (ytr - mu)
        beta = np.linalg.solve(G + alpha * np.eye(G.shape[0]), b)
        return Zte @ beta + mu

    def standardise(Xtr):
        m = Xtr.mean(0); s = Xtr.std(0); s[s < 1e-8] = 1.0
        return m, s

    def inner_choose_alpha(Xtr, ytr, gtr, alphas, seed=0):
        """Grouped (by protein) 5-fold CV inside the outer training set."""
        ups = sorted(set(gtr))
        rng = np.random.default_rng(seed)
        order = list(ups); rng.shuffle(order)
        folds = [order[i::5] for i in range(5)]
        best, best_a = -1.0, alphas[-1]
        for a in alphas:
            oof = np.full(len(ytr), np.nan)
            for fold in folds:
                te = np.isin(gtr, fold); tr = ~te
                if te.sum() == 0 or tr.sum() == 0:
                    continue
                m, s = standardise(Xtr[tr])
                oof[te] = ridge_solve((Xtr[tr] - m) / s, ytr[tr], (Xtr[te] - m) / s, a)
            ok = np.isfinite(oof)
            if ok.sum() == 0 or len(set(ytr[ok])) < 2:
                continue
            auc = auroc(ytr[ok], oof[ok])
            if np.isfinite(auc) and auc > best + 1e-9:
                best, best_a = auc, a
        return best_a, best

    # per-domain residue list (all S positions of the domain)
    dom_res = {dom: np.array([key_ri[k][1] for k in keys], int) for dom, keys in doms_by.items()}
    dom_uniprot = {dom: next(iter({k[0] for k in keys})) for dom, keys in doms_by.items()}
    probe_pred = {}
    chosen = {}
    uprot_domains = defaultdict(list)
    for dom, u in dom_uniprot.items():
        uprot_domains[u].append(dom)
    tprobe = time.time()
    labelled = set(prot)
    # one all-data model serves every protein that has no Domainome labels (these
    # domains are never evaluated; the scores are for the raw table only)
    alpha_all, auc_all = inner_choose_alpha(X, y, prot, ALPHAS, seed=0)
    m_all, s_all = standardise(X)
    Zall = (X - m_all) / s_all
    Gall = Zall.T @ Zall
    ball = Zall.T @ (y - y.mean())
    beta_all = np.linalg.solve(Gall + alpha_all * np.eye(Gall.shape[0]), ball)
    for u in sorted(uprot_domains):
        test_doms = uprot_domains[u]
        if u in labelled:
            tr = prot != u
            alpha, inner_auc = inner_choose_alpha(X[tr], y[tr], prot[tr], ALPHAS, seed=0)
            chosen[u] = {"alpha": alpha, "inner_auc": round(float(inner_auc), 4),
                         "n_train": int(tr.sum()), "n_test_positions": int((~tr).sum())}
            m, s = standardise(X[tr])
            Ztr = (X[tr] - m) / s
            G = Ztr.T @ Ztr
            bb = Ztr.T @ (y[tr] - y[tr].mean())
            beta = np.linalg.solve(G + alpha * np.eye(G.shape[0]), bb)
            for dom in test_doms:
                Z = (emb[dom][dom_res[dom]] - m) / s
                probe_pred[dom] = Z @ beta + y[tr].mean()
        else:
            chosen[u] = {"alpha": alpha_all, "inner_auc": round(float(auc_all), 4),
                         "n_train": int(len(y)), "n_test_positions": 0, "extrapolated": True}
            for dom in test_doms:
                Z = (emb[dom][dom_res[dom]] - m_all) / s_all
                probe_pred[dom] = Z @ beta_all + y.mean()
    print(f"probe done in {time.time()-tprobe:.1f}s", flush=True)

    # ---- write per-residue table -------------------------------------------------
    os.makedirs(PARTDIR, exist_ok=True)
    out = os.path.join(PARTDIR, "embed_pc1_probe.tsv")
    n = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["domain", "res_index", "uniprot", "uniprot_pos", "aa", "pc1", "probe", "probe_cv"])
        for k, (dom, ri) in sorted(key_ri.items()):
            u = k[0]
            vals = probe_pred.get(dom)
            pv = float(vals[np.where(dom_res[dom] == ri)[0][0]]) if vals is not None else float("nan")
            w.writerow([dom, ri, u, k[1], seqs[dom][ri], round(float(pc1[dom][ri]), 6),
                        round(pv, 6), int(not chosen.get(u, {}).get("extrapolated", False))])
            n += 1
    meta = {"stage": "embed", "domains_all": len(seqs), "positions_written": n,
            "pc1_sign": sign, "pc1_median_rho": round(float(np.median(rhos)), 4),
            "probe": {"alphas": ALPHAS, "rows": int(len(y)),
                      "positives": int(y.sum()), "proteins": int(len(set(prot))),
                      "folds": chosen},
            "seconds": round(time.time() - t0, 1), "provenance": prov, "output": out}
    with open(os.path.join(PARTDIR, "embed.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"wrote {out}: {n} positions", flush=True)


# ---------------------------------------------------------------- scoring
def stage_score(args):
    S = F.build()
    seqs = domain_sequences()
    key_ri = {}
    for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
        if r["uniprot_pos"] != "NA":
            key_ri[(r["domain"], int(r["uniprot_pos"]))] = int(r["res_index"])
    raw_ent = {}
    parts = sorted(glob.glob(os.path.join(PARTDIR, "entropy_shard*of*.tsv")))
    for p in parts:
        for r in csv.DictReader(open(p), delimiter="\t"):
            raw_ent[(r["domain"], int(r["res_index"]))] = (float(r["entropy"]), float(r["wt_nll"]))
    emb = {}
    ep = os.path.join(PARTDIR, "embed_pc1_probe.tsv")
    if not os.path.exists(ep):
        sys.exit("missing results/esm2_zeroshot_parts/embed_pc1_probe.tsv; run --stage embed")
    for r in csv.DictReader(open(ep), delimiter="\t"):
        emb[(r["domain"], int(r["res_index"]))] = (float(r["pc1"]), float(r["probe"]),
                                                   int(r["probe_cv"]))
    meta_pc1 = json.load(open(os.path.join(PARTDIR, "embed.json")))

    # within-domain percentile ranks over the S positions (same convention as F.build)
    doms_by = defaultdict(list)
    for k, rec in S.items():
        ri = key_ri.get((rec["dom"], k[1]))
        if ri is not None:
            doms_by[rec["dom"]].append((k, ri))
    scores = {"entropy": {}, "wt_nll": {}, "probe": {}, "pc1": {}}
    coverage = {s: 0 for s in scores}
    for dom, items in doms_by.items():
        keys = [x[0] for x in items]
        for s, slot in (("entropy", 0), ("wt_nll", 1)):
            vals = np.array([raw_ent.get((dom, ri), (np.nan, np.nan))[slot] for _, ri in items], float)
            ok = np.isfinite(vals)
            if ok.sum() > 2:
                r = np.full(len(vals), np.nan); r[ok] = F.rp(vals[ok])
                for k, rv in zip(keys, r):
                    scores[s][k] = float(rv)
                coverage[s] += int(ok.sum())
        vals = np.array([emb.get((dom, ri), (np.nan, np.nan, 0))[0] for _, ri in items], float)
        ok = np.isfinite(vals)
        if ok.sum() > 2:
            r = np.full(len(vals), np.nan); r[ok] = F.rp(vals[ok])
            for k, rv in zip(keys, r):
                scores["pc1"][k] = float(rv)
            coverage["pc1"] += int(ok.sum())
        vals = np.array([emb.get((dom, ri), (np.nan, np.nan, 0))[1] for _, ri in items], float)
        ok = np.isfinite(vals)
        if ok.sum() > 2:
            r = np.full(len(vals), np.nan); r[ok] = F.rp(vals[ok])
            for k, rv in zip(keys, r):
                scores["probe"][k] = float(rv)
            coverage["probe"] += int(ok.sum())
    sign = meta_pc1["pc1_sign"]
    orient = {"entropy": -1.0, "wt_nll": -1.0, "probe": +1.0, "pc1": -sign}

    # evaluation sample: the paper's exact 661 sites (prereg/stable, Domainome label,
    # finite MD RMSF@320 and static rASA -- identical to results/bootstrap_ci.tsv),
    # further restricted to positions with all four ESM2 scores present.
    lab = F.labels()
    paper = F.table(S, "prereg", "rank", ["rmsf320", "rsa"], lab=lab)
    paper_keys = {(u, t[0]) for u, v in paper.items() for t in v}
    prots = defaultdict(list)
    for k, v in lab.items():
        rec = S.get(k)
        if rec is None or not rec["stable"] or k not in paper_keys:
            continue
        if any(k not in scores[s] for s in scores):
            continue
        prots[k[0]].append((k[1], v >= 0.5, [scores[s][k] for s in ("entropy", "wt_nll", "probe", "pc1")]))
    prots = {u: v for u, v in prots.items() if 0 < sum(t[1] for t in v) < len(v)}
    units = sorted(prots)
    feats = ("entropy", "wt_nll", "probe", "pc1")

    rng = np.random.default_rng(RNG_SEED)
    draws = [rng.choice(len(units), len(units), replace=True) for _ in range(B)]
    start, i0 = {}, 0
    for u in units:
        start[u] = i0; i0 += len(prots[u])
    sels = [np.concatenate([np.arange(start[units[j]], start[units[j]] + len(prots[units[j]]))
                            for j in d]) for d in draws]

    rows, detail = [], {}
    for fi, f in enumerate(feats):
        xs = np.array([orient[f] * t[2][fi] for u in units for t in prots[u]])
        ys = np.array([int(t[1]) for u in units for t in prots[u]])
        a = auroc(ys, xs)
        vals = np.array([auroc(ys[s], xs[s]) for s in sels])
        vals = vals[np.isfinite(vals)]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        rows.append((f, round(float(a), 4), round(float(lo), 4), round(float(hi), 4),
                     len(xs), int(ys.sum())))
        detail[f] = {"auroc": float(a), "ci": [float(lo), float(hi)],
                     "n_missing_eval_positions": int(sum(1 for k in paper_keys if k not in scores[f]))}
        print(f"{f:8s} AUROC {a:.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
              f"n={len(xs)} pos={int(ys.sum())}", flush=True)

    with open("results/esm2_zeroshot.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["score", "auroc", "ci_lo", "ci_hi", "n_positions", "n_positives"])
        w.writerows(rows)

    # raw per-residue table (all S positions; eval flag marks the 661 positions)
    eval_keys = set()
    for u, v in prots.items():
        for pos, _y, _f in v:
            eval_keys.add((u, pos))
    with open("results/esm2_zeroshot_raw.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["domain", "res_index", "uniprot", "uniprot_pos", "aa", "stable",
                    "entropy", "wt_nll", "probe", "probe_cv", "pc1", "in_eval"])
        for k, rec in sorted(S.items(), key=lambda kv: (kv[1]["dom"], kv[1]["resseq"])):
            dom = rec["dom"]; ri = key_ri.get((dom, k[1]))
            if ri is None:
                continue
            e = raw_ent.get((dom, ri), (np.nan, np.nan))
            p = emb.get((dom, ri), (np.nan, np.nan, 0))
            w.writerow([dom, ri, k[0], k[1], rec["aa"], int(rec["stable"]),
                        round(e[0], 6), round(e[1], 6), round(p[1], 6), int(p[2]),
                        round(p[0], 6), int(k in eval_keys)])

    meta = {"sample": "prereg (stable)", "scoring": "within-domain percentile rank",
            "direction": "pre-registered: more rigid -> more damaging; flexibility scores negated",
            "orientations": orient, "n_proteins": len(units),
            "coverage_within_S": coverage, "n_S": len(S), "results": detail,
            "bootstrap_B": B, "rng_seed": RNG_SEED,
            "entropy_parts": [os.path.basename(p) for p in parts],
            "pc1": {"sign": sign, "median_rho": meta_pc1["pc1_median_rho"]},
            "probe": {k: v for k, v in meta_pc1["probe"].items() if k != "folds"}}
    meta["n_positions"] = sum(len(v) for v in prots.values())
    meta["n_positives"] = int(sum(t[1] for v in prots.values() for t in v))
    with open("results/esm2_zeroshot.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"wrote results/esm2_zeroshot.tsv and results/esm2_zeroshot_raw.tsv "
          f"({meta['n_positions']} positions / {meta['n_positives']} positives, "
          f"{len(units)} proteins)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["pilot", "entropy", "embed", "score", "entropy+embed"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=None, help="masked-copy batch size override")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="first N domains only (debug)")
    ap.add_argument("--pilot-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=RNG_SEED)
    args = ap.parse_args()
    if args.stage == "pilot":
        stage_pilot(args)
    elif args.stage == "entropy":
        stage_entropy(args)
    elif args.stage == "embed":
        stage_embed(args)
    elif args.stage == "score":
        stage_score(args)
    elif args.stage == "entropy+embed":
        stage_entropy(args)
        stage_embed(args)


if __name__ == "__main__":
    main()
