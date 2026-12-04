#!/usr/bin/env python3
"""Leakage control for the frozen-ESM2 ridge probe (code/90 --stage embed).

The probe is supervised, so its AUROC can only be believed if the leave-one-protein-
out pipeline is leak-free.  This script reruns the *identical* pipeline with the
Domainome labels permuted within each protein (preserving each protein's number of
positives) and re-selects alpha by the same inner grouped CV.  If any label
information crossed the outer fold boundary, the permuted AUROC would stay above
0.5.  The unpermuted run is rerun too and must reproduce the code/90 value
(0.9034), which proves this copy of the pipeline is faithful.

Prints only; writes nothing.
"""
import csv, importlib.util as ilu, os, sys
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
_spec = ilu.spec_from_file_location("M", os.path.join(HERE, "90_esm2_zeroshot.py"))
M = ilu.module_from_spec(_spec); _spec.loader.exec_module(M)
F = M.F

torch.set_num_threads(int(os.environ.get("NTHREADS", "8")))
seqs = M.domain_sequences()
model, _prov = M.build_esm()
emb = {}
with torch.inference_mode():
    for j, dom in enumerate(sorted(seqs), 1):
        seq = seqs[dom]
        h = model.esm(input_ids=torch.tensor([M.encode(seq)])).last_hidden_state
        emb[dom] = h[0, 1:1 + len(seq)].numpy().astype(np.float32)
print(f"embeddings: {len(emb)} domains", flush=True)

S = F.build()
pos_of = {}
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["uniprot_pos"] != "NA":
        pos_of[(r["domain"], int(r["uniprot_pos"]))] = int(r["res_index"])
key_ri = {}
for uk, rec in S.items():
    ri = pos_of.get((rec["dom"], uk[1]))
    if ri is not None:
        key_ri[uk] = (rec["dom"], ri)
assert len(key_ri) == len(S)

doms_by = defaultdict(list)
for k, (dom, ri) in key_ri.items():
    doms_by[dom].append(k)
dom_res = {dom: np.array([key_ri[k][1] for k in keys], int) for dom, keys in doms_by.items()}
dom_uniprot = {dom: next(iter({k[0] for k in keys})) for dom, keys in doms_by.items()}
uprot_domains = defaultdict(list)
for dom, u in dom_uniprot.items():
    uprot_domains[u].append(dom)

lab = F.labels()
X, y, prot = [], [], []
for k, rec in S.items():
    if k not in lab or k not in key_ri:
        continue
    dom, ri = key_ri[k]
    X.append(emb[dom][ri]); y.append(1.0 if lab[k] >= 0.5 else 0.0); prot.append(k[0])
X = np.asarray(X, np.float64); y = np.asarray(y, np.float64); prot = np.asarray(prot)
print(f"probe rows: {len(y)} ({int(y.sum())} positives) / {len(set(prot))} proteins", flush=True)

# paper eval positions (661) and the label of each
paper = F.table(S, "prereg", "rank", ["rmsf320", "rsa"], lab=lab)
paper_keys = [(u, t[0]) for u in sorted(paper) for t in paper[u]]
key_index = {}
for i, k in enumerate(k for k in S if k in lab and k in key_ri):
    key_index[k] = i
paper_idx = np.array([key_index[k] for k in paper_keys])
paper_y = np.array([int(t[1]) for u in sorted(paper) for t in paper[u]])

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
        auc = F.auroc(ytr[ok], oof[ok])
        if np.isfinite(auc) and auc > best + 1e-9:
            best, best_a = auc, a
    return best_a, best


def loocv_pred(yy):
    pred = {}
    labelled = set(prot)
    for u in sorted(uprot_domains):
        if u not in labelled:
            continue
        tr = prot != u
        alpha, _ia = inner_choose_alpha(X[tr], yy[tr], prot[tr], ALPHAS, seed=0)
        m, s = standardise(X[tr])
        Ztr = (X[tr] - m) / s
        G = Ztr.T @ Ztr
        bb = Ztr.T @ (yy[tr] - yy[tr].mean())
        beta = np.linalg.solve(G + alpha * np.eye(G.shape[0]), bb)
        for dom in uprot_domains[u]:
            Z = (emb[dom][dom_res[dom]] - m) / s
            pred[dom] = Z @ beta + yy[tr].mean()
    return pred


def score_against(yy, pred):
    xs = []
    for k in paper_keys:
        u, p = k
        dom, ri = key_ri[k]
        xs.append(pred[dom][np.where(dom_res[dom] == ri)[0][0]])
    return F.auroc(yy, np.asarray(xs))


pred0 = loocv_pred(y)
a0 = score_against(paper_y, pred0)
print(f"unpermuted rerun: AUROC {a0:.4f}  (code/90 reported 0.9034)", flush=True)

rng = np.random.default_rng(20261126)
for seed in (1, 2, 3):
    yp = y.copy()
    for u in sorted(set(prot)):
        m = prot == u
        yp[m] = rng.permutation(yp[m])
    ap = score_against(yp[paper_idx], loocv_pred(yp))
    print(f"permuted labels seed {seed}: AUROC {ap:.4f}", flush=True)
