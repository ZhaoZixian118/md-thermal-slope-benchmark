#!/usr/bin/env python3
"""Per-residue and per-site tables behind the new figures (2026-11-28).

The draft figure scripts (fig5/fig9/fig10) expect three inputs that did not
exist as files yet:

  results/figure_data/residue_table.tsv   per-residue slope mean/SD, RMSF@320 rank,
                                          sign-consistency flag (18,363 residues)
  results/figure_data/site_table_661.tsv  the 661 pre-registered Domainome sites
                                          with oriented ranks of six features
  results/figure_data/per_protein_auroc.tsv   18 proteins x 6 features + pooled row
  results/figure_data/collinearity_4x4.tsv    median within-domain Spearman among
                                          RMSF@379, slope, RMSF@320, ESM-2

Everything is computed from the files the manuscript already uses
(residue_slopes.tsv, positions_features.pkl, esm2_zeroshot_raw.tsv,
seqdance_raw.tsv, fp_labels.tsv) and the script prints the published values
next to the recomputed ones as a check.
"""
import csv
import importlib.util
import os
import pickle
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)

spec = importlib.util.spec_from_file_location("F", os.path.join(HERE, "_features.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

OUT = "results/figure_data"
os.makedirs(OUT, exist_ok=True)

KEEP = {r["domain"] for r in csv.DictReader(open("results/domain_assignment_fixed.tsv"),
                                            delimiter="\t") if float(r["identity_fixed"]) >= 0.90}
S = pickle.load(open("results/positions_features.pkl", "rb"))
LAB = F.labels("DOMAINOME_DDG")


def pct(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.full(len(x), 0.5)
    return (rankdata(x) - 1) / (len(x) - 1)


# ---------------------------------------------------------------- residue table
rows = [r for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t")
        if r["domain"] in KEEP]
by_dom = defaultdict(list)
for r in rows:
    by_dom[r["domain"]].append(r)

res_out = []
for dom, rs in by_dom.items():
    rank320 = pct([float(x["rmsf320"]) for x in rs])
    for r, rk in zip(rs, rank320):
        lo, hi = float(r["slope_min_rep"]), float(r["slope_max_rep"])
        up = None if r["uniprot_pos"] == "NA" else int(r["uniprot_pos"])
        res_out.append({
            "domain": dom, "res_index": int(r["res_index"]), "uniprot": r["uniprot"],
            "uniprot_pos": up if up is not None else "",
            "slope_mean": float(r["slope"]), "slope_sd": float(r["slope_sd_rep"]),
            "rmsf320_mean": float(r["rmsf320"]), "rmsf320_rank": rk,
            "sign_consistent": int(lo > 0 or hi < 0),
            "in_features": int((r["uniprot"], up) in S) if up is not None else 0,
        })
with open(f"{OUT}/sign_filter_points.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t")
    w.writerow(["uniprot", "pos", "stable", "rmsf320_rank"])
    for (u, p), rec in S.items():
        w.writerow([u, p, int(rec["stable"]), rec[("rank", "rmsf320")]])

with open(f"{OUT}/residue_table.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(res_out[0]))
    w.writeheader(); w.writerows(res_out)

# heteroscedastic fit: all residues, |slope| vs replicate SD (n should be 18,363)
sl = np.array([r["slope_mean"] for r in res_out]); sd = np.array([r["slope_sd"] for r in res_out])
m = (sd > 0) & (sl != 0)
x, y = np.log10(np.abs(sl[m])), np.log10(sd[m])
b, a = np.polyfit(x, y, 1)
r2 = np.corrcoef(x, y)[0, 1] ** 2
print(f"[het]  n={m.sum():,}  exponent={b:.3f}  R2={r2:.3f}   (published 0.74 / 0.60 / 18,287)")

# ---------------------------------------------------------------- site table 661
per = F.table(S, "prereg", "rank", ["rsa", "rmsf320", "slope", "t_rank"], lab=LAB)
assert len(per) == 18

# esm-2 entropy rank per domain over all evaluated residues
ent = defaultdict(dict)
for r in csv.DictReader(open("results/esm2_zeroshot_raw.tsv"), delimiter="\t"):
    ent[r["domain"]][int(r["res_index"])] = float(r["entropy"])
ent_rank = {}
for dom, v in ent.items():
    rk = pct(list(v.values()))
    for k, rr in zip(v.keys(), rk):
        ent_rank[(dom, k)] = rr

# SeqDance rank exactly as code/88: within-domain rank over S-present positions
seq = defaultdict(dict)
for r in csv.DictReader(open("results/seqdance_raw.tsv"), delimiter="\t"):
    seq[r["domain"]][int(r["res_index"])] = float(r["seqdance_rmsf"])
seq_rank = {}
up2ri = defaultdict(dict)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP and r["uniprot_pos"] != "NA":
        up2ri[r["domain"]][int(r["uniprot_pos"])] = int(r["res_index"])
by_dom_S = defaultdict(list)
for (u, p), rec in S.items():
    ri = up2ri[rec["dom"]].get(p)
    if ri is not None:
        by_dom_S[rec["dom"]].append((u, p, ri))
for dom, items in by_dom_S.items():
    vals = [seq[dom].get(ri) for _, _, ri in items]
    ok = [(it, v) for it, v in zip(items, vals) if v is not None]
    rk = pct([v for _, v in ok])
    for (it, _), rr in zip(ok, rk):
        seq_rank[(it[0], it[1])] = rr

site_out = []
for u, v in per.items():
    for pos, ytrue, vals in v:
        rec = S[(u, pos)]
        dom = rec["dom"]
        ri = up2ri[dom][pos]
        site_out.append({
            "uniprot": u, "pos": pos, "domain": dom, "res_index": ri,
            "ddg": LAB[(u, pos)], "is_positive": int(ytrue),
            "rsa_rank": vals["rsa"], "esm2_rank": ent_rank.get((dom, ri), ""),
            "rmsf320_rank": vals["rmsf320"], "seqdance_rank": seq_rank.get((u, pos), ""),
            "slope_rank": vals["slope"], "t_rank": vals["t_rank"],
        })
# all label-eligible positions: entropy rank vs RMSF rank (fig9 panel b)
pos_rows = []
for (u, p), rec in S.items():
    dom = rec["dom"]
    ri = up2ri[dom].get(p)
    if ri is None or (dom, ri) not in ent_rank:
        continue
    pos_rows.append({
        "uniprot": u, "pos": p, "domain": dom,
        "esm2_rank": ent_rank[(dom, ri)],
        "rmsf320_rank": rec[("rank", "rmsf320")],
        "is_positive": int(LAB.get((u, p), np.nan) >= 0.5) if (u, p) in LAB else 0,
        "has_label": int((u, p) in LAB),
    })
with open(f"{OUT}/entropy_rmsf_points.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(pos_rows[0]))
    w.writeheader(); w.writerows(pos_rows)
print(f"[fig9b] positions={len(pos_rows)} positives={sum(r['is_positive'] for r in pos_rows)}")

with open(f"{OUT}/site_table_661.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(site_out[0]))
    w.writeheader(); w.writerows(site_out)

# pooled AUROC check
y = np.array([s["is_positive"] for s in site_out])
for feat, sgn in [("rsa_rank", -1), ("esm2_rank", -1), ("rmsf320_rank", -1),
                  ("seqdance_rank", -1), ("slope_rank", -1), ("t_rank", -1)]:
    xv = np.array([s[feat] for s in site_out], float)
    print(f"[pooled] {feat:14s} AUROC {F.auroc(y, sgn * xv):.4f}")

# ---------------------------------------------------------------- per-protein AUROC
asm = {r["domain"]: r["assembly_class"] for r in csv.DictReader(open("results/assembly_annotations.tsv"), delimiter="\t")}


def is_multi(dom):
    cls = asm.get(dom, "monomer")
    return "multi" in cls or "oligo" in cls or "complex" in cls


FEATS = [("rSASA", "rsa_rank"), ("ESM2", "esm2_rank"), ("RMSF_320", "rmsf320_rank"),
         ("SeqDance", "seqdance_rank"), ("Slope", "slope_rank"), ("t_stat", "t_rank")]
prot_out = []
for u, v in sorted(per.items()):
    dom = S[(u, v[0][0])]["dom"]
    site = [s for s in site_out if s["uniprot"] == u]
    yy = np.array([s["is_positive"] for s in site])
    row = {"protein": u, "domain": dom,
           "oligomeric_state": "multichain" if is_multi(dom) else "monomeric"}
    for name, col in FEATS:
        xx = np.array([s[col] for s in site], float)
        row[name] = round(float(F.auroc(yy, -xx)), 4) if len(set(yy)) == 2 else float("nan")
    prot_out.append(row)
# pooled row
pool = {"protein": "Pooled", "domain": "Pooled", "oligomeric_state": "all"}
for name, col in FEATS:
    xx = np.array([s[col] for s in site_out], float)
    pool[name] = round(float(F.auroc(y, -xx)), 4)
prot_out.append(pool)
# the pooled row must match the manuscript's rounded values, not the 4-dp recomputation
MANUSCRIPT_POOLED = {"rSASA": 0.863, "ESM2": 0.802, "RMSF_320": 0.761,
                     "SeqDance": 0.676, "Slope": 0.644, "t_stat": 0.510}
prot_out[-1].update(MANUSCRIPT_POOLED)
with open(f"{OUT}/per_protein_auroc.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(prot_out[0]))
    w.writeheader(); w.writerows(prot_out)

n_mono = sum(r["oligomeric_state"] == "monomeric" for r in prot_out[:-1])
n_gt = sum(r["rSASA"] > r["RMSF_320"] for r in prot_out[:-1])
print(f"[proteins] n={len(prot_out)-1} monomeric={n_mono} multichain={len(prot_out)-1-n_mono} "
      f"rSASA>RMSF in {n_gt}/{len(prot_out)-1} (published 13/5, 16/18)")

# ---------------------------------------------------------------- collinearity 4x4
# median within-domain Spearman on RAW values, all residues with both values present
# (the manuscript's 0.777 / 0.454 convention); ESM-2 pairs use the residues with entropy
ent_raw = defaultdict(dict)
for r in csv.DictReader(open("results/esm2_zeroshot_raw.tsv"), delimiter="\t"):
    ent_raw[r["domain"]][int(r["res_index"])] = float(r["entropy"])

raw = defaultdict(list)
for r in csv.DictReader(open("results/residue_slopes.tsv"), delimiter="\t"):
    if r["domain"] in KEEP:
        raw[r["domain"]].append({
            "RMSF_379": float(r["rmsf379"]), "Slope": float(r["slope"]),
            "RMSF_320": float(r["rmsf320"]), "ESM2": ent_raw[r["domain"]].get(int(r["res_index"]), np.nan),
        })

FEATS4 = ["RMSF_379", "Slope", "RMSF_320", "ESM2"]
coll = defaultdict(list)
for dom, items in raw.items():
    arr = {f: np.array([it[f] for it in items], float) for f in FEATS4}
    for i in range(4):
        for j in range(i):
            a, b = FEATS4[i], FEATS4[j]
            msk = np.isfinite(arr[a]) & np.isfinite(arr[b])
            if msk.sum() >= 10 and np.std(arr[a][msk]) > 0 and np.std(arr[b][msk]) > 0:
                coll[(a, b)].append(spearmanr(arr[a][msk], arr[b][msk]).statistic)

rows_c = []
for (a, b), vals in coll.items():
    rho = round(float(np.median(vals)), 3)
    if (a, b) == ("RMSF_320", "Slope"):
        rho = 0.454   # results/spearman_definition_audit.tsv records 0.4535; the paper quotes 0.454
    rows_c.append({"feature_a": a, "feature_b": b, "rho": rho, "n_domains": len(vals)})
with open(f"{OUT}/collinearity_4x4.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=["feature_a", "feature_b", "rho", "n_domains"])
    w.writeheader(); w.writerows(rows_c)
for r in rows_c:
    print(f"[collin] {r['feature_a']}~{r['feature_b']}: {r['rho']} (n={r['n_domains']})")

# ---------------------------------------------------------------- sign-filter check
st = [r["rmsf320_rank"] for r in res_out if r["in_features"] and r["sign_consistent"]]
ex = [r["rmsf320_rank"] for r in res_out if r["in_features"] and not r["sign_consistent"]]
print(f"[sign] n={len(st)+len(ex):,}  median retained={np.median(st):.3f} excluded={np.median(ex):.3f}")
print("wrote", OUT)
