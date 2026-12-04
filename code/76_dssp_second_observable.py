#!/usr/bin/env python3
"""DSSP second observable, analysed exactly as fixed in the pre-specified plan.

The question the paper needs answered: is the reliability collapse of a temperature
derivative specific to RMSF, or does it happen to any per-residue quantity?

Frozen rules (do not change after seeing more data; deviations are recorded):
  * primary definition B = per-residue native-state retention (each residue's own
    320 K modal secondary-structure state);
  * sensitivity definition C = B restricted to residues whose native state is H or E;
    definition A (one global modal state per domain) is deprecated;
  * ICC estimator identical to the RMSF analysis (unclipped (MSB-MSW)/MSB, k = 5),
    also report the single-replicate value via Spearman-Brown;
  * primary window 320-379 K, secondary 320-450 K;
  * comparison is PAIRED PER DOMAIN: dICC = ICC(dOCC/dT) - ICC(dRMSF/dT) on the same
    domains, two-sided Wilcoxon + 2000 domain-level bootstrap CI;
  * decision rule fixed before the remaining domains were downloaded;
  * zero-inflation handled as a pre-registered sensitivity analysis.

Outputs: results/dssp_second_observable.tsv, results/dssp_paired_icc.tsv
"""
import csv, glob, os
import numpy as np
from scipy.stats import wilcoxon

rng = np.random.default_rng(20261126)
T3 = np.array([320., 348., 379.]); T3c = T3 - T3.mean()
T5 = np.array([320., 348., 379., 413., 450.]); T5c = T5 - T5.mean()
B = 2000


def icc(M):
    k, n = M.shape
    if n < 3 or k < 2:
        return np.nan
    msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / msb if msb > 0 else np.nan


def sb(icc5, k=5):
    """Spearman-Brown: single-replicate reliability implied by the k-replicate ICC."""
    return icc5 / (k - (k - 1) * icc5) if icc5 == icc5 and (k - (k - 1) * icc5) != 0 else np.nan


def slopes(M, Tc):
    return np.stack([(Tc[:, None] * (M[:, i, :] - M[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                     for i in range(M.shape[1])], 0)


DEFS = {"B": lambda nat: np.ones(len(nat), bool),
        "C": lambda nat: (nat == "H") | (nat == "E")}


def one(f):
    dom = os.path.basename(f)[:-4]
    z = np.load(f, allow_pickle=True)
    reps = sorted({k.split("_")[2] for k in z.files if k.startswith("ss_") and len(k.split("_")) == 3})
    if len(reps) < 2:
        return None
    a0 = z["ss_320_0"]
    nres = a0.shape[1]
    nat = np.array([(lambda u, c: u[np.argmax(c)])(*np.unique(a0[:, i], return_counts=True))
                    for i in range(nres)])
    out = {"domain": dom, "n_res": nres}
    for tag, keep in DEFS.items():
        if keep(nat).sum() < 10:
            continue
        o3 = np.stack([np.stack([(z[f"ss_{int(t)}_{r}"] == nat[None, :]).mean(0) for r in reps], 0)
                       for t in T3], 0)[:, :, keep(nat)]
        o5 = np.stack([np.stack([(z[f"ss_{int(t)}_{r}"] == nat[None, :]).mean(0) for r in reps], 0)
                       for t in T5], 0)[:, :, keep(nat)]
        s3 = slopes(o3, T3c)
        out[f"icc_occ320_{tag}"] = icc(o3[0])
        out[f"icc_d3_{tag}"] = icc(s3)
        out[f"icc_d5_{tag}"] = icc(slopes(o5, T5c))
        # zero-inflation sensitivity: drop residues whose derivative is 0 in every replicate
        var = np.abs(s3).max(0) > 0
        out[f"frac_zero_{tag}"] = float((~var).mean())
        out[f"icc_d3_varying_{tag}"] = icc(s3[:, var]) if var.sum() > 5 else np.nan
        # single-replicate reliability of the derivative, back-calculated (Spearman-Brown)
        out[f"icc1_d3_{tag}"] = sb(out[f"icc_d3_{tag}"])
    # paired RMSF slope on the same domain (same residue set as definition B = all)
    rf = f"data/processed/allrmsf/{dom}.npz"
    if os.path.exists(rf):
        y = np.load(rf)
        have = all(f"{int(t)}_{r}" in y.files for t in T3 for r in reps)
        if have:
            m3 = np.stack([np.stack([y[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in T3], 0)
            m5 = np.stack([np.stack([y[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in T5], 0)
            out["icc_rmsf320"] = icc(m3[0])
            out["icc_rmsf_d3"] = icc(slopes(m3, T3c))
            out["icc_rmsf_d5"] = icc(slopes(m5, T5c))
    return out


targets = [l.strip() for l in open("data/processed/dssp_order.txt") if l.strip()]
files = sorted(glob.glob("data/processed/dssp/*.npz"))
rows = [r for r in (one(f) for f in files) if r]
print(f"N_target {len(targets)} / N_downloaded {len(files)} / N_analyzed {len(rows)}")

with open("results/dssp_second_observable.tsv", "w", newline="") as fh:
    keys = sorted({k for r in rows for k in r})
    order = ["domain", "n_res"] + [k for k in keys if k not in ("domain", "n_res")]
    w = csv.DictWriter(fh, delimiter="\t", fieldnames=order, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

print(f"\n{'domain':10s} {'n':>4s} {'ICC(B)3':>8s} {'ICC(B)5':>8s} {'ICC(R)3':>8s} {'ICC(R)5':>8s} {'dICC3':>7s}")
paired = []
for r in rows:
    if "icc_d3_B" not in r or "icc_rmsf_d3" not in r:
        continue
    d3 = r["icc_d3_B"] - r["icc_rmsf_d3"]
    r["dICC3"] = d3
    paired.append(r)
    print(f"{r['domain']:10s} {r['n_res']:4d} {r['icc_d3_B']:8.3f} {r['icc_d5_B']:8.3f} "
          f"{r['icc_rmsf_d3']:8.3f} {r['icc_rmsf_d5']:8.3f} {d3:+7.3f}")

out = []
if len(paired) >= 6:
    for tag, win in (("B", "d3"), ("B", "d5"), ("C", "d3")):
        a = np.array([r[f"icc_{win}_{tag}"] for r in paired], float)
        b = np.array([r["icc_rmsf_d3" if win == "d3" else "icc_rmsf_d5"] for r in paired], float)
        ok = ~np.isnan(a) & ~np.isnan(b)
        a, b = a[ok], b[ok]
        if len(a) < 6:
            continue
        d = a - b
        try:
            p = float(wilcoxon(a, b).pvalue)
        except ValueError:
            p = np.nan
        boots = np.array([np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(B)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append({"definition": tag, "window": "320-379" if win == "d3" else "320-450",
                    "n_domains": len(a), "median_icc_occ_deriv": round(float(np.median(a)), 3),
                    "median_icc_rmsf_deriv": round(float(np.median(b)), 3),
                    "median_delta": round(float(np.median(d)), 3),
                    "boot_ci_lo": round(float(lo), 3), "boot_ci_hi": round(float(hi), 3),
                    "wilcoxon_p": round(p, 4),
                    "n_positive": int((d > 0).sum())})
        print(f"\n[{tag}, {out[-1]['window']} K] n={len(a)}  median ICC(occ')={np.median(a):.3f}  "
              f"median ICC(RMSF')={np.median(b):.3f}  dICC={np.median(d):+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]  Wilcoxon p={p:.4f}  ({int((d>0).sum())}/{len(d)} positive)")

    with open("results/dssp_paired_icc.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)

    # frozen decision rule (primary = definition B, 320-379 K)
    prim = [o for o in out if o["definition"] == "B" and o["window"] == "320-379"][0]
    if abs(prim["median_delta"]) < 0.10 or prim["boot_ci_lo"] <= 0 <= prim["boot_ci_hi"]:
        verdict = "天然态温区同样存在导数信度断崖（不是 RMSF 专属）"
    elif prim["median_delta"] >= 0.15 and prim["wilcoxon_p"] < 0.05:
        verdict = "有界观测量在天然态温区显著更稳健"
    else:
        verdict = "证据不足以区分"
    print(f"\n冻结判据裁决：{verdict}")
    print("wrote results/dssp_paired_icc.tsv")
