#!/usr/bin/env python3
"""DSSP reference-state correction (post-hoc audit of code/76).

code/76 defined each residue's native secondary-structure state as the modal state
in the 320 K trajectory of replicate 0.  That reference is derived from one of the
five replicates whose agreement is then measured by ICC.  Because the reference is
the mode of replicate 0, replicate 0 is guaranteed to agree with it at least as
often as the other replicates: the design is not exchangeable, and the resulting
ICC is biased upward.

This script keeps the frozen ICC estimator, windows, and decision rule of
the frozen DSSP analysis plan unchanged, and replaces ONLY the reference-state definition
with definitions that treat the five replicates symmetrically:

  old    : modal state over all frames of ss_320_0 (code/76; biased)
  f0_5   : majority vote of frame 0 of the 320 K trajectory across the 5 replicates
  f0_25  : majority vote of frame 0 across all 25 trajectories (5 temperatures x 5 reps)

Frame 0 is a snapshot of the simulated starting structure.  Each replicate
contributes exactly one frame, so no replicate is privileged.  Ties are broken
lexicographically (numpy.unique order, ' ' < 'A' < 'B' < ...); a structure-
preferring priority (H > E > B > G > I > T > S > ' ') is reported as a sensitivity.

Definitions:
  B = all residues
  C = residues whose reference state is H or E (frozen sensitivity definition)

Outputs:
  results/dssp_reference_fixed.tsv    per-domain old / f0_5 / f0_25 ICCs and deltas
  results/dssp_reference_paired.tsv   paired DeltaICC summaries, including vs old
  results/dssp_replicate_bias.tsv     per-replicate native-state occupancy by reference
"""
import csv
import glob
import os

import numpy as np
from scipy.stats import wilcoxon

rng = np.random.default_rng(20261126)
T3 = np.array([320.0, 348.0, 379.0])
T3c = T3 - T3.mean()
T5 = np.array([320.0, 348.0, 379.0, 413.0, 450.0])
T5c = T5 - T5.mean()
B_BOOT = 2000
PRIORITY = "HEBGITS "


def icc(M):
    """Unclipped one-way random-effects ICC with k rows (replicates)."""
    k, n = M.shape
    if n < 3 or k < 2:
        return np.nan
    msb = k * ((M.mean(0) - M.mean()) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(0)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / msb if msb > 0 else np.nan


def slopes(M, Tc):
    """Per-replicate OLS slope of each residue's occupancy/RMSF against T."""
    return np.stack([(Tc[:, None] * (M[:, i, :] - M[:, i, :].mean(0))).sum(0) / (Tc ** 2).sum()
                     for i in range(M.shape[1])], 0)


def mode_lex(votes):
    """Most frequent state; ties broken by numpy.unique order (lexicographic)."""
    u, c = np.unique(votes, return_counts=True)
    return u[np.argmax(c)]


def mode_priority(votes):
    """Most frequent state; ties broken H > E > B > G > I > T > S > ' '."""
    u, c = np.unique(votes, return_counts=True)
    best = c.max()
    cand = list(u[c == best])
    cand.sort(key=lambda s: PRIORITY.index(s) if s in PRIORITY else 99)
    return cand[0]


def reference(z, reps, kind, tie="lex"):
    """Return (per-residue reference array, number of tied residues)."""
    fn = mode_priority if tie == "priority" else mode_lex
    nres = z["ss_320_0"].shape[1]
    if kind == "old":
        return np.array([fn(z["ss_320_0"][:, i]) for i in range(nres)]), 0
    if kind == "f0_5":
        mat = np.stack([z[f"ss_320_{r}"][0] for r in reps], 0)  # (5, nres)
    elif kind == "f0_25":
        mat = np.stack([z[f"ss_{int(t)}_{r}"][0] for t in T5 for r in reps], 0)
    else:
        raise ValueError(kind)
    nat, ties = [], 0
    for i in range(nres):
        u, c = np.unique(mat[:, i], return_counts=True)
        ties += int((c == c.max()).sum() > 1)
        nat.append(fn(mat[:, i]))
    return np.array(nat), ties


def definition_metrics(z, reps, nat, keep):
    """ICC(occupancy@320), ICC(dOCC/dT) for the 3- and 5-point windows."""
    o3 = np.stack([np.stack([(z[f"ss_{int(t)}_{r}"] == nat[None, :]).mean(0) for r in reps], 0)
                   for t in T3], 0)[:, :, keep]
    o5 = np.stack([np.stack([(z[f"ss_{int(t)}_{r}"] == nat[None, :]).mean(0) for r in reps], 0)
                   for t in T5], 0)[:, :, keep]
    return {
        "icc_occ320": icc(o3[0]),
        "icc_d3": icc(slopes(o3, T3c)),
        "icc_d5": icc(slopes(o5, T5c)),
        "occ320_by_rep": o3[0].mean(1),  # mean over kept residues, one value per replicate
    }


def summarize(d, rmsf_d3, rmsf_d5, window):
    """Paired DeltaICC = ICC(occ derivative) - ICC(RMSF derivative)."""
    a = np.array(d[f"icc_{window}"], float)
    b = np.array(rmsf_d3 if window == "d3" else rmsf_d5, float)
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[ok], b[ok]
    if len(a) < 6:
        return None
    delta = a - b
    try:
        p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        p = np.nan
    boots = np.array([np.median(delta[rng.integers(0, len(delta), len(delta))])
                      for _ in range(B_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_domains": len(a),
        "median_icc_occ_deriv": float(np.median(a)),
        "median_icc_rmsf_deriv": float(np.median(b)),
        "median_delta": float(np.median(delta)),
        "boot_ci_lo": float(lo),
        "boot_ci_hi": float(hi),
        "wilcoxon_p": p,
        "n_positive": int((delta > 0).sum()),
        "_delta_vector": delta,
    }


def main():
    files = sorted(glob.glob("data/processed/dssp/*.npz"))
    rows = []
    paired_sets = {}
    bias = {k: [] for k in ("old", "f0_5", "f0_25")}
    tie_counts = {k: 0 for k in ("f0_5", "f0_25")}
    n_res_total = 0

    for f in files:
        dom = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        reps = sorted({k.split("_")[2] for k in z.files
                       if k.startswith("ss_") and len(k.split("_")) == 3})
        if len(reps) < 2:
            continue
        nres = z["ss_320_0"].shape[1]
        n_res_total += nres
        rec = {"domain": dom, "n_res": nres}

        refs = {}
        for kind in ("old", "f0_5", "f0_25"):
            nat, ties = reference(z, reps, kind)
            refs[kind] = nat
            if kind != "old":
                rec[f"n_ties_{kind}"] = ties
                tie_counts[kind] += ties
            keep = np.ones(nres, bool) if kind == "old" else np.ones(nres, bool)
            m = definition_metrics(z, reps, nat, keep)
            rec[f"n_HEC_{kind}"] = int(((nat == "H") | (nat == "E")).sum())
            rec[f"icc_occ320_{kind}_B"] = m["icc_occ320"]
            rec[f"icc_d3_{kind}_B"] = m["icc_d3"]
            rec[f"icc_d5_{kind}_B"] = m["icc_d5"]
            bias[kind].append(m["occ320_by_rep"])
            # frozen definition C requires at least 10 H/E residues in the domain
            if rec[f"n_HEC_{kind}"] >= 10:
                fresh = definition_metrics(z, reps, nat, (nat == "H") | (nat == "E"))
                rec[f"icc_d3_{kind}_C"] = fresh["icc_d3"]
                rec[f"icc_d5_{kind}_C"] = fresh["icc_d5"]
            else:
                rec[f"icc_d3_{kind}_C"] = np.nan
                rec[f"icc_d5_{kind}_C"] = np.nan

        rec["n_ref_changed_f0_5"] = int((refs["old"] != refs["f0_5"]).sum())
        rec["n_ref_changed_f0_25"] = int((refs["old"] != refs["f0_25"]).sum())
        rec["frac_ref_changed_f0_5"] = rec["n_ref_changed_f0_5"] / nres
        rec["frac_ref_changed_f0_25"] = rec["n_ref_changed_f0_25"] / nres

        # RMSF derivatives
        rf = f"data/processed/allrmsf/{dom}.npz"
        if not os.path.exists(rf):
            continue
        y = np.load(rf)
        if not all(f"{int(t)}_{r}" in y.files for t in T3 for r in reps):
            continue
        m3 = np.stack([np.stack([y[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in T3], 0)
        m5 = np.stack([np.stack([y[f"{int(t)}_{r}"] * 10.0 for r in reps], 0) for t in T5], 0)
        rec["icc_rmsf320"] = icc(m3[0])
        rec["icc_rmsf_d3"] = icc(slopes(m3, T3c))
        rec["icc_rmsf_d5"] = icc(slopes(m5, T5c))

        for kind in ("old", "f0_5", "f0_25"):
            for tag in ("B", "C"):
                rec[f"dICC_{tag}_d3_{kind}"] = rec[f"icc_d3_{kind}_{tag}"] - rec["icc_rmsf_d3"]
                rec[f"dICC_{tag}_d5_{kind}"] = rec[f"icc_d5_{kind}_{tag}"] - rec["icc_rmsf_d5"]
        rec["delta_icc_d3_B_f0_5_vs_old"] = rec["icc_d3_f0_5_B"] - rec["icc_d3_old_B"]
        rec["delta_icc_d3_B_f0_25_vs_old"] = rec["icc_d3_f0_25_B"] - rec["icc_d3_old_B"]
        rec["delta_icc_d3_C_f0_5_vs_old"] = rec["icc_d3_f0_5_C"] - rec["icc_d3_old_C"]
        rec["delta_icc_d3_C_f0_25_vs_old"] = rec["icc_d3_f0_25_C"] - rec["icc_d3_old_C"]
        rows.append(rec)

    # per-domain table
    with open("results/dssp_reference_fixed.tsv", "w", newline="") as fh:
        keys = list(rows[0].keys())
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote results/dssp_reference_fixed.tsv  ({len(rows)} domains, {n_res_total} residues)")

    # paired summaries
    out = []
    for tag in ("B", "C"):
        for window, label in (("d3", "320-379"), ("d5", "320-450")):
            base = summarize({f"icc_{window}": [r[f"icc_{window}_old_{tag}"] for r in rows]},
                             [r["icc_rmsf_d3"] for r in rows],
                             [r["icc_rmsf_d5"] for r in rows], window)
            for kind in ("old", "f0_5", "f0_25"):
                s = summarize({f"icc_{window}": [r[f"icc_{window}_{kind}_{tag}"] for r in rows]},
                              [r["icc_rmsf_d3"] for r in rows],
                              [r["icc_rmsf_d5"] for r in rows], window)
                if s is None:
                    continue
                rec = {"definition": tag, "window": label, "reference": kind}
                rec.update({k: v for k, v in s.items() if not k.startswith("_")})
                if base is not None:
                    rec["median_delta_minus_old"] = s["median_delta"] - base["median_delta"]
                out.append(rec)

    with open("results/dssp_reference_paired.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(out[0].keys()))
        w.writeheader()
        for r in out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote results/dssp_reference_paired.tsv")

    for tag in ("B", "C"):
        for window in ("d3", "d5"):
            print(f"\n[{tag}, {window}]")
            for kind in ("old", "f0_5", "f0_25"):
                r = [x for x in out if x["definition"] == tag and x["window"] ==
                     ("320-379" if window == "d3" else "320-450") and x["reference"] == kind]
                if not r:
                    continue
                r = r[0]
                print(f"  {kind:6s} n={r['n_domains']:3d} medianICC={r['median_icc_occ_deriv']:.3f} "
                      f"medianDelta={r['median_delta']:+.3f} "
                      f"CI[{r['boot_ci_lo']:+.3f},{r['boot_ci_hi']:+.3f}] "
                      f"p={r['wilcoxon_p']:.3g} pos={r['n_positive']}/{r['n_domains']}")

    # replicate bias in native-state occupancy at 320 K
    bias_rows = []
    for kind in ("old", "f0_5", "f0_25"):
        M = np.array(bias[kind])  # domains x replicates
        means = M.mean(0)
        row = {"reference": kind}
        for i, v in enumerate(means):
            row[f"occ_rep{i}"] = float(v)
        row["max_minus_min"] = float(means.max() - means.min())
        row["median_domain_range"] = float(np.median(M.max(1) - M.min(1)))
        bias_rows.append(row)
    with open("results/dssp_replicate_bias.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(bias_rows[0].keys()))
        w.writeheader()
        for r in bias_rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("\nwrote results/dssp_replicate_bias.tsv")
    for r in bias_rows:
        print(f"  {r['reference']:6s} occ320 by replicate: " +
              " ".join(f"{r[f'occ_rep{i}']:.3f}" for i in range(5)) +
              f"  range {r['max_minus_min']:.3f}")

    # tie-break sensitivity (structure-preferring priority)
    print("\ntie-break sensitivity (frame-0 majority, priority H>E>B>G>I>T>S>space):")
    tie_ref = {}
    for kind in ("f0_5", "f0_25"):
        vals = {"B": [], "C": []}
        for f in files:
            dom = os.path.basename(f)[:-4]
            z = np.load(f, allow_pickle=True)
            reps = sorted({k.split("_")[2] for k in z.files
                           if k.startswith("ss_") and len(k.split("_")) == 3})
            nat, _ = reference(z, reps, kind, tie="priority")
            keepB = np.ones(len(nat), bool)
            keepC = (nat == "H") | (nat == "E")
            vals["B"].append(definition_metrics(z, reps, nat, keepB)["icc_d3"])
            vals["C"].append(definition_metrics(z, reps, nat, keepC)["icc_d3"]
                             if keepC.sum() >= 10 else np.nan)
        for tag in ("B", "C"):
            a = np.array(vals[tag]); s = np.array([r["icc_rmsf_d3"] for r in rows])
            ok = ~np.isnan(a) & ~np.isnan(s)
            print(f"  {kind} {tag}: n={ok.sum()} medianICC={np.nanmedian(a):.3f} "
                  f"medianDelta={np.nanmedian(a[ok]-s[ok]):+.3f}")

    # frozen decision rule, based on the corrected primary definition
    prim = [x for x in out if x["definition"] == "B" and x["window"] == "320-379"
            and x["reference"] == "f0_5"][0]
    if abs(prim["median_delta"]) < 0.10 or prim["boot_ci_lo"] <= 0 <= prim["boot_ci_hi"]:
        verdict = "same derivative-reliability cliff (not specific to RMSF)"
    elif prim["median_delta"] >= 0.15 and prim["wilcoxon_p"] < 0.05:
        verdict = "bounded observable significantly more reliable"
    else:
        verdict = "insufficient evidence"
    print(f"\nfrozen decision rule on corrected primary (B, 320-379, f0_5): {verdict}")


if __name__ == "__main__":
    main()
