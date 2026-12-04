#!/usr/bin/env python3
"""R3: how reliable is a per-residue thermal slope, as a function of sampling?

Two orthogonal axes, both inside the mdCATH data:
  (a) number of replicates  k = 1..5  (analytic from the variance components)
  (b) temperature span / number of temperatures used in the fit

Reliability is ICC = s2_between / (s2_between + s2_within / k) on the per-residue slopes,
where s2_between and s2_within come from a one-way ANOVA of replicate slopes within a domain.

One caveat applies: mdCATH replicates are independent trajectories at each temperature,
so replicate r at 320 K and replicate r at 348 K are NOT a physical pair. Averaging k slopes
is nonetheless the same estimator as fitting the mean of k replicates (linearity), so the
variance decomposition stays valid; we never interpret replicate-wise pairing physically.
"""
import glob, os
import numpy as np

TEMPS3 = np.array([320., 348., 379.])
ALL = np.array([320., 348., 379., 413., 450.])


def slope_matrix(mat, temps, available=None):
    """mat: (n_temp_available, rep, res) in Angstrom -> (rep, res) slopes over `temps`."""
    if available is None:                      # 3-temperature files: rows are 320/348/379
        idx = [int(t) for t in temps]
        idx = [0, 1, 2][:len(temps)] if max(idx) > 2 else idx
    else:
        idx = [int(np.where(available == t)[0][0]) for t in temps]
    sub = mat[idx]                      # (nT, rep, res)
    Tc = np.array(temps, float) - np.mean(temps)
    return (Tc[:, None, None] * (sub - sub.mean(0))).sum(0) / (Tc ** 2).sum()


def variance_components(slopes):
    """One-way ANOVA over residues for k replicates -> (s2_between, s2_within)."""
    k, n = slopes.shape
    if k < 2 or n < 5:
        return np.nan, np.nan
    msb = k * ((slopes.mean(0) - slopes.mean()) ** 2).sum() / (n - 1)
    msw = ((slopes - slopes.mean(0)) ** 2).sum() / (n * (k - 1))
    s2b = max((msb - msw) / k, 0.0)
    return s2b, msw


def icc(s2b, s2w, k):
    scalar = np.isscalar(s2b)
    s2b = np.atleast_1d(np.asarray(s2b, float)); s2w = np.atleast_1d(np.asarray(s2w, float))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s2b / (s2b + s2w / k)
    out[(s2b + s2w) <= 0] = np.nan
    return float(out[0]) if scalar else out


def load(npz):
    z = np.load(npz)
    temps = sorted({int(k.split("_")[0]) for k in z.files})
    reps = sorted({k.split("_")[1] for k in z.files if k.startswith(f"{temps[0]}_")})
    mat = np.stack([np.stack([z[f"{t}_{r}"] * 10.0 for r in reps], 0) for t in temps], 0)
    return np.array(temps, float), mat


def main():
    out_rows = []
    files3 = sorted(glob.glob("data/processed/domains/*.npz"))
    print(f"domains with the 3-temperature files: {len(files3)}")

    # (a) replicates axis, 3-temperature slope
    rows = []
    for f in files3:
        temps, mat = load(f)
        if len(temps) < 3:
            continue
        s = slope_matrix(mat, [320, 348, 379])
        s2b, s2w = variance_components(s)
        if s2b != s2b:
            continue
        rows.append((os.path.basename(f)[:-4], s2b, s2w))
    s2b = np.array([r[1] for r in rows]); s2w = np.array([r[2] for r in rows])
    print(f"\n(a) replicates axis (3 temperatures), {len(rows)} domains")
    print(f"{'k':>3} {'ICC median':>11} {'IQR':>18} {'frac>=0.8':>10}")
    for k in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 26, 30):
        v = icc(s2b, s2w, k)
        v = v[~np.isnan(v)]
        out_rows.append(("replicates", k, len(v), float(np.median(v)),
                         float(np.percentile(v, 25)), float(np.percentile(v, 75)),
                         float(np.mean(v >= 0.8))))
        print(f"{k:>3} {np.median(v):>11.3f} {np.percentile(v,25):>8.3f}..{np.percentile(v,75):<8.3f} "
              f"{np.mean(v >= 0.8):>10.2f}")

    # Spearman-Brown: rho is the single-measurement ICC (k = 1); k needed for ICC >= 0.8
    rho = np.clip(s2b / (s2b + s2w), 1e-6, 0.999999)
    k_need = 4 * (1 - rho) / rho          # solves k*rho/(1+(k-1)rho) = 0.8
    print(f"\nSpearman-Brown: rho (single-measurement ICC) median {np.median(rho):.3f} "
          f"IQR {np.percentile(rho,25):.3f}..{np.percentile(rho,75):.3f}")
    print(f"  replicates needed for ICC>=0.8: median {np.median(k_need):.1f}, "
          f"IQR {np.percentile(k_need,25):.1f}..{np.percentile(k_need,75):.1f}")

    # (b) temperature-span axis, all 5 replicates
    files5 = sorted(glob.glob("data/processed/domains5/*.npz"))
    print(f"\ndomains with the 5-temperature files: {len(files5)}")
    if files5:
        spans = [("320-348", [320, 348]), ("320-379", [320, 348, 379]),
                 ("320-413", [320, 348, 379, 413]), ("320-450", [320, 348, 379, 413, 450])]
        res = {name: [] for name, _ in spans}
        for f in files5:
            temps, mat = load(f)
            if len(temps) < 5:
                continue
            for name, ts in spans:
                s = slope_matrix(mat, ts, available=temps)
                s2b, s2w = variance_components(s)
                if s2b == s2b:
                    res[name].append(icc(s2b, s2w, 5))
        print(f"{'span':>9} {'ICC median':>11} {'IQR':>18} {'frac>=0.8':>10}")
        for name, _ in spans:
            v = np.array([x for x in res[name] if x == x])
            if len(v):
                out_rows.append(("span", name, len(v), float(np.median(v)),
                                 float(np.percentile(v, 25)), float(np.percentile(v, 75)),
                                 float(np.mean(v >= 0.8))))
                print(f"{name:>9} {np.median(v):>11.3f} {np.percentile(v,25):>8.3f}..{np.percentile(v,75):<8.3f} "
                      f"{np.mean(v >= 0.8):>10.2f}")
        out_rows.append(("spearman_brown_rho", "median", len(rho), float(np.median(rho)),
                         float(np.percentile(rho, 25)), float(np.percentile(rho, 75)), float("nan")))
        out_rows.append(("replicates_for_ICC0.8", "median", len(k_need), float(np.median(k_need)),
                         float(np.percentile(k_need, 25)), float(np.percentile(k_need, 75)), float("nan")))
        with open("results/reliability_scaling.tsv", "w") as fh:
            fh.write("axis\tlevel\tn_domains\tmedian\tq25\tq75\tfrac_ge_0.8\n")
            for row in out_rows:
                fh.write("\t".join(str(x) for x in row) + "\n")
        print("wrote results/reliability_scaling.tsv")


if __name__ == "__main__":
    main()
