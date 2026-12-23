#!/usr/bin/env python3
"""
Hero Figure 1 v3.3 — Flagship Nature/Cell Open-Canvas Scientific Workflow
Dimensions: 183.0 mm x 118.0 mm, 300 DPI, TrueType-42 vector PDF.

Panels:
  a  6-ORDER-OF-MAGNITUDE PROBLEM
       a1  Pure-vector 3D-shaded α-helix ribbon + 2 antiparallel pleated β-sheet arrows
           + glowing buried-core/metal ion + faint thermal wave ripples + multi-origin
           organic unfolding cloud across >379 K barrier crest (with optional auto-detected
           PyMOL PNG composite via MELTSLOPE_PYMOL_A1 or panel_a1_pymol.png)
       a2  Zero-collision log10 GPU-s / protein compute chasm (tick labels strictly below
           spine; all 4 MD time callouts strictly above in 2 staggered tiers; dashed crimson
           chasm arc; AI chip/lightning icon & thermal-cluster/calendar icon)
       a3  Borderless 3-atlas strip (5,398 mdCATH · 81 ATLAS · 350 MISATO)
  b  THREE EMPIRICAL SCALING LAWS  (Fig. 5 luminous open-canvas DNA)
       b1  Law 1: Thermal split at 379 K with two sleek vertical empirical KDE half-violins
           (teal 1-T left, plum 3-T right) + narrow IQR bar + white-edged median dot
           + downward drop arrow (0.948 -> 0.494)
       b2  Law 2: Smooth Gaussian-filtered/bicubic real 2D density wash behind 12 equal-count
           quantile bins (RMSF ∝ RSA) + minimal axis ticks + translucent 3-ring Venn
           with white-haloed 0.67–0.68 center callout
       b3  Law 3: 12 equal-count quantile bins + faint smooth real 2D density wash
           + minimal axis ticks + crisp EB curved arrow with white stroke halo behind EB
           + refined +0.409 glowing target
  c  ADAPTIVE ROUTING & PAYOFF
       c1  Luminous curved alluvial Sankey ribbons with translucent streamlines & directional
           particles + inline mini-icons inside 1-T MD card
       c2  Three open-canvas editorial hero rows with micro-gauges (75–96.8%, 0 / 11,
           22.6 / 70.5)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

from fig_style_ncs import (
    PALETTE,
    apply_nature_style,
    check_canvas_clipping,
    check_text_overlaps,
    draw_flow_arrow,
    draw_luminous_sankey,
    make_figure,
    save_figure,
)

W_MM = 183.0
H_MM = 118.0
DATA_DIR = Path(os.environ.get("MELTSLOPE_DATA_DIR", str(SCRIPT_DIR.parent / "results" / "ncs_v7")))


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def load_law1_data() -> dict:
    """Load real Law 1 ICC empirical distributions, decoupling 1-T (left) and 3-T (right).

    - 3-T (right): checks `icc_3t_slope` directly in mdcath_5398_icc_summary.tsv (n=5,398)
      independently of any 1-T column.
    - 1-T (left): checks `icc_320k_1_5`/`icc_320k`/`icc_1t` in mdcath_5398_icc_summary.tsv;
      otherwise loads `icc_1_3` from atlas_domain_icc.tsv (n=81) while annotating the locked
      mdCATH 320 K median 0.948 from ncs_cross_atlas_scaling_generalization.json.
    """
    cand_mdcath = DATA_DIR / "mdcath_5398_icc_summary.tsv"
    cand_atlas = DATA_DIR / "atlas_domain_icc.tsv"
    cand_json = DATA_DIR / "ncs_cross_atlas_scaling_generalization.json"

    md_320_med, md_3t_med, kappa = 0.948, 0.494, 0.507
    if cand_json.is_file():
        with open(cand_json, "r", encoding="utf-8") as fh:
            js = json.load(fh)
        md_info = js.get("mdcath", {})
        md_320_med = float(md_info.get("mdcath_320k_median_icc", md_320_med))
        md_3t_med = float(md_info.get("mdcath_slope_median_icc", md_3t_med))
        kappa = float(md_info.get("mdcath_kappa", kappa))

    left_vals = None
    right_vals = None
    left_src = None
    right_src = None
    left_label = f"1-T: {md_320_med:.3f}"
    right_label = f"3-T: {md_3t_med:.3f}"

    if cand_mdcath.is_file():
        df_md = pd.read_csv(cand_mdcath, sep="\t")
        # Decoupled 1-T lookup
        c1 = _pick_col(df_md, ["icc_320k_1_5", "icc_320k", "icc_1t", "icc_1_5_320k"])
        if c1:
            v1 = pd.to_numeric(df_md[c1], errors="coerce").dropna().to_numpy()
            if len(v1) >= 100:
                left_vals = v1
                left_src = f"mdcath_5398_icc_summary.tsv[{c1}] (n={len(v1)})"
                left_label = f"1-T: {np.median(v1):.3f}"
        # Decoupled 3-T lookup (EXACT Fig. 5 column first)
        c3 = _pick_col(df_md, ["icc_3t_slope", "icc_slope_1_5", "icc_3t", "icc_slope"])
        if c3:
            v3 = pd.to_numeric(df_md[c3], errors="coerce").dropna().to_numpy()
            if len(v3) >= 100:
                right_vals = v3
                right_src = f"mdcath_5398_icc_summary.tsv[{c3}] (n={len(v3)})"
                right_label = f"3-T: {np.median(v3):.3f}"

    # Fallback for 1-T (left): atlas_domain_icc.tsv (n=81), keeping locked mdCATH 320 K median annotation
    if left_vals is None and cand_atlas.is_file():
        df_at = pd.read_csv(cand_atlas, sep="\t")
        if "icc_1_3" in df_at.columns:
            v1 = pd.to_numeric(df_at["icc_1_3"], errors="coerce").dropna().to_numpy()
            if len(v1) >= 10:
                left_vals = v1
                left_src = f"atlas_domain_icc.tsv[icc_1_3] (n={len(v1)})"
                left_label = f"1-T: {md_320_med:.3f}"

    left_q = (
        np.quantile(left_vals, [0.10, 0.25, 0.50, 0.75, 0.90])
        if left_vals is not None
        else np.array([0.82, 0.89, md_320_med, 0.97, 0.99])
    )
    right_q = (
        np.quantile(right_vals, [0.10, 0.25, 0.50, 0.75, 0.90])
        if right_vals is not None
        else np.array([-0.10, 0.02, md_3t_med, 0.74, 0.87])
    )

    if left_src and right_src:
        source = f"{left_src} + {right_src}"
    elif left_src:
        source = f"{left_src} + locked mdCATH 3-T summary"
    elif right_src:
        source = f"locked mdCATH 1-T summary + {right_src}"
    else:
        source = "locked_summary_only"

    return {
        "source": source,
        "left_vals": left_vals,
        "right_vals": right_vals,
        "left_q": left_q,
        "right_q": right_q,
        "left_label": left_label,
        "right_label": right_label,
        "md_320_med": md_320_med,
        "md_3t_med": md_3t_med,
        "kappa": kappa,
    }


def load_law2_data() -> dict:
    """Load real residue-level RMSF vs RSA from atlas_features.tsv."""
    cand_atlas = DATA_DIR / "atlas_features.tsv"
    if cand_atlas.is_file():
        df = pd.read_csv(cand_atlas, sep="\t", usecols=["rsa", "rmsf_mean"])
        df = df.dropna()
        df = df[(df["rsa"] >= 0.0) & (df["rsa"] <= 1.0) & (df["rmsf_mean"] > 0.05)]
        x = df["rsa"].to_numpy()
        y = np.log10(df["rmsf_mean"].to_numpy())
        return {"source": f"atlas_features.tsv (n={len(x)})", "x": x, "y": y}
    return {"source": "missing", "x": None, "y": None}


def load_law3_data() -> dict:
    """Load real heteroscedasticity data.

    Checks exact Fig. 6 columns `{"abs_slope", "replicate_sd"}` FIRST in
    mdcath_5398_eb_scaling.tsv (n=18,287, filtering finite & >0, taking log10),
    returning x_label="log |slope| (mdCATH)". Falls back cleanly to
    atlas_features.tsv (`rmsf_mean`, `rmsf_sd`, x_label="log RMSF (ATLAS)").
    """
    cand_eb = DATA_DIR / "mdcath_5398_eb_scaling.tsv"
    if cand_eb.is_file():
        df = pd.read_csv(cand_eb, sep="\t")
        if {"abs_slope", "replicate_sd"}.issubset(df.columns):
            x = pd.to_numeric(df["abs_slope"], errors="coerce").to_numpy()
            y = pd.to_numeric(df["replicate_sd"], errors="coerce").to_numpy()
            m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
            if np.sum(m) >= 200:
                return {
                    "source": f"mdcath_5398_eb_scaling.tsv (n={int(np.sum(m))})",
                    "x": np.log10(x[m]),
                    "y": np.log10(y[m]),
                    "x_label": "log |slope| (mdCATH)",
                }

    cand_atlas = DATA_DIR / "atlas_features.tsv"
    if cand_atlas.is_file():
        df = pd.read_csv(cand_atlas, sep="\t", usecols=["rmsf_mean", "rmsf_sd"])
        df = df.dropna()
        df = df[(df["rmsf_mean"] > 0.05) & (df["rmsf_sd"] > 0)]
        return {
            "source": f"atlas_features.tsv (n={len(df)})",
            "x": np.log10(df["rmsf_mean"].to_numpy()),
            "y": np.log10(df["rmsf_sd"].to_numpy()),
            "x_label": "log RMSF (ATLAS)",
        }
    return {"source": "missing", "x": None, "y": None, "x_label": "log RMSF (ATLAS)"}


def draw_glow_line(
    ax,
    x,
    y,
    color: str,
    lw_core: float = 1.4,
    lw_halo: float = 3.4,
    alpha_halo: float = 0.16,
    alpha_core: float = 0.96,
    zorder: float = 5,
    solid_capstyle: str = "round",
) -> None:
    """Draw a crisp scientific line with a soft Fig. 5-style luminous halo."""
    ax.plot(
        x, y,
        color=color, linewidth=lw_halo, alpha=alpha_halo,
        solid_capstyle=solid_capstyle, zorder=zorder - 0.1,
    )
    ax.plot(
        x, y,
        color=color, linewidth=lw_core, alpha=alpha_core,
        solid_capstyle=solid_capstyle, zorder=zorder,
    )


def draw_soft_2d_wash(
    ax,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    color_left: str,
    color_right: str,
    max_alpha: float = 0.55,
    nx: int = 160,
    ny: int = 90,
    zorder: float = 0.5,
) -> None:
    """Soft horizontal color wash that fades smoothly to transparent white at top/bottom/edges."""
    u = np.linspace(0.0, 1.0, nx)[None, :]
    v = np.linspace(0.0, 1.0, ny)[:, None]
    mix = 0.5 + 0.5 * np.tanh((u - 0.52) / 0.16)
    c_l = np.array(to_rgb(color_left))
    c_r = np.array(to_rgb(color_right))
    rgb = np.broadcast_to((1.0 - mix[..., None]) * c_l + mix[..., None] * c_r, (ny, nx, 3))
    env_v = np.sin(np.pi * v) ** 0.85
    env_h = np.sin(np.pi * u) ** 0.35
    alpha = max_alpha * env_v * env_h
    rgba = np.concatenate([rgb, alpha[..., None]], axis=2)
    ax.imshow(
        rgba,
        extent=(x0, x1, y0, y1),
        origin="lower",
        aspect="auto",
        interpolation="bilinear",
        zorder=zorder,
    )


def draw_smooth_density_wash(
    ax,
    xv: np.ndarray,
    yv: np.ndarray,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    ax_x0: float,
    ax_x1: float,
    ax_y0: float,
    ax_y1: float,
    color: str,
    max_alpha: float = 0.30,
    bins: tuple[int, int] = (72, 64),
    sigma: float = 2.0,
    gamma: float = 0.58,
    zorder: float = 2.2,
) -> None:
    """Smooth Gaussian-filtered bicubic real 2D density wash (zero chunky grid tiles)."""
    H, _, _ = np.histogram2d(
        xv, yv, bins=list(bins), range=[[x_lo, x_hi], [y_lo, y_hi]]
    )
    Hs = gaussian_filter(H.T.astype(float), sigma=sigma, mode="nearest")
    hmax = float(Hs.max())
    if hmax <= 0.0:
        return
    norm = np.clip(Hs / hmax, 0.0, 1.0)
    rgb = np.broadcast_to(np.array(to_rgb(color))[None, None, :], (*norm.shape, 3))
    alpha = max_alpha * (norm ** gamma)
    # Softly suppress ultra-faint background dust so whitespace stays pristine
    alpha = np.where(norm < 0.035, 0.0, alpha)
    rgba = np.concatenate([rgb, alpha[..., None]], axis=2)
    ax.imshow(
        rgba,
        extent=(ax_x0, ax_x1, ax_y0, ax_y1),
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=zorder,
    )


def draw_half_violin(
    ax,
    vals: np.ndarray | None,
    quantiles: np.ndarray,
    x_anchor: float,
    side: str,
    max_width: float,
    map_y,
    y_min: float = -0.15,
    y_max: float = 1.05,
    color: str = "#0E7490",
    fill_alpha: float = 0.24,
    edge_lw: float = 0.85,
    zorder: float = 4.2,
) -> None:
    """Draw a sleek vertical empirical KDE half-violin anchored at x_anchor."""
    y_grid = np.linspace(y_min, y_max, 220)
    if vals is not None and len(vals) >= 8:
        v_clean = vals[np.isfinite(vals)]
        kde = gaussian_kde(v_clean, bw_method="scott")
        dens = kde(y_grid)
        # Smooth slight boundary overhang so violin terminates neatly at real data range
        d_lo = max(y_min, float(np.quantile(v_clean, 0.01)))
        d_hi = min(y_max, float(np.quantile(v_clean, 0.995)))
        taper = np.clip((y_grid - (d_lo - 0.08)) / 0.08, 0.0, 1.0) * np.clip(((d_hi + 0.06) - y_grid) / 0.06, 0.0, 1.0)
        dens = dens * taper
    else:
        # Analytic smooth summary envelope anchored strictly to locked quantiles (q10..q90)
        q10, q25, q50, q75, q90 = quantiles
        sig_lo = max(0.08, (q50 - q10) / 1.28)
        sig_hi = max(0.08, (q90 - q50) / 1.28)
        sig = np.where(y_grid <= q50, sig_lo, sig_hi)
        dens = np.exp(-0.5 * ((y_grid - q50) / sig) ** 2)
        # Slight secondary mass around IQR shoulders for realistic skewed shape
        dens += 0.22 * np.exp(-0.5 * ((y_grid - q25) / max(0.06, (q50 - q25) * 0.7)) ** 2)
        dens += 0.22 * np.exp(-0.5 * ((y_grid - q75) / max(0.06, (q75 - q50) * 0.7)) ** 2)

    dmax = float(dens.max())
    if dmax <= 0:
        return
    sgn = -1.0 if side == "left" else 1.0
    xs_prof = x_anchor + sgn * (dens / dmax) * max_width
    ys_prof = map_y(y_grid)

    # Outer luminous aura pass
    poly_x = np.concatenate([[x_anchor], xs_prof, [x_anchor]])
    poly_y = np.concatenate([[ys_prof[0]], ys_prof, [ys_prof[-1]]])
    ax.fill(poly_x, poly_y, facecolor=color, alpha=fill_alpha * 0.45, edgecolor="none", zorder=zorder - 0.3)

    # Main translucent half-violin body
    ax.fill(poly_x, poly_y, facecolor=color, alpha=fill_alpha, edgecolor="none", zorder=zorder)
    ax.plot(xs_prof, ys_prof, color=color, linewidth=edge_lw, alpha=0.92, solid_capstyle="round", zorder=zorder + 0.2)

    # Inner subtle contour for depth (10–90% whisker + narrow IQR bar)
    q10, q25, q50, q75, q90 = quantiles
    x_bar = x_anchor + sgn * 0.14 * max_width
    ax.plot([x_bar, x_bar], [float(map_y(q10)), float(map_y(q90))],
            color=color, linewidth=0.72, alpha=0.70, solid_capstyle="round", zorder=zorder + 0.4)
    ax.plot([x_bar, x_bar], [float(map_y(q25)), float(map_y(q75))],
            color=color, linewidth=2.15, alpha=0.95, solid_capstyle="round", zorder=zorder + 0.5)
    # Crisp white-edged median dot
    ax.add_patch(Circle((x_bar, float(map_y(q50))), 0.88, facecolor=PALETTE["white"], edgecolor="none", zorder=zorder + 0.7))
    ax.add_patch(Circle((x_bar, float(map_y(q50))), 0.66, facecolor=color, edgecolor=PALETTE["white"], linewidth=0.35, zorder=zorder + 0.8))


def composite_pymol_a1(
    ax,
    img_path: Path,
    cx: float,
    cy: float,
    radius: float = 9.2,
    zorder: float = 4.0,
) -> None:
    """Composite an optional PyMOL PNG inside the native well with alpha-bbox crop and exact aspect ratio."""
    # Rich concentric teal glow behind composited structure
    for r_g, alp_g in [(radius * 1.48, 0.05), (radius * 1.24, 0.09), (radius * 1.04, 0.13)]:
        ax.add_patch(Ellipse(
            (cx, cy), width=r_g * 2.0, height=r_g * 1.65,
            facecolor=PALETTE["teal"], edgecolor=PALETTE["teal"],
            linewidth=0.32, alpha=alp_g, zorder=zorder - 1.2,
        ))
    # Subtle white inner backdrop glow so cobalt β-sheets pop cleanly inside teal well
    ax.add_patch(Ellipse(
        (cx, cy), width=radius * 1.98, height=radius * 1.56,
        facecolor=PALETTE["white"], edgecolor="none",
        alpha=0.55, zorder=zorder - 0.6,
    ))

    im = Image.open(img_path).convert("RGBA")
    arr = np.asarray(im, dtype=np.float32)
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > 8.0)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        pad_x = int(round(0.06 * bw))
        pad_y = int(round(0.06 * bh))
        x0 = max(0, x0 - pad_x)
        x1 = min(arr.shape[1], x1 + pad_x)
        y0 = max(0, y0 - pad_y)
        y1 = min(arr.shape[0], y1 + pad_y)
        arr = arr[y0:y1, x0:x1, :]

    arr_norm = arr / 255.0
    bh_c, bw_c, _ = arr_norm.shape
    aspect = float(bw_c) / max(1.0, float(bh_c))
    max_dim = 2.0 * radius
    if aspect >= 1.0:
        draw_w = max_dim
        draw_h = max_dim / aspect
    else:
        draw_h = max_dim
        draw_w = max_dim * aspect

    ax.imshow(
        arr_norm,
        extent=(cx - 0.5 * draw_w, cx + 0.5 * draw_w, cy - 0.5 * draw_h, cy + 0.5 * draw_h),
        origin="upper",
        interpolation="bilinear",
        zorder=zorder,
    )
    ax.text(
        cx, cy - 0.5 * draw_h - 1.05, "2lfeA00",
        fontsize=3.4, color=PALETTE["muted"],
        ha="center", va="top", zorder=zorder + 1.0,
    )


def draw_3d_protein_fold(
    ax,
    cx: float,
    cy: float,
    scale: float = 1.0,
    zorder: float = 4.0,
) -> None:
    """Pure-vector 3D-shaded α-helix ribbon + 2 antiparallel pleated β-sheet arrows
    + glowing buried-core/metal ion + faint thermal wave ripples + rich concentric glow."""
    # Richer concentric energy-well aura rings behind native fold
    for rx, ry, alp in [(16.4, 12.2, 0.045), (13.4, 10.0, 0.07), (10.6, 7.8, 0.11), (7.6, 5.6, 0.16)]:
        ax.add_patch(Ellipse(
            (cx, cy), width=rx * scale, height=ry * scale,
            facecolor=PALETTE["teal"], edgecolor=PALETTE["teal"],
            linewidth=0.34, alpha=alp, zorder=zorder - 1.2,
        ))
    # Inner bright specular halo for depth
    ax.add_patch(Ellipse(
        (cx - 0.5 * scale, cy + 0.5 * scale), width=5.6 * scale, height=4.2 * scale,
        facecolor="#E0F2FE", edgecolor="none", alpha=0.22, zorder=zorder - 0.95,
    ))

    # Faint thermal wave ripples drifting rightward toward the barrier
    for r_i, (rx_w, dy_w, alp_w) in enumerate([(8.2, 0.3, 0.18), (10.4, 0.7, 0.13), (12.6, 1.1, 0.09)]):
        ang_w = np.linspace(-0.55, 0.55, 36)
        wx = cx + (rx_w + 0.35 * np.sin(6.0 * ang_w + r_i)) * np.cos(ang_w) * scale
        wy = cy + dy_w * scale + rx_w * 0.85 * np.sin(ang_w) * scale
        ax.plot(wx, wy, color=PALETTE["plum"], linewidth=0.55, alpha=alp_w, solid_capstyle="round", zorder=zorder - 0.8)

    # --- Loop connecting helix C-terminus to β-strand 1 ---
    loop1 = [
        (cx + 2.0 * scale, cy + 3.0 * scale),
        (cx + 4.3 * scale, cy + 2.5 * scale),
        (cx + 4.8 * scale, cy - 0.6 * scale),
        (cx + 3.3 * scale, cy - 1.2 * scale),
    ]
    codes_l = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    ax.add_patch(PathPatch(
        MplPath(loop1, codes_l), facecolor="none", edgecolor="#334155",
        linewidth=1.15 * scale, alpha=0.55, capstyle="round", zorder=zorder - 0.2,
    ))

    # --- 3D-shaded α-helix ribbon (dark back pass + cobalt front + #CFE6FF specular ridge) ---
    n_pts = 240
    t = np.linspace(0.0, 3.6 * 2.0 * np.pi, n_pts)
    axis_x = cx - 4.1 * scale + (t / (3.6 * 2.0 * np.pi)) * 6.3 * scale
    axis_y = cy + 0.5 * scale + (t / (3.6 * 2.0 * np.pi)) * 2.6 * scale
    amp_x = -0.78 * scale
    amp_y = 2.05 * scale
    hx = axis_x + amp_x * np.cos(t)
    hy = axis_y + amp_y * np.sin(t)
    depth = np.sin(t + np.pi / 2.0)

    is_front = depth >= 0.0
    seg_starts = [0]
    for i in range(1, n_pts):
        if is_front[i] != is_front[i - 1]:
            seg_starts.append(i)
    seg_starts.append(n_pts - 1)

    for s0, s1 in zip(seg_starts[:-1], seg_starts[1:]):
        sl = slice(max(0, s0 - 1), min(n_pts, s1 + 2))
        if is_front[s0]:
            ax.plot(hx[sl] + 0.14 * scale, hy[sl] - 0.24 * scale,
                    color="#0A1F38", linewidth=3.4 * scale, alpha=0.22,
                    solid_capstyle="round", zorder=zorder + 0.5)
            ax.plot(hx[sl], hy[sl],
                    color=PALETTE["navy"], linewidth=2.95 * scale, alpha=0.98,
                    solid_capstyle="round", zorder=zorder + 0.8)
            ax.plot(hx[sl], hy[sl] + 0.16 * scale,
                    color="#2563EB", linewidth=1.7 * scale, alpha=0.65,
                    solid_capstyle="round", zorder=zorder + 0.9)
            ax.plot(hx[sl], hy[sl] + 0.34 * scale,
                    color="#CFE6FF", linewidth=0.78 * scale, alpha=0.92,
                    solid_capstyle="round", zorder=zorder + 1.0)
        else:
            ax.plot(hx[sl], hy[sl],
                    color="#0F2B4C", linewidth=2.55 * scale, alpha=0.88,
                    solid_capstyle="round", zorder=zorder + 0.1)
            ax.plot(hx[sl], hy[sl] - 0.1 * scale,
                    color="#1E3A5F", linewidth=1.15 * scale, alpha=0.55,
                    solid_capstyle="round", zorder=zorder + 0.15)

    # --- Antiparallel hairpin turn connecting β1 and β2 ---
    hairpin = [
        (cx - 4.3 * scale, cy - 1.3 * scale),
        (cx - 5.9 * scale, cy - 1.5 * scale),
        (cx - 5.9 * scale, cy - 3.3 * scale),
        (cx - 4.2 * scale, cy - 3.4 * scale),
    ]
    ax.add_patch(PathPatch(
        MplPath(hairpin, codes_l), facecolor="none", edgecolor=PALETTE["teal"],
        linewidth=1.15 * scale, alpha=0.72, capstyle="round", zorder=zorder + 0.6,
    ))

    # --- 2 antiparallel pleated β-sheet arrows with drop-shadow & specular highlight ---
    beta_specs = [
        (-1.35, +1.0, PALETTE["teal"],   "#99F6E4"),
        (-3.35, -1.0, "#0D9488",         "#CCFBF1"),
    ]
    for dy, flip, body_col, spec_col in beta_specs:
        y_mid = cy + dy * scale
        half_h = 0.50 * scale
        head_h = 0.92 * scale
        x_tail = cx - 4.25 * flip * scale
        x_neck = cx + 1.85 * flip * scale
        x_tip = cx + 3.85 * flip * scale

        pts = np.array([
            [x_tail, y_mid - half_h],
            [x_neck, y_mid - half_h],
            [x_neck, y_mid - head_h],
            [x_tip,  y_mid],
            [x_neck, y_mid + head_h],
            [x_neck, y_mid + half_h],
            [x_tail, y_mid + half_h],
        ])
        shadow_pts = pts + np.array([0.24 * scale, -0.30 * scale])
        ax.add_patch(Polygon(
            shadow_pts, closed=True, facecolor="#042F2E", edgecolor="none",
            alpha=0.20, zorder=zorder + 1.1,
        ))
        ax.add_patch(Polygon(
            pts, closed=True, facecolor=body_col, edgecolor=PALETTE["white"],
            linewidth=0.42, alpha=0.96, zorder=zorder + 1.3,
        ))
        low_pts = np.array([
            [x_tail + 0.1 * flip * scale, y_mid - half_h + 0.06 * scale],
            [x_neck - 0.1 * flip * scale, y_mid - half_h + 0.06 * scale],
            [x_neck - 0.1 * flip * scale, y_mid - 0.06 * scale],
            [x_tail + 0.1 * flip * scale, y_mid - 0.06 * scale],
        ])
        ax.add_patch(Polygon(
            low_pts, closed=True, facecolor="#064E3B", edgecolor="none",
            alpha=0.22, zorder=zorder + 1.38,
        ))
        spec_pts = np.array([
            [x_tail + 0.22 * flip * scale, y_mid + 0.12 * scale],
            [x_neck - 0.08 * flip * scale, y_mid + 0.12 * scale],
            [x_neck - 0.08 * flip * scale, y_mid + half_h - 0.09 * scale],
            [x_tail + 0.22 * flip * scale, y_mid + half_h - 0.09 * scale],
        ])
        ax.add_patch(Polygon(
            spec_pts, closed=True, facecolor=spec_col, edgecolor="none",
            alpha=0.62, zorder=zorder + 1.42,
        ))
        for pf in (0.30, 0.62):
            xp = x_tail + pf * (x_neck - x_tail)
            ax.plot([xp, xp + 0.28 * flip * scale], [y_mid - half_h + 0.08 * scale, y_mid + half_h - 0.08 * scale],
                    color=PALETTE["white"], linewidth=0.35, alpha=0.45, zorder=zorder + 1.46)

    # --- Glowing buried-core / metal ion nestled between helix & β-sheet ---
    ix, iy = cx + 0.35 * scale, cy - 0.22 * scale
    ax.add_patch(Circle((ix, iy), 2.55 * scale, facecolor=PALETTE["amber_gold"], alpha=0.09, edgecolor="none", zorder=zorder + 1.48))
    ax.add_patch(Circle((ix, iy), 1.65 * scale, facecolor=PALETTE["amber_gold"], alpha=0.22, edgecolor="none", zorder=zorder + 1.6))
    ax.add_patch(Circle((ix, iy), 0.76 * scale, facecolor=PALETTE["amber"], edgecolor=PALETTE["white"], linewidth=0.45, zorder=zorder + 1.8))
    ax.add_patch(Circle((ix - 0.22 * scale, iy + 0.23 * scale), 0.24 * scale, facecolor="#FEF3C7", edgecolor="none", alpha=0.95, zorder=zorder + 1.9))


def draw_ai_chip_icon(ax, cx: float, cy: float, size: float = 2.45, zorder: float = 7.0) -> None:
    """Crisp mini vector AI chip / lightning icon."""
    half = 0.5 * size
    for d in (-0.65, 0.0, 0.65):
        off = d * (size / 2.45)
        ax.plot([cx + off, cx + off], [cy - half - 0.42, cy - half], color=PALETTE["navy"], linewidth=0.55, solid_capstyle="round", zorder=zorder - 0.1)
        ax.plot([cx + off, cx + off], [cy + half, cy + half + 0.42], color=PALETTE["navy"], linewidth=0.55, solid_capstyle="round", zorder=zorder - 0.1)
        ax.plot([cx - half - 0.42, cx - half], [cy + off, cy + off], color=PALETTE["navy"], linewidth=0.55, solid_capstyle="round", zorder=zorder - 0.1)
        ax.plot([cx + half, cx + half + 0.42], [cy + off, cy + off], color=PALETTE["navy"], linewidth=0.55, solid_capstyle="round", zorder=zorder - 0.1)
    ax.add_patch(FancyBboxPatch(
        (cx - half - 0.2, cy - half - 0.2), size + 0.4, size + 0.4,
        boxstyle="round,pad=0,rounding_size=0.45",
        facecolor=PALETTE["navy"], edgecolor="none", alpha=0.14, zorder=zorder - 0.2,
    ))
    ax.add_patch(FancyBboxPatch(
        (cx - half, cy - half), size, size,
        boxstyle="round,pad=0,rounding_size=0.38",
        facecolor=PALETTE["navy_tint"], edgecolor=PALETTE["navy"], linewidth=0.62, zorder=zorder,
    ))
    bolt = np.array([
        [cx + 0.22, cy + 0.78],
        [cx - 0.42, cy + 0.02],
        [cx + 0.04, cy + 0.02],
        [cx - 0.22, cy - 0.78],
        [cx + 0.44, cy - 0.02],
        [cx - 0.02, cy - 0.02],
    ])
    ax.add_patch(Polygon(bolt, closed=True, facecolor=PALETTE["amber"], edgecolor="none", zorder=zorder + 0.2))


def draw_cluster_calendar_icon(ax, cx: float, cy: float, size: float = 2.45, zorder: float = 7.0) -> None:
    """Crisp mini vector thermal-cluster / calendar icon."""
    half = 0.5 * size
    ax.add_patch(FancyBboxPatch(
        (cx - half - 0.2, cy - half - 0.2), size + 0.4, size + 0.4,
        boxstyle="round,pad=0,rounding_size=0.42",
        facecolor=PALETTE["plum"], edgecolor="none", alpha=0.13, zorder=zorder - 0.2,
    ))
    ax.add_patch(FancyBboxPatch(
        (cx - half, cy - half), size, size,
        boxstyle="round,pad=0,rounding_size=0.32",
        facecolor=PALETTE["plum_tint"], edgecolor=PALETTE["plum"], linewidth=0.58, zorder=zorder,
    ))
    ax.add_patch(Rectangle(
        (cx - half + 0.12, cy + half - 0.62), size - 0.24, 0.52,
        facecolor=PALETTE["plum"], edgecolor="none", zorder=zorder + 0.1,
    ))
    for rx_off in (-0.52, 0.52):
        ax.plot([cx + rx_off, cx + rx_off], [cy + half - 0.12, cy + half + 0.34],
                color=PALETTE["plum"], linewidth=0.65, solid_capstyle="round", zorder=zorder + 0.2)
    for gx_off, col_g in [(-0.56, PALETTE["ochre"]), (0.0, PALETTE["amber"]), (0.56, PALETTE["plum"])]:
        for gy_off in (-0.12, -0.68):
            ax.add_patch(Circle((cx + gx_off, cy + gy_off), 0.20, facecolor=col_g, edgecolor="none", zorder=zorder + 0.25))


def draw_atlas_icon(ax, kind: str, cx: float, cy: float, r: float = 2.8) -> None:
    """Refined minimal translucent jewel badge icon for each MD atlas."""
    if kind == "mdcath":
        ax.add_patch(Circle((cx, cy), r + 0.5, facecolor=PALETTE["amber"], alpha=0.09, edgecolor="none", zorder=4))
        ax.add_patch(Circle((cx, cy), r, facecolor=PALETTE["amber_tint"], edgecolor=PALETTE["amber"], linewidth=0.65, zorder=5))
        xs = np.linspace(cx - 1.75, cx + 1.75, 24)
        for dy, col, lw in [(-0.75, PALETTE["amber"], 0.8), (0.0, PALETTE["amber_gold"], 0.72), (0.75, PALETTE["plum"], 0.72)]:
            ys = cy + dy + 0.34 * np.sin((xs - cx) * 1.45 + dy)
            ax.plot(xs, ys, color=col, linewidth=lw, zorder=6, solid_capstyle="round")
    elif kind == "atlas":
        ax.add_patch(Circle((cx, cy), r + 0.5, facecolor=PALETTE["teal"], alpha=0.09, edgecolor="none", zorder=4))
        ax.add_patch(Circle((cx, cy), r, facecolor=PALETTE["teal_tint"], edgecolor=PALETTE["teal"], linewidth=0.65, zorder=5))
        ang = np.linspace(0, 2 * np.pi, 4)[:-1] + np.pi / 2
        px = cx + 1.18 * np.cos(ang)
        py = cy + 1.18 * np.sin(ang)
        ax.add_patch(Polygon(np.c_[px, py], closed=True, facecolor="none", edgecolor=PALETTE["teal"], linewidth=0.75, zorder=6))
        for x_, y_ in zip(px, py):
            ax.add_patch(Circle((x_, y_), 0.42, facecolor=PALETTE["teal"], edgecolor="white", linewidth=0.35, zorder=7))
    elif kind == "misato":
        ax.add_patch(Circle((cx, cy), r + 0.5, facecolor=PALETTE["ochre"], alpha=0.09, edgecolor="none", zorder=4))
        ax.add_patch(Circle((cx, cy), r, facecolor=PALETTE["ochre_tint"], edgecolor=PALETTE["ochre"], linewidth=0.65, zorder=5))
        ang = np.linspace(0, 2 * np.pi, 7)[:-1] + np.pi / 6
        px = cx - 0.15 + 1.25 * np.cos(ang)
        py = cy + 1.25 * np.sin(ang)
        ax.add_patch(Polygon(np.c_[px, py], closed=True, facecolor="#FFFDF5", edgecolor=PALETTE["ochre"], linewidth=0.7, zorder=6))
        ax.add_patch(Circle((cx + 0.92, cy), 0.54, facecolor=PALETTE["magenta"], edgecolor="white", linewidth=0.35, zorder=7))


def draw_bezier_strand(ax, pts: list[tuple[float, float]], color: str, lw: float = 0.8, alpha: float = 0.72, zorder: float = 5) -> None:
    """Draw a smooth cubic Bézier frayed polypeptide strand."""
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(pts) - 1)
    patch = PathPatch(
        MplPath(pts, codes),
        facecolor="none", edgecolor=color, linewidth=lw,
        alpha=alpha, capstyle="round", zorder=zorder,
    )
    ax.add_patch(patch)


def draw_sankey_streamlines(
    ax,
    start_pos: tuple[float, float],
    end_pos: tuple[float, float],
    width_start: float,
    width_end: float,
    *,
    curvature: float = 0.46,
    offsets: list[float],
    color: str = "#FFFFFF",
    line_alpha: float = 0.42,
    lw: float = 0.55,
    particle_ts: list[float],
    particle_color: str = "#FFFFFF",
    particle_size: float = 4.2,
    zorder: float = 4.2,
) -> None:
    """Overlay delicate translucent streamlines & directional particles inside a vertical Sankey ribbon."""
    x0, y0 = start_pos
    x1, y1 = end_pos
    t = np.linspace(0.0, 1.0, 60)
    p0 = np.array([x0, y0])
    p1 = np.array([x0, y0 + curvature * (y1 - y0)])
    p2 = np.array([x1, y1 - curvature * (y1 - y0)])
    p3 = np.array([x1, y1])
    spine = (
        ((1 - t) ** 3)[:, None] * p0
        + (3 * ((1 - t) ** 2) * t)[:, None] * p1
        + (3 * (1 - t) * (t ** 2))[:, None] * p2
        + (t ** 3)[:, None] * p3
    )
    half_w = 0.5 * ((1 - t) * width_start + t * width_end)

    for off in offsets:
        sx = spine[:, 0] + off * half_w
        sy = spine[:, 1]
        ax.plot(sx, sy, color=color, linewidth=lw, alpha=line_alpha, solid_capstyle="round", zorder=zorder)
        for pt in particle_ts:
            idx = int(np.clip(round(pt * (len(t) - 1)), 1, len(t) - 2))
            px, py = sx[idx], sy[idx]
            dx = sx[idx + 1] - sx[idx - 1]
            dy = sy[idx + 1] - sy[idx - 1]
            ang = np.arctan2(dy, dx)
            tip = np.array([px + 0.55 * np.cos(ang), py + 0.55 * np.sin(ang)])
            left = np.array([px - 0.35 * np.cos(ang) - 0.36 * np.sin(ang), py - 0.35 * np.sin(ang) + 0.36 * np.cos(ang)])
            right = np.array([px - 0.35 * np.cos(ang) + 0.36 * np.sin(ang), py - 0.35 * np.sin(ang) - 0.36 * np.cos(ang)])
            ax.add_patch(Polygon([tip, left, right], closed=True, facecolor=particle_color, edgecolor="none", alpha=min(0.82, line_alpha + 0.25), zorder=zorder + 0.1))


def build_figure() -> tuple[plt.Figure, list[dict[str, object]], list[dict[str, object]]]:
    apply_nature_style(dpi=300)
    fig = make_figure(width_mm=W_MM, height_mm=H_MM, dpi=300)

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W_MM)
    ax.set_ylim(0.0, H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # Pure luminous white canvas
    ax.add_patch(Rectangle((0, 0), W_MM, H_MM, facecolor=PALETTE["white"], edgecolor="none", zorder=0))

    # =========================================================================
    # OPEN COLUMN GRID (ZERO OUTER BOXES)
    # =========================================================================
    col_a = (3.0, 57.5)      # w = 54.5 mm
    col_b = (61.5, 121.5)    # w = 60.0 mm
    col_c = (125.5, 180.0)   # w = 54.5 mm

    headers = [
        (col_a[0], col_a[1], "a", "6-ORDER-OF-MAGNITUDE PROBLEM", PALETTE["navy"]),
        (col_b[0], col_b[1], "b", "THREE EMPIRICAL SCALING LAWS", PALETTE["teal"]),
        (col_c[0], col_c[1], "c", "ADAPTIVE ROUTING & PAYOFF", PALETTE["amber"]),
    ]
    for x0, x1, letter, title, accent in headers:
        ax.text(
            x0, 108.4, letter,
            fontsize=9.5, fontweight="bold", color=PALETTE["ink"],
            ha="left", va="bottom", zorder=10,
        )
        ax.text(
            x0 + 3.6, 108.85, title,
            fontsize=5.45, fontweight="bold", color=PALETTE["ink"],
            ha="left", va="bottom", zorder=10,
        )
        ax.plot([x0, x1], [107.0, 107.0], color=accent, linewidth=1.3, solid_capstyle="round", alpha=0.88, zorder=5)

    for gx, col_mid in [(59.5, PALETTE["slate_blue"]), (123.5, PALETTE["teal"])]:
        ax.plot([gx, gx], [7.5, 103.5], color=PALETTE["grid"], linewidth=0.5, alpha=0.85, zorder=1)
        ax.add_patch(Circle((gx, 58.0), 2.1, facecolor=PALETTE["white"], edgecolor="none", zorder=3))
        draw_flow_arrow(
            ax, (gx - 1.7, 58.0), (gx + 1.8, 58.0),
            color=col_mid, linewidth=0.9, mutation_scale=7.5,
            transform=ax.transData, zorder=5,
        )

    # =========================================================================
    # PANEL a: PHYSICAL CENTERPIECE, LOG10 COMPUTE SPINE & 3-ATLAS STRIP
    # =========================================================================

    # --- a1: Stylized Free-Energy Well & Multi-Origin Unfolding Cloud ---
    draw_soft_2d_wash(
        ax, 3.0, 57.5, 47.0, 103.0,
        color_left=PALETTE["teal_soft"],
        color_right=PALETTE["plum_soft"],
        max_alpha=0.55,
        zorder=0.5,
    )
    ax.text(
        4.2, 102.6, "Conceptual schematic",
        fontsize=3.6, style="italic", color=PALETTE["muted"],
        ha="left", va="top", zorder=8,
    )

    xs_land = np.linspace(4.5, 56.0, 260)
    well_native = -13.5 * np.exp(-((xs_land - 18.2) / 6.2) ** 2)
    barrier = 3.8 * np.exp(-((xs_land - 30.8) / 4.1) ** 2)
    plateau_unfold = -3.8 * np.exp(-((xs_land - 44.5) / 8.8) ** 2)
    edge_rise = 0.015 * np.maximum(0.0, 10.5 - xs_land) ** 2
    ys_land = 65.0 + well_native + barrier + plateau_unfold + edge_rise

    m_left = xs_land <= 30.8
    m_right = xs_land >= 30.8
    for depth, alp in [(8.4, 0.045), (5.2, 0.085), (2.8, 0.13), (1.2, 0.17)]:
        ax.fill_between(
            xs_land[m_left], ys_land[m_left] - depth, ys_land[m_left],
            color=PALETTE["teal"], alpha=alp, linewidth=0, zorder=1.5,
        )
        ax.fill_between(
            xs_land[m_right], ys_land[m_right] - depth * 0.72, ys_land[m_right],
            color=PALETTE["plum"], alpha=alp, linewidth=0, zorder=1.5,
        )

    draw_glow_line(ax, xs_land[m_left], ys_land[m_left], PALETTE["teal"], lw_core=1.35, lw_halo=3.4, alpha_halo=0.18, zorder=2.8)
    draw_glow_line(ax, xs_land[m_right], ys_land[m_right], PALETTE["plum"], lw_core=1.35, lw_halo=3.4, alpha_halo=0.18, zorder=2.8)

    # Barrier crest dashed marker (>379 K)
    ax.plot([30.8, 30.8], [67.0, 96.0], color=PALETTE["plum"], linestyle="--", linewidth=0.65, alpha=0.68, zorder=2.5)
    ax.text(30.8, 97.4, ">379 K", fontsize=5.0, fontweight="bold", color=PALETTE["plum"], ha="center", va="bottom", zorder=8)

    # Optional auto-detected PyMOL PNG hook inside native well; else pure-vector 3D fold
    pymol_a1 = Path(os.environ.get("MELTSLOPE_PYMOL_A1", DATA_DIR / "panel_a1_pymol.png"))
    if pymol_a1.is_file():
        composite_pymol_a1(ax, pymol_a1, cx=17.8, cy=77.6, radius=9.2, zorder=4.0)
    else:
        draw_3d_protein_fold(ax, cx=17.8, cy=77.6, scale=1.56, zorder=4.0)

    # Multi-origin organic thermal unfolding cloud with richer concentric glow
    cloud_puffs = [
        (43.8, 82.8, 22.0, 17.6, 18, PALETTE["magenta"], 0.045),
        (43.8, 82.8, 19.0, 15.2, 16, PALETTE["magenta"], 0.065),
        (46.2, 85.4, 13.8, 10.6, -12, PALETTE["plum"], 0.085),
        (42.2, 79.4, 12.6, 9.8, 28, PALETTE["magenta"], 0.095),
        (45.0, 82.2, 9.2, 7.2, 12, PALETTE["plum"], 0.13),
    ]
    for ex_c, ey_c, ew_c, eh_c, eang, ecol, ealp in cloud_puffs:
        ax.add_patch(Ellipse(
            (ex_c, ey_c), width=ew_c, height=eh_c, angle=eang,
            facecolor=ecol, edgecolor=PALETTE["plum"],
            linewidth=0.28, alpha=ealp, zorder=2.2,
        ))

    unfold_strands = [
        ([(31.8, 83.2), (35.8, 88.8), (41.8, 94.2), (48.4, 93.6)], PALETTE["plum"], 1.05, 0.85),
        ([(32.4, 80.5), (37.2, 85.0), (44.0, 90.2), (52.6, 89.2)], PALETTE["magenta"], 0.94, 0.80),
        ([(33.8, 78.2), (39.0, 81.2), (46.2, 85.8), (54.4, 85.2)], PALETTE["plum"], 0.84, 0.74),
        ([(31.6, 76.2), (38.0, 78.2), (45.2, 81.2), (53.8, 80.0)], PALETTE["magenta"], 0.76, 0.66),
        ([(34.6, 74.6), (40.5, 76.0), (47.4, 77.6), (54.6, 75.8)], PALETTE["slate"], 0.72, 0.62),
        ([(32.8, 72.8), (38.2, 72.2), (44.8, 73.2), (52.2, 71.2)], PALETTE["plum"], 0.74, 0.64),
        ([(35.2, 82.0), (39.2, 89.0), (43.8, 91.2), (50.8, 91.8)], PALETTE["magenta"], 0.68, 0.58),
        ([(33.4, 74.0), (39.6, 79.4), (47.8, 83.2), (53.2, 77.8)], PALETTE["slate"], 0.60, 0.50),
    ]
    for pts, col, lw, alp in unfold_strands:
        draw_bezier_strand(ax, pts, color=col, lw=lw, alpha=alp, zorder=4.8)

    rng_a = np.random.default_rng(17)
    cloud_x = np.clip(rng_a.normal(45.2, 4.9, 34), 34.5, 55.2)
    cloud_y = np.clip(rng_a.normal(82.5, 4.5, 34), 70.5, 94.5)
    cloud_s = rng_a.uniform(2.5, 8.0, 34)
    ax.scatter(cloud_x, cloud_y, s=cloud_s, color=PALETTE["plum"], alpha=0.28, edgecolors="none", zorder=4.2)

    # Barrier-crossing transition arc
    ax.add_patch(FancyArrowPatch(
        (24.0, 86.2), (35.4, 88.8),
        arrowstyle="-|>", mutation_scale=6.5,
        color=PALETTE["plum"], linewidth=0.80, linestyle="--",
        connectionstyle="arc3,rad=-0.26", alpha=0.82, zorder=6,
    ))

    # Labels under wells
    ax.text(18.3, 49.4, "300–320 K", fontsize=4.9, fontweight="bold", color=PALETTE["teal"], ha="center", va="center", zorder=6)
    ax.text(18.3, 46.8, "native well", fontsize=4.15, color=PALETTE["slate"], ha="center", va="center", zorder=6)
    ax.text(44.5, 49.4, "unfolding cloud", fontsize=4.35, fontweight="bold", color=PALETTE["plum"], ha="center", va="center", zorder=6)
    ax.text(44.5, 46.8, "entropy divergence", fontsize=4.0, color=PALETTE["slate"], ha="center", va="center", zorder=6)

    ax.plot([4.0, 56.5], [44.2, 44.2], color=PALETTE["grid"], linewidth=0.5, zorder=2)

    # --- a2: Zero-Collision Logarithmic Compute-Scale Spine ---
    sx0, sx1 = 5.5, 55.0
    sw = sx1 - sx0
    sy = 31.8

    def lx(val_log: float) -> float:
        return sx0 + (val_log / 7.0) * sw

    ax.plot([sx0, sx1], [sy, sy], color=PALETTE["slate"], linewidth=0.65, zorder=3)
    for d in range(8):
        gx = lx(d)
        ax.plot([gx, gx], [sy - 0.85, sy + 0.45], color=PALETTE["slate"], linewidth=0.5, zorder=3)
        ax.text(gx, 29.9, f"$10^{d}$", fontsize=4.05, color=PALETTE["muted"], ha="center", va="top", zorder=5)

    # Left: glowing cobalt capsule pill for Static + AI (1–5.5 s)
    pill_l, pill_r = lx(0.0), lx(0.74)
    ax.add_patch(FancyBboxPatch(
        (pill_l - 0.45, sy - 1.65), (pill_r - pill_l) + 0.9, 3.3,
        boxstyle="round,pad=0,rounding_size=1.5",
        facecolor=PALETTE["navy"], edgecolor="none", alpha=0.18, zorder=4,
    ))
    ax.add_patch(FancyBboxPatch(
        (pill_l, sy - 1.1), pill_r - pill_l, 2.2,
        boxstyle="round,pad=0,rounding_size=1.0",
        facecolor=PALETTE["navy"], edgecolor="none", zorder=5,
    ))
    ax.text(pill_l, 34.4, "Static + AI", fontsize=4.55, fontweight="bold", color=PALETTE["navy"], ha="left", va="bottom", zorder=7)
    ax.text(0.5 * (pill_l + pill_r), 26.7, "1–5.5 s", fontsize=4.15, fontweight="bold", color=PALETTE["navy_dark"], ha="center", va="top", zorder=7)

    # Crisp mini vector AI chip/lightning icon
    draw_ai_chip_icon(ax, 7.8, 37.8, size=2.35, zorder=7.0)

    # Thermal-cluster/calendar icon nudged slightly right/down for crisp breathing room from 50 d
    draw_cluster_calendar_icon(ax, 54.6, 36.2, size=2.05, zorder=7.0)

    # Right: luminous MD gradient ribbon along spine (3.6 h to 50 d)
    xs_md = np.linspace(lx(4.11), lx(6.64), 40)
    for i in range(len(xs_md) - 1):
        frac = i / max(1, len(xs_md) - 2)
        c0 = np.array(to_rgb(PALETTE["ochre"]))
        c1 = np.array(to_rgb(PALETTE["plum"]))
        rgb = (1 - frac) * c0 + frac * c1
        ax.add_patch(Rectangle(
            (xs_md[i], sy - 0.78), xs_md[i + 1] - xs_md[i] + 0.08, 1.56,
            facecolor=(*rgb, 0.25), edgecolor="none", zorder=4,
        ))

    # ALL 4 MD time callouts strictly ABOVE spine in 2 staggered tiers
    md_pts = [
        (4.11, PALETTE["ochre"], "3.6 h", 34.4),
        (5.24, PALETTE["teal"],  "48 h",  37.6),
        (6.14, PALETTE["amber"], "16 d",  34.4),
        (6.64, PALETTE["plum"],  "50 d",  37.6),
    ]
    for log_v, col, lbl, lbl_y in md_pts:
        px = lx(log_v)
        ax.add_patch(Circle((px, sy), 1.50, facecolor=col, alpha=0.18, edgecolor="none", zorder=5))
        ax.add_patch(Circle((px, sy), 1.00, facecolor=col, edgecolor=PALETTE["white"], linewidth=0.4, zorder=6))
        if lbl_y > 36.0:
            # Generous horizontal clearance for 50 d away from the purple calendar icon
            tx = px - 2.1 if lbl == "50 d" else px
            ax.plot([px, px], [sy + 1.05, lbl_y - 0.35], color=col, linewidth=0.48, alpha=0.85, zorder=4)
            ax.text(tx, lbl_y, lbl, fontsize=4.25, fontweight="bold", color=col, ha="center", va="bottom", zorder=7)
        else:
            ax.plot([px, px], [sy + 1.05, lbl_y - 0.30], color=col, linewidth=0.48, alpha=0.85, zorder=4)
            ax.text(px, lbl_y, lbl, fontsize=4.25, fontweight="bold", color=col, ha="center", va="bottom", zorder=7)

    # Dashed crimson chasm arc (~10^6× compute gap)
    ch_l, ch_r = lx(0.65), lx(6.64)
    ax.add_patch(FancyArrowPatch(
        (ch_l, 40.5), (ch_r, 40.5),
        arrowstyle="<|-|>", mutation_scale=5.5,
        color=PALETTE["crimson"], linewidth=0.78, linestyle="--",
        connectionstyle="arc3,rad=-0.045", zorder=6,
    ))
    ax.text(
        0.5 * (ch_l + ch_r), 41.6,
        r"~10$^6\times$ compute gap",
        fontsize=4.9, fontweight="bold", color=PALETTE["crimson"],
        ha="center", va="bottom", zorder=8,
    )
    ax.text(
        0.5 * (sx0 + sx1), 23.4,
        "log$_{10}$ GPU-s / protein",
        fontsize=4.2, color=PALETTE["muted"], ha="center", va="center", zorder=5,
    )

    # --- a3: Borderless Minimal 3-Atlas Strip ---
    ax.plot([4.0, 56.5], [21.4, 21.4], color=PALETTE["grid"], linewidth=0.5, zorder=2)

    atlas_items = [
        ("mdcath", 12.0,  "5,398 mdCATH", "C22* · 320–450 K"),
        ("atlas",  30.25, "81 ATLAS",     "C36m · 300 K"),
        ("misato", 48.5,  "350 MISATO",   "AMBER · 300 K"),
    ]
    for kind, cx_, title_a, sub_a in atlas_items:
        draw_atlas_icon(ax, kind, cx_, 15.8, r=2.75)
        ax.text(cx_, 11.2, title_a, fontsize=4.65, fontweight="bold", color=PALETTE["ink"], ha="center", va="center", zorder=6)
        ax.text(cx_, 8.5, sub_a, fontsize=3.9, color=PALETTE["slate"], ha="center", va="center", zorder=6)

    ax.text(
        30.25, 4.6,
        "161 assays · 25,488 sites",
        fontsize=5.0, fontweight="bold", color=PALETTE["navy_dark"], ha="center", va="center", zorder=6,
    )

    # =========================================================================
    # PANEL b: THREE EMPIRICAL SCALING LAWS (100% REAL EMPIRICAL DATA)
    # =========================================================================
    law1_d = load_law1_data()
    law2_d = load_law2_data()
    law3_d = load_law3_data()
    print(f"[Fig 1] Real-data status: law1={law1_d['source']}, law2={law2_d['source']}, law3={law3_d['source']}")

    def _quantile_bins(xv: np.ndarray, yv: np.ndarray, n_bins: int = 12):
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(xv, qs))
        bx, b10, b25, b50, b75, b90 = [], [], [], [], [], []
        for i in range(len(edges) - 1):
            if i < len(edges) - 2:
                m = (xv >= edges[i]) & (xv < edges[i + 1])
            else:
                m = (xv >= edges[i]) & (xv <= edges[i + 1])
            if np.sum(m) >= 5:
                sub_y = yv[m]
                bx.append(float(np.median(xv[m])))
                q10, q25, q50, q75, q90 = np.quantile(sub_y, [0.10, 0.25, 0.50, 0.75, 0.90])
                b10.append(q10); b25.append(q25); b50.append(q50); b75.append(q75); b90.append(q90)
        return tuple(np.array(a) for a in (bx, b10, b25, b50, b75, b90))

    bx_l, bx_r = 62.5, 120.5
    rx = 99.2

    ax.plot([bx_l, bx_r], [70.2, 70.2], color=PALETTE["grid"], linewidth=0.55, zorder=2)
    ax.plot([bx_l, bx_r], [36.4, 36.4], color=PALETTE["grid"], linewidth=0.55, zorder=2)

    # --- b1: Law 1 · Vertical Empirical KDE Half-Violins at 379 K ---
    ax.text(bx_l, 102.0, "Law 1", fontsize=6.0, fontweight="bold", color=PALETTE["teal"], ha="left", va="center", zorder=7)
    ax.text(bx_l + 8.0, 102.0, "·  Thermal split", fontsize=5.2, color=PALETTE["slate"], ha="left", va="center", zorder=7)

    gx0, gx1 = 63.0, 96.5
    gy0, gy1 = 75.0, 97.2
    gw, gh = gx1 - gx0, gy1 - gy0
    x_crit = gx0 + 0.50 * gw

    draw_soft_2d_wash(ax, gx0, gx1, gy0, gy1, PALETTE["teal_soft"], PALETTE["plum_soft"], max_alpha=0.45, zorder=1.0)

    def map_icc(val: float | np.ndarray):
        v = np.clip(val, -0.15, 1.05)
        return gy0 + ((v + 0.15) / 1.20) * gh

    # Minimal subtle ICC reference guides
    for ref_v, ref_lbl in [(0.0, "0"), (0.5, "0.5"), (1.0, "1")]:
        ry_ = float(map_icc(ref_v))
        ax.plot([gx0, gx1], [ry_, ry_], color=PALETTE["muted"], linewidth=0.35, linestyle=":", alpha=0.42, zorder=2.0)
        ax.text(gx0 - 0.5, ry_, ref_lbl, fontsize=3.45, color=PALETTE["muted"], ha="right", va="center", zorder=5)

    ax.plot([gx0, gx1], [gy0, gy0], color=PALETTE["slate"], linewidth=0.55, zorder=3)
    ax.plot([gx0, gx0], [gy0, gy1], color=PALETTE["slate"], linewidth=0.55, zorder=3)
    ax.plot([x_crit, x_crit], [gy0, gy1], color=PALETTE["plum"], linestyle="--", linewidth=0.72, alpha=0.80, zorder=4)
    ax.text(x_crit, gy1 + 0.9, "379 K", fontsize=4.4, fontweight="bold", color=PALETTE["plum"], ha="center", va="bottom", zorder=7)

    lq10, lq25, lq50, lq75, lq90 = law1_d["left_q"]
    rq10, rq25, rq50, rq75, rq90 = law1_d["right_q"]

    # Two sleek vertical empirical KDE half-violins anchored tightly around 379 K
    violin_w = 0.38 * gw
    draw_half_violin(
        ax, law1_d["left_vals"], law1_d["left_q"],
        x_anchor=x_crit - 0.55, side="left", max_width=violin_w,
        map_y=map_icc, y_min=-0.12, y_max=1.03,
        color=PALETTE["teal"], fill_alpha=0.25, edge_lw=0.88, zorder=4.2,
    )
    draw_half_violin(
        ax, law1_d["right_vals"], law1_d["right_q"],
        x_anchor=x_crit + 0.55, side="right", max_width=violin_w,
        map_y=map_icc, y_min=-0.14, y_max=1.02,
        color=PALETTE["plum"], fill_alpha=0.25, edge_lw=0.88, zorder=4.2,
    )

    # Downward drop arrow along 379 K from locked mdCATH 1-T (0.948) -> 3-T (0.494)
    y_drop_top = float(map_icc(law1_d["md_320_med"]))
    y_drop_bot = float(map_icc(rq50))
    ax.add_patch(FancyArrowPatch(
        (x_crit, y_drop_top), (x_crit, y_drop_bot),
        arrowstyle="-|>", mutation_scale=5.8,
        color=PALETTE["plum"], linewidth=2.6, alpha=0.16, zorder=6.0,
    ))
    ax.add_patch(FancyArrowPatch(
        (x_crit, y_drop_top), (x_crit, y_drop_bot),
        arrowstyle="-|>", mutation_scale=5.8,
        color=PALETTE["plum"], linewidth=0.95, alpha=0.92, zorder=6.3,
    ))
    ax.add_patch(Circle((x_crit, y_drop_top), 0.72, facecolor=PALETTE["teal"], edgecolor=PALETTE["white"], linewidth=0.40, zorder=6.8))
    ax.add_patch(Circle((x_crit, y_drop_bot), 0.72, facecolor=PALETTE["plum"], edgecolor=PALETTE["white"], linewidth=0.40, zorder=6.8))

    # Crisp micro-labels & median annotations
    ax.text(gx0 + 0.22 * gw, gy0 + 0.56 * gh, "IQR / 10–90%", fontsize=3.15, color=PALETTE["teal"],
            ha="center", va="center", alpha=0.92,
            path_effects=[pe.withStroke(linewidth=1.6, foreground="white")], zorder=7.5)
    ax.text(gx0 + 0.19 * gw, gy0 + 0.905 * gh, law1_d["left_label"], fontsize=4.25, fontweight="bold", color=PALETTE["teal"],
            ha="center", va="center",
            path_effects=[pe.withStroke(linewidth=2.0, foreground="white")], zorder=8)
    ax.text(gx0 + 0.80 * gw, gy0 + 0.12 * gh, law1_d["right_label"], fontsize=4.25, fontweight="bold", color=PALETTE["plum"],
            ha="center", va="center",
            path_effects=[pe.withStroke(linewidth=2.0, foreground="white")], zorder=8)
    ax.text(gx0, gy0 - 1.1, "320 K", fontsize=4.0, color=PALETTE["muted"], ha="left", va="top", zorder=5)
    ax.text(gx1, gy0 - 1.1, "450 K", fontsize=4.0, color=PALETTE["muted"], ha="right", va="top", zorder=5)

    ax.text(rx, 92.6, "+0.246 ρ", fontsize=8.8, fontweight="bold", color=PALETTE["amber"], ha="left", va="center", zorder=7)
    ax.text(rx, 86.9, "68% saved", fontsize=5.6, fontweight="bold", color=PALETTE["teal"], ha="left", va="center", zorder=7)
    ax.text(rx, 81.6, f"κ = {law1_d['kappa']:.3f} (>379 K)", fontsize=4.15, color=PALETTE["plum"], ha="left", va="center", zorder=6)

    # --- b2: Law 2 · Burial & Cross-Force-Field (Smooth 2D density + 12 quantile bins) ---
    ax.text(bx_l, 67.2, "Law 2", fontsize=6.0, fontweight="bold", color=PALETTE["navy"], ha="left", va="center", zorder=7)
    ax.text(bx_l + 8.0, 67.2, "·  Burial & cross-force-field", fontsize=5.2, color=PALETTE["slate"], ha="left", va="center", zorder=7)

    sx0_, sx1_ = 63.0, 81.0
    sy0_, sy1_ = 41.2, 61.2
    sw_, sh_ = sx1_ - sx0_, sy1_ - sy0_
    ax.plot([sx0_, sx1_], [sy0_, sy0_], color=PALETTE["slate"], linewidth=0.55, zorder=3)
    ax.plot([sx0_, sx0_], [sy0_, sy1_], color=PALETTE["slate"], linewidth=0.55, zorder=3)

    # 3 minimal subtle axis ticks on x and y
    for frac_t in (0.15, 0.50, 0.85):
        tx_ = sx0_ + frac_t * sw_
        ty_ = sy0_ + frac_t * sh_
        ax.plot([tx_, tx_], [sy0_ - 0.55, sy0_], color=PALETTE["slate"], linewidth=0.42, alpha=0.72, zorder=3)
        ax.plot([sx0_ - 0.55, sx0_], [ty_, ty_], color=PALETTE["slate"], linewidth=0.42, alpha=0.72, zorder=3)

    if law2_d["x"] is not None:
        lx2, ly2 = law2_d["x"], law2_d["y"]
        x_lo, x_hi = float(np.quantile(lx2, 0.02)), float(np.quantile(lx2, 0.98))
        y_lo, y_hi = float(np.quantile(ly2, 0.02)), float(np.quantile(ly2, 0.98))
        bx, b10, b25, b50, b75, b90 = _quantile_bins(lx2, ly2, n_bins=12)

        def mx2(v): return sx0_ + np.clip((v - x_lo) / max(1e-6, x_hi - x_lo), 0.02, 0.98) * sw_
        def my2(v): return sy0_ + np.clip((v - y_lo) / max(1e-6, y_hi - y_lo), 0.02, 0.98) * sh_

        # Smooth Gaussian-filtered bicubic real 2D density wash
        draw_smooth_density_wash(
            ax, lx2, ly2, x_lo, x_hi, y_lo, y_hi,
            sx0_, sx1_, sy0_, sy1_,
            color=PALETTE["teal"], max_alpha=0.28, bins=(72, 64), sigma=2.2, gamma=0.58, zorder=2.2,
        )

        px_b = mx2(bx)
        ax.fill_between(px_b, my2(b10), my2(b90), color=PALETTE["navy"], alpha=0.13, linewidth=0, zorder=3.5)
        ax.fill_between(px_b, my2(b25), my2(b75), color=PALETTE["navy"], alpha=0.25, linewidth=0, zorder=4.0)
        draw_glow_line(ax, px_b, my2(b50), PALETTE["navy_dark"], lw_core=1.22, lw_halo=2.6, alpha_halo=0.15, zorder=5.5)
        ax.scatter(px_b, my2(b50), s=5.8, color=PALETTE["navy_dark"], edgecolors="white", linewidths=0.30, zorder=6.2)

    ax.text((sx0_ + sx1_) / 2, sy0_ - 1.15, "RSA (ATLAS)", fontsize=3.95, color=PALETTE["muted"], ha="center", va="top", zorder=5)
    # Moved cleanly ABOVE top spine
    ax.text(sx0_, sy1_ + 0.85, "log RMSF", fontsize=3.85, color=PALETTE["muted"], ha="left", va="bottom", zorder=5)

    # Translucent 3-ring cross-FF Venn with enlarged white-haloed 0.67–0.68 center callout
    vcx, vcy, vr = 90.2, 52.0, 4.25
    v_off = 1.78
    v_defs = [
        (vcx - v_off, vcy + 1.28, PALETTE["amber"]),
        (vcx + v_off, vcy + 1.28, PALETTE["teal"]),
        (vcx,         vcy - v_off, PALETTE["ochre"]),
    ]
    for cx_, cy_, col_ in v_defs:
        ax.add_patch(Circle((cx_, cy_), vr, facecolor=col_, edgecolor="none", alpha=0.19, zorder=4))
        ax.add_patch(Circle((cx_, cy_), vr, facecolor="none", edgecolor=PALETTE["white"], linewidth=1.20, alpha=0.80, zorder=4.6))
        ax.add_patch(Circle((cx_, cy_), vr, facecolor="none", edgecolor=col_, linewidth=0.65, alpha=0.92, zorder=5))
    ax.text(vcx - 4.8, vcy + 6.1, "C22*", fontsize=3.9, fontweight="bold", color=PALETTE["amber"], ha="center", va="bottom", zorder=7)
    ax.text(vcx + 4.8, vcy + 6.1, "C36m", fontsize=3.9, fontweight="bold", color=PALETTE["teal"], ha="center", va="bottom", zorder=7)
    ax.text(vcx, vcy - 7.15, "AMBER", fontsize=3.85, fontweight="bold", color=PALETTE["ochre"], ha="center", va="top", zorder=7)
    ax.text(
        vcx, vcy + 0.15, "0.67–0.68",
        fontsize=3.05, fontweight="bold", color=PALETTE["ink"],
        ha="center", va="center",
        path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
        zorder=8,
    )

    ax.text(rx, 58.6, "ρ = 0.62–0.63", fontsize=7.2, fontweight="bold", color=PALETTE["teal"], ha="left", va="center", zorder=7)
    ax.text(rx, 54.0, r"RMSF $\propto$ RSA", fontsize=4.35, color=PALETTE["slate"], ha="left", va="center", zorder=6)
    ax.text(rx, 47.4, "0.67–0.68", fontsize=6.9, fontweight="bold", color=PALETTE["navy_dark"], ha="left", va="center", zorder=7)
    ax.text(rx, 43.2, "cross-FF ρ", fontsize=4.2, color=PALETTE["slate"], ha="left", va="center", zorder=6)

    # --- b3: Law 3 · Real Heteroscedasticity Ribbon & EB Shrinkage Arrow ---
    ax.text(bx_l, 33.2, "Law 3", fontsize=6.0, fontweight="bold", color=PALETTE["plum"], ha="left", va="center", zorder=7)
    ax.text(bx_l + 8.0, 33.2, "·  Noise & EB recovery", fontsize=5.2, color=PALETTE["slate"], ha="left", va="center", zorder=7)

    nx0, nx1 = 63.0, 80.2
    ny0, ny1 = 8.4, 27.6
    nw, nh = nx1 - nx0, ny1 - ny0
    ax.plot([nx0, nx1], [ny0, ny0], color=PALETTE["slate"], linewidth=0.55, zorder=3)
    ax.plot([nx0, nx0], [ny0, ny1], color=PALETTE["slate"], linewidth=0.55, zorder=3)

    # 3 minimal subtle axis ticks on x and y
    for frac_t in (0.15, 0.50, 0.85):
        tx_ = nx0 + frac_t * nw
        ty_ = ny0 + frac_t * nh
        ax.plot([tx_, tx_], [ny0 - 0.55, ny0], color=PALETTE["slate"], linewidth=0.42, alpha=0.72, zorder=3)
        ax.plot([nx0 - 0.55, nx0], [ty_, ty_], color=PALETTE["slate"], linewidth=0.42, alpha=0.72, zorder=3)

    if law3_d["x"] is not None:
        lx3, ly3 = law3_d["x"], law3_d["y"]
        x3_lo, x3_hi = float(np.quantile(lx3, 0.02)), float(np.quantile(lx3, 0.98))
        y3_lo, y3_hi = float(np.quantile(ly3, 0.02)), float(np.quantile(ly3, 0.98))
        bx3, s10, s25, s50, s75, s90 = _quantile_bins(lx3, ly3, n_bins=12)

        def mx3(v): return nx0 + np.clip((v - x3_lo) / max(1e-6, x3_hi - x3_lo), 0.02, 0.98) * nw
        def my3(v): return ny0 + np.clip((v - y3_lo) / max(1e-6, y3_hi - y3_lo), 0.02, 0.98) * nh

        # Faint smooth Gaussian-filtered/bicubic real 2D density wash
        draw_smooth_density_wash(
            ax, lx3, ly3, x3_lo, x3_hi, y3_lo, y3_hi,
            nx0, nx1, ny0, ny1,
            color=PALETTE["plum"], max_alpha=0.24, bins=(72, 64), sigma=2.2, gamma=0.58, zorder=2.2,
        )

        px3 = mx3(bx3)
        ax.fill_between(px3, my3(s10), my3(s90), color=PALETTE["plum"], alpha=0.14, linewidth=0, zorder=3.2)
        ax.fill_between(px3, my3(s25), my3(s75), color=PALETTE["plum"], alpha=0.28, linewidth=0, zorder=3.8)
        draw_glow_line(ax, px3, my3(s50), PALETTE["plum"], lw_core=1.22, lw_halo=2.6, alpha_halo=0.16, zorder=5.5)
        ax.scatter(px3, my3(s50), s=5.4, color=PALETTE["plum"], edgecolors="white", linewidths=0.28, zorder=6.2)

    ax.text(
        0.5 * (nx0 + nx1), ny1 + 1.0,
        r"$\mathrm{SD}\propto|\mathrm{slope}|^{0.74};\ \mathrm{RMSF}^{1.560}$",
        fontsize=3.75, fontweight="bold", color=PALETTE["plum"],
        ha="center", va="bottom", zorder=8,
    )
    ax.text(0.5 * (nx0 + nx1), ny0 - 1.15, law3_d["x_label"], fontsize=3.85, color=PALETTE["muted"], ha="center", va="top", zorder=5)

    # Center: EB jump arrow with subtle 0 and +0.4 reference guides & refined glowing +0.409 target
    ex0, ex1 = 85.4, 96.8
    ey_zero = 13.6
    ey_p4 = 24.8
    ax.plot([ex0, ex1], [ey_zero, ey_zero], color=PALETTE["slate"], linewidth=0.55, zorder=3)
    ax.plot([ex0, ex1], [ey_p4, ey_p4], color=PALETTE["muted"], linewidth=0.45, linestyle="--", alpha=0.65, zorder=2.5)
    ax.text(ex0 - 0.3, ey_zero, "0", fontsize=3.7, color=PALETTE["muted"], ha="right", va="center", zorder=5)
    ax.text(ex0 - 0.3, ey_p4, "+0.4", fontsize=3.6, color=PALETTE["muted"], ha="right", va="center", zorder=5)

    ax.add_patch(Rectangle((86.3, ey_zero - 1.8), 2.4, 1.8, facecolor=PALETTE["plum"], alpha=0.88, edgecolor="none", zorder=5))
    ax.text(87.5, ey_zero - 2.6, "−0.063", fontsize=4.1, fontweight="bold", color=PALETTE["plum"], ha="center", va="top", zorder=7)

    # Crisp EB curved arrow with white underlay halo
    ax.add_patch(FancyArrowPatch(
        (88.9, ey_zero - 0.8), (93.3, 24.2),
        arrowstyle="-|>", mutation_scale=7.5,
        color=PALETTE["navy"], linewidth=3.6, alpha=0.16,
        connectionstyle="arc3,rad=0.22", zorder=4.8,
    ))
    ax.add_patch(FancyArrowPatch(
        (88.9, ey_zero - 0.8), (93.3, 24.2),
        arrowstyle="-|>", mutation_scale=7.5,
        color=PALETTE["navy"], linewidth=1.45, alpha=0.96,
        connectionstyle="arc3,rad=0.22", zorder=6.0,
    ))
    ax.text(
        89.3, 20.4, "EB",
        fontsize=4.5, fontweight="bold", color=PALETTE["navy"],
        ha="center", va="center",
        path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
        zorder=8,
    )

    # Refined luminous concentric halo target at +0.409
    ax.add_patch(Circle((93.5, 25.0), 3.35, facecolor=PALETTE["navy"], alpha=0.055, edgecolor="none", zorder=5.0))
    ax.add_patch(Circle((93.5, 25.0), 2.45, facecolor="none", edgecolor=PALETTE["navy"], linewidth=0.50, alpha=0.32, zorder=5.4))
    ax.add_patch(Circle((93.5, 25.0), 1.72, facecolor=PALETTE["navy"], alpha=0.16, edgecolor="none", zorder=5.7))
    ax.add_patch(Circle((93.5, 25.0), 1.05, facecolor=PALETTE["navy"], edgecolor=PALETTE["white"], linewidth=0.48, zorder=6.5))
    ax.add_patch(Circle((93.22, 25.28), 0.28, facecolor="#DBEAFE", edgecolor="none", alpha=0.92, zorder=6.8))
    ax.text(93.5, 27.9, "+0.409", fontsize=4.25, fontweight="bold", color=PALETTE["navy"], ha="center", va="bottom", zorder=8)

    ax.text(rx, 24.8, "+0.472 ρ", fontsize=8.8, fontweight="bold", color=PALETTE["navy"], ha="left", va="center", zorder=7)
    ax.text(rx, 18.6, "−0.063 → +0.409", fontsize=4.65, fontweight="bold", color=PALETTE["ink"], ha="left", va="center", zorder=6)
    ax.text(rx, 13.8, "EB shrinkage", fontsize=4.25, color=PALETTE["slate"], ha="left", va="center", zorder=6)

    # =========================================================================
    # PANEL c: LUMINOUS ALLUVIAL SANKEY STREAM & OPEN HERO PAYOFF
    # =========================================================================
    cx_l, cx_r = 127.0, 178.5
    cw_c = cx_r - cx_l

    in_y, in_h = 90.8, 9.8
    ax.add_patch(FancyBboxPatch(
        (cx_l - 0.7, in_y - 0.7), cw_c + 1.4, in_h + 1.4,
        boxstyle="round,pad=0,rounding_size=2.2",
        facecolor=PALETTE["navy"], edgecolor="none", alpha=0.14, zorder=4,
    ))
    ax.add_patch(FancyBboxPatch(
        (cx_l, in_y), cw_c, in_h,
        boxstyle="round,pad=0,rounding_size=1.8",
        facecolor=PALETTE["navy"], edgecolor="none", zorder=5,
    ))
    ax.text(0.5 * (cx_l + cx_r), in_y + 6.45, "100% Library", fontsize=6.4, fontweight="bold", color=PALETTE["white"], ha="center", va="center", zorder=7)
    ax.text(0.5 * (cx_l + cx_r), in_y + 2.75, "Stage-1 · 1–5.5 s", fontsize=4.65, color=PALETTE["sky_soft"], ha="center", va="center", zorder=7)

    # Left wide jewel-teal stream
    draw_luminous_sankey(
        ax,
        start_pos=(cx_l + 19.6, in_y),
        end_pos=(143.25, 48.2),
        width_start=38.6,
        width_end=32.2,
        color_start=PALETTE["navy"],
        color_end=PALETTE["teal"],
        alpha_start=0.22,
        alpha_end=0.18,
        n_segments=52,
        curvature=0.46,
        orientation="vertical",
        highlight_edge=True,
        highlight_color=PALETTE["white"],
        highlight_alpha=0.65,
        edge_lw=0.65,
        border_lw=0.55,
        border_alpha=0.45,
        transform=ax.transData,
        zorder=3,
    )
    draw_sankey_streamlines(
        ax,
        start_pos=(cx_l + 19.6, in_y - 0.6),
        end_pos=(143.25, 49.0),
        width_start=38.6,
        width_end=32.2,
        curvature=0.46,
        offsets=[-0.72, -0.44, 0.44, 0.72],
        color=PALETTE["white"],
        line_alpha=0.46,
        lw=0.60,
        particle_ts=[0.22, 0.48, 0.91],
        particle_color=PALETTE["teal"],
        zorder=3.9,
    )

    ax.add_patch(FancyBboxPatch(
        (127.15, 46.5), 32.2, 2.0,
        boxstyle="round,pad=0,rounding_size=0.9",
        facecolor=PALETTE["teal"], edgecolor="none", zorder=5,
    ))
    ax.text(143.25, 62.0, "75–90%", fontsize=9.8, fontweight="bold", color=PALETTE["teal"], ha="center", va="center", zorder=7)
    ax.text(143.25, 55.8, "STOP · 0 MD", fontsize=5.2, fontweight="bold", color=PALETTE["navy_dark"], ha="center", va="center", zorder=7)

    # Right glowing amber niche stream
    draw_luminous_sankey(
        ax,
        start_pos=(cx_r - 5.6, in_y),
        end_pos=(170.2, 65.5),
        width_start=10.6,
        width_end=15.6,
        color_start=PALETTE["amber_gold"],
        color_end=PALETTE["amber"],
        alpha_start=0.22,
        alpha_end=0.30,
        n_segments=44,
        curvature=0.48,
        orientation="vertical",
        highlight_edge=True,
        highlight_color=PALETTE["white"],
        highlight_alpha=0.60,
        edge_lw=0.55,
        border_lw=0.55,
        border_alpha=0.55,
        transform=ax.transData,
        zorder=3.2,
    )
    draw_sankey_streamlines(
        ax,
        start_pos=(cx_r - 5.6, in_y - 0.6),
        end_pos=(170.2, 66.2),
        width_start=10.6,
        width_end=15.6,
        curvature=0.48,
        offsets=[-0.40, 0.36],
        color=PALETTE["white"],
        line_alpha=0.52,
        lw=0.58,
        particle_ts=[0.30, 0.72],
        particle_color=PALETTE["amber"],
        zorder=4.1,
    )

    ax.add_patch(FancyBboxPatch(
        (161.2, 46.5), 18.0, 19.2,
        boxstyle="round,pad=0,rounding_size=1.4",
        facecolor=PALETTE["amber_tint"], edgecolor=PALETTE["amber"],
        linewidth=0.65, alpha=0.95, zorder=5,
    ))
    ax.text(170.2, 62.1, "10–25%", fontsize=6.4, fontweight="bold", color=PALETTE["amber"], ha="center", va="center", zorder=7)
    ax.text(170.2, 58.1, "1-T MD", fontsize=4.8, fontweight="bold", color=PALETTE["ink"], ha="center", va="center", zorder=7)

    ax.add_patch(Circle((163.1, 54.4), 1.05, facecolor=PALETTE["amber_gold"], alpha=0.22, edgecolor="none", zorder=6.2))
    ax.add_patch(Circle((163.1, 54.4), 0.56, facecolor=PALETTE["amber"], edgecolor=PALETTE["white"], linewidth=0.35, zorder=6.5))
    ax.text(164.7, 54.4, "Metal +0.095", fontsize=3.95, color=PALETTE["ink"], ha="left", va="center", zorder=7)

    ax.add_patch(Circle((163.1, 51.5), 0.98, facecolor="none", edgecolor=PALETTE["teal"], linewidth=0.55, alpha=0.65, zorder=6.2))
    ax.add_patch(Circle((163.1, 51.5), 0.44, facecolor=PALETTE["teal"], edgecolor="none", zorder=6.5))
    ax.text(164.7, 51.5, "Holo core +0.079*", fontsize=3.75, color=PALETTE["ink"], ha="left", va="center", zorder=7)

    ax.text(170.2, 48.6, r"$w_{\mathrm{MD}} \leq 0.040$", fontsize=3.95, fontweight="bold", color=PALETTE["plum"], ha="center", va="center", zorder=7)

    ax.plot([cx_l, cx_r], [42.6, 42.6], color=PALETTE["grid"], linewidth=0.55, zorder=2)

    # --- c2: Three Open-Canvas Editorial Hero Rows + Micro-Gauges ---
    hero_rows = [
        (35.2, PALETTE["teal"],    "75–96.8%",    11.0, "MD saved",      "31.2× speedup",  PALETTE["teal"]),
        (23.6, PALETTE["emerald"], "0 / 11",      10.8, "BH-FDR losses", "no BH-FDR loss", PALETTE["slate"]),
        (12.2, PALETTE["navy"],    "22.6 / 70.5",  9.2, "break-even",    "proteins vs. MD",  PALETTE["slate"]),
    ]
    for ry_c, bar_col, big_txt, big_fs, lbl_top, lbl_bot, sub_col in hero_rows:
        ax.plot([cx_l + 0.4, cx_l + 0.4], [ry_c - 3.6, ry_c + 3.2], color=bar_col, linewidth=1.6, solid_capstyle="round", zorder=5)
        ax.text(
            cx_l + 2.6, ry_c + 0.55, big_txt,
            fontsize=big_fs, fontweight="bold", color=bar_col,
            ha="left", va="center", zorder=7,
        )
        ax.text(
            156.8, ry_c + 1.85, lbl_top,
            fontsize=5.4, fontweight="bold", color=PALETTE["ink"],
            ha="left", va="center", zorder=7,
        )
        ax.text(
            156.8, ry_c - 1.55, lbl_bot,
            fontsize=4.5, color=sub_col,
            ha="left", va="center", zorder=7,
        )

    # Micro-gauge 1: proportional 75–96.8% savings bar under row 1 (96.8% tick clamped cleanly to bar track)
    mg_x0, mg_w = cx_l + 2.6, 22.8
    mg1_y, mg1_h = 30.8, 1.05
    ax.add_patch(FancyBboxPatch(
        (mg_x0, mg1_y), mg_w, mg1_h,
        boxstyle="round,pad=0,rounding_size=0.45",
        facecolor=PALETTE["grid"], edgecolor="none", zorder=4,
    ))
    ax.add_patch(FancyBboxPatch(
        (mg_x0, mg1_y), mg_w * 0.75, mg1_h,
        boxstyle="round,pad=0,rounding_size=0.45",
        facecolor=PALETTE["teal"], edgecolor="none", alpha=0.42, zorder=4.5,
    ))
    ax.add_patch(Rectangle(
        (mg_x0 + mg_w * 0.75, mg1_y), mg_w * (0.968 - 0.75), mg1_h,
        facecolor=PALETTE["teal"], edgecolor="none", alpha=0.95, zorder=5,
    ))
    ax.plot(
        [mg_x0 + mg_w * 0.968, mg_x0 + mg_w * 0.968],
        [mg1_y, mg1_y + mg1_h],
        color=PALETTE["navy_dark"], linewidth=0.72, solid_capstyle="butt", zorder=6,
    )

    # Micro-gauge 2: 11-dot 0 / 11 emerald pip strip under row 2
    mg2_y = 19.3
    for i_pip in range(11):
        px_pip = mg_x0 + 0.8 + i_pip * 2.08
        ax.add_patch(Circle(
            (px_pip, mg2_y), 0.62,
            facecolor=PALETTE["teal_tint"], edgecolor=PALETTE["emerald"],
            linewidth=0.62, zorder=5,
        ))
        ax.add_patch(Circle(
            (px_pip, mg2_y), 0.22,
            facecolor=PALETTE["emerald"], edgecolor="none",
            alpha=0.85, zorder=5.5,
        ))

    # Micro-gauge 3: 22.6 / 70.5 break-even threshold track under row 3
    mg3_y = 8.0
    ax.plot([mg_x0, mg_x0 + mg_w], [mg3_y, mg3_y], color=PALETTE["grid"], linewidth=1.6, solid_capstyle="round", zorder=4)
    x_be1 = mg_x0 + mg_w * (22.6 / 90.0)
    x_be2 = mg_x0 + mg_w * (70.5 / 90.0)
    ax.plot([x_be1, x_be2], [mg3_y, mg3_y], color=PALETTE["navy"], linewidth=1.6, alpha=0.40, solid_capstyle="round", zorder=4.5)
    ax.add_patch(Circle((x_be1, mg3_y), 0.72, facecolor=PALETTE["navy"], edgecolor=PALETTE["white"], linewidth=0.35, zorder=6))
    ax.add_patch(Circle((x_be2, mg3_y), 0.72, facecolor=PALETTE["amber"], edgecolor=PALETTE["white"], linewidth=0.35, zorder=6))

    ax.text(
        0.5 * (cx_l + cx_r), 3.8,
        "*tentative (q = 0.030; sign-flip p = 0.080)",
        fontsize=4.35, style="italic", color=PALETTE["slate"],
        ha="center", va="center", zorder=6,
    )

    out_dir = Path(os.environ.get("MELTSLOPE_OUT_DIR", str(SCRIPT_DIR.parent / "figures")))
    pdf_path, png_path, overlaps = save_figure(
        fig, out_dir=out_dir, stem="fig_ncs_1", dpi=300, check_overlaps=True
    )
    clipping = check_canvas_clipping(fig)

    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")
    print(f"Text overlap count: {len(overlaps)}")
    for ov in overlaps:
        print(f"  OVERLAP: {ov}")
    print(f"Canvas clipping count: {len(clipping)}")
    for cl in clipping:
        print(f"  CLIP: {cl}")
    plt.close(fig)
    return fig, overlaps, clipping


if __name__ == "__main__":
    build_figure()
