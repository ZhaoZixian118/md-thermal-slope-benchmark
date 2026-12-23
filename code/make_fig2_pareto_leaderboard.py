#!/usr/bin/env python3
"""
Upgraded Main Figure 2 v3 Flagship (183 x 146 mm, panels a, b):
  a. Compute-vs-accuracy Pareto frontier (log10 GPU-s per domain + human-time top axis)
     - Top pure-vector regime strip (lightning polygon + AI | Compute Chasm | 3-tier diamond + Explicit MD)
     - Smooth cool-to-warm Compute-Cliff gradient chasm (NO diagonal hatch)
     - Vertical-fade Pareto dominance ribbons clipped to post-step frontier down to MD baselines
     - White under-stroke on Fast-AI ascent curves
     - Fixed layout collision: elevated compute-gap arrow (x=10.5..1.28e4, y=0.922) with frosted pill
     - Direct vertical Δρ drop-loss brackets at MD points (−0.451, −0.354, −0.206)
     - Embedded Fast-AI linear zoom inset (ax_in) tucked into lower Compute Cliff cavity
     - Glowing concentric plum halo + crisp "Anti-Pareto" badge on 3T Melt Slope (0.145)
  b. 14-stratum comet-tail dumbbell leaderboard ordered by Stage-1 vs best explicit MD gap (Δρ)
     - 28-segment tapered comet-tail gradient bars (draw_gradient_bar) flaring from gold MD square
       to a 3-layer glowing navy AI head
     - Far-left atlas color rail paired with compact atlas pills
     - Right-hand inline continuous Δρ heat-bar track + proportional fill + high-contrast value
     - Summary badge: "14/14 strata · median +0.216"
     - Fusion triangle micro-stem offset threshold raised to 0.036 (y_off=0.29)

Reads real verified data from test_a_global_pareto.tsv.
Preserves exact label lock: 3x ThermoMPNN† (MegaScale), 2x ThermoMPNN (FireProtDB), +0.486.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import blended_transform_factory

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fig_style_ncs import (  # noqa: E402
    PALETTE,
    WIDTH_DOUBLE_MM,
    add_panel_label,
    apply_nature_style,
    auto_text_color,
    check_canvas_clipping,
    despine_clean,
    draw_pill_badge,
    make_figure,
    save_figure,
)

# OFFLINE_AGENT_DATA_HOOK: Override via env var MELTSLOPE_DATA_DIR or edit default path
DATA_DIR = Path(
    os.environ.get(
        "MELTSLOPE_DATA_DIR",
        str(SCRIPT_DIR.parent / "results" / "ncs_v7"),
    )
)
OUT_DIR = Path(
    os.environ.get(
        "MELTSLOPE_OUT_DIR",
        str(SCRIPT_DIR.parent / "figures"),
    )
)

HALO = [pe.withStroke(linewidth=2.2, foreground=PALETTE["white"])]
HALO_SOFT = [pe.withStroke(linewidth=1.8, foreground=PALETTE["white"])]


def resolve_data_file(filename: str) -> Path:
    candidates = [
        DATA_DIR / filename,
        SCRIPT_DIR.parent / "data" / filename,
        SCRIPT_DIR.parent / "downloads" / filename,
        Path.cwd() / "downloads" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {filename}. Checked: {candidates}")


def pareto_front_indices(xs: np.ndarray, ys: np.ndarray) -> list[int]:
    order = np.argsort(xs)
    best_y = -np.inf
    front = []
    for idx in order:
        if ys[idx] > best_y + 1e-12:
            front.append(int(idx))
            best_y = ys[idx]
    return front


def short_stratum_label(benchmark: str, assay_group: str) -> str:
    b_map = {
        "MegaScale": "MegaScale",
        "FireProtDB_ddG": "FireProtDB ΔΔG",
        "FireProtDB_dTm": "FireProtDB ΔTm",
        "ProteinGym": "PGym",
    }
    a_map = {
        "Stability": "Stab.",
        "Abundance": "Abund.",
        "Activity_Binding": "Act./Bind.",
    }
    return f"{b_map.get(benchmark, benchmark)} · {a_map.get(assay_group, assay_group)}"


def nice_predictor_name(pred: str) -> str:
    mapping = {
        "thermompnn": "ThermoMPNN",
        "rsa": "RSA",
        "plddt": "pLDDT",
        "contacts_12A": "Contacts 12 Å",
        "esm2_650m": "ESM-2 650M",
        "proteinmpnn_bb": "ProteinMPNN",
        "saprot": "SaProt 650M",
        "fusion_rsa_saprot": "RSA+SaProt",
    }
    return mapping.get(pred, pred)


def draw_gradient_bar(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    cmap: LinearSegmentedColormap,
    n_seg: int = 28,
    lw_start: float = 1.15,
    lw_end: float = 3.85,
    zorder: float = 2.2,
) -> None:
    """28-segment tapered comet-tail gradient dumbbell bar (gold MD -> glowing navy AI)."""
    xs = np.linspace(x0, x1, n_seg + 1)
    pts = np.array([xs, np.full_like(xs, y)]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    t = np.linspace(0.0, 1.0, n_seg)
    cols = cmap(t).copy()
    # Smooth comet-tail opacity ramp
    cols[:, 3] = 0.56 + 0.44 * (t ** 0.75)
    # Tapered width flaring from MD square to AI head
    lws = lw_start + (lw_end - lw_start) * (t ** 1.15)
    # Subtle white under-stroke for luminous separation
    lc_bg = LineCollection(
        segs,
        colors=[(1.0, 1.0, 1.0, 0.78)] * n_seg,
        linewidths=lws + 1.1,
        capstyle="round",
        zorder=zorder - 0.15,
    )
    ax.add_collection(lc_bg)
    lc = LineCollection(segs, colors=cols, linewidths=lws, capstyle="round", zorder=zorder)
    ax.add_collection(lc)


def draw_vertical_fade_ribbon(
    ax: plt.Axes,
    ext_x: np.ndarray,
    ext_y: np.ndarray,
    md_y: float,
    color_hex: str,
    alpha_top: float = 0.14,
    alpha_bot: float = 0.0,
    zorder: float = 1.1,
) -> None:
    """Draw a vertical-fade RGBA Pareto dominance ribbon clipped to the post-step frontier."""
    if len(ext_x) < 2:
        return
    # Build step-post vertices from frontier down to md_y
    verts: list[tuple[float, float]] = [(float(ext_x[0]), float(md_y))]
    for i in range(len(ext_x) - 1):
        verts.append((float(ext_x[i]), float(ext_y[i])))
        verts.append((float(ext_x[i + 1]), float(ext_y[i])))
    verts.append((float(ext_x[-1]), float(ext_y[-1])))
    verts.append((float(ext_x[-1]), float(md_y)))
    verts.append((float(ext_x[0]), float(md_y)))

    rgb = to_rgb(color_hex)
    y_max = float(np.max(ext_y))
    y_min = float(md_y)
    if y_max <= y_min + 1e-9:
        return

    # Build vertical RGBA gradient (row 0 = top/origin='upper' -> alpha_top, row -1 = md_y -> alpha_bot)
    n_h = 128
    grad_rgba = np.zeros((n_h, 4, 4), dtype=float)
    alphas = np.linspace(alpha_top, alpha_bot, n_h)
    grad_rgba[:, :, 0] = rgb[0]
    grad_rgba[:, :, 1] = rgb[1]
    grad_rgba[:, :, 2] = rgb[2]
    grad_rgba[:, :, 3] = alphas[:, None]

    # Use log-space extent safely via imshow in data coordinates
    path = MplPath(verts, closed=True)
    clip_patch = PathPatch(path, facecolor="none", edgecolor="none", lw=0.0, zorder=zorder)
    ax.add_patch(clip_patch)

    im = ax.imshow(
        grad_rgba,
        extent=[float(ext_x[0]), float(ext_x[-1]), y_min, y_max],
        aspect="auto",
        origin="upper",
        interpolation="bilinear",
        zorder=zorder,
    )
    im.set_clip_path(clip_patch)


def draw_lightning_icon(ax: plt.Axes, cx_axes: float, cy_data: float, w: float = 0.0085, h: float = 0.044, color: str = "#0B5CAD", zorder: float = 7) -> None:
    """Pure-vector lightning bolt polygon in blended (axes-x, data-y) coordinates."""
    tf = blended_transform_factory(ax.transAxes, ax.transData)
    pts = np.array(
        [
            [cx_axes + 0.12 * w, cy_data + 0.52 * h],
            [cx_axes - 0.52 * w, cy_data + 0.02 * h],
            [cx_axes - 0.02 * w, cy_data + 0.02 * h],
            [cx_axes - 0.22 * w, cy_data - 0.52 * h],
            [cx_axes + 0.54 * w, cy_data + 0.08 * h],
            [cx_axes + 0.04 * w, cy_data + 0.08 * h],
        ]
    )
    poly = Polygon(pts, closed=True, facecolor=color, edgecolor="none", transform=tf, zorder=zorder, clip_on=False)
    ax.add_patch(poly)


def draw_tier_diamond_icon(ax: plt.Axes, cx_axes: float, cy_data: float, w: float = 0.010, h: float = 0.042, color: str = "#D97706", zorder: float = 7) -> None:
    """Pure-vector 3-tier flame/diamond motif in blended (axes-x, data-y) coordinates."""
    tf = blended_transform_factory(ax.transAxes, ax.transData)
    tiers = [
        (1.00, 1.00, 0.30, "#F59E0B"),
        (0.70, 0.72, 0.60, color),
        (0.40, 0.44, 0.95, "#9A3412"),
    ]
    for sx, sy, alp, col in tiers:
        pts = np.array(
            [
                [cx_axes, cy_data + 0.52 * h * sy],
                [cx_axes + 0.52 * w * sx, cy_data],
                [cx_axes, cy_data - 0.52 * h * sy],
                [cx_axes - 0.52 * w * sx, cy_data],
            ]
        )
        poly = Polygon(pts, closed=True, facecolor=col, edgecolor="none", alpha=alp, transform=tf, zorder=zorder + (1.0 - sx), clip_on=False)
        ax.add_patch(poly)


def data_x_to_axes_x(ax: plt.Axes, x: float) -> float:
    lo, hi = ax.get_xlim()
    return (np.log10(x) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))


def build_fig2() -> tuple[Path, Path, list[dict[str, object]], list[dict[str, object]]]:
    apply_nature_style(dpi=300)
    ta = pd.read_csv(resolve_data_file("test_a_global_pareto.tsv"), sep="\t")

    fig = make_figure(width_mm=WIDTH_DOUBLE_MM, height_mm=146.0, dpi=300)

    # Stacked 2-row layout tuned for 183 x 146 mm canvas
    ax_a = fig.add_axes([0.076, 0.588, 0.896, 0.278])
    ax_b = fig.add_axes([0.272, 0.082, 0.478, 0.354])

    # =========================================================================
    # PANEL a: Global Compute-vs-Accuracy Pareto Frontier
    # =========================================================================
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.52, 7.8e6)
    ax_a.set_ylim(0.07, 1.105)

    # Background regime zones (luminous cool-to-warm chasm, ZERO diagonal hatch!)
    ax_a.axvspan(0.52, 7.5, color=PALETTE["navy_tint"], alpha=0.82, zorder=0, lw=0)

    cliff_cmap = LinearSegmentedColormap.from_list(
        "cliff_chasm",
        [(0.0, "#EBF3FC"), (0.34, "#F1F5F9"), (0.72, "#F6F8FB"), (1.0, "#FEF4E6")],
    )
    grad = np.linspace(0.0, 1.0, 256).reshape(1, -1)
    ax_a.imshow(
        grad,
        extent=[7.5, 1.0e4, 0.07, 1.035],
        aspect="auto",
        cmap=cliff_cmap,
        alpha=0.95,
        zorder=0.1,
        interpolation="bicubic",
    )
    ax_a.axvspan(1.0e4, 7.8e6, color=PALETTE["amber_tint"], alpha=0.38, zorder=0, lw=0)

    # Top pure-vector regime strip (y=1.035..1.105, NO emoji fonts!)
    ax_a.axvspan(0.52, 7.5, ymin=(1.035 - 0.07) / (1.105 - 0.07), ymax=1.0, color="#DCEBFB", alpha=0.98, zorder=0.6, lw=0)
    ax_a.axvspan(7.5, 1.0e4, ymin=(1.035 - 0.07) / (1.105 - 0.07), ymax=1.0, color="#EEF2F6", alpha=0.98, zorder=0.6, lw=0)
    ax_a.axvspan(1.0e4, 7.8e6, ymin=(1.035 - 0.07) / (1.105 - 0.07), ymax=1.0, color="#FDEBC8", alpha=0.95, zorder=0.6, lw=0)
    ax_a.axhline(1.035, color="#CBD5E1", linewidth=0.55, zorder=0.8)

    # Crisp subtle regime boundary dividers
    ax_a.axvline(7.5, color="#93C5FD", linewidth=0.65, linestyle="--", alpha=0.88, zorder=0.7)
    ax_a.axvline(1.0e4, color="#F59E0B", linewidth=0.65, linestyle="--", alpha=0.75, zorder=0.7)

    # Regime strip headers with pure-vector icons
    y_strip = 1.070
    ai_cx = data_x_to_axes_x(ax_a, np.sqrt(0.52 * 7.5))
    draw_lightning_icon(ax_a, ai_cx - 0.056, y_strip, w=0.0072, h=0.044, color=PALETTE["navy"], zorder=7.5)
    ax_a.text(
        ai_cx + 0.005,
        y_strip,
        "Stage-1 · 1.0–5.5 s",
        transform=blended_transform_factory(ax_a.transAxes, ax_a.transData),
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color=PALETTE["navy_dark"],
        zorder=7.5,
    )

    cliff_cx = data_x_to_axes_x(ax_a, np.sqrt(7.5 * 1.0e4))
    ax_a.text(
        cliff_cx,
        y_strip,
        "Compute gap ($10^3$–$10^5\\times$)",
        transform=blended_transform_factory(ax_a.transAxes, ax_a.transData),
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color=PALETTE["slate"],
        zorder=7.5,
    )

    md_cx = data_x_to_axes_x(ax_a, np.sqrt(1.0e4 * 7.8e6))
    draw_tier_diamond_icon(ax_a, md_cx - 0.088, y_strip, w=0.0095, h=0.044, color=PALETTE["amber"], zorder=7.5)
    ax_a.text(
        md_cx + 0.008,
        y_strip,
        "Explicit MD · days–months",
        transform=blended_transform_factory(ax_a.transAxes, ax_a.transData),
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color="#9A5200",
        zorder=7.5,
    )

    # FIXED layout collision: compute-gap arrow left edge at x=10.5, y=0.922 -> x=1.28e4, y=0.922
    ax_a.annotate(
        "",
        xy=(1.28e4, 0.922),
        xytext=(10.5, 0.922),
        arrowprops=dict(
            arrowstyle="<|-|>",
            color=PALETTE["navy_dark"],
            lw=0.92,
            mutation_scale=7.2,
        ),
        zorder=5.5,
    )
    ax_a.text(
        365.0,
        0.922,
        "$2.4\\times 10^3$–$7.9\\times 10^5\\times$ compute gap · no frontier gain",
        ha="center",
        va="center",
        fontsize=5.25,
        fontweight="bold",
        color=PALETTE["navy_dark"],
        bbox=dict(
            boxstyle="round,pad=0.20,rounding_size=0.35",
            facecolor=PALETTE["white"],
            edgecolor="#CBD5E1",
            linewidth=0.55,
            alpha=0.97,
        ),
        zorder=6.5,
    )

    # Grid lines (y only)
    ax_a.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.45, alpha=0.80, zorder=0.3)
    ax_a.set_axisbelow(True)

    series_specs = [
        {
            "atlas": "ATLAS",
            "benchmark": "MegaScale",
            "assay_group": "Stability",
            "label": "ATLAS MegaScale (k=5)",
            "color": PALETTE["teal"],
            "marker": "o",
            "ls": "-",
            "drop_label": "−0.451",
            "drop_x_mult": 1.48,
            "drop_ha": "left",
        },
        {
            "atlas": "mdCATH",
            "benchmark": "MegaScale",
            "assay_group": "Stability",
            "label": "mdCATH MegaScale (k=35)",
            "color": PALETTE["amber"],
            "marker": "s",
            "ls": "--",
            "drop_label": "−0.354",
            "drop_x_mult": 1.50,
            "drop_ha": "left",
        },
        {
            "atlas": "MISATO",
            "benchmark": "ProteinGym",
            "assay_group": "Abundance",
            "label": "MISATO PGym Abund. (k=22)",
            "color": PALETTE["navy"],
            "marker": "D",
            "ls": "-.",
            "drop_label": "−0.206",
            "drop_x_mult": 1.38,
            "drop_ha": "left",
        },
    ]

    # Store fast-AI series for the embedded linear zoom inset
    fast_ai_cache: list[tuple[dict[str, object], pd.DataFrame, np.ndarray, np.ndarray]] = []

    for sp in series_specs:
        sub = ta[
            (ta["atlas"] == sp["atlas"])
            & (ta["benchmark"] == sp["benchmark"])
            & (ta["assay_group"] == sp["assay_group"])
        ].sort_values("gpu_sec_per_domain")

        xs = sub["gpu_sec_per_domain"].to_numpy()
        ys = sub["mean_spearman_rho"].to_numpy()
        lo = sub["rho_ci_lo"].to_numpy()
        hi = sub["rho_ci_hi"].to_numpy()
        preds = sub["predictor"].to_list()

        # Subtle CI bars
        ax_a.vlines(xs, lo, hi, color=sp["color"], alpha=0.19, linewidth=0.70, zorder=2)

        # Pareto front (excluding 3T slope)
        non_3t = np.array([p != "slope_mdcath_320_379" for p in preds])
        fx = xs[non_3t]
        fy = ys[non_3t]
        f_idx = pareto_front_indices(fx, fy)
        px = fx[f_idx]
        py = fy[f_idx]
        fast_ai_cache.append((sp, sub[sub["gpu_sec_per_domain"] <= 6.2].copy(), px[px <= 6.2], py[px <= 6.2]))

        md_rows = sub[sub["tier"] == "Explicit_MD"]
        if len(md_rows) > 0:
            md_x = float(md_rows["gpu_sec_per_domain"].iloc[0])
            md_y = float(md_rows["mean_spearman_rho"].iloc[0])
            ext_x = np.append(px, md_x)
            ext_y = np.append(py, py[-1])

            # Vertical-fade Pareto dominance ribbon down to MD baseline
            draw_vertical_fade_ribbon(
                ax_a,
                ext_x,
                ext_y,
                md_y,
                color_hex=sp["color"],
                alpha_top=0.14,
                alpha_bot=0.0,
                zorder=1.15,
            )
            # Crisp white under-stroke on Fast-AI ascent curve
            ax_a.plot(
                px,
                py,
                color=PALETTE["white"],
                linewidth=2.85,
                linestyle="-",
                solid_capstyle="round",
                alpha=0.88,
                zorder=2.9,
            )
            # Ascent frontier segment (bold)
            ax_a.plot(
                px,
                py,
                color=sp["color"],
                linewidth=1.50,
                linestyle=sp["ls"],
                alpha=0.94,
                zorder=3.2,
            )
            # Flat zero-gain tail across Compute Cliff
            ax_a.plot(
                [px[-1], md_x],
                [py[-1], py[-1]],
                color=sp["color"],
                linewidth=1.15,
                linestyle=sp["ls"],
                alpha=0.60,
                zorder=3.0,
            )

            # Direct vertical Δρ drop-loss bracket at MD point
            bx = md_x * sp["drop_x_mult"]
            if sp["atlas"] == "ATLAS":
                bx = md_x * 1.62
            elif sp["atlas"] == "mdCATH":
                bx = md_x * 1.56
            else:
                bx = md_x * 1.48
            tick_lo = bx / 1.18
            tick_hi = bx * 1.18
            # Dotted connector from MD point to bottom bracket tick
            ax_a.plot([md_x, bx], [md_y, md_y], color=sp["color"], lw=0.50, ls=":", alpha=0.55, zorder=2.3)
            ax_a.plot([md_x, bx], [py[-1], py[-1]], color=sp["color"], lw=0.50, ls=":", alpha=0.55, zorder=2.3)
            # Main vertical bracket stem + end ticks
            ax_a.plot([bx, bx], [md_y, py[-1]], color=sp["color"], lw=0.90, alpha=0.82, zorder=3.6)
            ax_a.plot([tick_lo, tick_hi], [md_y, md_y], color=sp["color"], lw=0.85, alpha=0.82, zorder=3.6)
            ax_a.plot([tick_lo, tick_hi], [py[-1], py[-1]], color=sp["color"], lw=0.85, alpha=0.82, zorder=3.6)
            # Exact Δρ drop label centered beside bracket
            by_mid = 0.5 * (md_y + py[-1])
            if sp["atlas"] == "ATLAS":
                by_mid = 0.645
            elif sp["atlas"] == "mdCATH":
                by_mid = 0.575
            else:
                by_mid = 0.415
            ax_a.text(
                bx * 1.15,
                by_mid,
                sp["drop_label"],
                ha="left",
                va="center",
                fontsize=5.05,
                fontweight="bold",
                color=sp["color"],
                bbox=dict(
                    boxstyle="round,pad=0.12,rounding_size=0.25",
                    facecolor=PALETTE["white"],
                    edgecolor=sp["color"],
                    linewidth=0.40,
                    alpha=0.92,
                ),
                zorder=7.2,
            )
        else:
            ax_a.plot(px, py, color=sp["color"], linewidth=1.4, linestyle=sp["ls"], alpha=0.88, zorder=3.2)

        # Plot all points
        for x, y, p, tier in zip(xs, ys, preds, sub["tier"]):
            if p == "slope_mdcath_320_379":
                continue
            is_pareto = (x in px) and (y in py)
            is_fusion_md = tier == "ParamFree_MD_AI_Fusion"
            if is_fusion_md:
                ax_a.scatter(
                    x,
                    y,
                    s=24,
                    marker="^",
                    facecolor=PALETTE["white"],
                    edgecolor=sp["color"],
                    linewidth=0.95,
                    zorder=5,
                )
            else:
                ms = 5.3 if is_pareto else 3.6
                ax_a.scatter(
                    x,
                    y,
                    s=ms**2,
                    marker=sp["marker"],
                    facecolor=sp["color"],
                    edgecolor=PALETTE["white"],
                    linewidth=0.55,
                    alpha=0.96 if is_pareto else 0.68,
                    zorder=5 if is_pareto else 4,
                )

    # Anti-Pareto extreme: 3-T Melt Slope (mdCATH) with glowing concentric plum halo + badge
    slope_row = ta[
        (ta["predictor"] == "slope_mdcath_320_379")
        & (ta["atlas"] == "mdCATH")
        & (ta["benchmark"] == "MegaScale")
    ]
    sx = float(slope_row["gpu_sec_per_domain"].iloc[0])
    sy = float(slope_row["mean_spearman_rho"].iloc[0])
    slo = float(slope_row["rho_ci_lo"].iloc[0])
    shi = float(slope_row["rho_ci_hi"].iloc[0])

    ax_a.vlines(sx, slo, shi, color=PALETTE["plum"], alpha=0.62, linewidth=0.95, zorder=4.5)
    ax_a.scatter(sx, sy, s=250, marker="o", facecolor=PALETTE["plum"], edgecolor="none", alpha=0.11, zorder=5.8)
    ax_a.scatter(
        sx,
        sy,
        s=105,
        marker="o",
        facecolor=PALETTE["plum_tint"],
        edgecolor=PALETTE["plum"],
        linewidth=0.78,
        alpha=0.94,
        zorder=6.0,
    )
    ax_a.scatter(
        sx,
        sy,
        s=46,
        marker="X",
        facecolor=PALETTE["plum"],
        edgecolor=PALETTE["white"],
        linewidth=0.65,
        zorder=7.0,
    )
    ax_a.annotate(
        f"3T Melt Slope ({sy:.3f})\nPareto-dominated · $4.3\\times 10^6$ GPU-s",
        xy=(sx * 0.78, sy),
        xytext=(1.75e6, 0.165),
        ha="right",
        va="center",
        fontsize=5.15,
        fontweight="bold",
        color=PALETTE["plum"],
        bbox=dict(
            boxstyle="round,pad=0.22,rounding_size=0.35",
            facecolor=PALETTE["plum_tint"],
            edgecolor=PALETTE["plum"],
            linewidth=0.62,
        ),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["plum"], lw=0.75, mutation_scale=7.0),
        zorder=8.5,
    )

    # De-crowded main-axis direct labels (Fast-AI micro-labels moved into ax_in zoom inset!)
    direct_labels = [
        (2.40, 0.864, "ThermoMPNN† (0.859)", PALETTE["teal"], "left", "bottom"),
        (2.40, 0.756, "ThermoMPNN† (0.745)", PALETTE["amber"], "left", "bottom"),
        # MD regime labels
        (1.62e5, 0.362, "ATLAS 300 K\n(0.408)", PALETTE["teal"], "center", "top"),
        (1.38e6, 0.335, "mdCATH 320 K\n(0.391)", PALETTE["amber"], "center", "top"),
        (1.22e4, 0.270, "MISATO 10 ns\n(0.315)", PALETTE["navy"], "center", "top"),
        (1.48e5, 0.892, "TMPNN+ATLAS (0.738)", PALETTE["teal"], "center", "bottom"),
    ]
    for lx, ly, ltxt, lcol, ha, va in direct_labels:
        ax_a.text(
            lx,
            ly,
            ltxt,
            ha=ha,
            va=va,
            fontsize=5.2,
            fontweight="bold" if "ThermoMPNN" in ltxt else "normal",
            color=lcol,
            path_effects=HALO,
            zorder=9,
        )

    # =========================================================================
    # Embedded Fast-AI linear zoom inset (ax_in) tucked in Compute Cliff cavity
    # =========================================================================
    in_rect = [0.296, 0.618, 0.244, 0.116]
    # Frame padding encloses left y-ticks and bottom x-ticks cleanly inside card
    card_x0 = in_rect[0] - 0.022
    card_y0 = in_rect[1] - 0.020
    card_w = in_rect[2] + 0.028
    card_h = in_rect[3] + 0.026
    # Subtle drop-shadow + rounded white card behind inset
    shadow = FancyBboxPatch(
        (card_x0 + 0.003, card_y0 - 0.0035),
        card_w,
        card_h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor="#94A3B8",
        edgecolor="none",
        alpha=0.22,
        transform=fig.transFigure,
        zorder=7.0,
    )
    frame = FancyBboxPatch(
        (card_x0, card_y0),
        card_w,
        card_h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=PALETTE["white"],
        edgecolor="#94A3B8",
        linewidth=0.65,
        alpha=0.98,
        transform=fig.transFigure,
        zorder=7.2,
    )
    fig.patches.extend([shadow, frame])

    # Dashed connector from Fast-AI zone right edge to inset left edge (in figure coords)
    bbox_a = ax_a.get_position()
    x_zone_r = bbox_a.x0 + bbox_a.width * data_x_to_axes_x(ax_a, 6.15)
    y_data_to_fig = lambda yv: bbox_a.y0 + bbox_a.height * ((yv - 0.07) / (1.105 - 0.07))
    fig.add_artist(
        Line2D(
            [x_zone_r, card_x0],
            [y_data_to_fig(0.84), card_y0 + card_h - 0.008],
            transform=fig.transFigure,
            color="#64748B",
            lw=0.55,
            ls=(0, (2.2, 2.0)),
            alpha=0.72,
            zorder=6.8,
        )
    )
    fig.add_artist(
        Line2D(
            [x_zone_r, card_x0],
            [y_data_to_fig(0.32), card_y0 + 0.008],
            transform=fig.transFigure,
            color="#64748B",
            lw=0.55,
            ls=(0, (2.2, 2.0)),
            alpha=0.72,
            zorder=6.8,
        )
    )

    ax_in = fig.add_axes(in_rect, zorder=8.0)
    ax_in.set_facecolor("#FBFDFF")
    ax_in.set_xlim(0.72, 6.22)
    ax_in.set_ylim(0.28, 0.93)
    ax_in.yaxis.grid(True, color=PALETTE["grid"], lw=0.35, alpha=0.75, zorder=0)
    ax_in.set_axisbelow(True)

    # Tiny inset title inside top-right corner
    ax_in.text(
        0.975,
        0.93,
        "Fast-AI linear zoom (s)",
        transform=ax_in.transAxes,
        ha="right",
        va="top",
        fontsize=4.55,
        fontweight="bold",
        color=PALETTE["slate"],
        zorder=6,
    )

    for sp, fsub, fpx, fpy in fast_ai_cache:
        ax_in.plot(fpx, fpy, color=PALETTE["white"], lw=2.0, alpha=0.85, zorder=2.2)
        ax_in.plot(fpx, fpy, color=sp["color"], lw=1.05, ls=sp["ls"], alpha=0.92, zorder=2.5)
        for _, row in fsub.iterrows():
            x = float(row["gpu_sec_per_domain"])
            y = float(row["mean_spearman_rho"])
            if y < 0.28 or y > 0.92:
                continue
            is_par = (x in fpx) and (y in fpy)
            ax_in.scatter(
                x,
                y,
                s=16 if is_par else 9,
                marker=sp["marker"],
                facecolor=sp["color"],
                edgecolor=PALETTE["white"],
                linewidth=0.40,
                alpha=0.96 if is_par else 0.72,
                zorder=4 if is_par else 3,
            )

    # Clean staggered direct labels inside linear zoom inset (no overlaps!)
    inset_labels = [
        (1.00, 0.728, "RSA", PALETTE["teal"], "center", "bottom"),
        (2.00, 0.858, "TMPNN†", PALETTE["teal"], "center", "bottom"),
        (3.50, 0.340, "ESM-2", PALETTE["navy"], "center", "top"),
        (4.50, 0.625, "SaProt", PALETTE["teal"], "center", "bottom"),
        (5.50, 0.752, "RSA+SaProt", PALETTE["teal"], "center", "bottom"),
    ]
    # Use crisp minimal offsets with white halos
    ax_in.text(0.95, 0.725, "RSA", ha="center", va="bottom", fontsize=4.4, color=PALETTE["ink"], fontweight="bold", path_effects=HALO_SOFT, zorder=6)
    ax_in.text(2.15, 0.856, "TMPNN†", ha="left", va="center", fontsize=4.4, color=PALETTE["teal"], fontweight="bold", path_effects=HALO_SOFT, zorder=6)
    ax_in.text(3.50, 0.348, "ESM-2", ha="center", va="top", fontsize=4.35, color=PALETTE["navy"], path_effects=HALO_SOFT, zorder=6)
    ax_in.text(4.48, 0.630, "SaProt", ha="center", va="bottom", fontsize=4.35, color=PALETTE["slate"], path_effects=HALO_SOFT, zorder=6)
    ax_in.text(5.52, 0.762, "RSA+SaProt", ha="center", va="bottom", fontsize=4.25, color=PALETTE["amber"], fontweight="bold", path_effects=HALO_SOFT, zorder=6)

    ax_in.set_xticks([1, 2, 3, 4, 5, 6])
    ax_in.set_xticklabels(["1", "2", "3", "4", "5", "6"], fontsize=4.35, color=PALETTE["slate"])
    ax_in.set_yticks([0.4, 0.6, 0.8])
    ax_in.set_yticklabels(["0.4", "0.6", "0.8"], fontsize=4.35, color=PALETTE["slate"])
    ax_in.tick_params(axis="both", which="major", length=1.8, width=0.45, pad=1.2, color=PALETTE["slate"])
    despine_clean(ax_in, top=True, right=True, linewidth=0.45, color="#94A3B8")

    # Secondary top human-time axis
    ax_top = ax_a.twiny()
    ax_top.set_xscale("log")
    ax_top.set_xlim(ax_a.get_xlim())
    time_ticks = [1, 60, 3600, 86400, 604800, 2592000]
    time_labels = ["1 s", "1 min", "1 h", "1 d", "1 wk", "1 mo"]
    ax_top.set_xticks(time_ticks)
    ax_top.set_xticklabels(time_labels, fontsize=5.7, color=PALETTE["slate"])
    ax_top.set_xticks([], minor=True)
    ax_top.spines["top"].set_linewidth(0.55)
    ax_top.spines["top"].set_color(PALETTE["slate"])
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="major", length=2.4, pad=1.8, color=PALETTE["slate"])

    ax_a.set_xlabel("Marginal compute cost per protein domain (GPU-s, $\\log_{10}$ scale)", fontsize=6.5, labelpad=2.4)
    ax_a.set_ylabel("Mean Spearman ρ", fontsize=6.7, labelpad=3.0)
    ax_a.set_xticks([1, 10, 1e2, 1e3, 1e4, 1e5, 1e6])
    ax_a.set_xticklabels(["$10^0$", "$10^1$", "$10^2$", "$10^3$", "$10^4$", "$10^5$", "$10^6$"], fontsize=5.9)
    ax_a.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_a.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], fontsize=5.9)
    despine_clean(ax_a, top=True, right=True)

    # Panel a declarative title + letter
    add_panel_label(ax_a, "a", x=-0.072, y=1.185)
    ax_a.text(
        0.0,
        1.195,
        "AI dominates explicit MD across 6 orders of magnitude of compute",
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["ink"],
        clip_on=False,
    )

    # Top 4-item legend
    leg_handles = [
        Line2D(
            [0],
            [0],
            color=sp["color"],
            marker=sp["marker"],
            linestyle=sp["ls"],
            markersize=4.3,
            linewidth=1.2,
            label=sp["label"],
        )
        for sp in series_specs
    ] + [
        Line2D(
            [0],
            [0],
            color=PALETTE["slate"],
            marker="^",
            linestyle="none",
            markerfacecolor=PALETTE["white"],
            markersize=4.2,
            label="MD+AI fusion",
        )
    ]
    ax_a.legend(
        handles=leg_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.078),
        ncol=4,
        frameon=False,
        fontsize=5.75,
        handlelength=1.7,
        columnspacing=1.15,
    )

    # =========================================================================
    # PANEL b: 14-Stratum Comet-Tail Dumbbell Leaderboard (ordered by Δρ)
    # =========================================================================
    rows = []
    for (atlas, benchmark, assay_group), grp in ta.groupby(["atlas", "benchmark", "assay_group"]):
        k_val = int(grp["n_clusters"].iloc[0])
        stage1_pool = grp[grp["tier"].isin(["1s_Static", "2_5s_AI", "ParamFree_Static_AI_Fusion"])]
        s1_best = stage1_pool.loc[stage1_pool["mean_spearman_rho"].idxmax()]
        md_pool = grp[grp["tier"] == "Explicit_MD"]
        md_best = md_pool.loc[md_pool["mean_spearman_rho"].idxmax()]
        fusion_pool = grp[grp["tier"] == "ParamFree_MD_AI_Fusion"]
        f_rho = float(fusion_pool["mean_spearman_rho"].max()) if len(fusion_pool) > 0 else np.nan
        s1_rho = float(s1_best["mean_spearman_rho"])
        md_rho = float(md_best["mean_spearman_rho"])
        delta_rho = s1_rho - md_rho
        leader_name = nice_predictor_name(str(s1_best["predictor"]))
        # Label lock: dagger ONLY on MegaScale ThermoMPNN rows (3 total), bare on FireProtDB (2 total)
        if benchmark == "MegaScale" and leader_name == "ThermoMPNN":
            leader_name = "ThermoMPNN†"
        rows.append(
            {
                "atlas": atlas,
                "benchmark": benchmark,
                "assay_group": assay_group,
                "k": k_val,
                "label": f"{short_stratum_label(benchmark, assay_group)} (k={k_val})",
                "s1_rho": s1_rho,
                "md_rho": md_rho,
                "fusion_rho": f_rho,
                "delta_rho": delta_rho,
                "delta_fusion": f_rho - s1_rho if np.isfinite(f_rho) else np.nan,
                "leader": leader_name,
            }
        )
    df_lb = pd.DataFrame(rows).sort_values("delta_rho", ascending=True).reset_index(drop=True)
    med_delta = float(df_lb["delta_rho"].median())

    atlas_pill = {
        "ATLAS": (PALETTE["teal_tint"], PALETTE["teal"], PALETTE["teal"]),
        "mdCATH": (PALETTE["amber_tint"], "#9A5200", PALETTE["amber"]),
        "MISATO": (PALETTE["navy_tint"], PALETTE["navy_dark"], PALETTE["navy"]),
    }
    bar_cmap = LinearSegmentedColormap.from_list("md_to_ai", ["#E69F00", "#5A8FA8", "#0B5CAD"])
    delta_cmap = LinearSegmentedColormap.from_list(
        "fig5_delta",
        ["#DBEAFE", "#93C5FD", "#3B82F6", "#1D6FA5", "#0B4F94"],
    )
    delta_norm = Normalize(vmin=0.05, vmax=0.50)

    y_pos = np.arange(len(df_lb))
    ax_b.set_xlim(-0.05, 0.94)
    ax_b.set_ylim(-0.68, len(df_lb) - 0.25)

    # Crisp luminous alternating row banding (#F1F6FB)
    for yi in y_pos:
        if yi % 2 == 1:
            ax_b.axhspan(yi - 0.42, yi + 0.42, color="#F1F6FB", alpha=0.95, zorder=0, lw=0)

    ax_b.axvline(0.0, color="#CBD5E1", linewidth=0.55, zorder=1)
    ax_b.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.4, alpha=0.80, zorder=0.5)
    ax_b.set_axisbelow(True)

    tf_y = ax_b.get_yaxis_transform()
    track_x0 = 1.022
    track_w = 0.168
    track_h = 0.54
    leader_x = track_x0 + track_w + 0.032

    for yi, r in df_lb.iterrows():
        # 28-segment tapered comet-tail gradient bar
        draw_gradient_bar(
            ax_b,
            r["md_rho"],
            r["s1_rho"],
            yi,
            cmap=bar_cmap,
            n_seg=28,
            lw_start=1.15,
            lw_end=3.85,
            zorder=2.2,
        )

        # Best explicit MD marker (gold square)
        ax_b.scatter(
            r["md_rho"],
            yi,
            s=27,
            marker="s",
            facecolor=PALETTE["amber_gold"],
            edgecolor=PALETTE["white"],
            linewidth=0.65,
            zorder=4.5,
        )
        # 3-layer glowing navy AI head (#0B5CAD)
        ax_b.scatter(
            r["s1_rho"],
            yi,
            s=115,
            marker="o",
            facecolor=PALETTE["navy"],
            edgecolor="none",
            alpha=0.14,
            zorder=4.7,
        )
        ax_b.scatter(
            r["s1_rho"],
            yi,
            s=62,
            marker="o",
            facecolor=PALETTE["navy"],
            edgecolor="none",
            alpha=0.28,
            zorder=4.9,
        )
        ax_b.scatter(
            r["s1_rho"],
            yi,
            s=32,
            marker="o",
            facecolor=PALETTE["navy"],
            edgecolor=PALETTE["white"],
            linewidth=0.75,
            zorder=5.2,
        )

        # Fusion edge triangle (raised offset threshold 0.036, y_off=0.29)
        if np.isfinite(r["fusion_rho"]):
            y_off = 0.29 if abs(r["delta_fusion"]) < 0.036 else 0.0
            if y_off > 0:
                ax_b.plot(
                    [r["fusion_rho"], r["fusion_rho"]],
                    [yi, yi + y_off],
                    color=PALETTE["magenta"],
                    lw=0.60,
                    alpha=0.78,
                    zorder=6.0,
                )
            ax_b.scatter(
                r["fusion_rho"],
                yi + y_off,
                s=22,
                marker="^",
                facecolor=PALETTE["white"],
                edgecolor=PALETTE["magenta"],
                linewidth=1.0,
                zorder=6.5,
            )

        # Far-left atlas color rail + compact atlas pill + stratum label
        bg, fg, rail_col = atlas_pill[r["atlas"]]
        rail = FancyBboxPatch(
            (-0.525, yi - 0.36),
            0.013,
            0.72,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=rail_col,
            edgecolor="none",
            transform=tf_y,
            clip_on=False,
            zorder=8,
        )
        ax_b.add_patch(rail)

        ax_b.text(
            -0.440,
            yi,
            r["atlas"],
            transform=tf_y,
            ha="center",
            va="center",
            fontsize=5.0,
            fontweight="bold",
            color=fg,
            bbox=dict(boxstyle="round,pad=0.14,rounding_size=0.28", facecolor=bg, edgecolor="none"),
            clip_on=False,
            zorder=8,
        )
        ax_b.text(
            -0.016,
            yi,
            r["label"],
            transform=tf_y,
            ha="right",
            va="center",
            fontsize=5.6,
            color=PALETTE["ink"],
            clip_on=False,
            zorder=8,
        )

        # Right-hand inline continuous Δρ heat-bar track + proportional fill + WCAG value
        d_val = float(r["delta_rho"])
        frac = float(np.clip(d_val / 0.52, 0.14, 1.0))
        bar_col = to_hex(delta_cmap(delta_norm(d_val)))
        bar_ec = to_hex(delta_cmap(min(1.0, delta_norm(d_val) + 0.15)))

        track_bg = FancyBboxPatch(
            (track_x0, yi - track_h / 2.0),
            track_w,
            track_h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor="#EEF2F6",
            edgecolor="#DCE3EB",
            linewidth=0.40,
            transform=tf_y,
            clip_on=False,
            zorder=6,
        )
        ax_b.add_patch(track_bg)

        fill_bar = FancyBboxPatch(
            (track_x0, yi - track_h / 2.0),
            track_w * frac,
            track_h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor=bar_col,
            edgecolor=bar_ec,
            linewidth=0.35,
            transform=tf_y,
            clip_on=False,
            zorder=7,
        )
        ax_b.add_patch(fill_bar)

        # Place high-contrast value inside bar when wide enough, else dark ink on track
        if frac >= 0.56:
            txt_x = track_x0 + track_w * frac * 0.5
            txt_ha = "center"
            txt_col = auto_text_color(bar_col)
        else:
            txt_x = track_x0 + track_w * frac + 0.012
            txt_ha = "left"
            txt_col = PALETTE["ink"]
        ax_b.text(
            txt_x,
            yi,
            f"+{d_val:.3f}",
            transform=tf_y,
            ha=txt_ha,
            va="center",
            fontsize=5.0,
            fontweight="bold",
            color=txt_col,
            clip_on=False,
            zorder=9,
        )

        ax_b.text(
            leader_x,
            yi,
            r["leader"],
            transform=tf_y,
            ha="left",
            va="center",
            fontsize=5.55,
            fontweight="bold" if "ThermoMPNN†" in r["leader"] else "normal",
            color=PALETTE["ink"],
            clip_on=False,
            zorder=8,
        )

    # Column headers above right table
    ax_b.text(
        track_x0 + track_w / 2.0,
        len(df_lb) - 0.14,
        "Δρ (AI − MD)",
        transform=tf_y,
        ha="center",
        va="bottom",
        fontsize=5.45,
        fontweight="bold",
        color=PALETTE["slate"],
        clip_on=False,
    )
    ax_b.text(
        leader_x,
        len(df_lb) - 0.14,
        "Stage-1 leader",
        transform=tf_y,
        ha="left",
        va="bottom",
        fontsize=5.45,
        fontweight="bold",
        color=PALETTE["slate"],
        clip_on=False,
    )

    ax_b.set_yticks([])
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=5.9)
    ax_b.set_xlabel("Mean Spearman ρ (all 14 strata ordered by Δρ = Stage-1 − Best explicit MD)", fontsize=6.4, labelpad=2.4)
    despine_clean(ax_b, top=True, right=True, left=True)

    # Panel b declarative title + upgraded summary badge + letter
    add_panel_label(ax_b, "b", x=-0.525, y=1.105)
    ax_b.text(
        -0.478,
        1.112,
        "Stage-1 AI wins 14/14 strata by +0.079 to +0.486 (≤5.5 s)",
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.15,
        fontweight="bold",
        color=PALETTE["ink"],
        clip_on=False,
    )
    draw_pill_badge(
        ax_b,
        1.425,
        1.132,
        f"14/14 strata · median +{med_delta:.3f}",
        facecolor=PALETTE["teal_tint"],
        edgecolor=PALETTE["teal"],
        textcolor=PALETTE["teal"],
        fontsize=5.15,
        pad=0.18,
        linewidth=0.55,
        ha="right",
    )

    # Compact legend cleanly above dumbbell bars
    lb_leg = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PALETTE["amber_gold"], markeredgecolor=PALETTE["white"], markersize=5.0, label="Best explicit MD"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["navy"], markeredgecolor=PALETTE["white"], markersize=5.2, label="Stage-1 leader (≤5.5 s)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=PALETTE["white"], markeredgecolor=PALETTE["magenta"], markeredgewidth=1.0, markersize=4.7, label="Param-free MD+AI fusion"),
    ]
    ax_b.legend(
        handles=lb_leg,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.012),
        ncol=3,
        frameon=False,
        fontsize=5.55,
        handletextpad=0.35,
        columnspacing=0.95,
    )

    # Footnote explaining ThermoMPNN†
    fig.text(
        0.02,
        0.011,
        "†ThermoMPNN was trained on MegaScale stability data; non-MegaScale strata reflect zero-shot transfer.",
        fontsize=5.15,
        color=PALETTE["slate"],
        ha="left",
        va="bottom",
    )

    clipped = check_canvas_clipping(fig)
    pdf_path, png_path, overlaps = save_figure(fig, OUT_DIR, "fig_ncs_2", dpi=300, check_overlaps=True)
    plt.close(fig)

    # Quick label-check printout
    n_dag = sum(lbl == "ThermoMPNN†" for lbl in df_lb["leader"])
    n_bare = sum(lbl == "ThermoMPNN" for lbl in df_lb["leader"])
    print(f"[label lock] ThermoMPNN†={n_dag} (expect 3), ThermoMPNN={n_bare} (expect 2), max Δρ=+{df_lb['delta_rho'].max():.3f}, median Δρ=+{med_delta:.3f}")
    return pdf_path, png_path, overlaps, clipped


if __name__ == "__main__":
    pdf, png, ov, clip = build_fig2()
    print(f"Saved: {pdf}")
    print(f"Saved: {png}")
    print(f"Overlap count: {len(ov)}")
    for item in ov:
        print("  OVERLAP:", item)
    print(f"Clipping count: {len(clip)}")
    for item in clip:
        print("  CLIP:", item)
