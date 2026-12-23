#!/usr/bin/env python3
"""
Main Figure 3 v3.3 (183 x 136 mm, panels a, b, c, d) — Fig. 5 luminous aesthetic
with embedded pure-vector biophysical micro-schematics:
  a. Cross-FF transfer forest plot:
     - 12-strip luminous gradient TOST ±0.03 corridor, grouped swimlanes
     - Jewel-toned forest dots with haloed CIs
     - Exact panel title "Cross-FF transfer (0/8 equiv. · 6 testable, 2 k=2)"
       positioned cleanly left of bold panel label b
     - Icon A: 3-force-field divergence glyph (C22* / C36m / AMBER)
  b. Buried-core covariate absorption ladder (RSA < 0.20):
     - Dual-layer translucent 95% CI ribbons (outer full + inner core band)
     - 10-band gradient-shaded −74% ThermoMPNN absorption wedge & arrow
     - 3-ring luminous amber spotlight halo on MISATO +0.079 (q=0.030*, sf p=0.080)
     - Icon B: Protein cross-section (surface ring + dark buried core + amber spark)
  c. Paired holo-pocket forest plot (MISATO holo ≤ 6 Å):
     - Sleek M1 → M4 paired drop connectors (−21%, −32%) with haloed CIs
     - Icon C: Ligand-in-pocket ≤ 6 Å shell with hexagon ligand
  d. Apo-MD reference spotlight (R30-A02 upgraded honest summary / raincloud):
     - Whisper-light cool-slate horizontal swimlanes behind ACT_SITE & BINDING
       balancing the highlighted amber METAL (ion-free) band
     - "Null (0)" micro-pill header mirroring Panel a's "TOST ±0.03" pill
     - Rounded status pill badges aligned on exact x=0.222 spine with METAL card
     - Clean dotted leaders from haloed 0.0 hollow anchor circles to pill edges
     - Outer CI glow + crisp end-caps on METAL [+0.027, +0.202]
     - Full from_raw=True dynamic bootstrap raincloud support preserved
     - Icon D: Tetrahedral metal-coordination site inside the amber METAL band

Single-meaning color semantics: #D97706 amber ONLY for q < 0.05 positive MD niches.
Preserves # OFFLINE_AGENT_DATA_HOOK for uniprot_apo_site_residuals.tsv.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, RegularPolygon, Wedge

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fig_style_ncs import (  # noqa: E402
    PALETTE,
    WIDTH_DOUBLE_MM,
    add_panel_label,
    apply_nature_style,
    check_canvas_clipping,
    despine_clean,
    draw_raincloud,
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
OUT_DIR = Path(os.environ.get("MELTSLOPE_OUT_DIR", str(SCRIPT_DIR.parent / "figures")))

# White halo stroke ONLY for optional minor numeric labels (NEVER on required label strings)
HALO = [pe.withStroke(linewidth=2.3, foreground=PALETTE["white"])]


def resolve_data_file(filename: str) -> Path:
    candidates = [
        DATA_DIR / filename,
        SCRIPT_DIR.parent / "data" / filename,
        SCRIPT_DIR.parent / "downloads" / filename,
        Path(str(SCRIPT_DIR.parent / "results" / "ncs_v7")) / filename,
        Path.cwd() / "downloads" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {filename}. Checked: {candidates}")


def load_or_reconstruct_uniprot_site_points() -> dict[str, dict[str, object]]:
    """
    OFFLINE_AGENT_DATA_HOOK:
    Search DATA_DIR and SCRIPT_DIR.parent / "data" for raw per-domain UniProt
    thermal-slope residual tables (`uniprot_apo_site_residuals.tsv` or
    `apo_uniprot_site_residuals.tsv`, columns: `site_class`, `residual_diff`).

    - When raw data IS found (`from_raw=True`): compute exact mean and 95%
      bootstrap CI dynamically (fixing latent KeyError) and plot full rainclouds.
    - When raw data IS absent (`from_raw=False`): return ONLY verified summary
      statistics for METAL (+0.095, 95% CI [+0.027, +0.202], q=0.024, 14/16 > 0,
      n=16 domains) and null indicators for ACT_SITE (n=16) / BINDING (n=28).
      NO synthetic jittered dots, NO synthetic KDE half-violins, and NO invented
      null CI bars are generated or plotted.
    """
    candidate_names = [
        "uniprot_apo_site_residuals.tsv",
        "apo_uniprot_site_residuals.tsv",
    ]
    candidate_dirs = [DATA_DIR, SCRIPT_DIR.parent / "data"]
    raw_path = None
    for d in candidate_dirs:
        for name in candidate_names:
            cand = d / name
            if cand.exists():
                raw_path = cand
                break
        if raw_path is not None:
            break

    if raw_path is not None:
        df = pd.read_csv(raw_path, sep="\t")
        rng = np.random.default_rng(42)
        out: dict[str, dict[str, object]] = {}
        for cls, default_n in [("METAL", 16), ("ACT_SITE", 16), ("BINDING", 28)]:
            vals = df.loc[df["site_class"] == cls, "residual_diff"].dropna().to_numpy(dtype=float)
            if len(vals) > 0:
                mean_v = float(np.mean(vals))
                if len(vals) >= 2:
                    boots = rng.choice(vals, size=(10000, len(vals)), replace=True).mean(axis=1)
                    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
                else:
                    ci_lo, ci_hi = mean_v, mean_v
                n_pos = int(np.sum(vals > 0))
                out[cls] = {
                    "vals": vals,
                    "mean": mean_v,
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "n": len(vals),
                    "n_pos": n_pos,
                    "q": 0.024 if cls == "METAL" else None,
                    "pos_frac": f"{n_pos}/{len(vals)} > 0" if cls == "METAL" else "ns",
                    "sig": cls == "METAL",
                    "from_raw": True,
                }
            else:
                out[cls] = {
                    "vals": None,
                    "mean": None,
                    "ci_lo": None,
                    "ci_hi": None,
                    "n": default_n,
                    "q": None,
                    "pos_frac": "ns",
                    "sig": False,
                    "from_raw": False,
                }
        return out

    return {
        "METAL": {
            "vals": None,
            "mean": 0.095,
            "ci_lo": 0.027,
            "ci_hi": 0.202,
            "n": 16,
            "q": 0.024,
            "pos_frac": "14/16 > 0",
            "sig": True,
            "from_raw": False,
        },
        "ACT_SITE": {
            "vals": None,
            "mean": None,
            "ci_lo": None,
            "ci_hi": None,
            "n": 16,
            "q": None,
            "pos_frac": "ns",
            "sig": False,
            "from_raw": False,
        },
        "BINDING": {
            "vals": None,
            "mean": None,
            "ci_lo": None,
            "ci_hi": None,
            "n": 28,
            "q": None,
            "pos_frac": "ns",
            "sig": False,
            "from_raw": False,
        },
    }

# =============================================================================
# Pure-Vector Biophysical Micro-Schematic Icons
# =============================================================================
def _prep_icon_ax(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.patch.set_alpha(0.0)


def draw_icon_a_3ff(fig: plt.Figure, rect: list[float]) -> plt.Axes:
    """Icon A: 3-force-field divergence glyph (C22* / C36m / AMBER)."""
    ax = fig.add_axes(rect, zorder=15)
    _prep_icon_ax(ax)

    # Subtle rounded pill backing so the glyph reads crisply against gridlines
    ax.add_patch(
        FancyBboxPatch(
            (0.01, 0.01),
            0.98,
            0.98,
            boxstyle="round,pad=0.0,rounding_size=0.14",
            facecolor=PALETTE["white"],
            edgecolor="#DBEAFE",
            linewidth=0.45,
            alpha=0.90,
            zorder=0,
        )
    )

    # Subtle divergence dotted rays outward from centroid
    cx, cy = 0.50, 0.48
    nodes = [
        (0.50, 0.67, "#0F766E"),  # C22*
        (0.32, 0.37, "#1B3B6F"),  # C36m
        (0.68, 0.37, "#2C6E91"),  # AMBER
    ]
    for nx, ny, _ in nodes:
        ax.plot([cx, nx], [cy, ny], color="#525C68", lw=0.45, ls=":", zorder=2)

    for nx, ny, col in nodes:
        ax.add_patch(
            Circle((nx, ny), 0.150, facecolor=col, edgecolor=PALETTE["white"], linewidth=0.65, alpha=0.84, zorder=3)
        )

    # Soft central overlap highlight
    ax.add_patch(Circle((0.50, 0.47), 0.064, facecolor=PALETTE["white"], edgecolor="none", alpha=0.58, zorder=4))

    ax.text(0.50, 0.96, "C22*", ha="center", va="top", fontsize=4.0, fontweight="bold", color="#0F766E", zorder=6)
    ax.text(0.04, 0.05, "C36m", ha="left", va="bottom", fontsize=4.0, fontweight="bold", color="#1B3B6F", zorder=6)
    ax.text(0.96, 0.05, "AMBER", ha="right", va="bottom", fontsize=4.0, fontweight="bold", color="#2C6E91", zorder=6)
    return ax


def draw_icon_b_buried_core(fig: plt.Figure, rect: list[float]) -> plt.Axes:
    """Icon B: Protein cross-section (surface ring + dark buried core + amber spark)."""
    ax = fig.add_axes(rect, zorder=15)
    _prep_icon_ax(ax)

    # Outer solvent-exposed surface ring
    ax.add_patch(Circle((0.50, 0.50), 0.42, facecolor="#EBF3FC", edgecolor="#2C6E91", linewidth=0.90, zorder=1))
    # Intermediate dashed contour shell
    ax.add_patch(
        Circle((0.50, 0.50), 0.30, facecolor="#DBEAFE", edgecolor="#525C68", linewidth=0.45, linestyle="--", alpha=0.85, zorder=2)
    )
    # Dark buried core (RSA < 0.20)
    ax.add_patch(Circle((0.50, 0.50), 0.185, facecolor="#1B3B6F", edgecolor=PALETTE["white"], linewidth=0.65, zorder=3))
    # Luminous core glint
    ax.add_patch(Circle((0.44, 0.56), 0.052, facecolor="#93C5FD", edgecolor="none", alpha=0.58, zorder=4))
    # Single amber spark hinting at surviving buried-core niche
    ax.add_patch(Circle((0.55, 0.45), 0.044, facecolor="#D97706", edgecolor=PALETTE["white"], linewidth=0.35, zorder=5))
    return ax


def draw_icon_c_holo_pocket(fig: plt.Figure, rect: list[float]) -> plt.Axes:
    """Icon C: Ligand-in-pocket ≤ 6 Å shell with small hexagon ligand."""
    ax = fig.add_axes(rect, zorder=15)
    _prep_icon_ax(ax)

    px, py = 0.43, 0.50
    # Open C-arc pocket shell
    ax.add_patch(
        Wedge((px, py), 0.38, theta1=45, theta2=315, width=0.13, facecolor="#EBF3FC", edgecolor="#2C6E91", linewidth=0.72, zorder=1)
    )
    # Dashed ≤ 6 Å radius ring
    ax.add_patch(
        Circle((px, py), 0.27, facecolor="none", edgecolor="#0B5CAD", linewidth=0.55, linestyle=(0, (2.0, 1.4)), alpha=0.82, zorder=2)
    )
    # Soft inner halo around ligand
    ax.add_patch(Circle((px + 0.02, py), 0.175, facecolor="#DBEAFE", edgecolor="none", alpha=0.50, zorder=3))
    # Hexagon ligand
    ax.add_patch(
        RegularPolygon(
            (px + 0.02, py),
            numVertices=6,
            radius=0.132,
            orientation=np.pi / 6.0,
            facecolor="#0B5CAD",
            edgecolor=PALETTE["white"],
            linewidth=0.55,
            zorder=4,
        )
    )
    ax.text(0.84, 0.50, "6 Å", ha="left", va="center", fontsize=3.1, fontweight="bold", color="#0B5CAD", zorder=6)
    return ax


def draw_icon_d_metal_site(parent_ax: plt.Axes, bounds: list[float]) -> plt.Axes:
    """Icon D: Tetrahedral metal-coordination site inside the highlighted amber METAL band."""
    ax = parent_ax.inset_axes(bounds, zorder=12)
    _prep_icon_ax(ax)

    donors = [(0.50, 0.89), (0.14, 0.32), (0.86, 0.32), (0.64, 0.12)]
    # 4 dashed coordination bonds
    for dx, dy in donors:
        ax.plot([0.50, dx], [0.50, dy], linestyle=(0, (2.0, 1.3)), lw=0.75, color="#9A5200", alpha=0.88, zorder=3)

    # Central metal ion: double luminous amber glow + crisp white-rimmed sphere
    ax.add_patch(Circle((0.50, 0.50), 0.27, facecolor="#D97706", edgecolor="none", alpha=0.16, zorder=2))
    ax.add_patch(Circle((0.50, 0.50), 0.19, facecolor="#FEF3C7", edgecolor="#D97706", linewidth=0.50, alpha=0.88, zorder=4))
    ax.add_patch(Circle((0.50, 0.50), 0.13, facecolor="#D97706", edgecolor=PALETTE["white"], linewidth=0.65, zorder=5))
    ax.add_patch(Circle((0.46, 0.54), 0.036, facecolor="#FEF4E6", edgecolor="none", alpha=0.92, zorder=6))

    # 4 muted donor atom nodes (non-amber to keep amber strictly for the metal niche)
    for dx, dy in donors:
        ax.add_patch(Circle((dx, dy), 0.074, facecolor="#525C68", edgecolor=PALETTE["white"], linewidth=0.55, zorder=5))
    return ax


def build_fig3() -> tuple[Path, Path, list[dict[str, object]], list[dict[str, object]]]:
    apply_nature_style(dpi=300)
    tb = pd.read_csv(resolve_data_file("test_b_ncs_dedup_summary.tsv"), sep="\t")
    tc = pd.read_csv(resolve_data_file("test_c_ncs_full_covariates.tsv"), sep="\t")
    site_data = load_or_reconstruct_uniprot_site_points()

    fig = make_figure(width_mm=WIDTH_DOUBLE_MM, height_mm=136.0, dpi=300)

    # Adjusted v3 geometry eliminating Panel a title -> Panel b label collision
    ax_a = fig.add_axes([0.212, 0.558, 0.246, 0.332])
    ax_b = fig.add_axes([0.568, 0.558, 0.404, 0.332])
    ax_c = fig.add_axes([0.132, 0.095, 0.264, 0.324])
    ax_d = fig.add_axes([0.538, 0.095, 0.434, 0.324])

    # =========================================================================
    # PANEL a: Cross-FF Transfer Forest Plot (12-strip luminous TOST ±0.03)
    # =========================================================================
    pair_short = {
        "ATLAS_NPT_vs_mdCATH_NVT": "ATLAS vs mdCATH",
        "ATLAS_NPT_vs_MISATO_Holo": "ATLAS vs MISATO",
        "mdCATH_NVT_vs_MISATO_Holo": "mdCATH vs MISATO",
    }
    bench_short = {
        "ALL_POOLED": "Pooled",
        "FireProtDB_ddG": "FP ΔΔG",
        "FireProtDB_dTm": "FP ΔTm",
        "ProteinGym": "PGym",
    }

    tb_plot = tb.copy()
    tb_plot["row_label"] = [
        f"{pair_short.get(p, p)} · {bench_short.get(b, b)} (k={int(k)})"
        for p, b, k in zip(tb_plot["cohort_pair"], tb_plot["benchmark"], tb_plot["n_unique_clusters"])
    ]
    order_key = {
        "ATLAS_NPT_vs_mdCATH_NVT": 0,
        "ATLAS_NPT_vs_MISATO_Holo": 1,
        "mdCATH_NVT_vs_MISATO_Holo": 2,
    }
    bench_key = {"ALL_POOLED": 0, "FireProtDB_dTm": 1, "FireProtDB_ddG": 2, "ProteinGym": 3}
    tb_plot["sort_p"] = tb_plot["cohort_pair"].map(order_key)
    tb_plot["sort_b"] = tb_plot["benchmark"].map(bench_key)
    tb_plot = tb_plot.sort_values(["sort_p", "sort_b"], ascending=[False, False]).reset_index(drop=True)

    y_coords = []
    cur_y = 0.0
    prev_p = None
    group_spans: dict[str, list[float]] = {}
    for _, r in tb_plot.iterrows():
        if prev_p is not None and r["cohort_pair"] != prev_p:
            cur_y += 0.45
        y_coords.append(cur_y)
        group_spans.setdefault(r["cohort_pair"], []).append(cur_y)
        cur_y += 1.0
        prev_p = r["cohort_pair"]
    y_coords = np.array(y_coords)

    ax_a.set_xlim(-0.55, 0.28)
    ax_a.set_ylim(-0.6, max(y_coords) + 0.72)

    # Grouped alternating swimlane strips
    for g_idx, cp in enumerate(["mdCATH_NVT_vs_MISATO_Holo", "ATLAS_NPT_vs_MISATO_Holo", "ATLAS_NPT_vs_mdCATH_NVT"]):
        ys_g = group_spans.get(cp, [])
        if ys_g and g_idx % 2 == 1:
            ax_a.axhspan(min(ys_g) - 0.44, max(ys_g) + 0.44, color="#F1F6FB", alpha=0.92, zorder=0, lw=0)

    # 12-strip symmetric luminous gradient TOST ±0.03 ribbon
    n_strips = 12
    edges = np.linspace(-0.03, 0.03, n_strips + 1)
    for i in range(n_strips):
        mid = 0.5 * (edges[i] + edges[i + 1])
        dist_frac = abs(mid) / 0.03  # 0 at center, 1 at ±0.03 edge
        alpha_val = 0.55 - (0.55 - 0.14) * dist_frac
        col_strip = "#BFDBFE" if dist_frac < 0.65 else PALETTE["ice_tint"]
        ax_a.axvspan(edges[i], edges[i + 1], color=col_strip, alpha=alpha_val, zorder=0.22, lw=0)

    ax_a.axvline(-0.03, color="#60A5FA", linewidth=0.60, linestyle=":", zorder=0.6)
    ax_a.axvline(0.03, color="#60A5FA", linewidth=0.60, linestyle=":", zorder=0.6)
    ax_a.axvline(0.0, color=PALETTE["navy_dark"], linewidth=0.75, linestyle="--", alpha=0.80, zorder=1.0)
    ax_a.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.4, alpha=0.75, zorder=0.3)

    ax_a.text(
        0.0,
        max(y_coords) + 0.48,
        "TOST ±0.03",
        ha="center",
        va="bottom",
        fontsize=4.9,
        color=PALETTE["navy_dark"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14,rounding_size=0.28", facecolor=PALETTE["white"], edgecolor="#BFDBFE", lw=0.45),
        zorder=5,
    )

    for yi, r in zip(y_coords, tb_plot.to_dict(orient="records")):
        is_k2 = int(r["n_unique_clusters"]) <= 2
        is_pgym_trend = (r["cohort_pair"] == "mdCATH_NVT_vs_MISATO_Holo") and (r["benchmark"] == "ProteinGym")
        col = PALETTE["navy_dark"] if r["benchmark"] == "ALL_POOLED" else PALETTE["slate_blue"]
        m_style = "o" if not is_k2 else "s"
        m_face = col if not is_k2 else PALETTE["white"]

        # Translucent outer CI glow + crisp solid CI bar
        ax_a.plot(
            [r["delta_rho_ci_lo"], r["delta_rho_ci_hi"]],
            [yi, yi],
            color=col,
            linewidth=3.2,
            solid_capstyle="round",
            alpha=0.14,
            zorder=2.1,
        )
        ax_a.plot(
            [r["delta_rho_ci_lo"], r["delta_rho_ci_hi"]],
            [yi, yi],
            color=col,
            linewidth=1.35,
            solid_capstyle="round",
            alpha=0.92,
            zorder=2.6,
        )
        if not is_k2:
            ax_a.scatter(
                r["delta_rho"],
                yi,
                s=58,
                marker="o",
                facecolor=col,
                edgecolor="none",
                alpha=0.16,
                zorder=3.8,
            )
        ax_a.scatter(
            r["delta_rho"],
            yi,
            s=28 if not is_k2 else 24,
            marker=m_style,
            facecolor=m_face,
            edgecolor=PALETTE["white"] if not is_k2 else col,
            linewidth=0.75 if not is_k2 else 0.90,
            zorder=4.6,
        )
        if is_pgym_trend:
            ax_a.text(
                r["delta_rho"],
                yi + 0.30,
                f"{r['delta_rho']:.3f} (trend, q={r['bh_q_perm']:.2f})",
                ha="center",
                va="bottom",
                fontsize=4.75,
                color=PALETTE["slate"],
                fontweight="bold",
                path_effects=HALO,
                zorder=5.5,
            )

    ax_a.set_yticks(y_coords)
    ax_a.set_yticklabels(tb_plot["row_label"], fontsize=5.1, color=PALETTE["ink"])
    ax_a.set_xticks([-0.4, -0.2, 0.0, 0.2])
    ax_a.set_xticklabels(["−0.4", "−0.2", "0.0", "+0.2"], fontsize=5.7)
    ax_a.set_xlabel("Δρ ($\\mathrm{FF}_1 - \\mathrm{FF}_2$) · 95% CI", fontsize=6.25, labelpad=2.4)
    # Exact panel title — NO withStroke, positioned cleanly left of bold label b
    ax_a.set_title(
        "Cross-FF transfer (0/8 equiv. · 6 testable, 2 k=2)",
        fontsize=5.35,
        fontweight="bold",
        pad=7.0,
        loc="left",
        x=-0.04,
    )
    despine_clean(ax_a, top=True, right=True)
    add_panel_label(ax_a, "a", x=-0.82, y=1.085)

    # Icon A: 3-FF divergence glyph in empty top-left corner of ax_a
    draw_icon_a_3ff(fig, [0.218, 0.785, 0.074, 0.095])

    # =========================================================================
    # PANEL b: Buried-Core Covariate Absorption Ladder (M1 → M4)
    # =========================================================================
    models = ["M1_static", "M2_saprot", "M3_saprot_esm2", "M4_full_modern"]
    x_ticks = np.array([1.0, 2.0, 3.0, 4.0])
    x_labels = ["M1\nStatic", "M2\n+SaProt", "M3\n+ESM-2", "M4\n+ThermoMPNN"]

    bc = tc[tc["stratum"] == "Buried_Core_RSA_lt020"].copy()
    ladder_specs = [
        {
            "atlas": "ATLAS",
            "benchmark": "MegaScale",
            "assay_group": "Stability",
            "label": "ATLAS MegaScale (k=5)",
            "color": PALETTE["teal"],
            "marker": "o",
            "x_off": [0.0, 0.0, 0.0, 0.0],
        },
        {
            "atlas": "mdCATH",
            "benchmark": "MegaScale",
            "assay_group": "Stability",
            "label": "mdCATH MegaScale (k=34→31)",
            "color": PALETTE["slate_blue"],
            "marker": "s",
            "x_off": [0.0, 0.0, 0.0, -0.08],
        },
        {
            "atlas": "MISATO",
            "benchmark": "ProteinGym",
            "assay_group": "Abundance",
            "label": "MISATO PGym Abund. (k=18, q=0.030*)",
            "color": PALETTE["amber"],  # ONLY q<0.05 surviving MD niche!
            "marker": "D",
            "x_off": [0.0, 0.0, 0.0, +0.08],
        },
    ]

    ax_b.set_xlim(0.72, 4.38)
    ax_b.set_ylim(-0.145, 0.56)
    ax_b.axhline(0.0, color=PALETTE["slate"], linewidth=0.65, linestyle="--", zorder=1)
    ax_b.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.4, alpha=0.8, zorder=0.3)

    for sp in ladder_specs:
        sub = bc[
            (bc["atlas"] == sp["atlas"])
            & (bc["benchmark"] == sp["benchmark"])
            & (bc["assay_group"] == sp["assay_group"])
        ]
        xs, ys, lo, hi = [], [], [], []
        for i, m in enumerate(models):
            rm = sub[sub["model_id"] == m]
            if len(rm) > 0:
                xs.append(x_ticks[i] + sp["x_off"][i])
                ys.append(float(rm["partial_rho"].iloc[0]))
                lo.append(float(rm["partial_rho_ci_lo"].iloc[0]))
                hi.append(float(rm["partial_rho_ci_hi"].iloc[0]))
        xs, ys, lo, hi = map(np.array, (xs, ys, lo, hi))

        # Dual-layer smooth translucent 95% CI ribbon (outer full + inner core)
        inner_lo = ys - 0.45 * (ys - lo)
        inner_hi = ys + 0.45 * (hi - ys)
        ax_b.fill_between(xs, lo, hi, color=sp["color"], alpha=0.095, linewidth=0.0, zorder=1.5)
        ax_b.fill_between(xs, inner_lo, inner_hi, color=sp["color"], alpha=0.135, linewidth=0.0, zorder=1.7)
        ax_b.plot(xs, ys, color=sp["color"], linewidth=1.65, zorder=3.2)
        ax_b.vlines(xs, lo, hi, color=sp["color"], alpha=0.32, linewidth=0.65, zorder=2.2)

        # 3-ring luminous amber spotlight halo on surviving MISATO M4 point
        if sp["atlas"] == "MISATO":
            ax_b.scatter(xs[-1], ys[-1], s=240, marker="o", facecolor=PALETTE["amber"], edgecolor="none", alpha=0.12, zorder=4.1)
            ax_b.scatter(xs[-1], ys[-1], s=120, marker="o", facecolor="#FEF3C7", edgecolor=PALETTE["amber"], lw=0.65, alpha=0.72, zorder=4.3)
            ax_b.scatter(xs[-1], ys[-1], s=58, marker="o", facecolor=PALETTE["amber_tint"], edgecolor=PALETTE["amber"], lw=0.80, alpha=0.95, zorder=4.5)

        ax_b.scatter(
            xs,
            ys,
            s=32 if sp["atlas"] == "MISATO" else 24,
            marker=sp["marker"],
            facecolor=sp["color"],
            edgecolor=PALETTE["white"],
            linewidth=0.65,
            zorder=5.2,
        )

    # 10-band gradient-shaded −74% ThermoMPNN absorption wedge & arrow (M3 → M4)
    md_m3 = float(
        bc[(bc["atlas"] == "mdCATH") & (bc["benchmark"] == "MegaScale") & (bc["model_id"] == "M3_saprot_esm2")][
            "partial_rho"
        ].iloc[0]
    )
    md_m4 = float(
        bc[(bc["atlas"] == "mdCATH") & (bc["benchmark"] == "MegaScale") & (bc["model_id"] == "M4_full_modern")][
            "partial_rho"
        ].iloc[0]
    )
    n_bands = 10
    for b_idx in range(n_bands):
        f0 = b_idx / n_bands
        f1 = (b_idx + 1) / n_bands
        y_top = md_m3 - f0 * (md_m3 - md_m4)
        y_bot = md_m3 - f1 * (md_m3 - md_m4)
        x_left_bot = 3.0 + f1 * 0.92
        x_left_top = 3.0 + f0 * 0.92
        alpha_band = 0.20 - 0.15 * f0
        ax_b.fill(
            [x_left_top, 3.92, 3.92, x_left_bot],
            [y_top, y_top, y_bot, y_bot],
            color=PALETTE["slate_blue"],
            alpha=alpha_band,
            lw=0,
            zorder=1.3,
        )

    ax_b.plot([3.0, 3.92], [md_m3, md_m3], color=PALETTE["slate_blue"], lw=0.65, ls=":", alpha=0.80, zorder=2.0)
    drop_arr = FancyArrowPatch(
        (3.52, md_m3),
        (3.52, 0.5 * (md_m3 + md_m4) - 0.008),
        arrowstyle="-|>",
        mutation_scale=8.0,
        color=PALETTE["slate_blue"],
        lw=1.05,
        zorder=6.0,
    )
    ax_b.add_patch(drop_arr)
    ax_b.text(
        3.56,
        0.5 * (md_m3 + md_m4) + 0.025,
        "−74%",
        ha="left",
        va="center",
        fontsize=5.55,
        fontweight="bold",
        color=PALETTE["slate_blue"],
        path_effects=HALO,
        zorder=7,
    )

    # Highlight surviving MISATO +0.079 — NO withStroke on required string
    mis_m4 = float(
        bc[
            (bc["atlas"] == "MISATO")
            & (bc["benchmark"] == "ProteinGym")
            & (bc["assay_group"] == "Abundance")
            & (bc["model_id"] == "M4_full_modern")
        ]["partial_rho"].iloc[0]
    )
    ax_b.annotate(
        f"MISATO +{mis_m4:.3f}\n(q=0.030*, sf p=0.080)",
        xy=(4.08, mis_m4 - 0.012),
        xytext=(3.28, -0.076),
        ha="center",
        va="center",
        fontsize=5.15,
        fontweight="bold",
        color="#9A5200",
        bbox=dict(
            boxstyle="round,pad=0.22,rounding_size=0.32",
            facecolor=PALETTE["amber_tint"],
            edgecolor=PALETTE["amber"],
            linewidth=0.58,
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            color=PALETTE["amber"],
            lw=0.85,
            connectionstyle="arc3,rad=0.28",
            mutation_scale=7.0,
        ),
        zorder=8,
    )

    # Direct label for ATLAS MegaScale M4 (ns)
    ax_b.text(
        4.0,
        0.340,
        "ATLAS\n(q=0.56, ns)",
        ha="center",
        va="bottom",
        fontsize=5.0,
        color=PALETTE["teal"],
        path_effects=HALO,
        zorder=7,
    )

    ax_b.set_xticks(x_ticks)
    ax_b.set_xticklabels(x_labels, fontsize=5.6)
    ax_b.set_yticks([0.0, 0.2, 0.4])
    ax_b.set_yticklabels(["0.0", "0.2", "0.4"], fontsize=5.7)
    ax_b.set_ylabel("Partial Spearman ρ (residualized)", fontsize=6.25, labelpad=2.4)
    ax_b.set_title("Buried-core sequential controls (RSA < 0.20)", fontsize=6.05, fontweight="bold", pad=7.0, loc="left")
    ax_b.legend(
        handles=[
            Line2D([0], [0], color=sp["color"], marker=sp["marker"], lw=1.45, ms=4.0, label=sp["label"])
            for sp in ladder_specs
        ],
        loc="upper right",
        fontsize=4.9,
        frameon=False,
        handlelength=1.35,
    )
    despine_clean(ax_b, top=True, right=True)
    add_panel_label(ax_b, "b", x=-0.115, y=1.085)

    # Icon B: Protein cross-section in title strip cleanly right of Panel b title
    draw_icon_b_buried_core(fig, [0.924, 0.892, 0.044, 0.056])

    # =========================================================================
    # PANEL c: Paired Holo-Pocket Forest Plot with sleek M1 → M4 drop arrows
    # =========================================================================
    holo = tc[(tc["stratum"] == "Holo_Pocket_le6A") & (tc["model_id"].isin(["M1_static", "M4_full_modern"]))].copy()
    holo_assays = [
        ("Activity_Binding", "PGym Act./Bind.\n(k=9)"),
        ("Abundance", "PGym Abund.\n(k=10)"),
    ]

    ax_c.set_xlim(-0.12, 0.36)
    ax_c.set_ylim(-0.55, 1.65)
    ax_c.axvspan(-0.12, 0.0, color="#F8FAFC", alpha=0.85, zorder=0, lw=0)
    ax_c.axvline(0.0, color=PALETTE["slate"], linewidth=0.65, linestyle="--", zorder=1)
    ax_c.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.4, alpha=0.8, zorder=0.3)

    for idx, (ag, lbl) in enumerate(holo_assays):
        vals_pair = {}
        for m_id, y_off, col, mkr in [
            ("M1_static", +0.18, PALETTE["slate"], "o"),
            ("M4_full_modern", -0.18, PALETTE["navy"], "s"),
        ]:
            rm = holo[(holo["assay_group"] == ag) & (holo["model_id"] == m_id)]
            val = float(rm["partial_rho"].iloc[0])
            lo = float(rm["partial_rho_ci_lo"].iloc[0])
            hi = float(rm["partial_rho_ci_hi"].iloc[0])
            qv = float(rm["bh_q"].iloc[0])
            vals_pair[m_id] = (val, idx + y_off)

            # Soft outer CI glow + crisp CI bar
            ax_c.plot([lo, hi], [idx + y_off, idx + y_off], color=col, linewidth=3.4, solid_capstyle="round", alpha=0.13, zorder=2.1)
            ax_c.plot([lo, hi], [idx + y_off, idx + y_off], color=col, linewidth=1.45, solid_capstyle="round", zorder=2.6)
            ax_c.scatter(val, idx + y_off, s=54, marker="o", facecolor=col, edgecolor="none", alpha=0.16, zorder=3.8)
            ax_c.scatter(val, idx + y_off, s=28, marker=mkr, facecolor=col, edgecolor=PALETTE["white"], lw=0.65, zorder=4.6)

            x_txt = val + (0.015 if (ag == "Activity_Binding" and m_id == "M4_full_modern") else 0.0)
            ax_c.text(
                x_txt,
                idx + y_off + (0.095 if y_off > 0 else -0.105),
                f"+{val:.3f} (q={qv:.2f})",
                ha="center",
                va="bottom" if y_off > 0 else "top",
                fontsize=4.85,
                color=col,
                path_effects=[pe.withStroke(linewidth=2.8, foreground=PALETTE["white"])],
                zorder=6,
            )

        # Sleek curved M1 -> M4 drop connector
        p1, y1 = vals_pair["M1_static"]
        p4, y4 = vals_pair["M4_full_modern"]
        pct_drop = round((p4 - p1) / p1 * 100.0)
        drop = FancyArrowPatch(
            (p1, y1 - 0.045),
            (p4, y4 + 0.045),
            arrowstyle="-|>",
            mutation_scale=7.0,
            color=PALETTE["navy_dark"],
            lw=0.90,
            alpha=0.78,
            connectionstyle="arc3,rad=0.22",
            zorder=3.8,
        )
        ax_c.add_patch(drop)
        ax_c.text(
            0.5 * (p1 + p4) - 0.025,
            idx,
            f"−{abs(pct_drop)}%",
            ha="right",
            va="center",
            fontsize=4.75,
            fontweight="bold",
            color=PALETTE["navy_dark"],
            path_effects=HALO,
            zorder=6.5,
        )

    ax_c.set_yticks([0, 1])
    ax_c.set_yticklabels([a[1] for a in holo_assays], fontsize=5.6, color=PALETTE["ink"])
    ax_c.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    ax_c.set_xticklabels(["−0.1", "0.0", "+0.1", "+0.2", "+0.3"], fontsize=5.7)
    ax_c.set_xlabel("Partial ρ (MISATO holo ≤ 6 Å)", fontsize=6.25, labelpad=2.4)
    ax_c.set_title("Holo pocket (null after 5 covariates)", fontsize=5.80, fontweight="bold", pad=14.0, loc="left")
    ax_c.legend(
        handles=[
            Line2D([0], [0], color=PALETTE["slate"], marker="o", lw=1.2, ms=4.0, label="M1 static (RSA+pLDDT)"),
            Line2D([0], [0], color=PALETTE["navy"], marker="s", lw=1.2, ms=4.0, label="M4 full (+5 cov.)"),
        ],
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.005),
        ncol=2,
        fontsize=4.6,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.8,
    )
    despine_clean(ax_c, top=True, right=True)
    add_panel_label(ax_c, "c", x=-0.42, y=1.125)

    # Icon C: Ligand-in-pocket ≤ 6 Å right of Panel c title strip (zero legend collision)
    draw_icon_c_holo_pocket(fig, [0.390, 0.436, 0.040, 0.052])

    # =========================================================================
    # PANEL d: Apo-MD Reference Spotlight (Dual-Layer Horizontal Rainclouds)
    # =========================================================================
    classes = [
        ("BINDING", "BINDING\n(n=28 domains)", PALETTE["slate_blue"]),
        ("ACT_SITE", "ACT_SITE\n(n=16 domains)", PALETTE["slate"]),
        ("METAL", "METAL (ion-free)\n(n=16 domains)", PALETTE["amber"]),
    ]

    ax_d.set_xlim(-0.18, 0.40)
    ax_d.set_ylim(-0.55, 2.74)
    ax_d.axvline(0.0, color=PALETTE["slate"], linewidth=0.70, linestyle="--", zorder=1)
    ax_d.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.4, alpha=0.8, zorder=0.3)

    # Whisper-light cool-slate horizontal swimlanes behind ACT_SITE & BINDING
    # balancing the highlighted amber METAL (ion-free) spotlight band
    ax_d.axhspan(-0.42, 0.42, color="#F1F5F9", alpha=0.90, zorder=0, lw=0)
    ax_d.axhline(-0.42, color="#CBD5E1", lw=0.45, alpha=0.90, zorder=0.4)
    ax_d.axhline(0.42, color="#CBD5E1", lw=0.45, alpha=0.90, zorder=0.4)

    ax_d.axhspan(0.58, 1.42, color="#F8FAFC", alpha=0.92, zorder=0, lw=0)
    ax_d.axhline(0.58, color="#E2E8F0", lw=0.45, alpha=0.90, zorder=0.4)
    ax_d.axhline(1.42, color="#E2E8F0", lw=0.45, alpha=0.90, zorder=0.4)

    # Highlighted amber METAL (ion-free) spotlight band with hairline borders
    ax_d.axhspan(1.56, 2.48, color=PALETTE["amber_tint"], alpha=0.76, zorder=0, lw=0)
    ax_d.axhline(1.56, color="#FCD34D", lw=0.45, alpha=0.80, zorder=0.4)
    ax_d.axhline(2.48, color="#FCD34D", lw=0.45, alpha=0.80, zorder=0.4)

    # "Null (0)" micro-pill header mirroring Panel a's "TOST ±0.03" pill
    ax_d.text(
        0.0,
        2.53,
        "Null (0)",
        ha="center",
        va="bottom",
        fontsize=4.55,
        color=PALETTE["slate"],
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.14,rounding_size=0.28",
            facecolor=PALETTE["white"],
            edgecolor="#CBD5E1",
            lw=0.45,
        ),
        zorder=5,
    )

    for yi, (cls_key, cls_lbl, col) in enumerate(classes):
        d = site_data[cls_key]
        vals = d["vals"]
        from_raw = bool(d["from_raw"])

        if from_raw and vals is not None:
            # Real per-domain data present: render full dual-layer raincloud + IQR + CI
            draw_raincloud(
                ax_d,
                vals,
                position=yi,
                color=col,
                orientation="horizontal",
                side="top",
                violin_width=0.37,
                violin_alpha=0.28 if cls_key == "METAL" else 0.20,
                violin_edge_lw=0.80,
                violin_offset=0.06,
                show_points=True,
                point_size=9.5,
                point_alpha=0.64 if cls_key == "METAL" else 0.46,
                jitter_range=(-0.27, -0.07),
                seed=11 + yi,
                summary_bar="none",
                median_size=0.0,
                zorder=2.2,
            )
            draw_raincloud(
                ax_d,
                vals,
                position=yi,
                color=col,
                orientation="horizontal",
                side="top",
                violin_width=0.215,
                violin_alpha=0.24 if cls_key == "METAL" else 0.16,
                violin_edge_lw=0.0,
                violin_offset=0.06,
                show_points=False,
                summary_bar="none",
                median_size=0.0,
                zorder=2.4,
            )
            q25, q75 = np.percentile(vals, [25, 75])
            ax_d.plot([q25, q75], [yi, yi], color=col, linewidth=3.3, solid_capstyle="round", alpha=0.30, zorder=4.4)

        if d["mean"] is not None and d["ci_lo"] is not None and d["ci_hi"] is not None:
            mean_v = float(d["mean"])
            lo_v = float(d["ci_lo"])
            hi_v = float(d["ci_hi"])
            # Subtle zero-to-mean stem when showing summary-only estimate
            if not from_raw:
                ax_d.plot([0.0, mean_v], [yi, yi], color=col, linewidth=1.0, linestyle="-", alpha=0.35, zorder=3.0)
            # Soft outer CI glow + exact verified 95% CI horizontal bar with crisp end-caps
            ax_d.plot([lo_v, hi_v], [yi, yi], color=col, linewidth=4.8, solid_capstyle="round", alpha=0.14, zorder=4.4)
            ax_d.plot([lo_v, hi_v], [yi, yi], color=col, linewidth=2.2, solid_capstyle="round", zorder=4.8)
            cap_h = 0.095
            ax_d.plot([lo_v, lo_v], [yi - cap_h, yi + cap_h], color=col, linewidth=1.35, solid_capstyle="round", zorder=4.8)
            ax_d.plot([hi_v, hi_v], [yi - cap_h, yi + cap_h], color=col, linewidth=1.35, solid_capstyle="round", zorder=4.8)

            # Triple-ring luminous amber diamond halo for METAL
            if cls_key == "METAL":
                ax_d.scatter(mean_v, yi, s=230, marker="o", facecolor=PALETTE["amber"], edgecolor="none", alpha=0.14, zorder=4.85)
                ax_d.scatter(mean_v, yi, s=120, marker="o", facecolor="#FEF3C7", edgecolor="none", alpha=0.45, zorder=4.92)
                ax_d.scatter(mean_v, yi, s=74, marker="o", facecolor=PALETTE["amber_tint"], edgecolor=PALETTE["amber"], lw=0.72, alpha=0.92, zorder=5.0)

            ax_d.scatter(
                mean_v,
                yi,
                s=46 if cls_key == "METAL" else 34,
                marker="D" if cls_key == "METAL" else "o",
                facecolor=col,
                edgecolor=PALETTE["white"],
                linewidth=0.80,
                zorder=5.5,
            )
        else:
            # Honest summary-only null row (no invented CI, no synthetic dots/KDE)
            ax_d.plot([0.015, 0.215], [yi, yi], color=col, linewidth=0.75, linestyle=":", alpha=0.65, zorder=2.5)
            ax_d.scatter(0.0, yi, s=82, marker="o", facecolor=col, edgecolor="none", alpha=0.10, zorder=4.2)
            ax_d.scatter(0.0, yi, s=32, marker="o", facecolor=PALETTE["white"], edgecolor=col, linewidth=1.20, zorder=4.5)

    # Icon D: Tetrahedral metal-coordination site inside the empty left side of METAL band
    draw_icon_d_metal_site(ax_d, [0.025, 0.680, 0.148, 0.228])

    # Crisp METAL callout card cleanly right of distribution (left spine x=0.222)
    ax_d.text(
        0.222,
        2.02,
        "+0.095\n[+0.027, +0.202]\nq = 0.024*\n14/16 > 0",
        ha="left",
        va="center",
        fontsize=5.0,
        fontweight="bold",
        color="#9A5200",
        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.32", facecolor=PALETTE["white"], edgecolor=PALETTE["amber"], linewidth=0.58),
        zorder=7,
    )
    # Rounded status pill badges aligned on exact x=0.222 spine with METAL card
    ax_d.text(
        0.222,
        1.0,
        "Null (ns, catalytic)",
        ha="left",
        va="center",
        fontsize=4.85,
        fontweight="bold",
        color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.24,rounding_size=0.30", facecolor=PALETTE["white"], edgecolor="#CBD5E1", linewidth=0.55),
        zorder=7,
    )
    ax_d.text(
        0.222,
        0.0,
        "Null (ns, general ligand)",
        ha="left",
        va="center",
        fontsize=4.85,
        fontweight="bold",
        color=PALETTE["slate_blue"],
        bbox=dict(boxstyle="round,pad=0.24,rounding_size=0.30", facecolor=PALETTE["white"], edgecolor="#93C5FD", linewidth=0.55),
        zorder=7,
    )

    # NO withStroke on y-tick labels containing required label strings
    ax_d.set_yticks([0, 1, 2])
    ax_d.set_yticklabels([c[1] for c in classes], fontsize=5.5, color=PALETTE["ink"])
    ax_d.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    ax_d.set_xticklabels(["−0.1", "0.0", "+0.1", "+0.2", "+0.3"], fontsize=5.7)
    ax_d.set_xlabel("Site − non-site thermal-slope residual (orthogonal to 320 K RMSF)", fontsize=6.05, labelpad=2.4)
    ax_d.set_title("Apo-MD reference spotlight: ion-free UniProt metal sites", fontsize=6.15, fontweight="bold", pad=7.0, loc="left")
    despine_clean(ax_d, top=True, right=True)
    add_panel_label(ax_d, "d", x=-0.22, y=1.085)

    fig.text(
        0.02,
        0.011,
        "Color key: amber reserved strictly for positive MD niches with BH-FDR q < 0.05."
        + ("" if site_data["METAL"]["from_raw"] else " Panel d shows verified summary estimates; ACT_SITE and BINDING are non-significant."),
        fontsize=4.9,
        color=PALETTE["slate"],
        ha="left",
        va="bottom",
    )

    clip = check_canvas_clipping(fig)
    pdf_path, png_path, overlaps = save_figure(fig, OUT_DIR, "fig_ncs_3", dpi=300, check_overlaps=True)
    plt.close(fig)
    return pdf_path, png_path, overlaps, clip


if __name__ == "__main__":
    pdf, png, ov, clip = build_fig3()
    print(f"Saved: {pdf}")
    print(f"Saved: {png}")
    print(f"Overlap count: {len(ov)}")
    for item in ov:
        print("  OVERLAP:", item)
    print(f"Clipping count: {len(clip)}")
    for item in clip:
        print("  CLIP:", item)
