#!/usr/bin/env python3
"""
Main Figure 4 v3 Flagship (183 x 136 mm, panels a, b) — Nested CV & Translational Triage Engine:
  a. 11-stratum true nested-CV forest plot (61 disjoint outer folds; m=66 tests, 6 protocols)
     - Luminous dual-zone gradient backdrop (rose regression zone x<0 vs jewel-teal gain zone x>0)
     - Seamless cross-track alternating row bands gliding from ax_a across gutter into ax_w
     - Glowing crimson spotlight halo + micro-pill on −0.028* (q=0.0066)
     - Right-aligned header summary pill "RegSimplex shrinks w_MD ≤ 0.040 → 0/11 regressions"
     - Jewel-toned Mean w_MD micro-gauge track (0 -> 0.040) with bright end-cap dots (wm >= 0.002)
  b. Unified left-to-right translational pipeline (ZERO floating mini-charts, ZERO collisions):
     - 3 whisper-light stage cards linked by 2 crisp filled directional chevrons (▸)
     - Stage 1: Sequential blue-teal gradient Stage-1 screening cost bars (1.0–5.5 s)
     - Stage 2: Multi-stop luminous Sankey ribbons with white cubic-Bézier streamlines & particles
     - Stage 3: 0–100% bullet-bar compute savings tracks (96.8% (31.2×) to 75.0%)
     - Dedicated bottom strip: 3 rounded trigger pills with square-aspect pure-vector icons + skip rule
     - Sleek full-width break-even callout bar (22.6 proteins vs 70.5 proteins)

Preserves all required label strings verbatim: "0/11 BH-FDR reg.", "96.8% (31.2×)", "m=66",
"Selective triage routing", "75–90%", "10–25%", "22.6 proteins", "70.5 proteins".
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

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
    draw_luminous_sankey,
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

HALO = [pe.withStroke(linewidth=2.2, foreground=PALETTE["white"])]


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


def short_label(atlas: str, benchmark: str, assay_group: str, outer_folds: int) -> str:
    b_map = {
        "MegaScale": "MegaScale",
        "FireProtDB_ddG": "FP ΔΔG",
        "FireProtDB_dTm": "FP ΔTm",
        "ProteinGym": "PGym",
    }
    a_map = {
        "Stability": "Stab.",
        "Abundance": "Abund.",
        "Activity_Binding": "Act./Bind.",
    }
    return f"{atlas} · {b_map.get(benchmark, benchmark)} {a_map.get(assay_group, assay_group)} ({outer_folds}f)"


def _cubic_bezier_ribbon(
    start_pos: tuple[float, float],
    end_pos: tuple[float, float],
    width_start: float,
    width_end: float,
    frac_offset: float,
    curvature: float = 0.48,
    n_pts: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) along a streamline at fractional vertical offset inside a Sankey ribbon."""
    x0, y0 = start_pos
    x1, y1 = end_pos
    dx = (x1 - x0) * curvature
    t = np.linspace(0.0, 1.0, n_pts)
    omt = 1.0 - t

    cx = omt**3 * x0 + 3 * omt**2 * t * (x0 + dx) + 3 * omt * t**2 * (x1 - dx) + t**3 * x1
    cy = omt**3 * y0 + 3 * omt**2 * t * y0 + 3 * omt * t**2 * y1 + t**3 * y1
    half_w = 0.5 * (width_start * omt + width_end * t)
    return cx, cy + frac_offset * (2.0 * half_w)


def _draw_square_icon_axes(fig: plt.Figure, cx_fig: float, cy_fig: float, size_mm: float) -> plt.Axes:
    """Create a perfectly square axes inset in figure coordinates so circles stay round."""
    fig_w_mm = fig.get_figwidth() * 25.4
    fig_h_mm = fig.get_figheight() * 25.4
    w_frac = size_mm / fig_w_mm
    h_frac = size_mm / fig_h_mm
    ax_i = fig.add_axes([cx_fig - w_frac / 2.0, cy_fig - h_frac / 2.0, w_frac, h_frac], zorder=12)
    ax_i.set_xlim(0.0, 1.0)
    ax_i.set_ylim(0.0, 1.0)
    ax_i.set_aspect("equal")
    ax_i.axis("off")
    return ax_i


def build_fig4() -> tuple[Path, Path, list[dict[str, object]], list[dict[str, object]]]:
    apply_nature_style(dpi=300)
    td = pd.read_csv(resolve_data_file("test_d_ncs_true_nested_cv.tsv"), sep="\t")
    cl = pd.read_csv(resolve_data_file("ncs_compute_cost_ledger.tsv"), sep="\t")

    fig = make_figure(width_mm=WIDTH_DOUBLE_MM, height_mm=136.0, dpi=300)

    # Top row: Panel a (forest plot + jewel-toned Mean w_MD micro-gauge track)
    ax_a = fig.add_axes([0.215, 0.520, 0.568, 0.325])
    ax_w = fig.add_axes([0.818, 0.520, 0.152, 0.325], sharey=ax_a)
    ax_a.set_facecolor("none")
    ax_w.set_facecolor("none")

    # Panel b unified stage backdrop cards (whisper-light, zero heavy PowerPoint borders)
    stage_cards = [
        ([0.032, 0.138, 0.260, 0.292], "#F8FAFC", "#E2E8F0"),  # Stage 1: Screen
        ([0.312, 0.138, 0.348, 0.292], "#F4F9FB", "#D7E6EE"),  # Stage 2: Triage Sankey
        ([0.680, 0.138, 0.288, 0.292], "#F6FBF9", "#CFEAE2"),  # Stage 3: Savings & Payoff
    ]
    for (bx, by, bw, bh), fc, ec in stage_cards:
        fig.patches.append(
            FancyBboxPatch(
                (bx, by),
                bw,
                bh,
                boxstyle="round,pad=0.0,rounding_size=0.012",
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.55,
                transform=fig.transFigure,
                zorder=-2,
            )
        )

    # Crisp filled directional chevrons (▸) linking Stage 1 → Stage 2 → Stage 3
    chevrons = [
        ([(0.296, 0.297), (0.308, 0.284), (0.296, 0.271)], PALETTE["navy"], 0.62),
        ([(0.664, 0.297), (0.676, 0.284), (0.664, 0.271)], PALETTE["teal"], 0.66),
    ]
    for pts, col, alp in chevrons:
        fig.patches.append(
            Polygon(
                pts,
                closed=True,
                facecolor=col,
                edgecolor="none",
                alpha=alp,
                transform=fig.transFigure,
                zorder=3,
            )
        )

    # Bottom row: 3 unified pipeline stages
    ax_b1 = fig.add_axes([0.102, 0.172, 0.180, 0.222])  # Left: Stage-1 GPU-s bars
    ax_b2 = fig.add_axes([0.318, 0.150, 0.338, 0.268])  # Center: Luminous Sankey routing
    ax_b3 = fig.add_axes([0.752, 0.172, 0.206, 0.222])  # Right: 0–100% bullet savings tracks
    ax_b1.set_facecolor("none")
    ax_b3.set_facecolor("none")

    # Dedicated clean strip for triggers + skip note
    ax_trig = fig.add_axes([0.035, 0.056, 0.930, 0.068])
    ax_trig.set_xlim(0.0, 1.0)
    ax_trig.set_ylim(0.0, 1.0)
    ax_trig.axis("off")

    # Sleek full-width break-even callout bar
    ax_be = fig.add_axes([0.035, 0.012, 0.930, 0.034])
    ax_be.set_xlim(0.0, 1.0)
    ax_be.set_ylim(0.0, 1.0)
    ax_be.axis("off")

    # =========================================================================
    # PANEL a: 11-Stratum True Nested-CV Forest Plot + Micro-Gauge Track
    # =========================================================================
    reg = td[td["model_name"] == "Stage2_RegSimplex_TrueNestedCV"].copy()
    eq = td[td["model_name"] == "Stage2_EqualWeight_MD_Fusion"].copy()

    merged = reg.merge(
        eq[
            [
                "atlas",
                "benchmark",
                "assay_group",
                "delta_rho_vs_static_ai",
                "delta_rho_ci_lo",
                "delta_rho_ci_hi",
                "bh_q_perm_vs_static_ai",
            ]
        ],
        on=["atlas", "benchmark", "assay_group"],
        suffixes=("_reg", "_eq"),
    )
    merged = merged.sort_values("delta_rho_vs_static_ai_reg", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(merged))

    ax_a.set_xlim(-0.138, 0.042)
    ax_a.set_ylim(-0.62, len(merged) - 0.32)

    # Luminous dual-zone gradient backdrop (rose regression x<0 vs jewel-teal gain x>0)
    n_grad = 256
    t_neg = np.linspace(0.0, 1.0, n_grad)
    rgba_neg = np.zeros((1, n_grad, 4))
    neg_cmap = LinearSegmentedColormap.from_list("reg_rose", ["#F9CFD2", "#FDECEC", "#FFFFFF"])
    rgba_neg[0, :, :3] = neg_cmap(t_neg)[:, :3]
    rgba_neg[0, :, 3] = 0.54 * (1.0 - t_neg) ** 0.85
    ax_a.imshow(
        rgba_neg,
        extent=[-0.138, 0.0, -0.62, len(merged) - 0.32],
        aspect="auto",
        interpolation="bicubic",
        zorder=0.0,
    )

    t_pos = np.linspace(0.0, 1.0, n_grad)
    rgba_pos = np.zeros((1, n_grad, 4))
    pos_cmap = LinearSegmentedColormap.from_list("gain_teal", ["#FFFFFF", "#E6F4F2", "#BCEEE5"])
    rgba_pos[0, :, :3] = pos_cmap(t_pos)[:, :3]
    rgba_pos[0, :, 3] = 0.65 * (t_pos ** 0.72)
    ax_a.imshow(
        rgba_pos,
        extent=[0.0, 0.042, -0.62, len(merged) - 0.32],
        aspect="auto",
        interpolation="bicubic",
        zorder=0.0,
    )

    # Seamless cross-track alternating row bands gliding from ax_a across gutter into ax_w
    inv_fig = fig.transFigure.inverted()
    for yi in y_pos:
        p_bot = inv_fig.transform(ax_a.transData.transform((0.0, yi - 0.43)))
        p_top = inv_fig.transform(ax_a.transData.transform((0.0, yi + 0.43)))
        p_mid = inv_fig.transform(ax_a.transData.transform((0.0, yi)))
        if yi % 2 == 1:
            fig.patches.append(
                Rectangle(
                    (0.215, p_bot[1]),
                    0.970 - 0.215,
                    p_top[1] - p_bot[1],
                    facecolor="#EDF2F8",
                    alpha=0.58,
                    edgecolor="none",
                    transform=fig.transFigure,
                    zorder=-1.0,
                )
            )
        # Delicate dotted guide across the gutter linking Δρ row directly to Mean w_MD gauge
        fig.add_artist(
            Line2D(
                [0.785, 0.816],
                [p_mid[1], p_mid[1]],
                transform=fig.transFigure,
                color="#CBD5E1",
                linewidth=0.40,
                linestyle=":",
                alpha=0.80,
                zorder=0.5,
            )
        )

    ax_a.axvline(0.0, color=PALETTE["slate"], linewidth=0.85, linestyle="--", zorder=1.2)
    ax_a.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.38, alpha=0.70, zorder=0.4)

    # Subtle reference hairlines + dashed max=0.040 hairline in ax_w
    for x_ref in (0.01, 0.02, 0.03):
        ax_w.axvline(x_ref, color="#CBD5E1", linewidth=0.38, linestyle=":", alpha=0.75, zorder=0.6)
    ax_w.axvline(0.040, color=PALETTE["navy_dark"], linewidth=0.75, linestyle="--", alpha=0.78, zorder=1.5)

    wmd_cmap = LinearSegmentedColormap.from_list("wmd_jewel", ["#38BDF8", "#0B5CAD", "#1B3B6F"])

    for yi, r in merged.iterrows():
        # Equal-weight naive MD fusion (lower offset -0.18)
        eq_sig = float(r["bh_q_perm_vs_static_ai_eq"]) < 0.05
        eq_col = PALETTE["crimson"] if eq_sig else PALETTE["slate"]
        lo_eq_raw = float(r["delta_rho_ci_lo_eq"])
        hi_eq_raw = float(r["delta_rho_ci_hi_eq"])
        lo_eq = max(-0.136, lo_eq_raw)
        hi_eq = min(0.040, hi_eq_raw)
        clipped_eq_hi = hi_eq_raw > 0.040

        ax_a.plot(
            [lo_eq, hi_eq],
            [yi - 0.18, yi - 0.18],
            color=eq_col,
            lw=1.30 if eq_sig else 1.10,
            solid_capstyle="round",
            alpha=0.92 if eq_sig else 0.85,
            zorder=2.6,
        )
        if clipped_eq_hi:
            ax_a.scatter(
                0.040,
                yi - 0.18,
                s=13,
                marker=">",
                color=eq_col,
                edgecolor=PALETTE["white"],
                lw=0.3,
                zorder=4.4,
            )

        if eq_sig:
            # Glowing crimson spotlight halo on the single significant naive-fusion regression
            ax_a.scatter(
                r["delta_rho_vs_static_ai_eq"],
                yi - 0.18,
                s=185,
                marker="o",
                facecolor=PALETTE["crimson"],
                edgecolor="none",
                alpha=0.11,
                zorder=3.5,
            )
            ax_a.scatter(
                r["delta_rho_vs_static_ai_eq"],
                yi - 0.18,
                s=86,
                marker="o",
                facecolor=PALETTE["crimson"],
                edgecolor="none",
                alpha=0.20,
                zorder=3.7,
            )
            ax_a.text(
                lo_eq_raw - 0.004,
                yi - 0.18,
                "−0.028* (q=0.0066)",
                ha="right",
                va="center",
                fontsize=4.75,
                fontweight="bold",
                color=PALETTE["crimson"],
                bbox=dict(
                    boxstyle="round,pad=0.16,rounding_size=0.32",
                    facecolor="#FFF5F5",
                    edgecolor="#EFA3A3",
                    linewidth=0.45,
                ),
                zorder=6,
            )

        ax_a.scatter(
            r["delta_rho_vs_static_ai_eq"],
            yi - 0.18,
            s=23 if eq_sig else 19,
            marker="D",
            facecolor=eq_col,
            edgecolor=PALETTE["white"],
            linewidth=0.58 if eq_sig else 0.48,
            zorder=4.6,
        )

        # RegSimplex True Nested-CV (upper offset +0.18)
        lo_r = float(r["delta_rho_ci_lo_reg"])
        hi_r = float(r["delta_rho_ci_hi_reg"])
        clipped_hi = hi_r > 0.040
        ax_a.plot(
            [max(-0.136, lo_r), min(0.040, hi_r)],
            [yi + 0.18, yi + 0.18],
            color=PALETTE["navy"],
            linewidth=1.35,
            solid_capstyle="round",
            zorder=3.2,
        )
        if clipped_hi:
            ax_a.scatter(0.040, yi + 0.18, s=16, marker=">", color=PALETTE["navy"], edgecolor=PALETTE["white"], lw=0.35, zorder=4.8)
            ax_a.text(0.038, yi + 0.34, f"+{hi_r:.3f}", ha="right", va="bottom", fontsize=4.3, color=PALETTE["navy_dark"], path_effects=HALO, zorder=6)

        ax_a.scatter(
            r["delta_rho_vs_static_ai_reg"],
            yi + 0.18,
            s=24,
            marker="o",
            facecolor=PALETTE["navy"],
            edgecolor=PALETTE["white"],
            linewidth=0.55,
            zorder=5.2,
        )

        # Jewel-toned Mean w_MD micro-gauge track (0 -> 0.040)
        wm = float(r["mean_w_md"])
        frac = min(1.0, wm / 0.040)
        ax_w.barh(yi, 0.040, height=0.54, color="#E2E8F0", alpha=0.45, edgecolor="none", zorder=1)
        bar_c = to_hex(wmd_cmap(max(0.10, frac)))
        ax_w.barh(yi, wm, height=0.54, color=bar_c, alpha=0.92, edgecolor="none", zorder=2)

        # Bright end-cap dot on nonzero micro-gauge bars (wm >= 0.002)
        if wm >= 0.002:
            ax_w.scatter(
                wm,
                yi,
                s=11,
                facecolor=bar_c,
                edgecolor=PALETTE["white"],
                linewidth=0.45,
                zorder=3.6,
            )

        # High-contrast label: white inside wide bar, navy outside narrow bar
        if wm >= 0.020:
            ax_w.text(
                wm - 0.0022,
                yi,
                f"{wm:.3f}",
                ha="right",
                va="center",
                fontsize=4.80,
                fontweight="bold",
                color=PALETTE["white"],
                zorder=4.5,
            )
        else:
            txt_w = f"{wm:.3f}" if wm >= 0.001 else f"{wm:.4f}"
            ax_w.text(
                wm + 0.0028,
                yi,
                txt_w,
                ha="left",
                va="center",
                fontsize=4.80,
                fontweight="normal",
                color=PALETTE["navy_dark"],
                zorder=4.5,
            )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(
        [short_label(r["atlas"], r["benchmark"], r["assay_group"], int(r["outer_folds"])) for _, r in merged.iterrows()],
        fontsize=5.45,
        color=PALETTE["ink"],
    )
    ax_a.set_xticks([-0.12, -0.09, -0.06, -0.03, 0.0, 0.03])
    ax_a.set_xticklabels(["−0.12", "−0.09", "−0.06", "−0.03", "0.00", "+0.03"], fontsize=5.7)
    ax_a.set_xlabel("Out-of-fold Δρ vs Stage-1 Static+AI (95% bootstrap CI)", fontsize=6.25, labelpad=2.4)
    ax_a.set_title(
        "True nested CV (61 disjoint outer folds; m=66 tests, 6 protocols) · 0/11 BH-FDR reg.",
        fontsize=6.0,
        fontweight="bold",
        pad=19.5,
        loc="left",
    )
    despine_clean(ax_a, top=True, right=True)
    add_panel_label(ax_a, "a", x=-0.355, y=1.16)

    # Micro-gauge axis styling
    ax_w.set_xlim(0.0, 0.049)
    ax_w.set_xticks([0.0, 0.02, 0.04])
    ax_w.set_xticklabels(["0", "0.02", "0.04"], fontsize=5.4)
    ax_w.tick_params(axis="y", left=False, labelleft=False)
    ax_w.set_xlabel(r"Mean $w_{\mathrm{MD}}$", fontsize=6.0, labelpad=2.4)
    ax_w.set_title("max = 0.040", fontsize=5.55, fontweight="bold", color=PALETTE["navy_dark"], pad=5.5, loc="left")
    despine_clean(ax_w, top=True, right=True, left=True)

    # Compact legend cleanly ABOVE Panel a
    leg_a = [
        Line2D([0], [0], color=PALETTE["navy"], marker="o", lw=1.25, ms=4.2, label="RegSimplex (min q=0.825)"),
        Line2D([0], [0], color=PALETTE["slate"], marker="D", lw=1.05, ms=3.8, label="Equal-Weight MD (ns)"),
        Line2D([0], [0], color=PALETTE["crimson"], marker="D", lw=1.05, ms=3.8, label="Equal-Weight MD (q=0.0066*)"),
    ]
    ax_a.legend(
        handles=leg_a,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        ncol=3,
        fontsize=4.95,
        frameon=False,
        handlelength=1.35,
        columnspacing=0.95,
    )

    # Crisp right-aligned header summary pill (zero collision with legend!)
    fig.text(
        0.968,
        0.916,
        r"RegSimplex shrinks $\mathit{w}_{\mathrm{MD}} \leq 0.040 \rightarrow$ 0/11 regressions",
        ha="right",
        va="center",
        fontsize=4.65,
        fontweight="bold",
        color=PALETTE["navy_dark"],
        bbox=dict(
            boxstyle="round,pad=0.22,rounding_size=0.35",
            facecolor=PALETTE["navy_tint"],
            edgecolor="#93C5FD",
            linewidth=0.50,
        ),
        zorder=10,
    )

    # =========================================================================
    # PANEL b (Stage 1): Sequential Blue-Teal Gradient Cost Bars (1.0–5.5 s)
    # =========================================================================
    s1_ids = [
        ("rsa_static", "RSA"),
        ("plddt_afdb", "pLDDT"),
        ("proteinmpnn_bb", "ProteinMPNN"),
        ("thermompnn", "ThermoMPNN"),
        ("esm2_650m", "ESM-2 650M"),
        ("saprot_650m", "SaProt 650M"),
    ]
    s1_labels, s1_secs = [], []
    for mid, short in s1_ids:
        val = float(cl.loc[cl["method_id"] == mid, "marginal_gpu_sec"].iloc[0])
        s1_labels.append(short)
        s1_secs.append(val)
    s1_labels.append("RSA+SaProt")
    s1_secs.append(5.5)

    seq_cmap = LinearSegmentedColormap.from_list("s1_seq", ["#38BDF8", "#0B5CAD", "#0F766E"])
    by = np.arange(len(s1_labels))
    for yi, (lbl, sec) in enumerate(zip(s1_labels, s1_secs)):
        c_bar = to_hex(seq_cmap(min(1.0, sec / 5.5)))
        is_combo = lbl == "RSA+SaProt"
        ax_b1.barh(
            yi,
            sec,
            height=0.62,
            color=c_bar,
            alpha=0.92,
            edgecolor=PALETTE["navy_dark"] if is_combo else "none",
            linewidth=0.55 if is_combo else 0.0,
            zorder=3,
        )
        ax_b1.text(
            sec + 0.16,
            yi,
            f"{sec:.1f} s",
            ha="left",
            va="center",
            fontsize=5.05,
            color=PALETTE["ink"],
            fontweight="bold" if is_combo else "normal",
        )

    ax_b1.set_yticks(by)
    ax_b1.set_yticklabels(s1_labels, fontsize=5.2, color=PALETTE["ink"])
    ax_b1.set_xlim(0, 7.6)
    ax_b1.set_xticks([0, 2, 4, 6])
    ax_b1.set_xticklabels(["0", "2", "4", "6"], fontsize=5.5)
    ax_b1.set_xlabel("GPU-s / protein", fontsize=5.95, labelpad=2.0)
    ax_b1.set_title("Stage-1 cost (1.0–5.5 s)", fontsize=5.55, fontweight="bold", pad=5.5, loc="left")
    ax_b1.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.38, alpha=0.8, zorder=0)
    despine_clean(ax_b1, top=True, right=True)
    add_panel_label(ax_b1, "b", x=-0.46, y=1.18)

    # =========================================================================
    # PANEL b (Stage 2): Multi-stop luminous Sankey + Streamlines & Particles
    # =========================================================================
    ax_b2.set_xlim(0.0, 1.0)
    ax_b2.set_ylim(0.0, 1.0)
    ax_b2.axis("off")

    ax_b2.text(
        0.50,
        0.965,
        "Selective triage routing",
        ha="center",
        va="top",
        fontsize=6.05,
        fontweight="bold",
        color=PALETTE["ink"],
    )

    # Rounded source node (100% Stage-1 screened)
    ax_b2.add_patch(
        FancyBboxPatch(
            (0.02, 0.13),
            0.056,
            0.68,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            facecolor=PALETTE["navy"],
            edgecolor=PALETTE["white"],
            lw=0.65,
            zorder=4,
        )
    )
    ax_b2.text(0.02, 0.835, "100%\nStage-1", ha="left", va="bottom", fontsize=4.9, fontweight="bold", color=PALETTE["navy_dark"])

    # Upper ribbon: 75–90% Stop · 0 MD (Multi-stop luminous Sankey)
    draw_luminous_sankey(
        ax_b2,
        start_pos=(0.076, 0.54),
        end_pos=(0.635, 0.61),
        width_start=0.52,
        width_end=0.46,
        color_start=PALETTE["navy"],
        color_end=PALETTE["teal"],
        alpha_start=0.58,
        alpha_end=0.80,
        n_segments=64,
        curvature=0.48,
        highlight_edge=True,
        highlight_alpha=0.68,
        border_lw=0.50,
        zorder=2.5,
    )
    # White cubic-Bézier flow streamlines + staggered particles inside Stop ribbon
    for off, t_dots in [
        (-0.30, (0.20, 0.56, 0.82)),
        (-0.10, (0.34, 0.70)),
        (0.10, (0.26, 0.60, 0.86)),
        (0.30, (0.42, 0.76)),
    ]:
        sx, sy = _cubic_bezier_ribbon((0.076, 0.54), (0.635, 0.61), 0.52, 0.46, off, curvature=0.48)
        ax_b2.plot(sx, sy, color="#FFFFFF", linewidth=0.46, alpha=0.38, zorder=3.3)
        idx = [int(td_i * (len(sx) - 1)) for td_i in t_dots]
        ax_b2.scatter(
            sx[idx],
            sy[idx],
            s=4.2,
            facecolor="#FFFFFF",
            edgecolor="none",
            alpha=0.72,
            zorder=3.6,
        )

    ax_b2.add_patch(
        FancyBboxPatch(
            (0.635, 0.38),
            0.044,
            0.46,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor=PALETTE["teal"],
            edgecolor=PALETTE["white"],
            lw=0.55,
            zorder=4,
        )
    )
    ax_b2.text(
        0.698,
        0.61,
        "75–90%\nStop · 0 MD\n(≤5.5 s/prot.)",
        ha="left",
        va="center",
        fontsize=5.25,
        fontweight="bold",
        color=PALETTE["teal"],
    )

    # Lower ribbon: 10–25% Escalate Single-T MD (Multi-stop luminous Sankey)
    draw_luminous_sankey(
        ax_b2,
        start_pos=(0.076, 0.21),
        end_pos=(0.635, 0.16),
        width_start=0.14,
        width_end=0.18,
        color_start=PALETTE["navy"],
        color_end=PALETTE["amber"],
        alpha_start=0.56,
        alpha_end=0.84,
        n_segments=64,
        curvature=0.48,
        highlight_edge=True,
        highlight_alpha=0.68,
        border_lw=0.50,
        zorder=2.5,
    )
    # White cubic-Bézier flow streamlines + staggered particles inside Escalate ribbon
    for off, t_dots in [
        (-0.22, (0.28, 0.68)),
        (0.22, (0.48, 0.84)),
    ]:
        sx, sy = _cubic_bezier_ribbon((0.076, 0.21), (0.635, 0.16), 0.14, 0.18, off, curvature=0.48)
        ax_b2.plot(sx, sy, color="#FFFFFF", linewidth=0.42, alpha=0.42, zorder=3.3)
        idx = [int(td_i * (len(sx) - 1)) for td_i in t_dots]
        ax_b2.scatter(
            sx[idx],
            sy[idx],
            s=3.6,
            facecolor="#FFFFFF",
            edgecolor="none",
            alpha=0.76,
            zorder=3.6,
        )

    ax_b2.add_patch(
        FancyBboxPatch(
            (0.635, 0.07),
            0.044,
            0.18,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor=PALETTE["amber"],
            edgecolor=PALETTE["white"],
            lw=0.55,
            zorder=4,
        )
    )
    ax_b2.text(
        0.698,
        0.16,
        "10–25%\nEscalate\nSingle-T MD",
        ha="left",
        va="center",
        fontsize=5.25,
        fontweight="bold",
        color="#9A5200",
    )

    # =========================================================================
    # PANEL b (Stage 3): 0–100% Bullet-Bar Compute Savings Tracks
    # =========================================================================
    payoff_items = [
        ("vs 3-T\n(10% routed)", 96.8, PALETTE["emerald"], "96.8% (31.2×)"),
        ("vs 3-T\n(25% routed)", 92.0, PALETTE["teal"], "92.0% (12.5×)"),
        ("vs 1-T\n(10% routed)", 90.0, PALETTE["navy"], "90.0%"),
        ("vs 1-T\n(25% routed)", 75.0, PALETTE["slate_blue"], "75.0%"),
    ]
    py = np.arange(len(payoff_items))[::-1]
    for yi, (lbl, pct, col, txt) in zip(py, payoff_items):
        ax_b3.barh(yi, 100.0, height=0.56, color="#EBF1F6", edgecolor="#D5E0EA", lw=0.45, zorder=1)
        is_top = pct == 96.8
        ax_b3.barh(
            yi,
            pct,
            height=0.56,
            color=col,
            alpha=0.92,
            edgecolor=to_rgba(PALETTE["emerald"], 0.45) if is_top else "none",
            linewidth=1.15 if is_top else 0.0,
            zorder=3,
        )
        ax_b3.text(
            pct - 3.0,
            yi,
            txt,
            ha="right",
            va="center",
            fontsize=4.95,
            fontweight="bold",
            color=auto_text_color(col),
            zorder=4.5,
        )

    ax_b3.set_yticks(py)
    ax_b3.set_yticklabels([p[0] for p in payoff_items], fontsize=5.15, color=PALETTE["ink"])
    ax_b3.set_xlim(0, 104)
    ax_b3.set_xticks([0, 25, 50, 75, 100])
    ax_b3.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=5.5)
    ax_b3.set_xlabel("GPU compute saved (%)", fontsize=5.95, labelpad=2.0)
    ax_b3.set_title("Savings & payoff (0/11 reg.)", fontsize=5.85, fontweight="bold", pad=5.5, loc="left")
    ax_b3.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.38, alpha=0.7, zorder=0)
    despine_clean(ax_b3, top=True, right=True)

    # =========================================================================
    # Dedicated bottom strip: 3 Trigger Pills + Square-Aspect Pure-Vector Icons
    # =========================================================================
    ax_trig.text(0.182, 0.66, "Escalation triggers:", ha="right", va="center", fontsize=5.05, fontweight="bold", color=PALETTE["slate"])

    pill_specs = [
        (0.205, "1. High discordance", PALETTE["ice_tint"], "#93C5FD", PALETTE["navy_dark"], "split"),
        (0.435, "2. Metal/ion pocket", PALETTE["amber_tint"], PALETTE["amber"], "#9A5200", "metal"),
        (0.665, "3. Buried holo core", PALETTE["teal_tint"], PALETTE["teal"], PALETTE["teal"], "core"),
    ]
    pill_w = 0.205
    pill_h = 0.46
    pill_y = 0.43
    trig_aspect = (0.068 * 136.0) / (0.930 * 183.0)  # height_mm / width_mm for round corners
    for px, text, fc, ec, tc, icon_kind in pill_specs:
        ax_trig.add_patch(
            FancyBboxPatch(
                (px, pill_y),
                pill_w,
                pill_h,
                boxstyle="round,pad=0.0,rounding_size=0.012",
                mutation_aspect=1.0 / trig_aspect,
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.55,
                zorder=4,
            )
        )
        # Text shifted slightly right to make clean room for the square-aspect vector icon
        ax_trig.text(
            px + 0.044,
            pill_y + pill_h / 2.0,
            text,
            ha="left",
            va="center",
            fontsize=4.85,
            fontweight="bold",
            color=tc,
            zorder=6,
        )
        # Compute icon center in figure coordinates for guaranteed 1:1 square aspect
        cx_fig = 0.035 + 0.930 * (px + 0.022)
        cy_fig = 0.056 + 0.068 * (pill_y + pill_h / 2.0)
        ax_ic = _draw_square_icon_axes(fig, cx_fig, cy_fig, size_mm=2.9)

        if icon_kind == "split":
            # Split-arrow gauge: central dot + diverging navy & amber arrows
            ax_ic.add_patch(Circle((0.20, 0.50), 0.11, facecolor=PALETTE["navy_dark"], edgecolor="none", zorder=5))
            ax_ic.add_patch(
                FancyArrowPatch(
                    (0.26, 0.54),
                    (0.90, 0.88),
                    arrowstyle="-|>",
                    mutation_scale=4.0,
                    linewidth=0.85,
                    color=PALETTE["navy"],
                    zorder=4,
                )
            )
            ax_ic.add_patch(
                FancyArrowPatch(
                    (0.26, 0.46),
                    (0.90, 0.12),
                    arrowstyle="-|>",
                    mutation_scale=4.0,
                    linewidth=0.85,
                    color=PALETTE["amber"],
                    zorder=4,
                )
            )
        elif icon_kind == "metal":
            # Amber metal dot + thin dashed coordination ring
            ax_ic.add_patch(
                Circle(
                    (0.50, 0.50),
                    0.39,
                    facecolor="none",
                    edgecolor=PALETTE["amber"],
                    linewidth=0.65,
                    linestyle=(0, (2, 1.5)),
                    zorder=4,
                )
            )
            ax_ic.add_patch(Circle((0.50, 0.50), 0.21, facecolor=PALETTE["amber"], edgecolor="#FFFFFF", linewidth=0.35, zorder=5))
        elif icon_kind == "core":
            # Concentric buried core ring
            ax_ic.add_patch(
                Circle(
                    (0.50, 0.50),
                    0.41,
                    facecolor="none",
                    edgecolor=PALETTE["teal"],
                    linewidth=0.75,
                    zorder=4,
                )
            )
            ax_ic.add_patch(Circle((0.50, 0.50), 0.19, facecolor=PALETTE["teal"], edgecolor="none", zorder=5))

    ax_trig.text(
        0.50,
        0.13,
        "Skip: 3-T temperature sweeps & naive equal-weight MD fusion",
        ha="center",
        va="center",
        fontsize=4.85,
        color=PALETTE["crimson"],
        style="italic",
    )

    # =========================================================================
    # Sleek full-width break-even callout bar (crisp isotropic corners)
    # =========================================================================
    be_aspect = (0.034 * 136.0) / (0.930 * 183.0)
    ax_be.add_patch(
        FancyBboxPatch(
            (0.0, 0.04),
            1.0,
            0.92,
            boxstyle="round,pad=0.0,rounding_size=0.006",
            mutation_aspect=1.0 / be_aspect,
            facecolor="#F1F5F9",
            edgecolor="#CBD5E1",
            linewidth=0.55,
            zorder=1,
        )
    )
    ax_be.add_patch(
        Rectangle(
            (0.0, 0.04),
            0.0065,
            0.92,
            facecolor=PALETTE["teal"],
            edgecolor="none",
            zorder=2,
        )
    )
    # Render text segments cleanly centered with balanced spacing around dot
    seg_y = 0.50
    ax_be.text(0.328, seg_y, "Pretraining break-even (27,076 GPU-h):", ha="right", va="center", fontsize=5.0, color=PALETTE["slate"], fontweight="bold")
    ax_be.text(0.336, seg_y, "22.6 proteins", ha="left", va="center", fontsize=5.05, color=PALETTE["emerald"], fontweight="bold")
    ax_be.text(0.425, seg_y, "(vs 3-T sweep)  ·  ", ha="left", va="center", fontsize=5.0, color=PALETTE["slate"])
    ax_be.text(0.542, seg_y, "70.5 proteins", ha="left", va="center", fontsize=5.05, color=PALETTE["navy_dark"], fontweight="bold")
    ax_be.text(0.631, seg_y, "(vs single-T 320 K MD)", ha="left", va="center", fontsize=5.0, color=PALETTE["slate"])

    clip = check_canvas_clipping(fig)
    pdf_path, png_path, overlaps = save_figure(fig, OUT_DIR, "fig_ncs_4", dpi=300, check_overlaps=True)
    plt.close(fig)
    return pdf_path, png_path, overlaps, clip


if __name__ == "__main__":
    pdf, png, ov, clip = build_fig4()
    print(f"Saved: {pdf}")
    print(f"Saved: {png}")
    print(f"Overlap count: {len(ov)}")
    for item in ov:
        print("  OVERLAP:", item)
    print(f"Clipping count: {len(clip)}")
    for item in clip:
        print("  CLIP:", item)
