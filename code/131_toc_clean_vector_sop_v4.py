#!/usr/bin/env python3
"""
Minimalist Nature-Studio Vector Clean TOC / Graphical Abstract (NC v4.0)
Project: 【30·MeltSlope-Dyn】
Canvas: 180.0 mm x 74.0 mm | Pure white canvas, >=40% negative space,
thin 0.6 pt neutral dividers, Liberation Sans >=7.0 pt, pdf.fonttype=42,
Okabe-Ito palette, ZERO SaaS cards / gradient bars / clipart / circular avatars.

Outputs:
  - nc_v4_build/previews/toc_clean_vector_sop.pdf
  - nc_v4_build/previews/toc_clean_vector_sop.png
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import matplotlib
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.74
from matplotlib import font_manager as _fm

for _f in (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
):
    if Path(_f).exists():
        try:
            _fm.fontManager.addfont(_f)
        except Exception:
            pass

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image

# ==================== PATHS ====================
SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_DIR = SCRIPT_DIR.parent
WORKSPACE_ROOT = BUILD_DIR.parent
OUT_PREV = BUILD_DIR / "previews"
OUT_PREV.mkdir(parents=True, exist_ok=True)

OUT_PDF = OUT_PREV / "toc_clean_vector_sop.pdf"
OUT_PNG = OUT_PREV / "toc_clean_vector_sop.png"

FIG1_CANDIDATES = [
    WORKSPACE_ROOT / "PART1_manuscripts_figures" / "FINAL_2026-12-10" / "NC" / "04_figures" / "fig1_concept.pdf",
    WORKSPACE_ROOT / "PART1_manuscripts_figures" / "FINAL_2026-12-10" / "ACS" / "JCIM" / "04_figures" / "fig1_concept.pdf",
    BUILD_DIR / "04_figures" / "fig1_concept.pdf",
]
FIG1_PDF = next((p for p in FIG1_CANDIDATES if p.exists()), None)

# ==================== STYLE ====================
FIG_W_MM = 180.0
FIG_H_MM = 74.0
MM_TO_IN = 1.0 / 25.4

C = {
    "blue": "#0072B2",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "ink": "#1A222A",
    "slate": "#4B5563",
    "gray": "#7A8694",
    "divider": "#D5DCE3",
    "white": "#FFFFFF",
}


def configure_rc() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "axes.unicode_minus": False,
        "axes.edgecolor": C["ink"],
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "figure.facecolor": C["white"],
        "axes.facecolor": C["white"],
    })


def extract_pymol_crops(pdf_path: Path | None) -> list[np.ndarray]:
    """Extract the 3 real PyMOL 2lfeA00 renders (320 K, 379 K, 450 K) with clean alpha matting."""
    if pdf_path is None or not pdf_path.exists():
        return []
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            prefix = str(Path(tmpdir) / "img")
            subprocess.run(
                ["pdfimages", "-png", str(pdf_path), prefix],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            imgs = []
            for idx in range(3):
                p = Path(f"{prefix}-00{idx}.png")
                if not p.exists():
                    continue
                im = Image.open(p).convert("RGBA")
                arr = np.array(im, dtype=np.float32)
                rgb = arr[:, :, :3]
                corners = np.concatenate(
                    [
                        rgb[:12, :12].reshape(-1, 3),
                        rgb[:12, -12:].reshape(-1, 3),
                        rgb[-12:, :12].reshape(-1, 3),
                        rgb[-12:, -12:].reshape(-1, 3),
                    ],
                    axis=0,
                )
                bg_rgb = np.median(corners, axis=0)
                dist = np.linalg.norm(rgb - bg_rgb, axis=2)
                alpha_f = np.clip((dist - 12.0) / 18.0, 0.0, 1.0)
                a_safe = np.maximum(alpha_f, 0.20)[:, :, None]
                rgb_clean = np.clip((rgb - (1.0 - alpha_f[:, :, None]) * bg_rgb) / a_safe, 0.0, 255.0)
                rgb_out = np.where(alpha_f[:, :, None] > 0.02, rgb_clean, rgb)
                arr[:, :, :3] = rgb_out
                arr[:, :, 3] = np.minimum(arr[:, :, 3], alpha_f * 255.0)
                ys, xs = np.where(arr[:, :, 3] > 20)
                if len(ys) > 0:
                    pad = 6
                    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
                    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
                    arr = arr[y0:y1, x0:x1]
                imgs.append(arr.astype(np.uint8))
            return imgs
    except Exception:
        return []


def draw_fallback_protein(ax: plt.Axes, cx: float, cy: float, spread: float, color: str) -> None:
    """Minimalist geometric vector fold silhouette if PyMOL crop is unavailable."""
    t = np.linspace(0, 2 * np.pi, 160)
    r = 4.2 + 1.2 * np.sin(3 * t)
    for k in range(3):
        ang = t + k * 0.25 * spread
        dx = spread * (k - 1) * 1.4
        dy = spread * (k - 1) * 0.9
        x = cx + (r + spread * 1.4 * np.cos(4 * t + k)) * np.cos(ang) * 0.85 + dx
        y = cy + (r + spread * 1.2 * np.sin(5 * t + k)) * np.sin(ang) * 0.72 + dy
        ax.plot(x, y, color=color, lw=1.0, alpha=0.85 - 0.22 * k, zorder=3)


def main() -> None:
    configure_rc()
    crops = extract_pymol_crops(FIG1_PDF)

    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)

    # Master full-bleed vector canvas in mm coordinates (0..180 x 0..74)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, FIG_W_MM)
    ax.set_ylim(0.0, FIG_H_MM)
    ax.axis("off")

    # Thin 0.6 pt neutral vertical dividers
    for x_div in (57.5, 113.0):
        ax.plot([x_div, x_div], [4.0, 70.0], color=C["divider"], lw=0.6, zorder=1)

    # =========================================================================
    # COLUMN 1: 1. Thermal Noise Collapse (x: 2.5 to 55.0 mm)
    # =========================================================================
    ax.plot([3.0, 13.0], [70.2, 70.2], color=C["vermilion"], lw=1.3, solid_capstyle="butt")
    ax.text(3.0, 68.5, "1. Thermal Noise Collapse", fontsize=8.4, fontweight="bold", color=C["ink"], va="top", ha="left")

    # 320 K -> 379 K -> 450 K PyMOL crops directly on pure white (no circles/cards)
    xs_mol = [11.2, 29.0, 46.8]
    temps = ["320 K", "379 K", "450 K"]
    t_cols = [C["blue"], C["orange"], C["vermilion"]]
    y_mol = 54.0

    for i, (xm, t_lbl, t_col) in enumerate(zip(xs_mol, temps, t_cols)):
        if len(crops) == 3:
            im_arr = crops[i]
            max_dim = max(im_arr.shape[0], im_arr.shape[1])
            zoom = 37.0 / max_dim
            oi = OffsetImage(im_arr, zoom=zoom, interpolation="lanczos")
            ab = AnnotationBbox(oi, (xm, y_mol), frameon=False, pad=0.0, zorder=3)
            ax.add_artist(ab)
        else:
            draw_fallback_protein(ax, xm, y_mol, spread=0.25 + i * 0.65, color=t_col)

        ax.text(xm, 44.8, t_lbl, fontsize=7.2, fontweight="bold", color=t_col, ha="center", va="top")

        if i < 2:
            arr = FancyArrowPatch(
                (xm + 6.8, y_mol), (xs_mol[i + 1] - 6.8, y_mol),
                arrowstyle="-|>,head_length=2.8,head_width=1.8",
                color=C["gray"], lw=0.75, zorder=2,
            )
            ax.add_patch(arr)

    # Minimalist Signal-vs-Noise Cone (320 -> 379 -> 450 K)
    x_cone = np.linspace(7.5, 50.5, 80)
    frac = (x_cone - 7.5) / (50.5 - 7.5)
    y_mid = 30.2

    noise_half = 1.4 + 6.8 * (frac ** 1.35)
    ax.fill_between(x_cone, y_mid - noise_half, y_mid + noise_half, color=C["vermilion"], alpha=0.14, lw=0, zorder=1)
    ax.plot(x_cone, y_mid + noise_half, color=C["vermilion"], lw=0.9, ls="--", zorder=2)
    ax.plot(x_cone, y_mid - noise_half, color=C["vermilion"], lw=0.9, ls="--", zorder=2)

    sig_half = 1.15 - 0.55 * frac
    ax.fill_between(x_cone, y_mid - sig_half, y_mid + sig_half, color=C["blue"], alpha=0.22, lw=0, zorder=2)
    ax.plot(x_cone, np.full_like(x_cone, y_mid), color=C["blue"], lw=1.1, zorder=3)

    ax.text(7.5, y_mid + 3.4, "Site signal", fontsize=7.0, fontweight="bold", color=C["blue"], ha="left", va="bottom")
    ax.text(50.5, y_mid + 8.8, "Thermal noise cone", fontsize=7.0, fontweight="bold", color=C["vermilion"], ha="right", va="bottom")
    ax.text(7.5, 20.5, "320 K", fontsize=7.0, color=C["slate"], ha="left", va="top")
    ax.text(29.0, 20.5, "379 K", fontsize=7.0, color=C["slate"], ha="center", va="top")
    ax.text(50.5, 20.5, "450 K", fontsize=7.0, color=C["slate"], ha="right", va="top")

    # Crisp bottom typographic metrics (zero boxes)
    ax.plot([3.0, 53.5], [16.2, 16.2], color=C["divider"], lw=0.55)
    ax.text(3.0, 14.0, "ICC:", fontsize=7.3, fontweight="bold", color=C["ink"], va="top", ha="left")
    ax.text(10.5, 14.0, "0.948 → 0.494", fontsize=7.3, fontweight="bold", color=C["vermilion"], va="top", ha="left")
    ax.text(33.5, 14.0, "(24.1% < 0)", fontsize=7.1, color=C["slate"], va="top", ha="left")

    ax.text(3.0, 8.4, "AUROC:", fontsize=7.3, fontweight="bold", color=C["ink"], va="top", ha="left")
    ax.text(15.5, 8.4, "0.644 → 0.528", fontsize=7.3, fontweight="bold", color=C["vermilion"], va="top", ha="left")
    ax.text(38.5, 8.4, "(tie-aware)", fontsize=7.0, style="italic", color=C["slate"], va="top", ha="left")

    # =========================================================================
    # COLUMN 2: 2. Signal Fate & Distillation (x: 60.5 to 110.5 mm)
    # =========================================================================
    ax.plot([60.5, 70.5], [70.2, 70.2], color=C["blue"], lw=1.3, solid_capstyle="butt")
    ax.text(60.5, 68.5, "2. Signal Fate & Distillation", fontsize=8.4, fontweight="bold", color=C["ink"], va="top", ha="left")

    # Origin dot
    ox, oy = 72.0, 42.8
    ax.plot(ox, oy, marker="o", ms=5.0, color=C["ink"], zorder=4)
    ax.text(ox - 2.2, oy, "Sequence &\nstructure", fontsize=7.0, color=C["slate"], ha="right", va="center", linespacing=1.15)

    # Upper branch: Dashed vermilion dead-end (ESMDance 0.597)
    p_up = MplPath(
        [(ox + 1.0, oy + 0.6), (77.5, oy + 12.2), (84.0, 55.8), (96.0, 55.8)],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    ax.add_patch(PathPatch(p_up, facecolor="none", edgecolor=C["vermilion"], lw=1.55, ls="--", zorder=3))
    ax.plot([96.0, 96.0], [53.4, 58.2], color=C["vermilion"], lw=1.5, zorder=4)
    ax.text(98.0, 55.8, "×", fontsize=10.5, fontweight="bold", color=C["vermilion"], va="center", ha="left")

    ax.text(76.0, 61.6, "Dynamics-head distillation", fontsize=7.2, fontweight="bold", color=C["vermilion"], ha="left", va="bottom")
    ax.text(76.0, 58.0, "ESMDance  0.597", fontsize=7.4, fontweight="bold", color=C["ink"], ha="left", va="bottom")
    # Nudged right and slightly up for crisp breathing room from the curved dashed spline
    ax.text(80.8, 53.5, "Transfers thermal noise", fontsize=7.0, style="italic", color=C["slate"], ha="left", va="top")

    # Lower branch: Solid blue/teal retained path (Static burial / Aux. fusion 0.844–0.863)
    p_lo = MplPath(
        [(ox + 1.0, oy - 0.6), (77.5, oy - 13.5), (84.0, 29.2), (102.5, 29.2)],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    ax.add_patch(PathPatch(p_lo, facecolor="none", edgecolor=C["blue"], lw=1.9, zorder=3))
    arr_lo = FancyArrowPatch(
        (100.5, 29.2), (105.5, 29.2),
        arrowstyle="-|>,head_length=4.0,head_width=2.6",
        color=C["teal"], lw=1.9, zorder=4,
    )
    ax.add_patch(arr_lo)

    # Nudged right for crisp breathing room from the curved blue spline
    ax.text(80.0, 35.8, "Static burial / Aux. fusion", fontsize=7.2, fontweight="bold", color=C["blue"], ha="left", va="bottom")
    ax.text(81.5, 32.0, "AUROC  0.844–0.863", fontsize=7.4, fontweight="bold", color=C["teal"], ha="left", va="bottom")
    ax.text(72.0, 26.2, "rASA 0.863 · ESM-2+rASA 0.844", fontsize=7.0, color=C["slate"], ha="left", va="top")

    # Minimal 1D quantitative hairline scale at bottom of Col 2 (0.50 to 0.90)
    sx0, sx1, sy = 62.0, 109.5, 11.8
    ax.plot([sx0, sx1], [sy, sy], color=C["ink"], lw=0.65, zorder=2)

    def map_s(v: float) -> float:
        return sx0 + (v - 0.50) / (0.90 - 0.50) * (sx1 - sx0)

    for tv in (0.50, 0.60, 0.70, 0.80, 0.90):
        tx = map_s(tv)
        ax.plot([tx, tx], [sy - 1.0, sy + 1.0], color=C["ink"], lw=0.6)
        ax.text(tx, sy - 2.1, f"{tv:.1f}", fontsize=7.0, color=C["slate"], ha="center", va="top")

    # Non-overlapping labels on 1D hairline
    px_esm = map_s(0.597)
    ax.plot(px_esm, sy, marker="o", ms=4.8, color=C["vermilion"], markeredgecolor=C["white"], markeredgewidth=0.5, zorder=4)
    ax.text(px_esm, sy + 2.6, "0.597", fontsize=7.0, fontweight="bold", color=C["vermilion"], ha="center", va="bottom")

    px_fus = map_s(0.844)
    ax.plot(px_fus, sy, marker="o", ms=4.8, color=C["teal"], markeredgecolor=C["white"], markeredgewidth=0.5, zorder=4)
    ax.text(px_fus - 1.4, sy + 2.6, "0.844", fontsize=7.0, fontweight="bold", color=C["teal"], ha="right", va="bottom")

    px_rsa = map_s(0.863)
    ax.plot(px_rsa, sy, marker="o", ms=4.8, color=C["blue"], markeredgecolor=C["white"], markeredgewidth=0.5, zorder=4)
    ax.plot([px_rsa, px_rsa], [sy + 1.4, sy + 6.4], color=C["blue"], lw=0.65, zorder=3)
    ax.text(px_rsa, sy + 6.8, "0.863", fontsize=7.0, fontweight="bold", color=C["blue"], ha="center", va="bottom")

    ax.text((sx0 + sx1) / 2.0, 4.8, "Domainome AUROC (tie-aware)", fontsize=7.0, color=C["slate"], ha="center", va="bottom")

    # =========================================================================
    # COLUMN 3: 3. Two-Stage Screening SOP (Real Log-Cost Axis)
    # =========================================================================
    ax.plot([116.0, 126.0], [70.2, 70.2], color=C["teal"], lw=1.3, solid_capstyle="butt")
    ax.text(116.0, 68.5, "3. Two-Stage Screening SOP", fontsize=8.4, fontweight="bold", color=C["ink"], va="top", ha="left")

    # Genuine quantitative log10-seconds axes
    ax_sop = fig.add_axes([125.0 / FIG_W_MM, 25.0 / FIG_H_MM, 52.2 / FIG_W_MM, 38.0 / FIG_H_MM])
    ax_sop.spines["top"].set_visible(False)
    ax_sop.spines["right"].set_visible(False)
    ax_sop.tick_params(axis="both", labelsize=7.0, pad=1.8)
    ax_sop.set_xscale("log")

    ax_sop.axvspan(0.4, 1.5e2, color=C["teal"], alpha=0.06, zorder=0)
    ax_sop.axhline(0.50, color="#9CA3AF", lw=0.7, ls="--", zorder=1)

    # Static rASA (~1 s, 0.863)
    ax_sop.plot(1.0, 0.863, marker="s", ms=5.2, color=C["blue"], markeredgecolor=C["white"], markeredgewidth=0.5, zorder=4)
    ax_sop.text(1.8, 0.866, "Static rASA\n0.863", fontsize=7.0, fontweight="bold", color=C["blue"], ha="left", va="center", linespacing=1.08)

    # ESM-2 / MPNN (~12 s, 0.802-0.806)
    ax_sop.plot([12.0, 12.0], [0.802, 0.806], color=C["teal"], lw=2.2, zorder=3)
    ax_sop.plot(12.0, 0.804, marker="o", ms=5.0, color=C["teal"], markeredgecolor=C["white"], markeredgewidth=0.5, zorder=4)
    ax_sop.text(26.0, 0.802, "ESM-2 / MPNN\n0.802–0.806", fontsize=7.0, fontweight="bold", color=C["teal"], ha="left", va="center", linespacing=1.08)

    # Single-T 320 K MD (~2e5 s, 0.761 all / 0.630 buried)
    t_320 = 2.0e5
    ax_sop.plot([t_320, t_320], [0.630, 0.761], color=C["orange"], lw=0.85, ls=":", zorder=2)
    ax_sop.plot(t_320, 0.761, marker="o", ms=5.2, color=C["orange"], markeredgecolor=C["white"], markeredgewidth=0.5, zorder=4)
    ax_sop.plot(t_320, 0.630, marker="D", ms=4.5, color=C["white"], markeredgecolor=C["orange"], markeredgewidth=1.2, zorder=4)
    ax_sop.text(t_320 * 0.55, 0.766, "320 K MD\n0.761", fontsize=7.0, fontweight="bold", color=C["orange"], ha="right", va="center", linespacing=1.05)
    ax_sop.text(t_320 * 0.55, 0.625, "buried\n0.630", fontsize=7.0, color=C["orange"], ha="right", va="center", linespacing=1.02)

    # Multi-T MD slope (~4.3e6 s, 0.644) - placed cleanly below-left to avoid any touch with 320 K MD
    t_multi = 4.3e6
    ax_sop.plot(t_multi, 0.644, marker="o", ms=5.2, color=C["vermilion"], markeredgecolor=C["white"], markeredgewidth=0.5, zorder=4)
    ax_sop.text(t_multi * 1.45, 0.668, "Multi-T MD\n0.644", fontsize=7.0, fontweight="bold", color=C["vermilion"], ha="right", va="bottom", linespacing=1.05)

    # Stage 1 label
    ax_sop.text(0.55, 0.522, "Stage 1\n(≤10² s)", fontsize=7.0, color=C["teal"], ha="left", va="bottom", linespacing=1.05)

    ax_sop.set_xlim(0.4, 9.5e6)
    ax_sop.set_ylim(0.49, 0.91)
    ax_sop.set_xticks([1e0, 1e2, 1e4, 1e6])
    ax_sop.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax_sop.minorticks_off()
    ax_sop.set_xlabel("Compute cost per domain (s, log scale)", fontsize=7.1, labelpad=2.0)
    ax_sop.set_ylabel("AUROC", fontsize=7.1, labelpad=2.0)

    # Concise 2-stage decision note at bottom of Column 3 (zero cards, zero clipping)
    ax.plot([116.0, 177.5], [15.4, 15.4], color=C["divider"], lw=0.55)
    ax.text(
        116.0, 13.6,
        "Stage 1: Rank with rASA + MPNN / ESM-2 (≤10 s).",
        fontsize=7.0, fontweight="bold", color=C["ink"], va="top", ha="left",
    )
    ax.text(
        116.0, 9.4,
        "Stage 2: Reserve 320 K MD for buried-core shortlist.",
        fontsize=7.0, color=C["slate"], va="top", ha="left",
    )
    ax.text(
        116.0, 5.2,
        "ProTherm: ESM-2 35M fails (0.500) → rASA/MPNN.",
        fontsize=7.0, fontweight="bold", color=C["vermilion"], va="top", ha="left",
    )

    fig.savefig(OUT_PDF, format="pdf")
    fig.savefig(OUT_PNG, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved: {OUT_PDF}")
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
