#!/usr/bin/env python3
"""NC v4.0 Asymmetric 3-Panel Hero Figure 1 builder for 【30·MeltSlope-Dyn】.

Design specification (the target journal v4.0):
  - Canvas: 180.0 mm x 106.0 mm, pure white background, top/right spines off,
    Liberation Sans >= 7.0 pt everywhere, pdf.fonttype = 42, Okabe-Ito palette,
    ZERO rounded SaaS cards, ZERO 9-row lollipop duplication.
  - Panel a (Left ~52% width, full height): Frameless dual-track physical
    contrast using real PyMOL 2lfeA00 frames:
      * Top track (#0072B2 accent): Large frameless folded 2lfeA00 (320 K) +
        crisp callout "Static burial (rASA) · ~1 s · AUROC 0.863".
      * Bottom track (#D55E00 accent): Larger frameless 320 K -> 379 K -> 450 K
        unfolding frames directly above the real 5-replicate RMSF fan-out curve
        (Folded 320–379 K vs Unfolding >379 K) + crisp callout
        "Multi-T MD (5 T × 5 reps) · ~50 d · AUROC 0.644".
  - Panel b (Top-right ~48% width): Full mdCATH library ICC collapse
    (n = 5,398 domains; 320 K RMSF med 0.948 vs Thermal slope med 0.494),
    pale vermilion ICC < 0 zone annotated "24.1% noise > signal".
  - Panel c (Bottom-right ~48% width): 7-anchor Accuracy vs. Compute Cost
    ladder (rASA 0.863, ESM-2 + MD fusion 0.844, ProteinMPNN 0.806,
    ESM-2 35M 0.802, 320 K RMSF 0.761, Thermal slope 0.644, ESMDance 0.597)
    on pure white with 2 faint vertical dashed tier lines, clean blue
    "Pareto frontier (0.863)" line, crisp short vertical rescue arrow
    "ESMDance -> fusion (+0.248)", and bottom span "~10^6x compute cost".
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.72
from matplotlib import font_manager as _fm

# Register Liberation Sans (Arial-metric system font for NC typography)
for _font_path in (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-BoldItalic.ttf",
):
    try:
        if Path(_font_path).is_file():
            _fm.fontManager.addfont(_font_path)
    except Exception:
        pass

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde


# ==================== PATHS & DATA RESOLUTION ====================
SCRIPT_PATH = Path(__file__).resolve()
NC_V4_DIR = SCRIPT_PATH.parent.parent
WORKSPACE_ROOT = NC_V4_DIR.parent
ROOT_TTL = WORKSPACE_ROOT.parent.parent

RESULTS_DIR = NC_V4_DIR / "results"
ORIG_NC_FIG1_PDF = (
    WORKSPACE_ROOT / "PART1_manuscripts_figures/FINAL_2026-12-10/NC/04_figures/fig1_concept.pdf"
)


def _resolve_existing(candidates: Sequence[Path]) -> Path:
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


ICC_CSV = _resolve_existing([
    RESULTS_DIR / "full_library_icc_5398.csv",
    Path("results/full_library_icc_5398.csv"),
])

REPLICATES_2LFEA00_CSV = _resolve_existing([
    RESULTS_DIR / "2lfeA00_replicates_rmsf.csv",
    Path("results/2lfeA00_replicates_rmsf.csv"),
])

COST_CSV = _resolve_existing([
    ROOT_TTL / "output/NC_FINAL_PACK_v2_2026-12-09/data/fig5_accuracy_cost_ladder_source.csv",
    ROOT_TTL / "intermediate/redesign_review/G30_FIGURE_REDESIGN_REVIEW_2026-12-09/03_data/fig5_accuracy_cost_ladder_source.csv",
    RESULTS_DIR / "fig5_accuracy_cost_ladder_source.csv",
])

PYMOL_FRAME_CANDIDATES = [
    [
        NC_V4_DIR / "figures/rebuild_2026-12-07/fig01/frames/frame-000.png",
        ROOT_TTL / "intermediate/fig01_frames/frame-000.png",
        WORKSPACE_ROOT / "nc_v4_build/03_source/fig01_frames/frame-000.png",
    ],
    [
        NC_V4_DIR / "figures/rebuild_2026-12-07/fig01/frames/frame-001.png",
        ROOT_TTL / "intermediate/fig01_frames/frame-001.png",
        WORKSPACE_ROOT / "nc_v4_build/03_source/fig01_frames/frame-001.png",
    ],
    [
        NC_V4_DIR / "figures/rebuild_2026-12-07/fig01/frames/frame-002.png",
        ROOT_TTL / "intermediate/fig01_frames/frame-002.png",
        WORKSPACE_ROOT / "nc_v4_build/03_source/fig01_frames/frame-002.png",
    ],
]

OUT_PDF_PRIMARY = NC_V4_DIR / "figures/fig1_concept.pdf"
OUT_PNG_PREVIEW = NC_V4_DIR / "figures/fig1_concept.png"

# Verified tie-aware Domainome AUROC & 95% CIs (18 proteins, 661 sites)
TIE_AWARE_ANCHORS: Dict[str, Tuple[float, float, float]] = {
    "rASA":              (0.863, 0.8382, 0.8897),
    "ESM-2 + MD fusion": (0.844, 0.7973, 0.8849),
    "ProteinMPNN":       (0.806, 0.7692, 0.8422),
    "ESM-2 35M":         (0.802, 0.7183, 0.8673),
    "320 K RMSF":        (0.761, 0.7118, 0.8061),
    "Thermal slope":     (0.644, 0.5641, 0.7281),
    "ESMDance":          (0.597, 0.5252, 0.6745),
}

# Okabe-Ito colorblind-safe palette
OI: Dict[str, str] = {
    "blue":      "#0072B2",
    "vermilion": "#D55E00",
    "green":     "#009E73",
    "sky":       "#56B4E9",
    "purple":    "#CC79A7",
    "orange":    "#E69F00",
    "dark":      "#222222",
    "gray":      "#666666",
    "mid_gray":  "#B8B8B8",
    "light_div": "#D6D6D6",
}


def configure_rcparams() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "font.size": 7.4,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.4,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
    })


def ensure_protein_frames() -> List[Path]:
    """Locate pure-white PyMOL 2lfeA00 frames, or extract from original PDF."""
    resolved = [_resolve_existing(cands) for cands in PYMOL_FRAME_CANDIDATES]
    if all(p.is_file() for p in resolved):
        return resolved

    extract_dir = NC_V4_DIR / "03_source/fig01_frames"
    extract_dir.mkdir(parents=True, exist_ok=True)
    if ORIG_NC_FIG1_PDF.is_file():
        subprocess.run(
            ["pdfimages", "-png", str(ORIG_NC_FIG1_PDF), str(extract_dir / "frame")],
            check=True,
            capture_output=True,
        )
        extracted = [
            extract_dir / "frame-000.png",
            extract_dir / "frame-001.png",
            extract_dir / "frame-002.png",
        ]
        if all(p.is_file() for p in extracted):
            return extracted
    raise FileNotFoundError("Could not locate or extract 2lfeA00 PyMOL frames.")


def load_clean_pymol_frame(png_path: Path, boost_contrast: bool = False) -> np.ndarray:
    """Load PyMOL frame onto pure white background, trimming outer white margin
    tightly and removing any pale card tint if extracted from a tinted PDF."""
    im = Image.open(png_path).convert("RGBA")
    white = Image.new("RGBA", im.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(white, im).convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0

    # Remove subtle card tint if extracted from a tinted PDF
    bg = arr[0, 0].copy()
    if np.min(bg) > 0.85 and np.min(bg) < 0.998:
        arr = np.clip(arr / np.maximum(bg[None, None, :], 1e-3), 0.0, 1.0)

    if boost_contrast:
        arr = np.clip(1.0 - (1.0 - arr) * 1.18, 0.0, 1.0)
        lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
        arr = np.clip(lum + 1.24 * (arr - lum), 0.0, 1.0)

    # Tight bounding-box crop on non-white pixels with 3 px clean padding
    mask = np.any(arr < 0.97, axis=-1)
    if np.any(mask):
        ys, xs = np.where(mask)
        y0 = max(0, int(ys.min()) - 3)
        y1 = min(arr.shape[0], int(ys.max()) + 4)
        x0 = max(0, int(xs.min()) - 3)
        x1 = min(arr.shape[1], int(xs.max()) + 4)
        arr = arr[y0:y1, x0:x1]
    return arr


def load_replicates_2lfea00(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    df = df.sort_values("temperature_K")
    temps = df["temperature_K"].to_numpy(dtype=float)
    rep_cols = [c for c in df.columns if c.lower().startswith("rep")]
    reps = df[rep_cols].to_numpy(dtype=float).T
    if np.nanmax(reps) < 2.0:
        reps = reps * 10.0  # nm -> Å
    return temps, reps


def load_cost_cis(csv_path: Path) -> Dict[str, Tuple[float, float, float]]:
    """Read 95% CIs from source CSV while locking tie-aware AUROC anchors."""
    anchors = dict(TIE_AWARE_ANCHORS)
    if not csv_path.is_file():
        return anchors
    df = pd.read_csv(csv_path)
    csv_to_anchor = {
        "RSA": "rASA",
        "A1 35M": "ESM-2 + MD fusion",
        "ProteinMPNN (bb)": "ProteinMPNN",
        "ESM-2 35M": "ESM-2 35M",
        "RMSF at 320 K": "320 K RMSF",
        "Thermal slope": "Thermal slope",
        "ESMDance": "ESMDance",
    }
    for _, row in df.iterrows():
        key = csv_to_anchor.get(str(row["feature"]))
        if key is not None:
            auroc = TIE_AWARE_ANCHORS[key][0]
            anchors[key] = (auroc, float(row["ci_lo"]), float(row["ci_hi"]))
    return anchors


def add_panel_header(fig: plt.Figure, x: float, y: float, letter: str, title: str, dx: float = 0.020) -> None:
    fig.text(
        x, y, letter,
        fontsize=10.5, fontweight="bold", color=OI["dark"],
        ha="left", va="bottom",
    )
    fig.text(
        x + dx, y + 0.002, title,
        fontsize=8.0, fontweight="bold", color=OI["dark"],
        ha="left", va="bottom",
    )


# ---------------------------------------------------------------------------
# Panel a: Frameless Dual-Track Physical Contrast (Left ~52%, full height)
# ---------------------------------------------------------------------------
def plot_panel_a(fig: plt.Figure) -> None:
    frame_paths = ensure_protein_frames()
    img_320 = load_clean_pymol_frame(frame_paths[0], boost_contrast=False)
    img_379 = load_clean_pymol_frame(frame_paths[1], boost_contrast=False)
    img_450 = load_clean_pymol_frame(frame_paths[2], boost_contrast=True)

    # --- Top track: Static burial (rASA) ---
    fig.add_artist(mlines.Line2D(
        [0.022, 0.022], [0.688, 0.910],
        transform=fig.transFigure, color=OI["blue"], linewidth=2.2, solid_capstyle="butt",
    ))

    # Large frameless folded 2lfeA00 structure (320 K)
    ax_static = fig.add_axes([0.032, 0.682, 0.195, 0.236])
    ax_static.imshow(img_320, interpolation="lanczos")
    ax_static.axis("off")

    # Crisp typographic callout to the right of the folded structure
    tx = 0.238
    fig.text(
        tx, 0.884, "Static burial (RSA)",
        fontsize=8.0, fontweight="bold", color=OI["blue"], ha="left", va="top",
    )
    fig.text(
        tx, 0.838, "~1 s  ·  AUROC 0.863",
        fontsize=7.6, fontweight="bold", color=OI["dark"], ha="left", va="top",
    )
    fig.text(
        tx, 0.784, "2lfeA00 native fold (320 K)\nCore packing (SS 0.881)",
        fontsize=7.0, color=OI["gray"], ha="left", va="top", linespacing=1.35,
    )

    # Clean thin horizontal divider separating Top track from Bottom track
    fig.add_artist(mlines.Line2D(
        [0.022, 0.498], [0.664, 0.664],
        transform=fig.transFigure, color=OI["light_div"], linewidth=0.7,
    ))

    # --- Bottom track: Multi-T MD (5 T x 5 reps) ---
    fig.add_artist(mlines.Line2D(
        [0.022, 0.022], [0.422, 0.644],
        transform=fig.transFigure, color=OI["vermilion"], linewidth=2.2, solid_capstyle="butt",
    ))

    # Crisp callout header for Bottom track (tight, even spacing)
    fig.text(
        0.034, 0.650, "Multi-T MD (5T library; 3T folded slope)",
        fontsize=6.8, fontweight="bold", color=OI["vermilion"], ha="left", va="top",
    )
    fig.text(
        0.034, 0.622, "320–379 K (3T × 5 reps) · ~50 GPU-d · AUROC 0.644",
        fontsize=6.4, fontweight="bold", color=OI["dark"], ha="left", va="top",
    )

    # Larger frameless 320 K -> 379 K -> 450 K unfolding frames (NO boxes, NO pills)
    strip_y = 0.445
    strip_h = 0.160
    frame_w = 0.138
    xs_frames = [0.034, 0.194, 0.354]
    frame_meta = [
        (img_320, "320 K (SS 0.88)\nFitted 3T window", OI["blue"]),
        (img_379, "379 K (SS 0.78)\nFitted 3T window", OI["green"]),
        (img_450, "450 K (SS 0.32)\nUnfolding (>379 K)", OI["vermilion"]),
    ]

    for x0, (img_arr, lbl, col) in zip(xs_frames, frame_meta):
        ax_f = fig.add_axes([x0, strip_y, frame_w, strip_h])
        ax_f.imshow(img_arr, interpolation="lanczos")
        ax_f.axis("off")
        fig.text(
            x0 + frame_w / 2.0, strip_y - 0.008, lbl,
            fontsize=7.0, fontweight="bold", color=col, ha="center", va="top",
        )

    for ax_x in (0.183, 0.343):
        fig.text(
            ax_x, strip_y + strip_h / 2.0, "→",
            fontsize=10.5, fontweight="bold", color=OI["gray"], ha="center", va="center",
        )

    # --- Real 5-replicate RMSF fan-out curve directly below unfolding strip ---
    ax_rmsf = fig.add_axes([0.082, 0.116, 0.415, 0.272])
    temps, reps = load_replicates_2lfea00(REPLICATES_2LFEA00_CSV)
    mean_curve = np.nanmean(reps, axis=0)

    x_lo, x_hi = 315.0, 472.0
    ax_rmsf.axvspan(379.0, x_hi, color=OI["vermilion"], alpha=0.06, zorder=0)
    ax_rmsf.axvline(379.0, color=OI["mid_gray"], linestyle="--", linewidth=0.8, zorder=1)

    for r in reps:
        ax_rmsf.plot(temps, r, color="#8A8A8A", linewidth=0.85, alpha=0.72, zorder=2)
    ax_rmsf.plot(
        temps, mean_curve,
        color=OI["vermilion"], linewidth=1.9, marker="o", markersize=3.0, zorder=3,
    )

    ax_rmsf.set_xlim(x_lo, x_hi)
    ax_rmsf.set_ylim(0.0, 9.6)
    ax_rmsf.set_xticks(temps)
    ax_rmsf.set_xticklabels([f"{int(round(t))}" for t in temps])
    ax_rmsf.set_yticks([0, 2, 4, 6, 8])
    ax_rmsf.set_xlabel("Temperature (K)", labelpad=2.5)
    ax_rmsf.set_ylabel("RMSF (Å)", labelpad=3.0)

    ax_rmsf.text(
        347.0, 9.05, "Folded\n320–379 K",
        fontsize=7.0, fontweight="bold", color=OI["blue"],
        ha="center", va="top", linespacing=1.12,
    )
    ax_rmsf.text(
        423.0, 9.05, "Unfolding\n>379 K",
        fontsize=7.0, fontweight="bold", color=OI["vermilion"],
        ha="center", va="top", linespacing=1.12,
    )
    ax_rmsf.text(
        320.0, 2.55, "5 reps",
        fontsize=7.0, color=OI["gray"], ha="left", va="bottom",
    )
    ax_rmsf.text(
        453.0, float(mean_curve[-1]), "Mean",
        fontsize=7.1, fontweight="bold", color=OI["vermilion"], ha="left", va="center",
    )


# ---------------------------------------------------------------------------
# Panel b: Full-library ICC Collapse (Top-right ~48% width)
# ---------------------------------------------------------------------------
def plot_panel_b(fig: plt.Figure, icc_df: pd.DataFrame) -> None:
    ax = fig.add_axes([0.590, 0.608, 0.394, 0.308])

    rmsf_icc = icc_df["icc_rmsf320"].dropna().to_numpy(dtype=float)
    slope_icc = icc_df["icc_slope"].dropna().to_numpy(dtype=float)

    y_min, y_max = -1.00, 1.08
    n_below_slope = int((slope_icc < y_min).sum())

    # Pale vermilion ICC < 0 zone
    ax.axhspan(y_min, 0.0, color=OI["vermilion"], alpha=0.075, zorder=0)
    ax.axhline(0.0, color=OI["gray"], linewidth=0.75, linestyle="-", zorder=1)
    ax.axhline(0.8, color=OI["mid_gray"], linewidth=0.75, linestyle="--", zorder=1)

    # Cleanly centered in open gap between blue KDE and vermilion scatter
    ax.text(
        0.53, 0.74, "ICC = 0.8",
        fontsize=7.0, color=OI["gray"], ha="center", va="top",
    )

    rng = np.random.default_rng(20261207)
    specs = [
        (0.0, rmsf_icc, OI["blue"]),
        (1.0, slope_icc, OI["vermilion"]),
    ]

    for xpos, vals, col in specs:
        vals_clipped = np.clip(vals, y_min + 0.02, 1.0)
        kde_vals = vals[(vals >= y_min) & (vals <= 1.0)]
        y_grid = np.linspace(max(y_min, kde_vals.min() - 0.04), min(1.0, kde_vals.max() + 0.02), 200)
        kde = gaussian_kde(kde_vals, bw_method="scott")
        dens = kde(y_grid)
        dens_scaled = 0.25 * dens / dens.max()

        ax.fill_betweenx(
            y_grid, xpos + 0.03, xpos + 0.03 + dens_scaled,
            color=col, alpha=0.30, linewidth=0, zorder=2,
        )
        ax.plot(
            xpos + 0.03 + dens_scaled, y_grid,
            color=col, linewidth=0.85, alpha=0.88, zorder=2,
        )

        jitter = rng.uniform(-0.22, -0.04, size=len(vals_clipped))
        ax.scatter(
            xpos + jitter, vals_clipped,
            s=1.8, color=col, alpha=0.14, edgecolors="none",
            zorder=3, rasterized=True,
        )

        med = float(np.median(vals))
        q25, q75 = np.percentile(vals, [25, 75])
        ax.plot([xpos - 0.23, xpos + 0.24], [med, med], color=col, linewidth=2.1, solid_capstyle="round", zorder=5)
        ax.plot([xpos, xpos], [max(y_min, q25), q75], color=OI["dark"], linewidth=1.25, zorder=4)

    med_r = float(np.median(rmsf_icc))
    med_s = float(np.median(slope_icc))
    pct_neg_s = 100.0 * float((slope_icc < 0).mean())

    # Clean, uncrowded median annotations inside generous x-limits
    ax.text(
        0.31, 0.94, f"med {med_r:.3f}",
        fontsize=7.1, fontweight="bold", color=OI["blue"], ha="left", va="center", zorder=6,
    )
    ax.text(
        1.27, med_s, f"med {med_s:.3f}",
        fontsize=7.1, fontweight="bold", color=OI["vermilion"], ha="left", va="center", zorder=6,
    )

    # Pale vermilion ICC < 0 zone annotation cleanly in wide-open gap (x in [0.10, 0.74])
    ax.text(
        0.41, -0.24, f"ICC < 0\n{pct_neg_s:.1f}% noise > signal",
        fontsize=7.0, fontweight="bold", color=OI["vermilion"],
        ha="center", va="top", linespacing=1.18,
    )

    # Subtle clipped-tail note aligned cleanly below
    ax.text(
        0.41, -0.92, f"↓ {n_below_slope} slope (< −1.0)",
        fontsize=7.0, color=OI["gray"], ha="center", va="bottom",
    )

    ax.set_xlim(-0.34, 1.72)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["320 K RMSF", "Thermal slope"])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_ylabel("5-replicate mean ICC", labelpad=2.5)


# ---------------------------------------------------------------------------
# Panel c: 7-Anchor Accuracy vs. Compute Cost Ladder (Bottom-right ~48% width)
# ---------------------------------------------------------------------------
def plot_panel_c(fig: plt.Figure, anchors: Dict[str, Tuple[float, float, float]]) -> None:
    ax = fig.add_axes([0.590, 0.116, 0.394, 0.326])

    # Pure white background with ONLY 2 faint vertical dashed tier lines
    ax.axvline(4.68, color="#CCCCCC", linestyle="--", linewidth=0.75, zorder=0)
    ax.axvline(8.02, color="#CCCCCC", linestyle="--", linewidth=0.75, zorder=0)

    # Subtle chance baseline
    ax.axhline(0.50, color=OI["mid_gray"], linestyle="--", linewidth=0.75, zorder=1)
    ax.text(0.18, 0.509, "chance (0.50)", fontsize=7.0, color=OI["gray"], ha="left", va="bottom")

    # Clean blue horizontal Pareto frontier (0.863) line
    ax.axhline(0.863, color=OI["blue"], linestyle=":", linewidth=1.05, zorder=2)
    ax.text(
        9.76, 0.878, "Pareto frontier (0.863)",
        fontsize=7.0, color=OI["blue"], style="italic", ha="right", va="bottom",
    )

    # 7-anchor specification:
    # (x, key, color, marker, is_bold)
    specs = [
        # Tier 1: ~1 s (Static / pLM / surrogate)
        (0.78, "rASA",              OI["blue"],      "o", True),
        (1.92, "ProteinMPNN",       OI["green"],     "D", False),
        (3.05, "ESM-2 35M",         OI["green"],     "s", False),
        (4.15, "ESMDance",          OI["purple"],    "^", True),
        # Tier 2: ~16 d (Single-T MD)
        (5.15, "ESM-2 + MD fusion", OI["sky"],       "s", True),
        (7.30, "320 K RMSF",        OI["blue"],      "o", True),
        # Tier 3: ~50 d (Multi-T MD)
        (8.85, "Thermal slope",     OI["vermilion"], "s", True),
    ]

    coords: Dict[str, Tuple[float, float, float, float, str, bool]] = {}
    for x, key, col, mk, is_bold in specs:
        y, lo, hi = anchors[key]
        ax.errorbar(
            x, y, yerr=[[y - lo], [hi - y]],
            fmt=mk, color=col, ecolor=col, elinewidth=1.0, capsize=2.2,
            markersize=4.7, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        )
        coords[key] = (x, y, lo, hi, col, is_bold)

    # Crisp short vertical/upward rescue arrow: ESMDance -> fusion (+0.248)
    x_ed, y_ed = coords["ESMDance"][0], coords["ESMDance"][1]
    x_fu, y_fu = coords["ESM-2 + MD fusion"][0], coords["ESM-2 + MD fusion"][1]
    ax.annotate(
        "",
        xy=(x_fu - 0.14, y_fu - 0.015),
        xytext=(x_ed + 0.14, y_ed + 0.018),
        arrowprops=dict(
            arrowstyle="->,head_width=0.20,head_length=0.26",
            color=OI["blue"], lw=1.15,
        ),
        zorder=5,
    )
    ax.text(
        5.22, 0.625, "→ fusion\n(+0.248)",
        fontsize=7.0, fontweight="bold", color=OI["blue"],
        ha="left", va="center", linespacing=1.06, zorder=6,
    )

    # Clean non-overlapping anchor labels (>= 7.0 pt)
    label_specs: Dict[str, Tuple[str, Tuple[float, float], str, str, str]] = {
        "rASA":              ("RSA\n0.863",              (0.78, 0.904), "center", "bottom", OI["blue"]),
        "ProteinMPNN":       ("ProteinMPNN\n0.806",       (1.62, 0.752), "center", "top",    OI["green"]),
        "ESM-2 35M":         ("ESM-2 35M\n0.802",         (3.05, 0.878), "center", "bottom", OI["green"]),
        "ESMDance":          ("ESMDance\n0.597",          (3.86, 0.597), "right",  "center", OI["purple"]),
        "ESM-2 + MD fusion": ("ESM-2 + MD\nfusion 0.844", (5.15, 0.902), "center", "bottom", OI["blue"]),
        "320 K RMSF":        ("320 K\nRMSF\n0.761",       (7.30, 0.696), "center", "top",    OI["blue"]),
        "Thermal slope":     ("Thermal\nslope 0.644",    (8.88, 0.742), "center", "bottom", OI["vermilion"]),
    }

    for key, (txt, (tx, ty), ha, va, col) in label_specs.items():
        is_bold = coords[key][5]
        ax.text(
            tx, ty, txt,
            fontsize=7.0, fontweight="bold" if is_bold else "normal",
            color=col, ha=ha, va=va, linespacing=1.04, zorder=6,
        )

    # Clean bottom span: ~10^6x compute cost
    ax.annotate(
        "",
        xy=(8.85, 0.434), xytext=(0.78, 0.434),
        arrowprops=dict(arrowstyle="<->", color=OI["dark"], lw=0.95),
        zorder=5,
    )
    ax.text(
        4.82, 0.443, r"~$\mathbf{10^{6}\times}$ compute cost",
        fontsize=7.0, fontweight="bold", color=OI["dark"], ha="center", va="bottom", zorder=6,
    )

    ax.set_xlim(0.0, 9.85)
    ax.set_ylim(0.405, 1.020)
    ax.set_xticks([2.40, 6.35, 8.85])
    ax.set_xticklabels(["~1 s\nStatic / pLM / surr.", "~16 d\nSingle-T MD", "~50 d\nMulti-T MD"])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("Compute cost tier", labelpad=2.5)
    ax.set_ylabel("Domainome AUROC", labelpad=2.5)


def build_figure() -> None:
    configure_rcparams()

    icc_df = pd.read_csv(ICC_CSV)
    anchors = load_cost_cis(COST_CSV)

    fig = plt.figure(figsize=(180.0 / 25.4, 106.0 / 25.4), facecolor="white")

    plot_panel_a(fig)
    plot_panel_b(fig, icc_df)
    plot_panel_c(fig, anchors)

    # Exact figure-grid alignment of panel letters
    add_panel_header(fig, 0.012, 0.948, "a", "Static burial vs. multi-temperature MD (2lfeA00)")
    add_panel_header(fig, 0.528, 0.948, "b", "High 320 K repeatability vs. slope (n = 5,398)")
    add_panel_header(fig, 0.528, 0.474, "c", "Accuracy vs. compute cost (Domainome)")

    for out_path in (OUT_PDF_PRIMARY, OUT_PNG_PREVIEW):
        out_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(OUT_PDF_PRIMARY, format="pdf")
    fig.savefig(OUT_PNG_PREVIEW, format="png", dpi=300)
    plt.close(fig)

    print(f"Saved PDF (primary): {OUT_PDF_PRIMARY} ({OUT_PDF_PRIMARY.stat().st_size:,} bytes)")
    print(f"Saved PNG (preview): {OUT_PNG_PREVIEW} ({OUT_PNG_PREVIEW.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_figure()
