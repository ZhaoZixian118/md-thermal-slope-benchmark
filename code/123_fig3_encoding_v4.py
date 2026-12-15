#!/usr/bin/env python3
"""
Production-ready the target journal v4.0 Figure 4 script (fig3_encoding).

Canvas: 180.0 mm x 88.0 mm (double-column), Liberation Sans, pdf.fonttype = 42,
all text >= 7.0 pt, subscripts >= 5.04 pt (mathtext.SHRINK_FACTOR = 0.72),
Okabe-Ito colorblind-safe palette.

v4.0 Human-Readability Upgrades:
  - Panel a: Plain-English y-axis labels (Slope (RMSF-residualized), log-RMSF slope,
    Moderated t-stat), sorted by descending AUROC, plus crisp top annotation
    "All 6 slope encodings < 320 K RMSF".
  - Panel b: Clean peak callout arrows at 379 K and 450 K: "Peaks at high-T endpoint".
  - Panel c: Fully de-jargonized title ("Variance ratio predicts high-T RMSF dominance (n = 185)"),
    legend ("Unbalanced SD (320 vs 450 K)" / "Balanced SD"), x-axis
    ("Analytical prediction (reps 1–3)"), and y-axis
    ("Observed slope–450 K corr. (reps 4–5)"), preserving r = 0.834, n = 185.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager as _fm

for _f in (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
):
    try:
        _fm.fontManager.addfont(_f)
    except Exception:
        pass

import matplotlib._mathtext
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# Ensure subscripts/superscripts meet >= 5.04 pt the target journal QC
matplotlib._mathtext.SHRINK_FACTOR = 0.72

# ==================== PATHS & DATA BLOCK ====================
_SCRIPT_DIR = Path(__file__).resolve().parent
_NC_V4_DIR = _SCRIPT_DIR.parent
_WS_ROOT = _NC_V4_DIR.parent

_DATA_CANDIDATES = [
    _NC_V4_DIR / "results",
    Path("results"),
    Path("results"),
]


def _resolve_data(filename: str) -> Path:
    for d in _DATA_CANDIDATES:
        cand = d / filename
        if cand.exists():
            return cand
    return _DATA_CANDIDATES[0] / filename


BOOTSTRAP_TSV = _resolve_data("bootstrap_ci.tsv")
SPEARMAN_CSV = _resolve_data("fig04_spearman_curves.csv")
IDENTITY_CSV = _resolve_data("fig04_identity_185.csv")
KAPPA_THRESH = 0.25

# Panel a: Seven scores on identical Domainome damaging pool positions
# Sorted in descending order of pre-specified AUROC (18 proteins, 661 sites, 81 positives)
# All-residue sample: 20 proteins, 1,207 sites (143 positives)
ENCODING_SCORES = [
    {
        "label": "RMSF at 320 K (baseline)",
        "auroc_prespec": 0.761,
        "auroc_all": 0.761,
        "ci_lo": 0.7118,
        "ci_hi": 0.8061,
        "tsv_feature": "rmsf320",
        "is_baseline": True,
    },
    {
        "label": "Slope (shrunken)",
        "auroc_prespec": 0.646,
        "auroc_all": 0.634,
        "ci_lo": 0.5667,
        "ci_hi": 0.7269,
        "tsv_feature": None,
        "is_baseline": False,
    },
    {
        "label": "Slope (OLS)",
        "auroc_prespec": 0.644,
        "auroc_all": 0.618,
        "ci_lo": 0.5641,
        "ci_hi": 0.7281,
        "tsv_feature": "slope",
        "is_baseline": False,
    },
    {
        "label": "Slope (RMSF-residualized)",
        "auroc_prespec": 0.636,
        "auroc_all": 0.604,
        "ci_lo": 0.5710,
        "ci_hi": 0.7072,
        "tsv_feature": "resid",
        "is_baseline": False,
    },
    {
        "label": "Moderated t-stat",
        "auroc_prespec": 0.604,
        "auroc_all": 0.568,
        "ci_lo": 0.5195,
        "ci_hi": 0.6825,
        "tsv_feature": None,
        "is_baseline": False,
    },
    {
        "label": "log-RMSF slope",
        "auroc_prespec": 0.526,
        "auroc_all": 0.514,
        "ci_lo": 0.4131,
        "ci_hi": 0.6353,
        "tsv_feature": "rel",
        "is_baseline": False,
    },
    {
        "label": "t statistic",
        "auroc_prespec": 0.510,
        "auroc_all": 0.505,
        "ci_lo": 0.4273,
        "ci_hi": 0.5923,
        "tsv_feature": "t_rank",
        "is_baseline": False,
    },
]

OUT_PDF_1 = _NC_V4_DIR / "figures" / "fig3_encoding.pdf"
OUT_PDF_2 = OUT_PDF_1
OUT_PNG = _NC_V4_DIR / "figures" / "fig3_encoding.png"

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_BLUE_REF = "#7FB8DC"
OI_VERMILION = "#D55E00"
OI_DARK = "#222222"
OI_GREY = "#666666"
OI_LIGHT_GREY = "#D9D9D9"

MM_TO_IN = 1.0 / 25.4


def load_bootstrap_tsv(tsv_path: Path) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    cis: dict[str, tuple[float, float]] = {}
    all_aurocs: dict[str, float] = {}
    if not tsv_path.exists():
        warnings.warn(f"BOOTSTRAP_TSV not found at {tsv_path}; using embedded verified values.")
        return cis, all_aurocs
    with open(tsv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            sample = (row.get("sample") or "").strip()
            scoring = (row.get("scoring") or "").strip()
            feat = (row.get("feature") or "").strip()
            if scoring != "rank" or not feat:
                continue
            if sample == "prereg":
                cis[feat] = (float(row["ci_lo"]), float(row["ci_hi"]))
            elif sample == "all":
                all_aurocs[feat] = float(row["auroc"])
    return cis, all_aurocs


def load_spearman_csv(csv_path: Path) -> dict[str, list[dict]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"SPEARMAN_CSV not found: {csv_path}")
    grouped: dict[str, list[dict]] = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_span = (row.get("span") or "").strip().replace("-", "–")
            rec = {
                "T": float(row["temperature_K"]),
                "median": float(row["median"]),
                "q25": float(row["q25"]),
                "q75": float(row["q75"]),
            }
            grouped.setdefault(raw_span, []).append(rec)
    for key in grouped:
        grouped[key].sort(key=lambda r: r["T"])
    return grouped


def load_identity_csv(csv_path: Path) -> dict[str, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(f"IDENTITY_CSV not found: {csv_path}")
    preds, obs, kappas = [], [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            preds.append(float(row["pred_corr"]))
            obs.append(float(row["obs_corr"]))
            kappas.append(float(row["kappa"]))
    return {
        "pred": np.asarray(preds, dtype=float),
        "obs": np.asarray(obs, dtype=float),
        "kappa": np.asarray(kappas, dtype=float),
    }


def configure_rcparams() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "font.size": 7.5,
            "axes.labelsize": 7.5,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "axes.edgecolor": OI_DARK,
            "text.color": OI_DARK,
            "axes.labelcolor": OI_DARK,
            "xtick.color": OI_DARK,
            "ytick.color": OI_DARK,
        }
    )


def style_axes(ax: mpl.axes.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", pad=2.5)


def plot_panel_a(
    ax: mpl.axes.Axes,
    tsv_cis: dict[str, tuple[float, float]],
    tsv_all: dict[str, float],
) -> None:
    """Panel a: Paired point-and-CI forest plot of 7 encodings (all 7 with both samples)."""
    n = len(ENCODING_SCORES)
    y_positions = np.arange(n)[::-1]
    offset = 0.145

    # Vertical chance line at 0.50
    ax.axvline(0.50, color=OI_GREY, linestyle="--", linewidth=0.85, zorder=1)
    ax.text(
        0.522,
        -0.58,
        "chance",
        fontsize=7.0,
        color=OI_GREY,
        va="bottom",
        ha="left",
    )

    # Subtle light-blue vertical dashed reference line at 0.761 (RMSF at 320 K baseline)
    ax.axvline(0.761, color=OI_BLUE_REF, linestyle="--", linewidth=0.85, zorder=1)

    # Subtle alternating row bands
    for i, y in enumerate(y_positions):
        if i % 2 == 1:
            ax.axhspan(y - 0.44, y + 0.44, color="#F5F6F8", zorder=0, lw=0)

    for y, item in zip(y_positions, ENCODING_SCORES):
        color = OI_BLUE if item["is_baseline"] else OI_VERMILION
        auroc_pre = item["auroc_prespec"]
        feat = item.get("tsv_feature")

        ci_lo, ci_hi = item["ci_lo"], item["ci_hi"]
        if feat and feat in tsv_cis:
            ci_lo, ci_hi = tsv_cis[feat]

        auroc_all = item["auroc_all"]
        if feat and feat in tsv_all:
            auroc_all = tsv_all[feat]

        y_pre = y + offset if auroc_all is not None else y
        y_all = y - offset

        # Pre-specified 95% CI whisker
        if ci_lo is not None and ci_hi is not None:
            ax.plot(
                [ci_lo, ci_hi],
                [y_pre, y_pre],
                color=color,
                linewidth=1.35,
                solid_capstyle="round",
                zorder=3,
            )
            ax.plot(
                [ci_lo, ci_lo],
                [y_pre - 0.09, y_pre + 0.09],
                color=color,
                linewidth=1.0,
                zorder=3,
            )
            ax.plot(
                [ci_hi, ci_hi],
                [y_pre - 0.09, y_pre + 0.09],
                color=color,
                linewidth=1.0,
                zorder=3,
            )

        # Pre-specified filled circle
        ax.scatter(
            [auroc_pre],
            [y_pre],
            s=28,
            facecolor=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=5,
        )

        # All-residue open circle
        if auroc_all is not None:
            ax.scatter(
                [auroc_all],
                [y_all],
                s=22,
                facecolor="white",
                edgecolor=color,
                linewidth=1.1,
                zorder=4,
            )

        # Right-hand numeric label for pre-specified AUROC
        ax.text(
            0.918,
            y,
            f"{auroc_pre:.3f}",
            fontsize=7.0,
            fontweight="bold" if item["is_baseline"] else "normal",
            color=color if item["is_baseline"] else OI_DARK,
            va="center",
            ha="right",
        )

    # Crisp top annotation cleanly above Panel a axes
    ax.text(
        0.50,
        1.022,
        "320 K RMSF leads MD (0.761)\nEB lifts t-stat (+0.094)",
        transform=ax.transAxes,
        fontsize=7.0,
        fontweight="bold",
        color=OI_VERMILION,
        ha="center",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.20",
            facecolor="#FFF7F2",
            edgecolor="#F2C6AE",
            linewidth=0.6,
        ),
        zorder=6,
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([item["label"] for item in ENCODING_SCORES], fontsize=7.0)
    ax.set_xlim(0.39, 0.925)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xticklabels(["0.4", "0.5", "0.6", "0.7", "0.8"])
    ax.set_ylim(-0.62, n - 0.45)
    ax.set_xlabel("Pooled oriented AUROC (95% CI)", labelpad=3.5)
    style_axes(ax)

    # Top legend positioned cleanly above the annotation
    legend_handles = [
        Line2D(
            [0], [0], marker="o", color=OI_DARK, linewidth=1.2,
            markerfacecolor=OI_DARK, markeredgecolor="white", markersize=4.6,
            label="Pre-spec. (661)",
        ),
        Line2D(
            [0], [0], marker="o", color="none",
            markerfacecolor="white", markeredgecolor=OI_DARK, markeredgewidth=1.1,
            markersize=4.4,
            label="All res. (1,207)",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(1.02, 1.135),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.65,
        borderpad=0.0,
        fontsize=7.0,
    )


def plot_panel_b(
    ax: mpl.axes.Axes, spearman_data: dict[str, list[dict]]
) -> None:
    """Panel b: Within-domain Spearman between thermal slope and single-T RMSF."""
    temps = [320, 348, 379, 413, 450]
    ax.axhline(0.0, color=OI_LIGHT_GREY, linestyle=":", linewidth=0.85, zorder=1)

    series_meta = [
        ("320–379 K", OI_VERMILION, "o"),
        ("320–450 K", OI_BLUE, "s"),
    ]

    peaks: dict[str, tuple[float, float]] = {}
    for span_label, color, marker in series_meta:
        rows = spearman_data.get(span_label, [])
        if not rows:
            continue
        xs = [r["T"] for r in rows]
        med = [r["median"] for r in rows]
        q25 = [r["q25"] for r in rows]
        q75 = [r["q75"] for r in rows]
        ax.fill_between(xs, q25, q75, color=color, alpha=0.16, linewidth=0, zorder=2)
        ax.plot(
            xs,
            med,
            color=color,
            marker=marker,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.5,
            label=span_label,
            zorder=4,
        )
        idx_max = int(np.argmax(med))
        peaks[span_label] = (xs[idx_max], med[idx_max])

    # Clean 2-line peak callout centered inside Panel b with arrows to 379 K and 450 K peaks
    callout_x, callout_y = 386.0, 1.03
    ax.text(
        callout_x,
        callout_y,
        "Peaks at\nhigh-T endpoint",
        fontsize=7.0,
        fontweight="bold",
        color=OI_DARK,
        ha="center",
        va="bottom",
        linespacing=1.12,
        zorder=6,
    )
    if "320–379 K" in peaks:
        px, py = peaks["320–379 K"]
        ax.annotate(
            "",
            xy=(px, py + 0.036),
            xytext=(375.0, callout_y - 0.015),
            arrowprops=dict(
                arrowstyle="-|>",
                color=OI_VERMILION,
                lw=1.0,
                shrinkA=0,
                shrinkB=2,
                mutation_scale=8.5,
            ),
            zorder=5,
        )
    if "320–450 K" in peaks:
        px, py = peaks["320–450 K"]
        ax.annotate(
            "",
            xy=(px - 1.5, py + 0.036),
            xytext=(416.0, callout_y - 0.015),
            arrowprops=dict(
                arrowstyle="-|>",
                color=OI_BLUE,
                lw=1.0,
                shrinkA=0,
                shrinkB=2,
                mutation_scale=8.5,
            ),
            zorder=5,
        )

    ax.set_xlim(308, 462)
    ax.set_xticks(temps)
    ax.set_xticklabels([str(t) for t in temps], fontsize=7.0)
    ax.set_ylim(-0.45, 1.24)
    ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["−0.4", "−0.2", "0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.set_xlabel("RMSF temperature (K)", labelpad=3.5)
    ax.set_ylabel("Median within-domain Spearman", labelpad=2.5)
    style_axes(ax)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.04),
        ncol=2,
        frameon=False,
        handlelength=1.25,
        handletextpad=0.3,
        columnspacing=0.55,
        borderpad=0.0,
        fontsize=7.0,
    )


def plot_panel_c(
    ax: mpl.axes.Axes, identity_data: dict[str, np.ndarray]
) -> None:
    """Panel c: De-jargonized out-of-sample check of variance-ratio high-T RMSF dominance."""
    lims = (-0.66, 1.05)
    ax.plot(lims, lims, color=OI_GREY, linestyle="--", linewidth=0.95, zorder=2)

    pred = identity_data["pred"]
    obs = identity_data["obs"]
    kappa = identity_data["kappa"]
    near = np.abs(kappa - 1.0) < KAPPA_THRESH
    far = ~near

    ax.scatter(
        pred[far],
        obs[far],
        s=14,
        facecolor=OI_BLUE,
        edgecolor="white",
        linewidth=0.3,
        alpha=0.68,
        label="Unbalanced SD (|κ − 1| ≥ 0.25)",
        zorder=3,
    )
    ax.scatter(
        pred[near],
        obs[near],
        s=20,
        facecolor=OI_VERMILION,
        edgecolor="white",
        linewidth=0.4,
        alpha=0.90,
        label="Near-balanced SD (|κ − 1| < 0.25)",
        zorder=4,
    )

    r_val = float(np.corrcoef(pred, obs)[0, 1]) if len(pred) > 1 else np.nan
    n_dom = len(pred)
    stats_text = (
        f"$r$ = {r_val:.3f} ($n$ = {n_dom})\n"
        r"dashed: $y = x$"
    )
    ax.text(
        0.96,
        0.04,
        stats_text,
        transform=ax.transAxes,
        fontsize=7.0,
        color=OI_DARK,
        ha="right",
        va="bottom",
        linespacing=1.28,
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor=OI_LIGHT_GREY,
            linewidth=0.6,
            alpha=0.92,
        ),
        zorder=5,
    )

    # Clean 2-row legend positioned cleanly ABOVE Panel c (zero point overlap)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.02),
        ncol=1,
        frameon=False,
        handletextpad=0.25,
        borderpad=0.0,
        labelspacing=0.22,
        fontsize=7.0,
    )

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax.set_xticklabels(["−0.5", "0.0", "0.5", "1.0"])
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax.set_yticklabels(["−0.5", "0.0", "0.5", "1.0"])
    ax.set_xlabel("Analytical prediction (reps 1–3)", labelpad=3.5)
    ax.set_ylabel("Observed slope–450 K corr. (reps 4–5)", labelpad=2.5)
    style_axes(ax)


def build_figure() -> None:
    configure_rcparams()
    tsv_cis, tsv_all = load_bootstrap_tsv(BOOTSTRAP_TSV)
    spearman_data = load_spearman_csv(SPEARMAN_CSV)
    identity_data = load_identity_csv(IDENTITY_CSV)

    # Exact the target journal double-column canvas: 180.0 mm x 88.0 mm
    fig_w = 180.0 * MM_TO_IN
    fig_h = 88.0 * MM_TO_IN
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    y0 = 0.160
    h = 0.560
    w_c = (h * fig_h) / fig_w  # Exact square aspect in normalized figure units (~0.274)

    ax_a = fig.add_axes([0.205, y0, 0.205, h])
    ax_b = fig.add_axes([0.478, y0, 0.158, h])
    ax_c = fig.add_axes([0.986 - w_c, y0, w_c, h])

    plot_panel_a(ax_a, tsv_cis, tsv_all)
    plot_panel_b(ax_b, spearman_data)
    plot_panel_c(ax_c, identity_data)

    # Bold lowercase panel letters (9.5 pt) + concise top titles (7.5 pt)
    header_y = 0.964
    title_y = header_y - 0.008
    fig.text(0.012, header_y, "a", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(0.032, title_y, "Encoding AUROC · Domainome", fontsize=7.5, va="top", ha="left", color=OI_DARK)

    fig.text(0.415, header_y, "b", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(0.435, title_y, r"Slope–RMSF corr. ($n$ = 157)", fontsize=7.5, va="top", ha="left", color=OI_DARK)

    fig.text(0.654, header_y, "c", fontsize=9.5, fontweight="bold", va="top", ha="left")
    fig.text(
        0.674,
        title_y,
        r"Variance ratio predicts high-T dominance ($n$ = 185)",
        fontsize=7.1,
        va="top",
        ha="left",
        color=OI_DARK,
    )

    for out_pdf in (OUT_PDF_1, OUT_PDF_2):
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, format="pdf", dpi=300)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, format="png", dpi=300)
    plt.close(fig)

    lims = (-0.66, 1.05)
    pred = identity_data["pred"]
    obs = identity_data["obs"]
    in_bounds = int(np.sum((pred >= lims[0]) & (pred <= lims[1]) & (obs >= lims[0]) & (obs <= lims[1])))
    r_val = float(np.corrcoef(pred, obs)[0, 1])
    print(f"[OK] Saved PDF 1     : {OUT_PDF_1} ({OUT_PDF_1.stat().st_size:,} bytes)")
    print(f"[OK] Saved PDF 2     : {OUT_PDF_2} ({OUT_PDF_2.stat().st_size:,} bytes)")
    print(f"[OK] Saved 300dpi PNG: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")
    print(f"[OK] Panel c check   : r = {r_val:.4f}, {in_bounds}/{len(pred)} domains inside {lims}")


if __name__ == "__main__":
    build_figure()
