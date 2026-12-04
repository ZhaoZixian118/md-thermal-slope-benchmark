"""Figure 1 concept schematic and ACS TOC graphic for MeltSlope-Dyn.

Outputs:
    figures/fig1_concept.pdf
    figures/fig1_concept.png
    figures/toc_graphic.pdf
    figures/toc_graphic.tif

Only the three PyMOL cartoon PNGs are raster; every other element is vector.
The numbers are the values supplied with the figure brief / manuscript.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
CONCEPT = FIG / "concept"
DATA = ROOT / "data" / "processed" / "domains5" / "2lfeA00.npz"

# ---------------------------------------------------------------- palette
STEEL = "#4E79A7"
TEAL = "#59988D"
CORAL = "#E06D44"
MEDBLUE = "#4A86C8"
PURPLE = "#8B5E83"
GREY = "#C4C4C4"
REP_GREY = "#9E9E9E"
CARD = "#F4F4F0"
RULE = "#E0E0E0"
INK = "#222222"
MUTED = "#555555"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def axes_in(fig, rect, **kw):
    """Add an axes whose rect is expressed in inches from the lower left."""
    w, h = fig.get_size_inches()
    return fig.add_axes(
        [rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h], **kw
    )


def ftext(fig, x, y, s, **kw):
    defaults = dict(ha="left", va="baseline", fontsize=7.0, color=INK)
    defaults.update(kw)
    w, h = fig.get_size_inches()
    return fig.text(x / w, y / h, s, **defaults)


def rule(fig, x):
    w, h = fig.get_size_inches()
    fig.add_artist(
        Line2D(
            [x / w, x / w],
            [0.12 / h, 3.76 / h],
            transform=fig.transFigure,
            color=RULE,
            lw=0.8,
            zorder=0,
        )
    )


def rounded_card(fig, rect):
    ax = axes_in(fig, rect, zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box = FancyBboxPatch(
        (0.004, 0.004),
        0.992,
        0.992,
        boxstyle="round,pad=0.0,rounding_size=0.055",
        transform=ax.transAxes,
        facecolor=CARD,
        edgecolor="none",
        clip_on=False,
        zorder=0,
    )
    ax.add_patch(box)
    return ax


def bezier_arrow(ax, start, c1, c2, end, color, lw=2.0, scale=8):
    path = MplPath(
        [start, c1, c2, end],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    arrow = FancyArrowPatch(
        path=path,
        arrowstyle="-|>",
        mutation_scale=scale,
        lw=lw,
        color=color,
        capstyle="round",
        joinstyle="round",
        shrinkA=0,
        shrinkB=0,
        clip_on=False,
        zorder=5,
    )
    ax.add_patch(arrow)


def cartoon_axis(fig, rect, path):
    ax = axes_in(fig, rect)
    ax.imshow(Image.open(path).convert("RGB"), aspect="equal", interpolation="lanczos")
    ax.axis("off")
    return ax


def draw_column_a(fig):
    ftext(fig, 0.14, 3.70, "a", fontsize=10.5, fontweight="bold", va="top")
    ftext(
        fig,
        0.34,
        3.70,
        "Multi-temperature MD",
        fontsize=9.0,
        fontweight="bold",
        va="top",
    )

    # ------------------------------------------------------------ cartoons
    labels = [("320 K", "2lfeA00_320K.png"), ("379 K", "2lfeA00_379K.png"), ("450 K", "2lfeA00_450K.png")]
    centers = [0.51, 1.24, 2.04]
    widths = [0.62, 0.64, 0.80]
    for cx, width, (label, name) in zip(centers, widths, labels):
        cartoon_axis(fig, [cx - width / 2, 2.90, width, 0.56], CONCEPT / name)
        ftext(fig, cx, 2.80, label, ha="center", va="top", fontsize=7.5)

    # ------------------------------------------------------- RMSF line plot
    z = np.load(DATA)
    temps = [320, 379, 450]
    series = []
    for r in range(5):
        # stored in nm; plotted in angstrom
        series.append([10.0 * float(z[f"{t}_{r}"].mean()) for t in temps])
    series = np.asarray(series)
    mean = series.mean(axis=0)

    ax = axes_in(fig, [0.54, 0.80, 1.80, 1.68])
    for y in series:
        ax.plot(
            temps,
            y,
            color="#B8B8B8",
            lw=1.2,
            alpha=0.6,
            solid_capstyle="round",
            zorder=2,
        )
    ax.plot(
        temps,
        mean,
        color=CORAL,
        lw=2.4,
        solid_capstyle="round",
        zorder=4,
    )
    ax.set_xlim(298, 470)
    ax.set_ylim(1.00, 8.55)
    ax.set_xticks(temps)
    ax.set_xticklabels(["320", "379", "450"], fontsize=7.0)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=2.2, pad=2.0, width=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
    ax.set_xlabel("Temperature (K)", fontsize=7.5, labelpad=2.0)
    ax.set_ylabel("Flexibility (RMSF)", fontsize=7.5, labelpad=2.5)
    # The coral line joins the 5-replicate mean RMSF at each temperature; it is
    # not the fitted slope.  Label it accordingly.  Two lines keep the text
    # left of the rising 379->450 K fan.
    ax.text(
        306,
        2.05,
        "Mean RMSF\n(5 reps)",
        color=CORAL,
        fontsize=7.0,
        ha="left",
        va="center",
        linespacing=0.95,
        zorder=6,
    )
    ftext(
        fig,
        1.44,
        0.31,
        "5,398 mdCATH domains (5 replicates)",
        ha="center",
        va="top",
        fontsize=7.2,
    )


def draw_column_b(fig):
    ftext(fig, 2.26, 3.70, "b", fontsize=10.5, fontweight="bold", va="top")
    ftext(
        fig,
        2.42,
        3.70,
        "Span trade-off and encoding",
        fontsize=8.3,
        fontweight="bold",
        va="top",
    )

    # ------------------------------------------------------- trade-off card
    card1 = rounded_card(fig, [2.60, 2.13, 1.82, 1.37])
    card1.text(
        0.05,
        0.95,
        "Temperature-Span Trade-off",
        fontsize=7.6,
        fontweight="bold",
        ha="left",
        va="top",
        transform=card1.transAxes,
    )
    ax = axes_in(fig, [2.70, 2.37, 1.63, 0.96], zorder=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.30)
    ax.axis("off")
    bezier_arrow(
        ax,
        (0.02, 0.22),
        (0.30, 0.30),
        (0.58, 0.68),
        (0.96, 0.82),
        STEEL,
    )
    bezier_arrow(
        ax,
        (0.02, 0.82),
        (0.30, 0.74),
        (0.60, 0.46),
        (0.96, 0.40),
        CORAL,
    )
    ax.text(
        0.02,
        1.18,
        "Repeatability (ICC)\n0.44 → 0.78",
        color=STEEL,
        fontsize=7.2,
        ha="left",
        va="top",
        linespacing=1.05,
    )
    ax.text(
        0.94,
        -0.01,
        "Accuracy (AUROC)\n0.64 → 0.53",
        color=CORAL,
        fontsize=7.0,
        ha="right",
        va="bottom",
        linespacing=1.0,
    )
    ftext(fig, 2.70, 2.23, "320–379 K", fontsize=7.0)
    ftext(fig, 4.33, 2.23, "320–450 K", ha="right", fontsize=7.0)

    # ------------------------------------------------------ encoding card
    card2 = rounded_card(fig, [2.60, 0.58, 1.82, 1.37])
    card2.text(
        0.5,
        0.92,
        "Encoding Sensitivity",
        fontsize=7.6,
        fontweight="bold",
        ha="center",
        va="top",
        transform=card2.transAxes,
    )
    axb = axes_in(fig, [2.69, 0.72, 1.64, 0.92], zorder=2)
    axb.set_facecolor("none")
    values = [0.644, 0.526, 0.510]
    names = ["Raw slope", "Log-transformed slope", "t statistic"]
    colors = [CORAL, GREY, GREY]
    ypos = [2, 1, 0]
    axb.set_xlim(0.445, 0.705)
    axb.set_ylim(-0.35, 2.85)
    axb.barh(
        ypos,
        [v - 0.45 for v in values],
        left=0.45,
        height=0.40,
        color=colors,
        edgecolor="none",
        zorder=2,
    )
    axb.axvline(
        0.50,
        color="black",
        lw=0.8,
        ls=(0, (3.0, 2.0)),
        zorder=3,
    )
    chance_label = axb.text(
        0.50,
        2.853,
        "chance",
        fontsize=7.0,
        ha="center",
        va="bottom",
        color=INK,
        zorder=6,
        bbox=dict(facecolor=CARD, edgecolor="none", pad=1.0),
    )
    chance_label.get_bbox_patch().set_zorder(6)
    for y, name, value in zip(ypos, names, values):
        label = axb.text(
            0.456,
            y + 0.45,
            name,
            fontsize=7.0,
            ha="left",
            va="center",
            color=INK,
            zorder=6,
            bbox=dict(facecolor=CARD, edgecolor="none", pad=1.0),
        )
        label.get_bbox_patch().set_zorder(6)
        axb.text(
            value + 0.005,
            y,
            f"{value:.3f}",
            fontsize=7.0,
            ha="left",
            va="center",
            color=INK,
            fontweight="bold",
            zorder=4,
        )
    axb.set_xticks([0.45, 0.50, 0.60, 0.70])
    axb.set_xticklabels(["0.45", "0.50", "0.60", "0.70"], fontsize=7.0)
    axb.set_yticks([])
    axb.tick_params(axis="x", length=2.2, pad=2.0, width=0.7)
    for side in ("top", "right"):
        axb.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axb.spines[side].set_linewidth(0.8)

    ftext(
        fig,
        3.51,
        0.40,
        "same slope, mutation-site ranking",
        ha="center",
        va="top",
        fontsize=7.0,
        style="italic",
        color=MUTED,
    )


def draw_column_c(fig):
    ftext(fig, 4.56, 3.70, "c", fontsize=10.5, fontweight="bold", va="top")
    ftext(
        fig,
        4.72,
        3.70,
        "Accuracy vs. cost",
        fontsize=8.3,
        fontweight="bold",
        va="top",
    )

    ax = axes_in(fig, [4.66, 0.84, 2.16, 2.46])
    ax.set_xlim(0.45, 0.92)
    ax.set_ylim(-0.55, 4.70)
    ax.axvline(0.45, color="#888888", lw=0.8, zorder=1)

    # top to bottom
    rows = [
        ("RSA", 0.45, 0.863, STEEL, "~1 s", "value"),
        ("Frozen ESM-2", 0.45, 0.802, TEAL, "~1 s", "value"),
        ("Single-temperature MD", 0.45, 0.761, MEDBLUE, "~16 days\n(5 × ≤500 ns)", "value"),
        ("Wild-type MD surrogates", 0.60, 0.68, PURPLE, "~1 s", "interval"),
        ("Thermal slope", 0.45, 0.644, CORAL, "~50 days\n(15 × ≤500 ns)", "value"),
    ]
    ypos = [4, 3, 2, 1, 0]
    for y, (name, left, right, color, cost, kind) in zip(ypos, rows):
        ax.barh(
            y,
            right - left,
            left=left,
            height=0.38,
            color=color,
            edgecolor="none",
            zorder=2,
        )
        ax.text(
            0.452,
            y + 0.46,
            name,
            fontsize=7.2,
            fontweight="bold",
            ha="left",
            va="center",
            color=INK,
            zorder=4,
        )
        if kind == "value":
            ax.text(
                right - 0.012,
                y,
                f"{right:.3f}",
                fontsize=7.0,
                fontweight="bold",
                ha="right",
                va="center",
                color="white",
                zorder=4,
            )
        else:
            ax.text(
                right + 0.008,
                y,
                "0.60–0.68",
                fontsize=7.0,
                fontweight="bold",
                ha="left",
                va="center",
                color=INK,
                zorder=4,
            )
        ax.text(
            0.83 if kind == "interval" else right + 0.008,
            y,
            cost,
            fontsize=7.0,
            ha="left",
            va="center",
            color=MUTED,
            linespacing=1.0,
            zorder=4,
        )

    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9"], fontsize=7.0)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=2.2, pad=2.0, width=0.7)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.8)

    ftext(
        fig,
        5.74,
        0.63,
        "Mutation-site ranking accuracy\n(Domainome in-cell abundance, AUROC)",
        ha="center",
        va="top",
        fontsize=7.2,
        linespacing=1.08,
    )
    ftext(
        fig,
        5.74,
        0.30,
        "In-cell abundance; the RSA advantage does not\n"
        "generalize to in-vitro $|\\Delta\\Delta\\mathrm{G}|$ (p = 0.10)",
        ha="center",
        va="top",
        fontsize=7.0,
        color=MUTED,
        linespacing=1.1,
    )


def make_fig1():
    fig = plt.figure(figsize=(7.0, 3.8), facecolor="white")
    rule(fig, 2.53)
    rule(fig, 4.50)
    draw_column_a(fig)
    draw_column_b(fig)
    draw_column_c(fig)
    fig.savefig(FIG / "fig1_concept.pdf", facecolor="white", dpi=600)
    fig.savefig(FIG / "fig1_concept.png", dpi=300, facecolor="white")
    plt.close(fig)

    png = FIG / "fig1_concept.png"
    Image.open(png).convert("RGB").save(png, dpi=(300, 300))


# ------------------------------------------------------------------ TOC
def make_toc():
    fig = plt.figure(figsize=(3.25, 1.75), facecolor="white")

    # cartoon row, left
    centers = [0.24, 0.60, 1.01]
    widths = [0.32, 0.32, 0.42]
    labels = ["320 K", "379 K", "450 K"]
    names = ["2lfeA00_320K.png", "2lfeA00_379K.png", "2lfeA00_450K.png"]
    for cx, width, label, name in zip(centers, widths, labels, names):
        cartoon_axis(fig, [cx - width / 2, 0.88, width, 0.33], CONCEPT / name)
        ftext(fig, cx, 0.80, label, ha="center", va="top", fontsize=7.0)

    # crossing arrows above the cartoon row
    axa = axes_in(fig, [0.10, 1.28, 1.10, 0.34])
    axa.set_xlim(0, 1)
    axa.set_ylim(0, 1)
    axa.axis("off")
    bezier_arrow(axa, (0.03, 0.18), (0.30, 0.26), (0.62, 0.74), (0.96, 0.84), STEEL, lw=1.8, scale=7)
    bezier_arrow(axa, (0.03, 0.84), (0.30, 0.74), (0.62, 0.26), (0.96, 0.16), CORAL, lw=1.8, scale=7)

    # four-bar summary, right
    ax = axes_in(fig, [1.54, 0.18, 1.10, 1.31])
    rows = [
        ("Static burial", 0.86, STEEL),
        ("ESM-2", 0.80, TEAL),
        ("Single-T MD", 0.76, MEDBLUE),
        ("Thermal slope", 0.64, CORAL),
    ]
    ypos = [3, 2, 1, 0]
    ax.set_xlim(0.45, 0.92)
    ax.set_ylim(-0.55, 3.80)
    ax.axvline(0.45, color="#888888", lw=0.7, zorder=1)
    for y, (name, value, color) in zip(ypos, rows):
        ax.barh(
            y,
            value - 0.45,
            left=0.45,
            height=0.34,
            color=color,
            edgecolor="none",
            zorder=2,
        )
        ax.text(
            0.452,
            y + 0.44,
            name,
            fontsize=7.0,
            ha="left",
            va="center",
            color=INK,
            zorder=4,
        )
        ax.text(
            0.912,
            y + 0.44,
            f"{value:.2f}",
            fontsize=7.0,
            ha="right",
            va="center",
            color=INK,
            fontweight="bold",
            zorder=4,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.7)

    wfig, hfig = fig.get_size_inches()
    bracket_x = 2.72
    for ylo, yhi in [(0.948, 1.249), (0.346, 0.647)]:
        fig.add_artist(
            Line2D(
                [bracket_x / wfig, bracket_x / wfig],
                [ylo / hfig, yhi / hfig],
                transform=fig.transFigure,
                color="#9A9A9A",
                lw=0.6,
                zorder=3,
            )
        )
        for yy in (ylo, yhi):
            fig.add_artist(
                Line2D(
                    [bracket_x / wfig, (bracket_x + 0.035) / wfig],
                    [yy / hfig, yy / hfig],
                    transform=fig.transFigure,
                    color="#9A9A9A",
                    lw=0.6,
                    zorder=3,
                )
            )

    ftext(fig, 2.95, 1.10, "~1 s", ha="center", va="center", fontsize=7.0, color=MUTED)
    ftext(
        fig,
        2.95,
        0.50,
        "~16/50\ndays",
        ha="center",
        va="center",
        fontsize=7.0,
        color=MUTED,
        linespacing=1.05,
    )

    fig.savefig(FIG / "toc_graphic.pdf", facecolor="white", dpi=600)
    tmp = FIG / "_toc_graphic.png"
    fig.savefig(tmp, dpi=300, facecolor="white")
    plt.close(fig)

    im = Image.open(tmp).convert("RGB")
    if im.size != (975, 525):
        im = im.resize((975, 525), Image.LANCZOS)
    im.save(FIG / "toc_graphic.tif", format="TIFF", dpi=(300, 300), compression="tiff_lzw")
    tmp.unlink()


if __name__ == "__main__":
    make_fig1()
    make_toc()
    for path in (
        FIG / "fig1_concept.pdf",
        FIG / "fig1_concept.png",
        FIG / "toc_graphic.pdf",
        FIG / "toc_graphic.tif",
    ):
        print("wrote", path)
