"""Unified Nature Portfolio / Science / Cell visual design system (v2 — Fig. 5 DNA).

Drop-in upgrade for v732_fig_style_ncs.py preserving 100% of v1 constants/helpers
while adding reusable scientific primitives:
  - draw_raincloud(...)
  - draw_hexbin_kde(...)
  - draw_luminous_sankey(...)
  - draw_protein_landscape_motif(...)
  - draw_gradient_band(...)
  - check_canvas_clipping(...)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.text import Text
from matplotlib.transforms import Transform
from scipy.stats import gaussian_kde

# =============================================================================
# 1. Exact Nature Portfolio Dimensions (mm -> inches)
# =============================================================================
MM_TO_IN = 1.0 / 25.4
WIDTH_SINGLE_MM = 89.0
WIDTH_1P5_MM = 120.0
WIDTH_DOUBLE_MM = 183.0
MAX_HEIGHT_MM = 215.0


def mm_to_in(mm: float) -> float:
    """Convert millimeters to inches."""
    return float(mm) * MM_TO_IN


# =============================================================================
# 2. Typography Constants (pt)
# =============================================================================
FONT_PANEL_LABEL = 9.0
FONT_TITLE = 8.0
FONT_AXIS_LABEL = 7.2
FONT_TICK = 6.3
FONT_LEGEND = 6.2
FONT_ANNOT = 6.0

# =============================================================================
# 3. WCAG-Verified Okabe-Ito / Wong + Fig. 5 Luminous Palette
# =============================================================================
PALETTE: dict[str, str] = {
    # Primary quantitative & AI / Stage-1
    "navy": "#0B5CAD",
    "navy_dark": "#1B3B6F",
    "slate_blue": "#2C6E91",
    "navy_tint": "#EBF3FC",
    # Single-T / Savings / Reliability / ATLAS
    "teal": "#0F766E",
    "emerald": "#009E73",
    "teal_tint": "#E6F4F2",
    # Positive MD niches (q < 0.05) / mdCATH / Targeted Escalation
    "amber": "#D97706",
    "amber_gold": "#E69F00",
    "amber_tint": "#FEF4E6",
    # MISATO / Holo / Auxiliary warm
    "ochre": "#B47B00",
    "ochre_tint": "#FBF5E0",
    # 3-T thermal / Unfolding / Failure / Rescue highlight
    "plum": "#6B2D5C",
    "plum_tint": "#F5ECF3",
    # Regression / Danger / Threshold
    "crimson": "#C94040",
    "crimson_tint": "#FDECEC",
    # Fusion / Accent
    "magenta": "#B8327A",
    # Neutral typography & structural hairlines
    "ink": "#1A1D21",
    "slate": "#525C68",
    "muted": "#8A94A0",
    "grid": "#E5E7EB",
    "bg_card": "#F8FAFC",
    "white": "#FFFFFF",
    # Additive v2 luminous canvas tokens
    "ice_tint": "#F0F6FC",
    "sky_soft": "#DBEAFE",
    "teal_soft": "#CCFBF1",
    "plum_soft": "#F3E8F1",
    "amber_soft": "#FEF3C7",
    "halo_white": "#FFFFFF",
}


# =============================================================================
# 4. Global Matplotlib Configuration (pdf.fonttype = 42, TrueType embedding)
# =============================================================================
def apply_nature_style(
    dpi: int = 300,
    base_linewidth: float = 0.6,
    show_grid: bool = False,
) -> None:
    """Configure Matplotlib rcParams for Nature / Science / Cell vector output."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "figure.facecolor": PALETTE["white"],
            "axes.facecolor": PALETTE["white"],
            "axes.edgecolor": PALETTE["ink"],
            "axes.linewidth": base_linewidth,
            "axes.titlesize": FONT_TITLE,
            "axes.titleweight": "bold",
            "axes.titlepad": 5.0,
            "axes.labelsize": FONT_AXIS_LABEL,
            "axes.labelcolor": PALETTE["ink"],
            "axes.labelpad": 3.5,
            "axes.grid": show_grid,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.45,
            "grid.linestyle": "-",
            "xtick.labelsize": FONT_TICK,
            "ytick.labelsize": FONT_TICK,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "xtick.major.width": base_linewidth,
            "ytick.major.width": base_linewidth,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.fontsize": FONT_LEGEND,
            "legend.frameon": False,
            "legend.handlelength": 1.4,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 0.9,
            "text.color": PALETTE["ink"],
            "lines.linewidth": 1.2,
            "patch.linewidth": base_linewidth,
        }
    )


def make_figure(
    width_mm: float = WIDTH_DOUBLE_MM,
    height_mm: float = 125.0,
    dpi: int = 300,
) -> Figure:
    """Create a figure with exact physical mm dimensions."""
    fig = plt.figure(
        figsize=(width_mm * MM_TO_IN, height_mm * MM_TO_IN),
        dpi=dpi,
        facecolor=PALETTE["white"],
    )
    return fig


def despine_clean(
    ax: Axes,
    top: bool = True,
    right: bool = True,
    left: bool = False,
    bottom: bool = False,
    linewidth: float = 0.6,
    color: str | None = None,
) -> Axes:
    """Remove unnecessary chart spines and set clean hairline thickness."""
    c = color or PALETTE["ink"]
    for side, hide in [("top", top), ("right", right), ("left", left), ("bottom", bottom)]:
        ax.spines[side].set_visible(not hide)
        if not hide:
            ax.spines[side].set_linewidth(linewidth)
            ax.spines[side].set_color(c)
    ax.tick_params(top=not top, right=not right)
    return ax


def add_panel_label(
    ax: Axes,
    label: str,
    x: float = -0.10,
    y: float = 1.04,
    fontsize: float = FONT_PANEL_LABEL,
    color: str | None = None,
    ha: str = "left",
    va: str = "bottom",
    transform: Transform | None = None,
) -> Text:
    """Place a Nature-style bold lowercase panel letter."""
    return ax.text(
        x,
        y,
        label,
        transform=transform or ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=color or PALETTE["ink"],
        ha=ha,
        va=va,
        clip_on=False,
        zorder=20,
    )


def auto_text_color(bg_hex: str) -> str:
    """Return #FFFFFF or #1A1D21 maximizing WCAG contrast against bg_hex."""
    h = bg_hex.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)
    return PALETTE["white"] if lum < 0.36 else PALETTE["ink"]


# =============================================================================
# 5. Legacy Card / Pill / Arrow Helpers (100% backward compatible)
# =============================================================================
def draw_rounded_card(
    ax: Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str | None = None,
    edgecolor: str | None = None,
    linewidth: float = 0.65,
    rounding: float = 0.015,
    alpha: float = 1.0,
    zorder: float = 1,
    transform: Transform | None = None,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor or PALETTE["bg_card"],
        edgecolor=edgecolor or PALETTE["grid"],
        linewidth=linewidth,
        alpha=alpha,
        transform=transform or ax.transAxes,
        zorder=zorder,
        clip_on=False,
    )
    ax.add_patch(patch)
    return patch


def draw_pill_badge(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    facecolor: str,
    edgecolor: str | None = None,
    textcolor: str | None = None,
    fontsize: float = 5.8,
    fontweight: str = "bold",
    ha: str = "center",
    va: str = "center",
    pad: float = 0.22,
    linewidth: float = 0.5,
    transform: Transform | None = None,
    zorder: float = 10,
) -> Text:
    fg = textcolor or auto_text_color(facecolor)
    ec = edgecolor or facecolor
    return ax.text(
        x,
        y,
        text,
        transform=transform or ax.transAxes,
        fontsize=fontsize,
        fontweight=fontweight,
        color=fg,
        ha=ha,
        va=va,
        zorder=zorder,
        clip_on=False,
        bbox=dict(
            boxstyle=f"round,pad={pad},rounding_size=0.35",
            facecolor=facecolor,
            edgecolor=ec,
            linewidth=linewidth,
        ),
    )


def draw_flow_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str | None = None,
    linewidth: float = 1.1,
    mutation_scale: float = 9.0,
    rad: float = 0.0,
    linestyle: str = "-",
    alpha: float = 0.9,
    transform: Transform | None = None,
    zorder: float = 6,
) -> FancyArrowPatch:
    arrow = FancyArrowPatch(
        posA=start,
        posB=end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color or PALETTE["slate"],
        alpha=alpha,
        connectionstyle=f"arc3,rad={rad}",
        transform=transform or ax.transAxes,
        zorder=zorder,
        clip_on=False,
    )
    ax.add_patch(arrow)
    return arrow


# =============================================================================
# 6. New v2 "Fig. 5 DNA" Reusable Scientific Primitives
# =============================================================================
def draw_raincloud(
    ax: Axes,
    values: Sequence[float] | np.ndarray,
    position: float,
    color: str,
    *,
    orientation: str = "vertical",
    side: str = "right",
    violin_width: float = 0.28,
    violin_alpha: float = 0.38,
    violin_edge_lw: float = 0.75,
    violin_edge_alpha: float = 0.85,
    violin_offset: float = 0.04,
    clip_bounds: tuple[float, float] | None = None,
    kde_bw: str | float = "scott",
    kde_points: int = 200,
    show_points: bool = True,
    point_size: float = 6.5,
    point_alpha: float = 0.58,
    jitter_range: tuple[float, float] = (-0.22, -0.05),
    seed: int = 7,
    summary_bar: str = "iqr",
    ci_bootstrap: int = 1000,
    bar_color: str | None = None,
    bar_lw: float = 1.6,
    median_size: float = 18.0,
    median_lw: float = 0.95,
    median_facecolor: str | None = None,
    zorder: int = 2,
) -> dict[str, object]:
    """Draw a Fig. 5c-style raincloud triad (half-violin + jitter + median/IQR)."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {"violin_fill": None, "violin_edge": None, "points": None, "bar": None, "median_marker": None, "stats": {}}

    rng = np.random.default_rng(seed)
    bc = bar_color or PALETTE["ink"]
    mfc = median_facecolor or PALETTE["white"]
    v_fill = None
    v_edge = None

    if len(vals) >= 5 and np.nanstd(vals) > 1e-12:
        pad = 0.06 * max(vals.max() - vals.min(), 1e-3)
        lo_g = vals.min() - pad
        hi_g = vals.max() + pad
        if clip_bounds is not None:
            lo_g = max(clip_bounds[0], lo_g)
            hi_g = min(clip_bounds[1], hi_g)
        grid = np.linspace(lo_g, hi_g, kde_points)
        try:
            dens = gaussian_kde(vals, bw_method=kde_bw)(grid)
            if dens.max() > 0:
                dens = (dens / dens.max()) * violin_width
            if orientation == "vertical":
                if side == "right":
                    base = position + violin_offset
                    v_fill = ax.fill_betweenx(grid, base, base + dens, color=color, alpha=violin_alpha, lw=0, zorder=zorder)
                    v_edge = ax.plot(base + dens, grid, color=color, lw=violin_edge_lw, alpha=violin_edge_alpha, zorder=zorder + 1)[0]
                else:
                    base = position - violin_offset
                    v_fill = ax.fill_betweenx(grid, base - dens, base, color=color, alpha=violin_alpha, lw=0, zorder=zorder)
                    v_edge = ax.plot(base - dens, grid, color=color, lw=violin_edge_lw, alpha=violin_edge_alpha, zorder=zorder + 1)[0]
            else:
                if side in ("top", "right"):
                    base = position + violin_offset
                    v_fill = ax.fill_between(grid, base, base + dens, color=color, alpha=violin_alpha, lw=0, zorder=zorder)
                    v_edge = ax.plot(grid, base + dens, color=color, lw=violin_edge_lw, alpha=violin_edge_alpha, zorder=zorder + 1)[0]
                else:
                    base = position - violin_offset
                    v_fill = ax.fill_between(grid, base - dens, base, color=color, alpha=violin_alpha, lw=0, zorder=zorder)
                    v_edge = ax.plot(grid, base - dens, color=color, lw=violin_edge_lw, alpha=violin_edge_alpha, zorder=zorder + 1)[0]
        except Exception:
            pass

    pts = None
    if show_points:
        j_lo, j_hi = jitter_range
        if side in ("left", "bottom") and j_hi <= 0:
            j_lo, j_hi = -j_hi, -j_lo
        jit = rng.uniform(j_lo, j_hi, size=len(vals))
        if orientation == "vertical":
            pts = ax.scatter(
                position + jit,
                vals,
                s=point_size,
                color=color,
                alpha=point_alpha,
                edgecolors=PALETTE["white"],
                linewidths=0.25,
                zorder=zorder + 1,
            )
        else:
            pts = ax.scatter(
                vals,
                position + jit,
                s=point_size,
                color=color,
                alpha=point_alpha,
                edgecolors=PALETTE["white"],
                linewidths=0.25,
                zorder=zorder + 1,
            )

    med = float(np.median(vals))
    bar_art = None
    low_v, high_v = med, med
    if summary_bar == "iqr":
        low_v, high_v = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
    elif summary_bar == "ci95":
        boots = rng.choice(vals, size=(ci_bootstrap, len(vals)), replace=True)
        meds = np.median(boots, axis=1)
        low_v, high_v = float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))

    if summary_bar != "none":
        if orientation == "vertical":
            bar_art = ax.plot([position, position], [low_v, high_v], color=bc, lw=bar_lw, solid_capstyle="round", zorder=zorder + 2)[0]
        else:
            bar_art = ax.plot([low_v, high_v], [position, position], color=bc, lw=bar_lw, solid_capstyle="round", zorder=zorder + 2)[0]

    if orientation == "vertical":
        med_art = ax.scatter([position], [med], s=median_size, facecolor=mfc, edgecolor=bc, linewidths=median_lw, zorder=zorder + 3)
    else:
        med_art = ax.scatter([med], [position], s=median_size, facecolor=mfc, edgecolor=bc, linewidths=median_lw, zorder=zorder + 3)

    return {
        "violin_fill": v_fill,
        "violin_edge": v_edge,
        "points": pts,
        "bar": bar_art,
        "median_marker": med_art,
        "stats": {"n": int(len(vals)), "median": med, "low": low_v, "high": high_v},
    }


def draw_hexbin_kde(
    ax: Axes,
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    extent: tuple[float, float, float, float] | None = None,
    gridsize: int = 36,
    cmap: str = "Blues",
    norm_vmin: float = 1.0,
    norm_vmax: float | None = None,
    mincnt: int = 1,
    hex_alpha: float = 0.86,
    hex_linewidths: float = 0.12,
    show_kde_contours: bool = True,
    kde_bw: str | float = 0.28,
    kde_grid: int = 90,
    kde_quantiles: Sequence[float] = (0.25, 0.55, 0.80, 0.93),
    kde_threshold_frac: float = 0.08,
    contour_color: str | None = None,
    contour_lw: float = 0.65,
    contour_alpha: float = 0.62,
    show_colorbar: bool = True,
    cax_bounds: tuple[float, float, float, float] = (0.65, 0.82, 0.30, 0.055),
    colorbar_orientation: str = "horizontal",
    colorbar_label: str = "Domains / hex",
    colorbar_ticks: Sequence[float] | None = None,
    colorbar_backdrop: bool = True,
    zorder: int = 2,
) -> dict[str, object]:
    """Draw a Fig. 5a-style log-normed hexbin with smooth KDE contour rings."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if extent is not None:
        in_ext = (xa >= extent[0]) & (xa <= extent[1]) & (ya >= extent[2]) & (ya <= extent[3])
    else:
        in_ext = np.ones_like(xa, dtype=bool)
        extent = (float(xa.min()), float(xa.max()), float(ya.min()), float(ya.max()))

    hb = ax.hexbin(
        xa,
        ya,
        gridsize=gridsize,
        extent=extent,
        cmap=cmap,
        norm=LogNorm(vmin=norm_vmin, vmax=norm_vmax) if norm_vmax else LogNorm(vmin=norm_vmin),
        mincnt=mincnt,
        edgecolors="none",
        linewidths=hex_linewidths,
        alpha=hex_alpha,
        zorder=zorder,
    )

    contours = None
    if show_kde_contours and np.sum(in_ext) >= 30:
        try:
            xk, yk = xa[in_ext], ya[in_ext]
            if len(xk) > 12000:
                idx = np.random.default_rng(42).choice(len(xk), size=12000, replace=False)
                xk, yk = xk[idx], yk[idx]
            xx, yy = np.meshgrid(
                np.linspace(extent[0], extent[1], kde_grid),
                np.linspace(extent[2], extent[3], kde_grid),
            )
            zz = gaussian_kde(np.vstack([xk, yk]), bw_method=kde_bw)(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
            pos_z = zz[zz > zz.max() * kde_threshold_frac]
            if len(pos_z) > 10:
                levels = np.unique(np.quantile(pos_z, kde_quantiles))
                if len(levels) >= 2:
                    contours = ax.contour(
                        xx,
                        yy,
                        zz,
                        levels=levels,
                        colors=contour_color or PALETTE["navy_dark"],
                        linewidths=contour_lw,
                        alpha=contour_alpha,
                        zorder=zorder + 1,
                    )
        except Exception:
            pass

    cax = None
    cbar = None
    if show_colorbar:
        if colorbar_backdrop:
            pad_x, pad_y = 0.02, 0.045
            draw_rounded_card(
                ax,
                cax_bounds[0] - pad_x,
                cax_bounds[1] - pad_y * 1.4,
                cax_bounds[2] + 2 * pad_x,
                cax_bounds[3] + 2.2 * pad_y,
                facecolor=PALETTE["white"],
                edgecolor="none",
                linewidth=0.0,
                rounding=0.02,
                alpha=0.82,
                zorder=zorder + 4,
            )
        cax = ax.inset_axes(list(cax_bounds), zorder=zorder + 5)
        cbar = plt.colorbar(hb, cax=cax, orientation=colorbar_orientation)
        cbar.outline.set_linewidth(0.45)
        cbar.outline.set_edgecolor(PALETTE["slate"])
        if colorbar_ticks is not None:
            cbar.set_ticks(list(colorbar_ticks))
            cbar.set_ticklabels([str(int(t)) if float(t).is_integer() else str(t) for t in colorbar_ticks])
        cax.tick_params(labelsize=4.9, length=2.0, width=0.45, pad=1.2)
        if colorbar_label:
            cbar.set_label(colorbar_label, fontsize=5.1, color=PALETTE["slate"], labelpad=1.5)

    return {"hexbin": hb, "contours": contours, "cax": cax, "colorbar": cbar}


def draw_luminous_sankey(
    ax: Axes,
    start_pos: tuple[float, float],
    end_pos: tuple[float, float],
    width_start: float,
    width_end: float | None = None,
    *,
    color_start: str = "#0B5CAD",
    color_end: str | None = None,
    alpha_start: float = 0.34,
    alpha_end: float = 0.22,
    n_segments: int = 48,
    curvature: float = 0.48,
    orientation: str = "horizontal",
    highlight_edge: bool = True,
    highlight_color: str | None = None,
    highlight_alpha: float = 0.65,
    edge_lw: float = 0.55,
    border_lw: float = 0.45,
    border_alpha: float = 0.45,
    transform: Transform | None = None,
    zorder: int = 3,
) -> dict[str, object]:
    """Draw a pure-vector multi-stop luminous cubic-Bezier Sankey ribbon."""
    w0 = float(width_start)
    w1 = float(width_end if width_end is not None else width_start)
    x0, y0 = start_pos
    x1, y1 = end_pos
    tf = transform or ax.transAxes

    t = np.linspace(0.0, 1.0, n_segments + 1)
    if orientation == "horizontal":
        p0 = np.array([x0, y0])
        p1 = np.array([x0 + curvature * (x1 - x0), y0])
        p2 = np.array([x1 - curvature * (x1 - x0), y1])
        p3 = np.array([x1, y1])
    else:
        p0 = np.array([x0, y0])
        p1 = np.array([x0, y0 + curvature * (y1 - y0)])
        p2 = np.array([x1, y1 - curvature * (y1 - y0)])
        p3 = np.array([x1, y1])

    spine = (
        ((1 - t) ** 3)[:, None] * p0
        + (3 * ((1 - t) ** 2) * t)[:, None] * p1
        + (3 * (1 - t) * (t**2))[:, None] * p2
        + (t**3)[:, None] * p3
    )
    half_w = 0.5 * ((1 - t) * w0 + t * w1)

    if orientation == "horizontal":
        upper = np.column_stack([spine[:, 0], spine[:, 1] + half_w])
        lower = np.column_stack([spine[:, 0], spine[:, 1] - half_w])
    else:
        upper = np.column_stack([spine[:, 0] - half_w, spine[:, 1]])
        lower = np.column_stack([spine[:, 0] + half_w, spine[:, 1]])

    c0 = np.array(to_rgba(color_start))
    c1 = np.array(to_rgba(color_end or color_start))
    ribbons: list[Polygon] = []
    for i in range(n_segments):
        frac = (i + 0.5) / n_segments
        rgb = (1 - frac) * c0[:3] + frac * c1[:3]
        alp = (1 - frac) * alpha_start + frac * alpha_end
        poly_pts = np.vstack([upper[i], upper[i + 1], lower[i + 1], lower[i]])
        p = Polygon(poly_pts, closed=True, facecolor=(*rgb, alp), edgecolor="none", transform=tf, zorder=zorder)
        ax.add_patch(p)
        ribbons.append(p)

    edge_col = color_end or color_start
    e1 = ax.plot(upper[:, 0], upper[:, 1], color=edge_col, lw=border_lw, alpha=border_alpha, transform=tf, zorder=zorder + 0.2)[0]
    e2 = ax.plot(lower[:, 0], lower[:, 1], color=edge_col, lw=border_lw, alpha=border_alpha, transform=tf, zorder=zorder + 0.2)[0]

    hl = None
    if highlight_edge:
        inner = 0.85 * upper + 0.15 * lower
        hl = ax.plot(
            inner[:, 0],
            inner[:, 1],
            color=highlight_color or PALETTE["white"],
            lw=edge_lw,
            alpha=highlight_alpha,
            transform=tf,
            zorder=zorder + 0.3,
        )[0]

    return {"ribbons": ribbons, "highlight": hl, "edges": [e1, e2], "spine": spine}


def draw_gradient_band(
    ax: Axes,
    start: float,
    end: float,
    color_start: str,
    color_end: str = "#FFFFFF",
    *,
    orientation: str = "vertical",
    alpha_start: float = 0.22,
    alpha_end: float = 0.0,
    n_steps: int = 32,
    edge_line: str = "none",
    edge_color: str | None = None,
    edge_ls: str = "--",
    edge_lw: float = 0.65,
    zorder: int = 0,
) -> dict[str, object]:
    """Draw a pure-vector multi-step luminous gradient span."""
    c0 = np.array(to_rgba(color_start))
    c1 = np.array(to_rgba(color_end))
    edges = np.linspace(start, end, n_steps + 1)
    patches = []
    for i in range(n_steps):
        frac = (i + 0.5) / n_steps
        rgb = (1 - frac) * c0[:3] + frac * c1[:3]
        alp = (1 - frac) * alpha_start + frac * alpha_end
        if orientation == "vertical":
            p = ax.axvspan(edges[i], edges[i + 1], facecolor=(*rgb, alp), edgecolor="none", lw=0, zorder=zorder)
        else:
            p = ax.axhspan(edges[i], edges[i + 1], facecolor=(*rgb, alp), edgecolor="none", lw=0, zorder=zorder)
        patches.append(p)

    edge_lines = []
    ec = edge_color or color_start
    if edge_line in ("start", "both"):
        fn = ax.axvline if orientation == "vertical" else ax.axhline
        edge_lines.append(fn(start, color=ec, ls=edge_ls, lw=edge_lw, alpha=0.7, zorder=zorder + 0.5))
    if edge_line in ("end", "both"):
        fn = ax.axvline if orientation == "vertical" else ax.axhline
        edge_lines.append(fn(end, color=ec, ls=edge_ls, lw=edge_lw, alpha=0.7, zorder=zorder + 0.5))

    return {"patches": patches, "edge_lines": edge_lines}


def draw_protein_landscape_motif(
    ax: Axes,
    center: tuple[float, float] = (0.5, 0.5),
    scale: float = 1.0,
    *,
    show_energy_contours: bool = True,
    helix_color: str | None = None,
    beta_color: str | None = None,
    trajectory_colors: Sequence[str] | None = None,
    transform: Transform | None = None,
    zorder: int = 2,
) -> dict[str, object]:
    """Draw a clean vector biophysical motif (native alpha/beta fold + unfolding fan)."""
    cx, cy = center
    tf = transform or ax.transData
    hc = helix_color or PALETTE["navy"]
    bc = beta_color or PALETTE["teal"]
    t_cols = list(trajectory_colors) if trajectory_colors else [PALETTE["plum"], PALETTE["magenta"], PALETTE["slate"]]

    contours_out = []
    if show_energy_contours:
        for rx, ry, alp in [(9.5, 7.0, 0.08), (7.0, 5.2, 0.13), (4.6, 3.4, 0.18)]:
            e = Ellipse((cx, cy), width=rx * scale, height=ry * scale, facecolor=bc, edgecolor=bc, lw=0.45, alpha=alp, transform=tf, zorder=zorder)
            ax.add_patch(e)
            contours_out.append(e)

    # Stylized alpha-helix sinusoidal ribbon
    t = np.linspace(-3.2, 3.2, 120)
    hx = cx - 2.2 * scale + 0.72 * t * scale
    hy = cy + 1.5 * scale * np.sin(2.5 * t) + 0.35 * t * scale
    h_back = ax.plot(hx, hy, color=hc, lw=2.3 * scale, solid_capstyle="round", alpha=0.88, transform=tf, zorder=zorder + 1)[0]
    h_spec = ax.plot(hx, hy + 0.16 * scale, color=PALETTE["navy_tint"], lw=0.7 * scale, alpha=0.8, transform=tf, zorder=zorder + 1.2)[0]

    # Stylized antiparallel beta-sheet arrows
    b_arts = []
    for dy, flip in [(-1.9, 1.0), (-3.1, -1.0)]:
        pts = np.array(
            [
                [cx - 3.6 * flip * scale, cy + (dy - 0.35) * scale],
                [cx + 1.6 * flip * scale, cy + (dy - 0.35) * scale],
                [cx + 1.6 * flip * scale, cy + (dy - 0.65) * scale],
                [cx + 3.2 * flip * scale, cy + dy * scale],
                [cx + 1.6 * flip * scale, cy + (dy + 0.65) * scale],
                [cx + 1.6 * flip * scale, cy + (dy + 0.35) * scale],
                [cx - 3.6 * flip * scale, cy + (dy + 0.35) * scale],
            ]
        )
        poly = Polygon(pts, closed=True, facecolor=bc, edgecolor=PALETTE["white"], lw=0.4, alpha=0.92, transform=tf, zorder=zorder + 1.3)
        ax.add_patch(poly)
        b_arts.append(poly)

    return {"contours": contours_out, "helix": [h_back, h_spec], "beta": b_arts, "trajectories": []}


# =============================================================================
# 7. Automated Overlap & Canvas Clipping QA + Save Helper
# =============================================================================
def check_text_overlaps(
    fig: Figure,
    min_pad_px: float = 0.5,
    include_ticks: bool = False,
) -> list[dict[str, object]]:
    """Detect bounding-box overlaps among rendered text artists."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts: list[Text] = []
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            texts.append(t)
    for ax in fig.axes:
        if ax.title.get_visible() and ax.title.get_text().strip():
            texts.append(ax.title)
        for lbl in (ax.xaxis.label, ax.yaxis.label):
            if lbl.get_visible() and lbl.get_text().strip():
                texts.append(lbl)
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                texts.append(t)
        if include_ticks:
            for tick_t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
                if tick_t.get_visible() and tick_t.get_text().strip():
                    texts.append(tick_t)

    boxes = []
    for t in texts:
        try:
            bb = t.get_window_extent(renderer=renderer)
            if bb.width > 0 and bb.height > 0:
                boxes.append((t, bb))
        except Exception:
            continue

    overlaps = []
    n = len(boxes)
    for i in range(n):
        t1, b1 = boxes[i]
        for j in range(i + 1, n):
            t2, b2 = boxes[j]
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > min_pad_px and iy > min_pad_px:
                overlaps.append(
                    {
                        "text1": t1.get_text().replace("\n", " "),
                        "text2": t2.get_text().replace("\n", " "),
                        "overlap_px": round(float(ix * iy), 1),
                    }
                )
    return overlaps


def check_canvas_clipping(
    fig: Figure,
    margin_px: float = 1.5,
) -> list[dict[str, object]]:
    """Detect visible text artists clipped outside the figure canvas bounds."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw = fig.get_figwidth() * fig.dpi
    fh = fig.get_figheight() * fig.dpi
    clipped = []
    all_t: list[Text] = list(fig.texts)
    for ax in fig.axes:
        all_t.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
        all_t.extend(ax.texts)
    for t in all_t:
        if not (t.get_visible() and t.get_text().strip()):
            continue
        try:
            bb = t.get_window_extent(renderer=renderer)
            if bb.x0 < margin_px or bb.x1 > fw - margin_px or bb.y0 < margin_px or bb.y1 > fh - margin_px:
                clipped.append(
                    {
                        "text": t.get_text().replace("\n", " "),
                        "bbox": (round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1)),
                        "canvas": (round(fw, 1), round(fh, 1)),
                    }
                )
        except Exception:
            continue
    return clipped


def save_figure(
    fig: Figure,
    out_dir: str | Path,
    stem: str,
    dpi: int = 300,
    check_overlaps: bool = True,
) -> tuple[Path, Path, list[dict[str, object]]]:
    """Save figure as TrueType-42 vector PDF and 300-DPI PNG, returning paths & overlap audit."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    overlaps = check_text_overlaps(fig) if check_overlaps else []
    pdf_path = out / f"{stem}.pdf"
    png_path = out / f"{stem}.png"
    fig.savefig(pdf_path, dpi=dpi, facecolor=PALETTE["white"])
    fig.savefig(png_path, dpi=dpi, facecolor=PALETTE["white"])
    return pdf_path, png_path, overlaps
