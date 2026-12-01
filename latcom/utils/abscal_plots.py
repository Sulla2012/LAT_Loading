"""
Plots of per obs abscals from make_abscal results (see abscal_utils). Kept apart
from abscal_utils so that module, imported by LAT_beams/make_abscal.py, does not
need matplotlib.
"""

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from latcom.utils.abscal_utils import compare_planets, norm_cal_df, null_test
from latcom.utils.common import BANDS

# MF/UHF bands; LF (f030/f040) has too few obs for a per band plot
PLOT_BANDS = ("f090", "f150", "f220", "f280")
# Axis name and unit of each per obs field; any other field is labelled by its key
AXIS_LABELS = {
    "pwv": ("PWV", "mm"),
    "el": ("Elevation", "deg"),
    "time": ("Date", None),
    "relcal": ("Relcal", None),
    "amp": ("Abscal amplitude", "pW"),
    "fit_amp": ("Beam fit amplitude", "pW"),
}
# Fields that take a few fixed values (e.g. scan elevations): medians are taken
# per value instead of in equal-count bins
DISCRETE_FIELDS = ("el",)
# Fewest obs at a value for its median to be plotted
MIN_PER_VALUE = 5
# Fixed color + marker per source so identity never depends on color alone
SOURCE_STYLE = {
    "jupiter": ("#257de0", "o"),
    "mars": ("#f47230", "s"),
    "uranus": ("#00b894", "^"),
}


def _binned_median(
    ax: plt.Axes, d: pd.DataFrame, nbins: int, discrete: bool = False
) -> None:
    """
    Plot the median and 16-84% spread of norm_cal in bins of x: equal-count bins,
    or one bin per value (rounded to an integer) for discrete fields.

    Parameters
    ----------
    ax : plt.Axes
        Axes to plot on.
    d : pd.DataFrame
        Rows of one band, see norm_cal_df.
    nbins : int
        Number of equal-count bins; nothing is plotted with fewer than 2 * nbins
        obs. Unused if discrete.
    discrete : bool, default False
        One bin per rounded x value, skipping values with fewer than
        MIN_PER_VALUE obs.
    """
    if discrete:
        value = d.x.round()
        d = d[value.map(value.value_counts()) >= MIN_PER_VALUE]
        g = d.groupby(d.x.round())
        label = "Median per value (16-84%)"
    elif len(d) >= 2 * nbins:
        g = d.groupby(pd.qcut(d.x, nbins, duplicates="drop"), observed=True)
        label = "Binned median (16-84%)"
    else:
        return
    xm, med = g.x.median(), g.norm_cal.median()
    lo, hi = g.norm_cal.quantile(0.16), g.norm_cal.quantile(0.84)
    ax.errorbar(
        xm,
        med,
        yerr=[med - lo, hi - med],
        fmt="o-",
        color="black",
        ms=5,
        lw=1.5,
        capsize=2,
        label=label,
        zorder=3,
    )


def _null_test_summary(d: pd.DataFrame, fit_unit: str | None) -> str:
    """
    Run null_test on one band and format its result for the panel text box.

    Parameters
    ----------
    d : pd.DataFrame
        Rows of one band, see norm_cal_df.
    fit_unit : str | None
        Unit of x_fit, for the slope; None if unitless.

    Returns
    -------
    summary : str
        Multi-line summary: N and passes, scatter, slope with its block bootstrap
        significance, effect over the 16-84% range of x and pass-aware Spearman.
    """
    nt = null_test(d.x_fit, d.norm_cal, d.time, d.source)
    per = f" / {fit_unit}" if fit_unit else ""
    return (
        f"N = {nt['n']} ({nt['npass']} passes), scatter = {d.norm_cal.std():.3f}\n"
        f"slope = {nt['slope']:.2g} ± {nt['slope_err']:.2g}{per} ({nt['z']:+.1f}σ)\n"
        f"Δ over 16-84% of x = {100 * nt['effect']:+.1f}%\n"
        f"Spearman ρ = {nt['spearman_rho']:+.2f} "
        f"(pass-perm. p = {nt['spearman_p']:.2g})"
    )


def plot_norm_cal(
    result_dict: dict,
    x_label: str = "pwv",
    bands: tuple[str, ...] = PLOT_BANDS,
    nbins: int = 8,
    discrete: bool | None = None,
    outdir: str | Path | None = None,
) -> plt.Figure:
    """
    Plot norm_cal vs one per obs field, one panel per band, each with a null test.

    Each panel shows the obs by source, the binned median and the null_test
    result (slope with per-source offsets and block bootstrap error over planet
    passes, effect size and pass-aware Spearman).

    Parameters
    ----------
    result_dict : dict
        Results by [ufm][freq] with norm_cal, see abscal_utils.normalize_abscals.
    x_label : str, default "pwv"
        Per obs field to plot against, e.g. "pwv", "el", "time", "relcal".
    bands : tuple[str, ...], default PLOT_BANDS
        Bands to plot, one panel each on a 2 column grid.
    nbins : int, default 8
        Number of equal-count bins for the binned median.
    discrete : bool | None, default None
        Take the median per (rounded) x value instead of in equal-count bins.
        Defaults to whether x_label is in DISCRETE_FIELDS.
    outdir : str | Path | None, default None
        If given, save norm_cal_vs_<x_label>.png and .pdf there.

    Returns
    -------
    fig : plt.Figure
        The figure.
    """
    df = norm_cal_df(result_dict, x_label)
    x_name, x_unit = AXIS_LABELS.get(x_label, (x_label, None))
    is_time = x_label == "time"
    fit_unit = "day" if is_time else x_unit
    if discrete is None:
        discrete = x_label in DISCRETE_FIELDS

    nrows = -(-len(bands) // 2)
    fig, axes = plt.subplots(
        nrows,
        2,
        figsize=(11, 4 * nrows),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    ylim = np.nanpercentile(df.norm_cal, [0.5, 99.5]) * [0.97, 1.03]
    for ax, band in zip(axes.flat, bands):
        d = df[df.band == band]
        ax.axhline(1, color="0.6", lw=1, ls="--", zorder=1)
        for src, (color, marker) in SOURCE_STYLE.items():
            s = d[d.source == src]
            if len(s):
                ax.scatter(
                    s.x,
                    s.norm_cal,
                    s=18,
                    c=color,
                    marker=marker,
                    alpha=0.6,
                    edgecolor="white",
                    linewidth=0.4,
                    label=src.capitalize(),
                    zorder=2,
                )
        _binned_median(ax, d, nbins, discrete)
        if len(d) > 2:
            ax.text(
                0.98,
                0.97,
                _null_test_summary(d, fit_unit),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "0.8",
                    "boxstyle": "round,pad=0.3",
                },
            )
        ax.set_title(band)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.3, lw=0.5)
    for ax in axes.flat[len(bands) :]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(f"{x_name} [{x_unit}]" if x_unit else x_name)
    for ax in axes[:, 0]:
        ax.set_ylabel("Abscal / epoch db abscal")
    if is_time:
        fig.autofmt_xdate()

    legend = {}
    for ax in axes.flat:
        legend |= {lab: h for h, lab in zip(*ax.get_legend_handles_labels())}
    fig.legend(
        legend.values(),
        legend.keys(),
        loc="outside lower center",
        ncol=len(legend),
        frameon=False,
    )
    fig.suptitle(f"Normalized abscal vs {x_name}")
    _save(fig, outdir, f"norm_cal_vs_{x_label}")
    return fig


def plot_planet_abscals(
    table: pd.DataFrame,
    freqs: Iterable[str] | None = None,
    outdir: str | Path | None = None,
) -> plt.Figure:
    """
    Plot the per band, per planet norm_cal with block bootstrap errors, and the
    planet differences in each band.

    Parameters
    ----------
    table : pd.DataFrame
        Per band and planet norm_cals, see abscal_utils.planet_abscals.
    freqs : Iterable[str] | None, default None
        Bands to plot, e.g. PLOT_BANDS to leave out LF; all bands in table if None.
    outdir : str | Path | None, default None
        If given, save planet_abscals.png and .pdf there.

    Returns
    -------
    fig : plt.Figure
        The figure.
    """
    if freqs is not None:
        table = table[table.index.get_level_values("band").isin(list(freqs))]
    bands = [b for b in BANDS if b in table.index.get_level_values("band")]
    sources = [s for s in SOURCE_STYLE if s in table.index.get_level_values("source")]
    # x of each (band, source): planets in a band spread 0.2 apart around its tick
    xpos = {}
    for i, band in enumerate(bands):
        present = [s for s in sources if (band, s) in table.index]
        xpos |= {
            (band, s): i + 0.2 * (j - (len(present) - 1) / 2)
            for j, s in enumerate(present)
        }
    diffs = compare_planets(table)

    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    ax.axhline(1, color="0.6", lw=1, ls="--", zorder=1)
    for src in sources:
        color, marker = SOURCE_STYLE[src]
        t = table.xs(src, level="source", drop_level=False)
        ax.errorbar(
            [xpos[key] for key in t.index],
            t.value,
            yerr=t.err,
            fmt=marker,
            color=color,
            ms=8,
            capsize=3,
            label=src.capitalize(),
            zorder=2,
        )
    for i, band in enumerate(bands):
        lines = [
            f"{r.a[:1].upper()}-{r.b[:1].upper()} = {100 * r.diff:+.1f}"
            f" ± {100 * r.err:.1f}% ({r.z:+.1f}σ)"
            for r in diffs[(diffs.band == band) & diffs.z.notna()].itertuples()
        ]
        npass = ", ".join(
            f"{s[:1].upper()}: {table.npass[band, s]}"
            for s in sources
            if (band, s) in table.index
        )
        ax.annotate(
            "\n".join([*lines, f"passes {npass}"]),
            (i, 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, -4),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
        )
    ax.set_xticks(np.arange(len(bands)), bands)
    ax.set_xlim(-0.5, len(bands) - 0.5)
    lo, hi = (table.value - table.err).min(), (table.value + table.err).max()
    ax.set_ylim(lo - 0.02, hi + 0.06)
    ax.set_ylabel("Median abscal / epoch db abscal")
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    fig.legend(loc="outside lower center", ncol=len(sources), frameon=False)
    ax.set_title("Per planet abscal (errors: block bootstrap over passes)")
    _save(fig, outdir, "planet_abscals")
    return fig


def _save(fig: plt.Figure, outdir: str | Path | None, name: str) -> None:
    """
    Save a figure as png and pdf.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    outdir : str | Path | None
        Output directory, created if needed; nothing is saved if None.
    name : str
        File name without extension.
    """
    if outdir is None:
        return
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
