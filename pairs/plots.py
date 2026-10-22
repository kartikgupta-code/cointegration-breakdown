"""Figure styling and chart builders.

Light style for notebooks 01-04 and a dark style for the 3D robustness figures in
notebook 05. The categorical palette is checked for colour-vision deficiency.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import FIGURES_DIR

# Categorical slots, in a fixed order (validated for colorblind readers).
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, GREEN, VIOLET, RED = "#e87ba4", "#008300", "#6250d6", "#e34948"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
# Outcome colors (good / bad), always paired with a label.
GOOD, BAD = "#0ca30c", "#d03b3b"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SHADE = "#cde2fb"  # light blue band for "cointegrated" periods

PCT = plt.FuncFormatter(lambda v, _: f"{v:.0%}")  # axis labels like 25%


def apply_style() -> None:
    """Quiet axes, light grid, readable fonts. Call once at the top of a notebook."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 160, "figure.figsize": (10, 4.2),
        "font.family": "sans-serif", "font.size": 10.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 24, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.prop_cycle": plt.cycler(color=SERIES),
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2, "lines.linewidth": 1.6,
        "legend.frameon": False, "legend.fontsize": 9.5, "legend.labelcolor": INK_2,
    })


def save(fig: plt.Figure, name: str) -> Path:
    """Save a figure to results/figures/<name>.png and return the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def _subtitle(ax: plt.Axes, text: str) -> None:
    ax.text(0, 1.015, text, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")


def _shade_true(ax: plt.Axes, mask: pd.Series, color: str = SHADE, label: str | None = None) -> None:
    """Shade the x-ranges where `mask` is True (e.g. periods a pair was cointegrated)."""
    mask = mask.fillna(False).astype(bool)
    starts = mask & ~mask.shift(1, fill_value=False)
    ends = mask & ~mask.shift(-1, fill_value=False)
    for i, (s, e) in enumerate(zip(mask.index[starts], mask.index[ends], strict=False)):
        ax.axvspan(s, e, color=color, lw=0, alpha=0.9, label=label if i == 0 else None, zorder=0)


def plot_prices(prices: pd.DataFrame, title: str, subtitle: str | None = None) -> plt.Figure:
    """Growth of $1 in each stock (prices rebased to 1 at the start)."""
    fig, ax = plt.subplots()
    rebased = prices / prices.iloc[0]
    for col, color in zip(rebased.columns, SERIES, strict=False):
        ax.plot(rebased.index, rebased[col], color=color, label=col)
        ax.annotate(col, (rebased.index[-1], rebased[col].iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", color=INK_2, va="center", fontsize=9.5)
    ax.set_ylabel("Growth of $1")
    ax.set_title(title)
    if subtitle:
        _subtitle(ax, subtitle)
    ax.legend(loc="upper left")
    return fig


def plot_zscore(z: pd.Series, title: str, entry: float = 2.0, stop: float = 4.0,
                subtitle: str | None = None) -> plt.Figure:
    """Z-score of the spread with entry (+/-2) and stop-loss (+/-4) lines."""
    fig, ax = plt.subplots()
    ax.plot(z.index, z, color=BLUE, lw=1.1, label="Spread z-score")
    for level, style, name in [(entry, "--", "entry"), (stop, ":", "stop-loss")]:
        for sign in (1, -1):
            ax.axhline(sign * level, color=MUTED, ls=style, lw=1)
        ax.text(z.index[0], level + 0.1, f"{name} (+/-{level:g})", color=INK_2, fontsize=9)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_ylabel("z-score (standard deviations)")
    ax.set_title(title)
    if subtitle:
        _subtitle(ax, subtitle)
    return fig


def plot_rolling_tests(roll: pd.DataFrame, title: str, threshold: float = 0.05,
                       subtitle: str | None = None) -> plt.Figure:
    """The heart of the project: rolling p-value (top) and half-life (bottom).

    Shaded bands mark windows where the pair passed the cointegration test.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1.3, 1]})
    together = roll["pvalue"] <= threshold
    _shade_true(ax1, together, label=f"Cointegrated (p <= {threshold:g})")
    ax1.plot(roll.index, roll["pvalue"], color=BLUE, lw=1.2, label="p-value, last 252 days")
    ax1.axhline(threshold, color=BAD, ls="--", lw=1)
    ax1.set_ylim(0, 1.18)  # headroom above 1 keeps the legend off the line
    ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("Engle-Granger p-value")
    ax1.set_title(title)
    if subtitle:
        _subtitle(ax1, subtitle)
    ax1.legend(loc="upper right", ncols=2)

    _shade_true(ax2, together)
    hl = roll["half_life"].replace(np.inf, np.nan)
    ax2.plot(roll.index, hl, color=ORANGE, lw=1.2)
    ax2.set_yscale("log")
    ax2.set_ylabel("Half-life (days, log scale)")
    if np.isinf(roll["half_life"]).any():
        ax2.text(0.01, 0.92, "Gaps = windows where the spread didn't revert at all (infinite half-life)",
                 transform=ax2.transAxes, color=INK_2, fontsize=9)
    fig.tight_layout()
    return fig


def plot_hedge_ratios(series: dict[str, pd.Series], title: str, subtitle: str | None = None) -> plt.Figure:
    """Compare hedge-ratio estimates over time (e.g. rolling OLS vs Kalman filter)."""
    fig, ax = plt.subplots()
    for (name, s), color in zip(series.items(), SERIES, strict=False):
        ax.plot(s.index, s, color=color, lw=1.3, label=name)
    ax.set_ylabel("Hedge ratio (beta)")
    ax.set_title(title)
    if subtitle:
        _subtitle(ax, subtitle)
    ax.legend(loc="upper left")
    return fig


def plot_bars(values: pd.Series, title: str, xlabel: str, ref: float | None = None,
              ref_label: str | None = None, color: str = BLUE, fmt: str = "{:.2f}",
              subtitle: str | None = None, percent: bool = False) -> plt.Figure:
    """Horizontal bar chart with value labels and an optional reference line."""
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(values) + 1.4))
    y = np.arange(len(values))
    lo = ref if ref is not None else 0
    ax.barh(y, values.to_numpy() - lo, left=lo, color=color, height=0.62)
    for yi, v in zip(y, values, strict=False):
        ax.text(v, yi, " " + fmt.format(v), va="center", ha="left" if v >= lo else "right",
                color=INK_2, fontsize=9)
    ax.set_yticks(y, values.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    if ref is not None:
        ax.axvline(ref, color=INK_2, lw=1, ls="--")
        if ref_label:
            ax.text(ref, -0.9, ref_label, color=INK_2, fontsize=9, ha="center")
    if percent:
        ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if subtitle:
        _subtitle(ax, subtitle)
    return fig


def plot_grouped_bars(df: pd.DataFrame, title: str, ylabel: str, fmt: str = "{:.0%}",
                      subtitle: str | None = None, colors: list[str] | None = None,
                      percent: bool = True) -> plt.Figure:
    """Vertical grouped bars: one group per row of `df`, one bar per column."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    n_groups, n_bars = df.shape
    width = 0.8 / n_bars
    colors = colors or SERIES
    for j, (col, color) in enumerate(zip(df.columns, colors, strict=False)):
        x = np.arange(n_groups) + (j - (n_bars - 1) / 2) * width
        ax.bar(x, df[col], width=width * 0.94, color=color, label=col)
        for xi, v in zip(x, df[col], strict=False):
            ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=9, color=INK_2)
    ax.set_xticks(np.arange(n_groups), df.index)
    ax.grid(axis="x", visible=False)
    if percent:
        ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if subtitle:
        _subtitle(ax, subtitle)
    ax.legend(loc="upper right")
    return fig


def _end_labels(ax: plt.Axes, ends: dict[str, tuple], log: bool = False) -> None:
    """Write each line's final value at its right end, nudging labels apart so they don't overlap."""
    if not ends:
        return
    tr = np.log if log else (lambda v: v)
    lo, hi = (tr(v) for v in ax.get_ylim())
    gap = (hi - lo) * 0.045
    items = sorted(ends.items(), key=lambda kv: kv[1][1])
    placed = []
    for _name, (x, y) in items:
        pos = tr(y)
        if placed and pos - placed[-1] < gap:
            pos = placed[-1] + gap
        placed.append(pos)
        ax.annotate(f"{y:.2f}", (x, np.exp(pos) if log else pos), xytext=(4, 0),
                    textcoords="offset points", color=INK_2, va="center", fontsize=9,
                    annotation_clip=False)


def plot_equity(curves: dict[str, pd.Series], title: str, split: str | None = None,
                subtitle: str | None = None, log: bool = False) -> plt.Figure:
    """Growth of $1 for several strategies, with a marker where the test period starts."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for (name, eq), color in zip(curves.items(), SERIES, strict=False):
        ax.plot(eq.index, eq, color=color, lw=1.4, label=name)
    if log:
        ax.set_yscale("log")
        plain = plt.FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(plain)
    if split:
        ax.axvline(pd.Timestamp(split), color=INK_2, lw=1, ls="--")
        ax.text(pd.Timestamp(split), ax.get_ylim()[1], "  test period starts", color=INK_2,
                fontsize=9, va="top")
    ax.axhline(1, color=AXIS, lw=1)
    _end_labels(ax, {k: (eq.index[-1], eq.iloc[-1]) for k, eq in curves.items()}, log)
    ax.set_ylabel("Growth of $1")
    ax.set_title(title)
    if subtitle:
        _subtitle(ax, subtitle)
    ax.legend(loc="upper left")
    return fig


def plot_case_study(prices: pd.DataFrame, frozen_z: pd.Series, risk: pd.Series | None,
                 entry_date, exit_date, title: str, subtitle: str | None = None,
                 stop: float = 4.0, risk_cutoff: float | None = None) -> plt.Figure:
    """Three stacked panels for one divergence event: prices, adverse z-score, model P(breakdown)."""
    n_panels = 3 if risk is not None else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 2.4 * n_panels + 0.8), sharex=True)
    ax = axes[0]
    rebased = prices / prices.loc[entry_date]
    for col, color in zip(rebased.columns, SERIES, strict=False):
        ax.plot(rebased.index, rebased[col], color=color, label=col)
    ax.set_ylabel("Price (1 = entry)")
    ax.legend(loc="upper left", ncols=2)
    ax.set_title(title)
    if subtitle:
        _subtitle(ax, subtitle)

    ax = axes[1]
    ax.plot(frozen_z.index, frozen_z, color=BLUE, lw=1.3)
    for sign in (1, -1):
        ax.axhline(sign * stop, color=BAD, ls=":", lw=1)
        ax.axhline(sign * 2, color=MUTED, ls="--", lw=1)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_ylabel("z (hedge frozen\nat entry)")

    if risk is not None:
        ax = axes[2]
        ax.plot(risk.index, risk, color=VIOLET, lw=1.3)
        if risk_cutoff is not None:
            ax.axhline(risk_cutoff, color=BAD, ls="--", lw=1)
            ax.text(risk.index[0], risk_cutoff, " filter cutoff", color=INK_2, fontsize=9, va="bottom")
        ax.set_ylabel("P(breakdown)")
        ax.set_ylim(0, 1)

    for ax in axes:
        ax.axvspan(pd.Timestamp(entry_date), pd.Timestamp(exit_date), color=SHADE, lw=0, zorder=0)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Dark "quant" style for the robustness figures (notebook 05).
# Same palette, stepped for a dark background so the 3D surfaces glow.
# ---------------------------------------------------------------------------
DARK_BG, DARK_PANEL, DARK_INK, DARK_INK_2, DARK_GRID = "#0e1117", "#161a23", "#eceef4", "#b6bccc", "#2a3040"
DARK_BLUE, DARK_CORAL, DARK_AQUA = "#4a92ea", "#f07a4a", "#22b884"
# Diverging: coral (losing) -> neutral -> blue (winning), for Sharpe surfaces
SHARPE_CMAP = LinearSegmentedColormap.from_list("sharpe", ["#f07a4a", "#7a3b26", "#2a2f3a", "#1f4f8a", "#7fb6f5"])
# Sequential glow: background -> blue -> pale, for evidence heights
# Evidence below p = 0.05 (height < 1.3 of 4) stays dark; only real cointegration glows.
GLOW_CMAP = LinearSegmentedColormap.from_list(
    "glow", [(0, "#10141f"), (0.32, "#1b2a45"), (0.33, "#2f74c9"), (0.6, "#7fb6f5"), (1, "#eef5fe")])


@contextmanager
def quant_style():
    """Temporarily switch matplotlib to the dark style used for the robustness figures."""
    with plt.rc_context({
        "figure.facecolor": DARK_BG, "axes.facecolor": DARK_BG, "savefig.facecolor": DARK_BG,
        "text.color": DARK_INK, "axes.labelcolor": DARK_INK_2, "axes.titlecolor": DARK_INK,
        "axes.edgecolor": DARK_GRID, "xtick.color": DARK_INK_2, "ytick.color": DARK_INK_2,
        "xtick.labelcolor": DARK_INK_2, "ytick.labelcolor": DARK_INK_2, "grid.color": DARK_GRID,
        "legend.labelcolor": DARK_INK_2, "axes.titlelocation": "left", "axes.titleweight": "bold",
    }):
        yield


def _style_3d(ax: plt.Axes) -> None:
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis._axinfo["grid"].update(color=DARK_GRID, linewidth=0.6)
        axis.line.set_color(DARK_GRID)
    ax.tick_params(colors=DARK_INK_2, labelsize=8.5)


def plot_sharpe_surfaces(grids: dict[str, pd.DataFrame], column: str, title: str,
                         subtitle: str, mark: tuple[float, float] | None = (2.0, 4.0)) -> plt.Figure:
    """Side-by-side 3D surfaces of Sharpe ratio over (entry z, stop z), shared colour scale."""
    with quant_style():
        fig = plt.figure(figsize=(13, 5.8))
        lim = max(np.nanmax(np.abs(g[column])) for g in grids.values())
        for k, (name, g) in enumerate(grids.items()):
            ax = fig.add_subplot(1, len(grids), k + 1, projection="3d")
            piv = g.pivot(index="entry", columns="stop", values=column)
            X, Y = np.meshgrid(piv.columns.to_numpy(float), piv.index.to_numpy(float))
            Z = piv.to_numpy(float)
            ax.plot_surface(X, Y, Z, cmap=SHARPE_CMAP, vmin=-lim, vmax=lim, edgecolor=DARK_BG,
                            linewidth=0.5, antialiased=True, alpha=0.97)
            ax.plot_surface(X, Y, np.zeros_like(Z), color=DARK_INK_2, alpha=0.08, linewidth=0)
            label = name
            if mark is not None:  # the default setting used in notebooks 03-04
                zm = piv.loc[mark[0], mark[1]]
                ax.scatter([mark[1]], [mark[0]], [zm], color=DARK_INK, s=36, depthshade=False, zorder=10)
                label += f"   ● default (2, 4): {zm:+.2f}"
            ax.set_zlim(-lim, lim)
            ax.set_xlabel("stop-loss |z|", labelpad=6)
            ax.set_ylabel("entry |z|", labelpad=6)
            ax.set_zlabel("Sharpe", labelpad=4)
            ax.view_init(elev=26, azim=-128)
            _style_3d(ax)
            fig.text(0.04 + k / len(grids), 0.84, label, ha="left", fontsize=12, fontweight="bold", color=DARK_INK)
        fig.suptitle(title, x=0.02, y=0.985, ha="left", fontsize=15, fontweight="bold", color=DARK_INK)
        fig.text(0.02, 0.915, subtitle, ha="left", fontsize=10, color=DARK_INK_2)
        fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.0, wspace=0.0)
    return fig


def plot_coin_flips(results: dict[str, dict], names: dict[str, str], title: str, subtitle: str) -> plt.Figure:
    """Small multiples: distribution of coin-flip Sharpes vs the real strategy's Sharpe."""
    with quant_style():
        fig, axes = plt.subplots(1, len(results), figsize=(13, 3.9), sharey=True)
        allv = np.concatenate([r["sims"] for r in results.values()] + [[r["actual"] for r in results.values()]])
        bins = np.linspace(allv.min() - 0.05, allv.max() + 0.05, 46)
        for ax, (key, r) in zip(axes, results.items(), strict=False):
            beat = r["p_value"] < 0.05
            ax.hist(r["sims"], bins=bins, color=DARK_BLUE, alpha=0.55, edgecolor=DARK_BG, linewidth=0.6)
            ax.axvline(r["actual"], color=DARK_CORAL if not beat else DARK_AQUA, lw=2.4)
            ax.text(r["actual"], ax.get_ylim()[1] * 0.97 if ax.get_ylim()[1] > 1 else 1,
                    f" realized {r['actual']:+.2f}\n p = {r['p_value']:.3f}", color=DARK_INK, fontsize=9.5, va="top")
            ax.set_title(names[key], fontsize=10.5, color=DARK_INK, pad=8)
            ax.grid(axis="y", color=DARK_GRID, lw=0.6)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.set_xlabel("Sharpe ratio, 2017–2026")
        axes[0].set_ylabel("coin-flip runs (of 1,000)")
        fig.suptitle(title, x=0.01, y=1.04, ha="left", fontsize=15, fontweight="bold", color=DARK_INK)
        fig.text(0.01, 0.955, subtitle, ha="left", fontsize=10, color=DARK_INK_2)
        fig.subplots_adjust(top=0.82, wspace=0.08)
    return fig


def plot_fan(dates: pd.DatetimeIndex, paths: np.ndarray, actual: pd.Series, title: str, subtitle: str,
             compare: dict[str, pd.Series] | None = None) -> plt.Figure:
    """Monte Carlo fan chart: 5-95% and 25-75% bands of bootstrapped equity, median, real path."""
    with quant_style():
        fig, ax = plt.subplots(figsize=(11, 4.8))
        q = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(dates, q[0], q[4], color=DARK_BLUE, alpha=0.16, lw=0, label="5–95% of simulations")
        ax.fill_between(dates, q[1], q[3], color=DARK_BLUE, alpha=0.32, lw=0, label="25–75%")
        ax.plot(dates, q[2], color=DARK_BLUE, lw=1.2, ls="--", label="median simulation")
        ax.plot(actual.index, actual, color=DARK_INK, lw=2, label="actual")
        for (name, s), color in zip((compare or {}).items(), [DARK_CORAL], strict=False):
            ax.plot(s.index, s, color=color, lw=1.6, label=name)
        ax.axhline(1, color=DARK_INK_2, lw=0.8, alpha=0.6)
        ax.grid(color=DARK_GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylabel("Growth of $1")
        ax.legend(loc="upper left", frameon=False, ncols=2)
        ax.set_title(title, fontsize=14, pad=26)
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=DARK_INK_2, fontsize=10, va="bottom")
    return fig


def plot_terrain(dates: pd.DatetimeIndex, sectors: list[str], grid: np.ndarray, title: str,
                 subtitle: str) -> plt.Figure:
    """3D landscape of cointegration evidence: pairs x time, height = -log10(p-value).

    Only cells that pass the test (p <= 0.05) are raised; everything else is drawn as flat
    ground, so the picture shows exactly where and when pairs were cointegrated.
    """
    grid = np.where(grid >= -np.log10(0.05), grid, 0.0)
    with quant_style():
        fig = plt.figure(figsize=(13, 7))
        ax = fig.add_subplot(projection="3d")
        X, Y = np.meshgrid(mdates.date2num(dates), np.arange(grid.shape[0]))
        ax.plot_surface(X, Y, grid, cmap=GLOW_CMAP, vmin=0, vmax=grid.max(), rcount=grid.shape[0],
                        ccount=grid.shape[1], linewidth=0, antialiased=False)
        years = pd.date_range(dates[0], dates[-1], freq="4YS")
        ax.set_xticks(mdates.date2num(years), [d.year for d in years])
        bounds = [i for i in range(1, len(sectors)) if sectors[i] != sectors[i - 1]]
        mids = [(a + b) / 2 for a, b in zip([0] + bounds, bounds + [len(sectors)], strict=False)]
        ax.set_yticks(mids, list(dict.fromkeys(sectors)), fontsize=8.5)
        ax.set_zlabel("evidence  −log₁₀ p", labelpad=6)
        ax.set_zlim(0, grid.max())
        ax.view_init(elev=42, azim=-62)
        ax.set_box_aspect((2.2, 1.6, 0.55))
        _style_3d(ax)
        fig.suptitle(title, x=0.03, y=0.97, ha="left", fontsize=15, fontweight="bold", color=DARK_INK)
        fig.text(0.03, 0.915, subtitle, ha="left", fontsize=10, color=DARK_INK_2)
        fig.subplots_adjust(left=0, right=1, top=0.98, bottom=0)
    return fig
