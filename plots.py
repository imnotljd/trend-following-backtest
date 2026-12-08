"""Static figures for the README and the report notebook (matplotlib)."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import compound, drawdown

# Fixed categorical order: colour follows the series, never its rank.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT_2, GRID, ZERO = "#191919", "#666666", "#e6e6e6", "#9a9a9a"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "legend.frameon": False, "lines.linewidth": 1.6,
})


def _color_map(names) -> dict:
    return {n: SERIES_COLORS[i % len(SERIES_COLORS)] for i, n in enumerate(names)}


def _pct(ax, axis="y", decimals=0):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def equity_and_drawdown(returns: dict[str, pd.Series], title: str = "Growth of $1 (log scale)"):
    colors = _color_map(returns)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    for name, r in returns.items():
        nav = (1 + r).cumprod()
        ax1.plot(nav.index, nav, color=colors[name], label=f"{name} ({nav.iloc[-1]:.2f})")
        dd = drawdown(r)
        ax2.plot(dd.index, dd, color=colors[name], linewidth=1.2)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_title(title)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.03),
               ncol=len(labels), title="Final value of $1 in brackets", title_fontsize=9)
    ax2.set_title("Drawdown")
    ax2.axhline(0, color=ZERO, linewidth=0.8)
    _pct(ax2)
    for a in (ax1, ax2):
        a.margins(x=0.01)
    return fig


def grouped_bars(table: pd.DataFrame, title: str, ylabel: str = "", pct: bool = True,
                 value_fmt: str = "{:.0%}"):
    """Rows become groups on the x-axis; columns become coloured bars."""
    colors = _color_map(table.columns)
    n_rows, n_cols = table.shape
    width = 0.8 / n_cols
    x = np.arange(n_rows)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * n_rows + 2), 3.8))
    for j, col in enumerate(table.columns):
        vals = table[col].to_numpy(float)
        bars = ax.bar(x + (j - (n_cols - 1) / 2) * width, vals, width * 0.92,
                      color=colors[col], label=col, edgecolor="white", linewidth=1)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.annotate(value_fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                            xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                            ha="center", va="bottom" if v >= 0 else "top",
                            fontsize=8, color=TEXT_2)
    ax.axhline(0, color=ZERO, linewidth=0.8)
    ax.set_xticks(x, [str(i) for i in table.index])
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if pct:
        _pct(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return fig


def smile(strategy: pd.Series, market: pd.Series, freq: str = "Q",
          names=("Trend strategy", "SPY")):
    """Quarterly strategy returns against equity returns, with a quadratic fit."""
    s, m = compound(strategy, freq), compound(market, freq)
    both = pd.concat([m, s], axis=1, join="inner").dropna()
    xs, ys = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(xs, ys, s=28, color=SERIES_COLORS[0], edgecolor="white", linewidth=1, zorder=3)
    coef = np.polyfit(xs, ys, 2)
    grid = np.linspace(xs.min(), xs.max(), 200)
    ax.plot(grid, np.polyval(coef, grid), color=TEXT_2, linewidth=1.4)
    for a in ("x", "y"):
        _pct(ax, a)
    ax.axhline(0, color=ZERO, linewidth=0.8)
    ax.axvline(0, color=ZERO, linewidth=0.8)
    ax.set_xlabel(f"{names[1]} quarterly return")
    ax.set_ylabel(f"{names[0]} quarterly return")
    ax.set_title("Return 'smile': trend vs equities, quarterly")
    ax.text(0.99, 0.02, f"grey line: quadratic fit, x² coefficient {coef[0]:.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT_2)
    return fig


def line_by_index(table: pd.DataFrame, title: str, ylabel: str, pct: bool = False):
    """One line per column against a numeric index (e.g. Sharpe vs cost)."""
    colors = _color_map(table.columns)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for col in table.columns:
        ax.plot(table.index, table[col], marker="o", markersize=6, color=colors[col], label=col,
                markeredgecolor="white")
    ax.set_xticks(table.index)
    ax.set_xlabel(table.index.name or "")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color=ZERO, linewidth=0.8)
    if pct:
        _pct(ax)
    ax.legend()
    return fig
