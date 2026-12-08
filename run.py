"""Run the whole study and write figures, tables and the README results section.

    python run.py                # download (or use cached) ETF data, full report
    python run.py --refresh      # force a fresh download
    python run.py --synthetic    # offline demo on random data -> output_synthetic/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from backtest import Config, buy_and_hold, fixed_mix, run_strategy
from data import DEFAULT_START, UNIVERSE, load_data, synthetic_prices, synthetic_rf
from metrics import calendar_returns, correlation, perf_table, year_table
from robustness import (IS_END, OOS_START, common_start, cost_sensitivity, in_out_sample,
                        lookback_sensitivity, run_lookbacks)

ROOT = Path(__file__).resolve().parent
LOOKBACKS = (1, 3, 6, 12)
COSTS = (0, 5, 10, 20)
CRISIS_YEARS = [2008, 2022]
START_MARK, END_MARK = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


# --------------------------------------------------------------------------- #
# Computation (also used by report.ipynb)
# --------------------------------------------------------------------------- #
def compute(px: pd.DataFrame, rf: pd.Series, cfg: Config = Config()) -> dict:
    runs = run_lookbacks(px, rf, cfg, LOOKBACKS)
    main = runs[cfg.lookback_months] if cfg.lookback_months in runs else run_strategy(px, rf, cfg)
    ma = run_strategy(px, rf, cfg.with_(signal="ma"))
    start = max(common_start(runs), ma.returns.index[0])

    ew = buy_and_hold(px, start, rf, cost_bps=cfg.cost_bps)
    sixty_forty = fixed_mix(px, {"SPY": 0.6, "IEF": 0.4}, start, rf, cfg.cost_bps)
    spy = buy_and_hold(px, start, rf, weights={"SPY": 1.0}, cost_bps=cfg.cost_bps)

    name = f"TSMOM {cfg.lookback_months}m"
    strategies = {name: main, "MA 50/200": ma}
    rets = {k: v.returns.loc[start:] for k, v in strategies.items()}
    rets |= {"Equal-weight B&H": ew.returns, "60/40 (SPY/IEF)": sixty_forty.returns}

    perf = perf_table(rets, rf)
    perf["Corr SPY (monthly)"] = [correlation(r, spy.returns, "M") for r in rets.values()]
    perf["Turnover / yr"] = [strategies[k].annual_turnover() if k in strategies else float("nan")
                             for k in rets]
    perf.index.name = "Strategy"

    crisis = year_table(rets | {"SPY": spy.returns}, CRISIS_YEARS)
    crisis.index.name = "Year"
    annual = pd.DataFrame({k: calendar_returns(v) for k, v in (rets | {"SPY": spy.returns}).items()})
    annual.index.name = "Year"

    split = in_out_sample(runs, rf, start)
    coverage = pd.DataFrame({
        "Asset class": pd.Series(UNIVERSE),
        "First price": px.apply(lambda c: c.first_valid_index()).dt.strftime("%Y-%m-%d"),
    })
    coverage.index.name = "ETF"
    return {
        "start": start, "end": px.index[-1], "rets": rets, "spy": spy.returns,
        "main": main, "runs": runs, "perf": perf, "crisis": crisis, "annual": annual,
        "corr_daily": {k: correlation(r, spy.returns, "D") for k, r in rets.items()},
        "lookback": lookback_sensitivity(runs, rf, start),
        "costs": cost_sensitivity(px, rf, cfg, COSTS, start),
        "split": split, "coverage": coverage,
        "positions": main.target_weights.iloc[-1].rename("weight").to_frame(),
        "cfg": cfg,
    }


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def md_table(df: pd.DataFrame, pct: tuple = (), dec: int = 2) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join([df.index.name or ""] + [str(c) for c in cols]) + " |",
             "|---|" + "---:|" * len(cols)]
    for idx, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, str):
                cells.append(v)
            elif pd.isna(v):
                cells.append("–")
            else:
                cells.append(f"{v:.1%}" if c in pct else f"{v:.{dec}f}")
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def make_figures(res: dict, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import plots

    fig_dir.mkdir(parents=True, exist_ok=True)
    figs = {
        "equity_drawdown.png": plots.equity_and_drawdown(res["rets"]),
        "crisis_years.png": plots.grouped_bars(
            res["crisis"], "Crisis years: calendar-year return", value_fmt="{:.0%}"),
        "lookback_sharpe.png": plots.grouped_bars(
            res["lookback"].set_axis([f"{i}m" for i in res["lookback"].index]),
            "TSMOM Sharpe ratio by lookback", "Sharpe", pct=False, value_fmt="{:.2f}"),
        "cost_sensitivity.png": plots.line_by_index(
            res["costs"][["Sharpe"]], "Sharpe ratio vs trading cost", "Sharpe"),
        "smile.png": plots.smile(res["rets"][next(iter(res["rets"]))], res["spy"]),
    }
    for name, fig in figs.items():
        fig.savefig(fig_dir / name)
        plt.close(fig)


def results_markdown(res: dict, fig_prefix: str = "figures") -> str:
    cfg, split = res["cfg"], res["split"]
    pct_cols = ("CAGR", "Vol", "MaxDD")
    main_name = next(iter(res["rets"]))
    lines = [
        f"_Generated by `run.py`. Sample {res['start']:%d %b %Y} – {res['end']:%d %b %Y}; "
        f"target vol {cfg.target_vol:.0%}, cost {cfg.cost_bps:g} bps per side, "
        f"trades executed {cfg.exec_delay} trading day after each month-end signal._",
        "",
        f"![Equity curves]({fig_prefix}/equity_drawdown.png)",
        "",
        "### Headline performance",
        md_table(res["perf"], pct=pct_cols),
        "",
        "Sharpe ratios are on returns in excess of 3-month T-bills. Turnover is the sum of "
        "absolute trades as a multiple of NAV per year.",
        "",
        "### Crisis years",
        md_table(res["crisis"], pct=tuple(res["crisis"].columns)),
        "",
        f"![Crisis years]({fig_prefix}/crisis_years.png)",
        "",
        f"![Smile]({fig_prefix}/smile.png)",
        "",
        f"Daily correlation of {main_name} with SPY: {res['corr_daily'][main_name]:.2f}.",
        "",
        "### Robustness",
        f"**In-sample / out-of-sample.** Lookback picked by in-sample Sharpe "
        f"(up to {pd.Timestamp(IS_END):%Y}): **{split['chosen_lookback']} months**. "
        f"Then run once on {pd.Timestamp(OOS_START):%Y} onwards with nothing changed.",
        "",
        md_table(split["table"], pct=pct_cols),
        "",
        "**Lookback sensitivity** (Sharpe):",
        "",
        md_table(res["lookback"]),
        "",
        f"![Lookback]({fig_prefix}/lookback_sharpe.png)",
        "",
        f"**Trading-cost sensitivity** ({main_name}):",
        "",
        md_table(res["costs"], pct=("CAGR", "MaxDD", "Cost drag / yr")),
        "",
        "### Data coverage",
        md_table(res["coverage"]),
    ]
    return "\n".join(lines)


def update_readme(block: str, readme: Path = ROOT / "README.md") -> None:
    text = readme.read_text()
    a, b = text.index(START_MARK) + len(START_MARK), text.index(END_MARK)
    readme.write_text(text[:a] + "\n" + block + "\n" + text[b:])


def save_tables(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for key in ("perf", "crisis", "annual", "lookback", "costs", "coverage", "positions"):
        res[key].to_csv(out / f"{key}.csv")
    res["split"]["table"].to_csv(out / "in_out_sample.csv")
    pd.DataFrame(res["rets"]).to_csv(out / "daily_returns.csv")
    (out / "summary.json").write_text(json.dumps({
        "sample_start": f"{res['start']:%Y-%m-%d}", "sample_end": f"{res['end']:%Y-%m-%d}",
        "chosen_lookback_months": int(res["split"]["chosen_lookback"]),
        "config": res["cfg"].__dict__,
    }, indent=2, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="offline demo on random prices")
    ap.add_argument("--refresh", action="store_true", help="re-download data")
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--no-readme", action="store_true", help="do not touch README.md")
    args = ap.parse_args()

    if args.synthetic:
        px = synthetic_prices(start=args.start)
        rf = synthetic_rf(px.index)
        out = ROOT / "output_synthetic"
    else:
        px, rf = load_data(start=args.start, refresh=args.refresh)
        out = ROOT

    res = compute(px, rf)
    save_tables(res, out / "results")
    make_figures(res, out / "figures")
    block = results_markdown(res)
    (out / "results" / "results.md").write_text(block)

    if not args.synthetic and not args.no_readme:
        update_readme(block)

    pd.set_option("display.width", 140)
    print(res["perf"].round(3).to_string(), "\n")
    print(res["crisis"].round(3).to_string(), "\n")
    print(f"Chosen lookback (in-sample): {res['split']['chosen_lookback']}m")
    print(res["split"]["table"].round(3).to_string())
    print(f"\nWrote figures and tables to {out}")


if __name__ == "__main__":
    main()
