"""Export the series and statistics behind the interactive results page (docs/index.html).

Run after the notebooks, which cache intermediate results in data/processed/:

    python scripts/export_site_data.py          # docs/data.js and docs/data_lab.js
    python scripts/export_site_data.py --lab    # docs/data_lab.js only (after notebook 05)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pairs import backtest as bt
from pairs import breakdown as bd
from pairs import cointegration as co
from pairs import data, universe
from pairs import metrics as m
from pairs import robustness as rb
from pairs import spread as sp

SITE = Path(__file__).resolve().parent.parent / "docs"
TABLES = data.TABLES_DIR
TEST_START = "2017-01-01"


def r(x, nd=4):
    """Round for JSON; NaN/inf become null."""
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def series(s: pd.Series, nd=4) -> list:
    return [r(v, nd) for v in s.to_numpy()]


def dates(idx) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in idx]


def main() -> None:
    raw = data.load_prices(universe.all_tickers(include_benchmark=True))
    prices, _ = data.clean_prices(raw)
    logp = np.log(prices)
    pairs = universe.within_sector_pairs(prices.columns.tolist())
    signals = data.load_processed("signals")
    saved = data.load_processed("breakdown_model")
    assert signals is not None and saved is not None, "Run notebook 02 first"
    model, cutoff, episodes = saved["model"], saved["cutoff"], saved["episodes"]
    out: dict = {}

    # --- Coke vs Pepsi ---------------------------------------------------------
    weekly = prices.index[::5]
    growth = prices.loc[weekly, ["KO", "PEP"]] / prices[["KO", "PEP"]].iloc[0]
    rz = sp.rolling_zscore(logp["PEP"], logp["KO"], 252)["z"].dropna()
    rz2 = rz.iloc[::2]
    roll = co.rolling_cointegration(logp["PEP"], logp["KO"], 252, 5)
    eg = co.engle_granger(logp["PEP"], logp["KO"])
    out["kopep"] = {
        "growth": {"d": dates(weekly), "KO": series(growth["KO"], 3), "PEP": series(growth["PEP"], 3)},
        "z": {"d": dates(rz2.index), "z": series(rz2, 2)},
        "pval": {"d": dates(roll.index), "p": series(roll["pvalue"], 3),
                 "hl": series(roll["half_life"].clip(upper=999), 1)},
        "full_pvalue": r(eg["pvalue"], 3),
        "return_corr": r(logp[["KO", "PEP"]].diff().corr().iloc[0, 1], 2),
        "share_pass": r((roll["pvalue"] <= 0.05).mean(), 3),
        "share_beyond_2": r((rz.abs() > 2).mean(), 3),
    }

    # --- 600 pairs: how often cointegrated, how long ----------------------------
    weekly_p = pd.DataFrame({f"{a}/{b}": s["pval"].iloc[::5] for (a, b), s in signals.items()}).dropna(how="all")
    share = (weekly_p <= 0.05).mean(axis=1).rolling(4).mean().dropna()
    out["share_coint"] = {"d": dates(share.index), "v": series(share, 3),
                          "avg": r((weekly_p <= 0.05).mean(axis=1).mean(), 3)}
    spells = pd.read_csv(TABLES / "02_relationship_spells.csv")
    finished = spells[~spells["ongoing"]]
    bins = [1, 2, 3, 5, 9, 17, 27, 53, 10_000]
    labels = ["1 wk", "2 wks", "3–4 wks", "5–8 wks", "9–16 wks", "17–26 wks", "27–52 wks", "≥ 52 wks"]
    counts = pd.cut(finished["length"], bins=bins, right=False, labels=labels).value_counts().sort_index()
    out["spells"] = {"labels": labels, "share": series(counts / counts.sum(), 4),
                     "median_weeks": r(finished["length"].median(), 1),
                     "share_year": r((finished["length"] >= 52).mean(), 4), "n": int(len(spells))}

    # --- Convergence vs random-walk null --------------------------------------------------------
    rng = np.random.default_rng(42)
    vol = logp.drop(columns="SPY").diff().std().median()
    cfg = bt.StrategyConfig(max_pval=None)
    fake = []
    for _ in range(100):
        wy = pd.Series(np.cumsum(rng.normal(0, vol, len(prices))) + 4, prices.index)
        wx = pd.Series(np.cumsum(rng.normal(0, vol, len(prices))) + 4, prices.index)
        fake += bt.simulate_pair(np.exp(wy), np.exp(wx), bd.pair_signals(wy, wx), cfg)
    fake = pd.DataFrame(fake)
    fake = fake[fake["outcome"] != "end_of_data"]

    def mix(df):
        v = df["outcome"].value_counts(normalize=True)
        return {"converged": r(v.get("converged", 0), 4), "stop": r(v.get("stop", 0), 4),
                "time": r(v.get("time", 0), 4),
                "n": int(len(df))}

    train = episodes["signal_date"] <= "2016-12-31"
    out["outcomes"] = {"real_train": mix(episodes[train]), "real_test": mix(episodes[~train]),
                       "random": mix(fake), "n_episodes": int(len(episodes))}
    out["convergence_by_level"] = [
        {"level": lvl, "p": r(episodes.loc[episodes["worst_z"] >= lvl, "outcome"].eq("converged").mean(), 4)}
        for lvl in [2.0, 2.5, 3.0, 3.5]
    ]

    # --- Warning signals -----------------------------------------------------------
    auc = pd.read_csv(TABLES / "02_signal_auc.csv", index_col=0)
    names = {
        "half_life": "AR(1) half-life, 252d",
        "pval": "Engle-Granger p-value, 252d",
        "half_life_short": "AR(1) half-life, 126d",
        "beta_drift": "Hedge-ratio drift |β126 − β252|",
        "pval_short": "Engle-Granger p-value, 126d",
        "z_speed": "Divergence speed (10-day Δz)",
        "abs_z": "|z| at entry",
        "corr_drop": "Return-correlation drop (252d − 63d)",
        "jump": "Max 1-day spread move, 5d (σ units)",
        "corr_long": "Return correlation, 252d",
        "frac_coint": "Cointegration track record, 2y",
        "vol_ratio": "Spread volatility ratio (21d / 252d)",
        "mkt_vol": "SPY realized volatility, 21d",
    }
    out["auc"] = [{"key": k, "name": names.get(k, k),
                   "train": r(row["AUC 2008-16"], 4), "test": r(row["AUC 2017-26"], 4)}
                  for k, row in auc.sort_values("AUC 2008-16", ascending=False).iterrows()]
    ep = episodes.dropna(subset=["risk"])
    test_ep = ep[ep["signal_date"] >= TEST_START]
    worst = test_ep.nsmallest(100, "net_return")
    worst200 = test_ep.nsmallest(200, "net_return")
    fast = worst200["days_held"] <= 10
    out["model"] = {
        "auc_train": r(bd.signal_auc(ep.loc[ep["signal_date"] < TEST_START, "risk"],
                                     ep.loc[ep["signal_date"] < TEST_START, "breakdown"]), 3),
        "auc_test": r(bd.signal_auc(test_ep["risk"], test_ep["breakdown"]), 3),
        "kept": {"ret": r(test_ep.loc[~test_ep["flagged"], "net_return"].mean(), 5),
                 "breakdown": r(test_ep.loc[~test_ep["flagged"], "breakdown"].mean(), 4),
                 "n": int((~test_ep["flagged"]).sum())},
        "skipped": {"ret": r(test_ep.loc[test_ep["flagged"], "net_return"].mean(), 5),
                    "breakdown": r(test_ep.loc[test_ep["flagged"], "breakdown"].mean(), 4),
                    "n": int(test_ep["flagged"].sum())},
        "worst100_flagged": r(worst["flagged"].mean(), 3),
        "all_flagged": r(test_ep["flagged"].mean(), 3),
        "slow_flagged": r(worst200.loc[~fast, "flagged"].mean(), 3),
        "fast_flagged": r(worst200.loc[fast, "flagged"].mean(), 3),
        "median_days_to_stop": r(episodes.loc[episodes["outcome"] == "stop", "days_held"].median(), 0),
    }

    # --- Backtest ---------------------------------------------------------------
    low_risk = lambda s: model.predict_daily(s) <= cutoff
    strategies = {
        "A": ("A · Unscreened (all divergences)", bt.StrategyConfig(max_pval=None), None),
        "B": ("B · Cointegration-screened (p ≤ 0.05)", bt.StrategyConfig(), None),
        "C": ("C · Unscreened + breakdown filter", bt.StrategyConfig(max_pval=None), low_risk),
        "D": ("D · Screened + breakdown filter", bt.StrategyConfig(), low_risk),
    }
    rets = {}
    for key, (_, c, allow) in strategies.items():
        tr = bt.run_universe(prices, pairs, signals, c, allow_fn=allow)
        rets[key] = bt.build_portfolio(tr, prices.index, slots=20)["ret"]
        print("backtest", key, "done")
    rets["SPY"] = prices["SPY"].pct_change().fillna(0)
    ret_df = pd.DataFrame(rets).loc["2008-01-04":]
    eq = (1 + ret_df).cumprod().iloc[::5]
    out["equity"] = {"d": dates(eq.index), **{k: series(eq[k], 4) for k in eq}}
    out["strategy_names"] = {k: v[0] for k, v in strategies.items()} | {"SPY": "SPY (buy and hold)"}
    stats = {}
    for k in ret_df:
        rt = ret_df[k].loc[TEST_START:]
        rn = ret_df[k].loc[:"2016-12-31"]
        stats[k] = {"test_sharpe": r(m.sharpe_ratio(rt), 2), "test_annual": r(m.annual_return(rt), 4),
                    "test_dd": r(m.max_drawdown(rt), 3), "test_total": r(m.equity_curve(rt).iloc[-1] - 1, 3),
                    "train_sharpe": r(m.sharpe_ratio(rn), 2)}
    out["stats"] = stats

    tried = pd.read_csv(TABLES / "03_everything_we_tried.csv", index_col=0)
    out["tried"] = [{"name": n, "train": r(row["train Sharpe"], 3), "test": r(row["test Sharpe"], 3)}
                    for n, row in tried.iterrows()]
    out["tried_corr"] = r(tried["train Sharpe"].corr(tried["test Sharpe"]), 2)
    gain = pd.read_csv(TABLES / "03_filter_gain_by_year.csv", index_col=0)
    out["filter_by_year"] = [{"year": int(y), "A": r(row["A · unscreened"], 5), "C": r(row["C · filtered"], 5)}
                             for y, row in gain.iterrows()]

    # --- Autopsies -----------------------------------------------------------------
    cases = [("STT/MET", "2008-12-16"), ("DVN/EQT", "2020-02-27"),
             ("EQT/MUR", "2022-03-04"), ("NVDA/HPQ", "2023-04-26")]
    out["autopsies"] = []
    for pair, sd in cases:
        e = episodes[(episodes["pair"] == pair) & (episodes["signal_date"] == pd.Timestamp(sd))].iloc[0]
        y, x = e["stock_y"], e["stock_x"]
        sig = signals[(y, x)]
        i0, i1 = sig.index.get_loc(e["signal_date"]), sig.index.get_loc(e["exit_date"])
        w = sig.index[max(i0 - 40, 0): min(i1 + 30, len(sig) - 1) + 1]
        a, b, s = sig.loc[e["signal_date"], ["alpha", "beta", "resid_std"]]
        zf = (logp.loc[w, y] - a - b * logp.loc[w, x]) / s
        risk = model.predict_daily(sig.loc[w])
        base = prices.loc[e["entry_date"], [y, x]]
        out["autopsies"].append({
            "pair": pair, "y": y, "x": x, "d": dates(w),
            "py": series(prices.loc[w, y] / base[y], 3), "px": series(prices.loc[w, x] / base[x], 3),
            "z": series(zf, 2), "risk": series(risk, 3),
            "entry": e["entry_date"].strftime("%Y-%m-%d"), "exit": e["exit_date"].strftime("%Y-%m-%d"),
            "direction": int(e["direction"]), "ret": r(e["net_return"], 4), "days": int(e["days_held"]),
            "risk_entry": r(e["risk"], 3), "pval_entry": r(sig.loc[e["signal_date"], "pval"], 3),
        })
    # --- Walk-forward ------------------------------------------------------------------
    wf_auc = pd.read_csv(TABLES / "06_walk_forward_auc.csv", index_col=0)
    wf_res = pd.read_csv(TABLES / "06_walk_forward_results.csv", index_col=[0, 1])
    wf_flip = pd.read_csv(TABLES / "06_walk_forward_coin_flip.csv", index_col=[0, 1])
    out["wf"] = {
        "auc": [{"year": int(y), "wf": r(row["AUC, walk-forward"], 3), "static": r(row["AUC, single split"], 3),
                 "n_train": int(row["training events"]), "n_test": int(row["test events"])}
                for y, row in wf_auc.iterrows()],
        "years_above": int((wf_auc["AUC, walk-forward"] > 0.5).sum()), "n_years": len(wf_auc),
        "sharpe": {f"{s}|{p}": r(wf_res.loc[(p, s), "sharpe"], 2) for p, s in wf_res.index},
        "dd": {s: r(wf_res.loc[("2017–2026", s), "max_drawdown"], 3) for s in wf_res.loc["2017–2026"].index},
        "p_full": r(wf_flip.loc[("C · Walk-forward filter", "2012–2026"), "p-value"], 3),
        "c_wf_test": r(wf_res.loc[("2017–2026", "C · Walk-forward filter"), "sharpe"], 2),
        "c_static_test": r(wf_res.loc[("2017–2026", "C · Single-split filter"), "sharpe"], 2),
        "p_test": r(wf_flip.loc[("C · Walk-forward filter", "2017–2026"), "p-value"], 3),
    }
    out["cutoff"] = r(cutoff, 3)
    out["meta"] = {"start": prices.index[0].strftime("%Y-%m-%d"), "end": prices.index[-1].strftime("%Y-%m-%d"),
                   "n_pairs": len(pairs), "n_stocks": prices.shape[1] - 1}

    js = "window.SITE_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (SITE / "data.js").write_text(js)
    print(f"Wrote docs/data.js ({len(js) / 1024:.0f} KB)")


def export_lab() -> None:
    """Robustness-lab data (notebook 05's cached results) into docs/data_lab.js."""
    cache = data.load_processed("robustness")
    terrain = data.load_processed("terrain")
    assert cache is not None and terrain is not None, "Run notebook 05 first"
    out: dict = {}

    def surface(g):
        entries = sorted(g["entry"].unique())
        stops = sorted(g["stop"].unique())
        piv = {c: g.pivot(index="entry", columns="stop", values=c).reindex(index=entries, columns=stops)
               for c in ("sharpe_in", "sharpe_out")}
        ok = g.dropna(subset=["sharpe_out"])
        return {"entry": entries, "stop": stops,
                "in": [[r(v, 3) for v in row] for row in piv["sharpe_in"].to_numpy()],
                "out": [[r(v, 3) for v in row] for row in piv["sharpe_out"].to_numpy()],
                "pos_in": r((ok["sharpe_in"] > 0).mean(), 3), "pos_out": r((ok["sharpe_out"] > 0).mean(), 3),
                "median_out": r(ok["sharpe_out"].median(), 3), "median_in": r(ok["sharpe_in"].median(), 3),
                "corr": r(ok["sharpe_in"].corr(ok["sharpe_out"]), 2), "n": int(len(ok))}
    out["surface"] = {"A": surface(cache["gridA"]), "C": surface(cache["gridC"])}

    coin = cache["coin"]
    edges = np.linspace(-1.6, 1.2, 57)
    out["coin"] = {"edges": [r(e, 3) for e in edges], "runs": {
        k: {"counts": np.histogram(v["sims"], bins=edges)[0].tolist(), "actual": r(v["actual"], 3),
            "p": r(v["p_value"], 3), "mean": r(v["sims"].mean(), 3), "n": int(v["n_trades"])}
        for k, v in coin.items()}}

    ret_c = coin["C"]["ret"].loc[TEST_START:]
    ret_a = coin["A"]["ret"].loc[TEST_START:]
    paths = rb.block_bootstrap(ret_c, n_paths=1000, block=21, seed=1)
    q = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)[:, ::5]
    final = paths[:, -1]
    out["fan"] = {"d": dates(ret_c.index[::5]), "q": [[r(v, 4) for v in row] for row in q],
                  "C": series(m.equity_curve(ret_c).iloc[::5], 4), "A": series(m.equity_curve(ret_a).iloc[::5], 4),
                  "p_below_1": r((final < 1).mean(), 3), "median": r(np.median(final), 3),
                  "p5": r(np.percentile(final, 5), 3), "p95": r(np.percentile(final, 95), 3)}

    grid = np.where(terrain["grid"] >= -np.log10(0.05), terrain["grid"], 0.0)
    sectors = terrain["sectors"]
    out["terrain"] = {"d": dates(terrain["dates"]), "pairs": terrain["labels"], "sectors": sectors,
                      "z": [[round(float(v), 1) if v else 0 for v in row] for row in grid],
                      "share": r((grid > 0).mean(), 3)}
    js = "window.LAB_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n"
    (SITE / "data_lab.js").write_text(js)
    print(f"Wrote docs/data_lab.js ({len(js) / 1024:.0f} KB)")


if __name__ == "__main__":
    import sys
    if "--lab" not in sys.argv:
        main()
    export_lab()
