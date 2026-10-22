# Cointegration Breakdown in Pairs Trading

[![CI](https://github.com/kartikgupta-code/cointegration-breakdown/actions/workflows/ci.yml/badge.svg)](https://github.com/kartikgupta-code/cointegration-breakdown/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Pairs trading assumes that the spread between two related stocks is mean-reverting. This project measures how often that assumption holds across **600 within-sector US equity pairs from 2007 to 2026**, and tests whether **cointegration breakdowns can be predicted out-of-sample** before they cause losses.

![Outcome of divergence events: real pairs vs random-walk null](results/figures/02_convergence_vs_random.png)

## Key results

| | |
|---|---|
| Cointegration prevalence | 7.5% of pairs reject "no cointegration" at 5% in a typical week, against 5% under the null. Median regime length: **3 weeks**. |
| Convergence after a 2σ divergence | **39.2%** for real pairs (2017–2026) vs **39.5%** for independent random walks under identical rules. |
| KO/PEP | Not cointegrated over 2007–2026 (Engle-Granger p = 0.96) despite 0.70 return correlation. |
| Breakdown prediction | Logistic model on 12 point-in-time features plus the entry z-score: AUC **0.604** in-sample, **0.597** out-of-sample. Flags 82% of the 100 worst out-of-sample trades (base rate 51%). |
| Backtest, out-of-sample (2017–2026), net of costs | Unscreened: Sharpe **−0.46**. Cointegration-screened: **−0.21**. Unscreened + breakdown filter: **+0.38** (1.9% CAGR, −11% max drawdown). SPY: 0.87. |
| Walk-forward | Refitting the model every January on resolved events only: AUC above 0.5 in **all 15 years** (2012–2026), filtered Sharpe **+0.27** out-of-sample (unfiltered −0.46). |
| Robustness | The filtered strategy beats 97.7% of 1,000 sign-randomized runs (p = 0.023) and is profitable out-of-sample in 79% of 43 entry/stop settings, versus 44% unfiltered. |

The filter turns a losing strategy into a modestly profitable, market-neutral one out-of-sample, and the effect survives annual walk-forward refitting. It is small, it does not appear in 2008–2016, and it does not survive a Bonferroni correction across the four strategies tested; see [Limitations](#limitations).

**Contents:** [Research design](#research-design) · [Results](#results) · [Walk-forward validation](#walk-forward-validation) · [Limitations](#limitations) · [Testing](#testing) · [Reproducing](#reproducing)

## Research design

1. **Universe.** 80 large caps across five sectors; pairs formed only within a sector (600 pairs).
2. **Spread.** Rolling 252-day OLS hedge ratio on log prices; z-score from in-window residual volatility. All estimates are point-in-time.
3. **Cointegration.** Engle-Granger test on rolling 252- and 126-day windows, recomputed weekly for every pair (~1.1 million tests). A batched implementation reproduces `statsmodels` to 10⁻¹² at about 20× the speed ([benchmark](scripts/benchmark_cointegration.py)).
4. **Events.** Every crossing of |z| = 2 is a divergence event. With the hedge frozen at entry, it is classified as *converged* (z → 0), *stopped out* (|z| = 4) or *timed out* (126 days). The last two are breakdowns.
5. **Prediction.** 12 features (cointegration statistics, half-lives, hedge-ratio drift, correlation change, spread volatility, divergence speed, market volatility), plus the entry z-score, combined in a logistic regression fitted on 2008–2016 only.
6. **Backtest.** t+1 execution, 5 bps per side, 1% annual borrow on the short leg, 20 equal capital slots. Four specifications are compared against SPY.
7. **Robustness.** Parameter surfaces, a sign-randomization test, a block bootstrap, and a full report of all 20 specifications tried.
8. **Walk-forward.** The model is refitted every January from 2012 on an expanding window, purged so that every training label is resolved before the year it is used in.

Full specification with formulas: [docs/methodology.md](docs/methodology.md).

## Results

### Cointegration is intermittent, even for KO/PEP

![Rolling Engle-Granger p-value and half-life for KO/PEP](results/figures/01_ko_pep_rolling_tests.png)

The trailing-year test rejects in 7.3% of weeks. Half-lives inside each window are short (median 19 days), while the full-sample half-life is 759 days: the spread reverts locally around a level that drifts. Across all 600 pairs the pattern is the same: only 0.6% of cointegration regimes last a year.

![Cointegration terrain across 600 pairs](results/figures/05_cointegration_terrain.png)

### Breakdowns are partly predictable

![Univariate AUC of breakdown features](results/figures/02_signal_auc.png)

Single features are weak (best AUC 0.56) but stable across periods. Combined, the strongest predictors are a long half-life (odds ratio 1.57 per σ), a wide gap at entry and a fast divergence. The model catches gradual breakdowns (85% of slow ones flagged) far better than news-driven shocks (45% of those stopped out within 10 days).

### Backtest

![Out-of-sample equity curves vs SPY](results/figures/03_equity_test_vs_spy.png)

| 2017–2026, net of costs | Growth of $1 | CAGR | Sharpe | Max drawdown | Corr. with SPY |
|---|---:|---:|---:|---:|---:|
| A · Unscreened | 0.80 | −2.2% | −0.46 | −23% | 0.01 |
| B · Cointegration-screened | 0.91 | −1.0% | −0.21 | −17% | 0.24 |
| **C · Unscreened + breakdown filter** | **1.20** | **+1.9%** | **+0.38** | **−11%** | 0.28 |
| D · Screened + breakdown filter | 1.00 | −0.0% | +0.02 | −12% | 0.26 |
| SPY buy-and-hold | 3.99 | +15.2% | 0.87 | −34% | 1.00 |

At the trade level, filtered trades average +0.30% each (t = 3.4) against −0.11% unfiltered, and the filter improves the mean trade return in 9 of 10 out-of-sample years. The edge is cost-sensitive: Sharpe 0.26 at 10 bps per side, 0.03 at 20 bps.

### Robustness

![Sign-randomization test](results/figures/05_coin_flip.png)

![Out-of-sample Sharpe surfaces](results/figures/05_sharpe_surface_oos.png)

Across all 20 specifications evaluated during development, in-sample and out-of-sample Sharpe ratios are uncorrelated (ρ = −0.03): the unfiltered strategy's default setting scores +0.37 in-sample and −0.46 out-of-sample. Block-bootstrapped final values for the filtered strategy range from $0.91 to $1.54 (5th–95th percentile).

### Walk-forward validation

![Breakdown model AUC by year, walk-forward vs single split](results/figures/06_walk_forward_auc.png)

The single split is replaced by 15 annual refits, each trained only on events that **exited** before 1 January of the year it trades. The model ranks breakdowns above convergences in every year, and its largest weights keep the same sign throughout (half-life, entry gap and divergence speed raise breakdown risk; a recent rise in spread volatility lowers it).

| Net of costs | 2012–2016 | 2017–2026 | 2012–2026 | Max drawdown 2017–2026 |
|---|---:|---:|---:|---:|
| A · Unscreened | +0.22 | −0.46 | −0.26 | −23% |
| C · Single-split filter | −0.53* | +0.38 | +0.12 | −11% |
| **C · Walk-forward filter** | **−0.06** | **+0.27** | **+0.18** | **−7%** |

Sharpe ratios. *In-sample for the single-split model. The walk-forward portfolio beats 96.6% of sign-randomized runs over 2012–2026 (p = 0.034) and 94.2% over 2017–2026 (p = 0.058). See [notebook 06](notebooks/06_walk_forward.ipynb).

### Case studies

![NVDA/HPQ breakdown, May 2023](results/figures/04_case4_nvda_hpq.png)

Four breakdowns are examined against contemporaneous news: State Street (January 2009), the OPEC+ price war (March 2020), the post-invasion gas re-rating (March 2022) and Nvidia's data-center guidance (May 2023). Two had passed the cointegration test days before breaking down. The model flagged the gradual NVDA/HPQ divergence and missed the two commodity shocks. See [notebook 04](notebooks/04_case_studies.ipynb).

## Limitations

- **Survivorship bias.** Only companies listed today are included; failed and acquired firms are missing, so breakdown rates are likely understated.
- **Fixed design choices.** The walk-forward refits the model's weights and cutoff, but the feature set and trading thresholds were chosen once during development, with the full sample available.
- **Multiple testing.** p = 0.023 does not clear a Bonferroni threshold of 0.0125 across four strategies.
- **In-sample weakness.** The filter does not improve the in-sample portfolio (Sharpe 0.02 vs 0.37), mainly because high-risk divergences converged strongly in 2009.
- **Execution.** Daily closes and flat costs; hard-to-borrow names would cost more.

## Testing

`make test` runs 35 unit tests on simulated data with known properties. They check that:

- **features are point-in-time**: every feature on day *t* is unchanged when data after *t* is deleted;
- **the backtest never uses future prices**: trades closed before day *t* are identical when prices after *t* are shocked;
- the batched Engle-Granger test matches `statsmodels` window by window;
- daily trade P&L sums to gross return minus costs, and fills happen the day after the signal;
- hedge ratio and half-life estimators recover their true values on a simulated cointegrated pair;
- the breakdown model recovers a planted signal, and walk-forward refits train only on resolved events.

CI runs lint and tests on Python 3.12 and 3.14 for every push.

## Repository structure

```
├── pairs/                 Library
│   ├── data.py            Download, cache and clean prices
│   ├── universe.py        Stock universe and within-sector pairs
│   ├── spread.py          Hedge ratio, spread, z-score, half-life, Kalman filter
│   ├── cointegration.py   ADF / Engle-Granger tests, batched rolling implementation
│   ├── breakdown.py       Point-in-time features, regimes, BreakdownModel, walk-forward
│   ├── backtest.py        Event-driven backtest and slot-based portfolio
│   ├── metrics.py         Sharpe, drawdown, trade statistics
│   ├── robustness.py      Parameter grid, sign-randomization test, block bootstrap
│   └── plots.py           Figures
├── notebooks/
│   ├── 01_ko_pep.ipynb           Single-pair analysis
│   ├── 02_cross_section.ipynb    600-pair study, event log, breakdown model
│   ├── 03_backtest.ipynb         Portfolio backtest, sensitivity, specification search
│   ├── 04_case_studies.ipynb     Four breakdowns and the news behind them
│   ├── 05_robustness.ipynb       Surfaces, randomization test, bootstrap, terrain
│   └── 06_walk_forward.ipynb     Annual refits, coefficient stability, walk-forward backtest
├── tests/                 Unit tests, including look-ahead checks
├── results/               Figures and tables produced by the notebooks
├── docs/
│   ├── methodology.md     Full specification
│   └── index.html         Interactive results page
└── scripts/
    ├── benchmark_cointegration.py   Batched vs statsmodels Engle-Granger: speed and agreement
    └── export_site_data.py          Data for the results page
```

## Reproducing

Requires Python 3.12+.

```bash
make install     # virtual environment with pinned dependencies
make test        # 35 unit tests, ~1 s
make reproduce   # downloads prices on first run, executes notebooks 01-06 (~6 min)
```

Prices are cached in `data/raw/` on first download and the sample end date is pinned (19 October 2026), so repeated runs on the same snapshot are deterministic. Yahoo back-adjusts history when dividends are paid, so a fresh download can differ slightly from the snapshot used here. The interactive results page is `docs/index.html`; open it in a browser after `make reproduce`.

## Acknowledgements

Parts of the implementation and visualizations were developed with AI coding assistance (Anthropic's Claude).

## License

MIT. Research code for educational purposes; not investment advice.
