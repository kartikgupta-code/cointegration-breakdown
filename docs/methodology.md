# Methodology

This document specifies every estimator, rule and test used in the study. Code references point to the `pairs` package.

## 1. Data

| Item | Specification |
|---|---|
| Source | Yahoo Finance adjusted daily closes via `yfinance` (`pairs/data.py`) |
| Sample | 3 Jan 2007 – 19 Oct 2026, 4,980 trading days |
| Universe | 80 US large caps, 16 per sector: consumer staples, energy, financials, utilities, technology (`pairs/universe.py`) |
| Benchmark | SPY |
| Pairs | All within-sector combinations: 5 × C(16, 2) = 600 |
| Cleaning | Tickers with < 98% coverage dropped (none); gaps of ≤ 5 days forward-filled |

Constituents are drawn from companies listed at the end of the sample, so the universe is subject to survivorship bias (Section 9).

## 2. Spread and z-score (`pairs/spread.py`)

For a pair with log prices $y_t$ and $x_t$, the hedge regression over a trailing window of $L = 252$ trading days ending at $t$ is

$$y_s = \alpha_t + \beta_t x_s + \varepsilon_s, \qquad s = t-L+1, \dots, t,$$

estimated by OLS. The spread and z-score are

$$s_t = y_t - \alpha_t - \beta_t x_t, \qquad z_t = \frac{s_t}{\hat\sigma_{\varepsilon,t}},$$

where $\hat\sigma_{\varepsilon,t}$ is the in-window residual standard deviation (in-window residuals have mean zero by construction). All quantities at $t$ use data up to and including $t$ only.

**Half-life.** From the AR(1) regression $\Delta s_t = a + b\, s_{t-1} + u_t$,

$$t_{1/2} = -\frac{\ln 2}{\ln(1 + b)}, \qquad b \in (-1, 0),$$

and $t_{1/2} = \infty$ for $b \ge 0$.

**Kalman filter (comparison only).** $(\alpha_t, \beta_t)$ follow a random walk with state covariance $\frac{\delta}{1-\delta} I$, $\delta = 10^{-5}$; the observation equation is $y_t = \alpha_t + \beta_t x_t + \eta_t$.

## 3. Cointegration tests (`pairs/cointegration.py`)

**Engle-Granger.** Step 1 is the OLS regression above. Step 2 is an ADF regression without constant on the residuals with $p = 1$ lag:

$$\Delta \hat\varepsilon_t = \gamma\, \hat\varepsilon_{t-1} + \phi_1 \Delta\hat\varepsilon_{t-1} + e_t.$$

The test statistic is the t-ratio of $\gamma$; p-values use the MacKinnon (1994) response surfaces for two variables with a constant; critical values follow MacKinnon (2010). H₀: no cointegration.

**Rolling implementation.** Tests are re-estimated every 5 trading days on trailing 252-day and 126-day windows. All windows for a pair are solved simultaneously with batched normal equations. The implementation reproduces `statsmodels.tsa.stattools.coint(..., maxlag=1, autolag=None)` to $10^{-8}$ relative tolerance (`tests/test_cointegration.py`).

**Cointegration regimes.** A regime starts at the first weekly rejection at 5% and ends after more than 4 consecutive non-rejections.

## 4. Trading rules and accounting (`pairs/backtest.py`)

| Rule | Value |
|---|---|
| Entry | $\lvert z_t\rvert$ crosses 2 from below (and $\lvert z_t\rvert < 4$); short the spread if $z_t > 0$, long if $z_t < 0$ |
| Execution | Signal at close $t$, fill at close $t+1$ |
| Hedge | $(\alpha, \beta, \hat\sigma_\varepsilon)$ frozen at the signal date; subsequent $z$ uses the frozen hedge |
| Convergence exit | $z$ returns to 0 |
| Stop-loss | $\lvert z\rvert \ge 4$ against the position |
| Time stop | 126 trading days |
| Sizing | \$1 gross: $\frac{1}{1+\lvert\beta\rvert}$ in $y$, $\frac{\lvert\beta\rvert}{1+\lvert\beta\rvert}$ in $x$, fixed share counts |
| Transaction cost | 5 bps per side on traded notional |
| Borrow cost | 1% per year on the short leg, accrued daily |
| Re-entry | A pair can re-enter only after its previous trade has closed |

A **divergence event** is any entry signal. It is a **breakdown** if it exits by stop-loss or time stop, and **converged** otherwise.

**Portfolio.** Capital is divided into 20 equal slots. Signals are processed in date order (ties: largest $\lvert z\rvert$ first) and skipped if all slots are occupied. Daily portfolio return is the sum of open trades' daily P&L divided by 20. Idle capital earns zero.

## 5. Strategies

| | Entry universe |
|---|---|
| A · Unscreened | every divergence |
| B · Screened | trailing 252-day Engle-Granger p ≤ 0.05 at the signal date |
| C · Unscreened + filter | A, excluding signals with predicted P(breakdown) above the cutoff |
| D · Screened + filter | B, excluding signals with predicted P(breakdown) above the cutoff |

## 6. Breakdown features and model (`pairs/breakdown.py`)

Features are measured on the signal date from trailing data only:

| Feature | Definition |
|---|---|
| `pval`, `pval_short` | Engle-Granger p-value, 252-day and 126-day windows |
| `half_life`, `half_life_short` | AR(1) half-life, 252-day and 126-day windows (capped at 500) |
| `beta_drift` | $\lvert \beta^{(126)} - \beta^{(252)} \rvert$ |
| `corr_long` | 252-day correlation of daily log returns |
| `corr_drop` | 252-day minus 63-day return correlation |
| `vol_ratio` | 21-day / 252-day standard deviation of daily spread changes |
| `jump` | Maximum absolute daily spread change over 5 days, in 252-day σ units |
| `z_speed` | $z_t - z_{t-10}$ |
| `frac_coint` | Share of the past 504 days with 252-day p ≤ 0.05 |
| `mkt_vol` | 21-day annualized SPY volatility |
| `abs_z` | $\lvert z_t\rvert$ at the signal date |

**Model.** Logistic regression of the breakdown indicator on the 13 features. Preprocessing is fitted on the training sample: half-lives are log-transformed, features are winsorized at the 1st/99th percentiles and standardized. Training sample: all divergence events of strategy A with signal dates in 2008–2016 and complete features (9,318 events). The **cutoff** is the median in-sample predicted probability (0.630).

**Evaluation.** Univariate and model AUC (Mann-Whitney form) are reported separately for 2008–2016 and 2017–2026.

**Walk-forward (`walk_forward_models`, notebook 06).** For each year $Y \in \{2012, \dots, 2026\}$ the model and cutoff are refitted on all events with exit date before 1 January $Y$ (an expanding window from 2008). Purging on the exit date ensures that no training label depends on prices from year $Y$ onward; the single split above trains on events *signalled* by December 2016, of which 266 (1.1%) resolve in 2017. Entries in year $Y$ are filtered with year $Y$'s model only.

## 7. Performance metrics (`pairs/metrics.py`)

Sharpe ratio $= \sqrt{252}\,\bar r / \hat\sigma_r$ on daily portfolio returns with a zero risk-free rate. CAGR is computed from the compounded equity curve. Max drawdown is the largest decline from a running peak. Trade-level t-statistics use the cross-sectional standard error and ignore overlap between trades, so they are optimistic.

## 8. Robustness tests (`pairs/robustness.py`)

**Parameter surface.** Entry $\in \{1.5, 1.75, \dots, 3.0\}$ × stop $\in \{3.0, 3.5, \dots, 6.0\}$, keeping only combinations with stop − entry ≥ 1 (43 settings). In- and out-of-sample Sharpe for strategies A and C.

**Sign-randomization test.** For the trades a strategy's portfolio actually held in 2017–2026, decompose daily P&L into a direction-dependent component $g_{i,t}$ and costs $c_t$. For $k = 1, \dots, 1000$, draw $\omega_{i}^{(k)} \in \{-1, +1\}$ uniformly and compute the Sharpe of $\sum_i \omega_i^{(k)} g_{i,t} + c_t$. The p-value is the share of draws with Sharpe at least equal to the realized one. Timing, sizing and costs are fixed, so the test isolates the direction decision.

**Block bootstrap.** 1,000 paths of length $T$ formed by concatenating random 21-day blocks of the strategy's daily returns.

**Cointegration terrain.** $-\log_{10} p$ of the 252-day Engle-Granger test for every pair, sampled every 20 trading days, displayed only where $p \le 0.05$.

**Random-walk null.** 100 pairs of independent Gaussian random walks with daily volatility equal to the median stock's, run through identical rules.

## 9. Limitations

- **Survivorship bias.** Delisted firms are absent; breakdown rates are likely understated.
- **Fixed design.** Walk-forward refitting re-estimates weights and cutoffs, but the feature set and trading thresholds were chosen once, with the full sample visible during development.
- **Multiple testing.** Four strategies were tested in the randomization test; p = 0.023 does not clear a Bonferroni threshold of 0.0125. Twenty specifications were evaluated in total (all reported in notebook 03).
- **Execution.** Daily closes only; costs are a flat 5 bps per side and 1% borrow, which understates costs for hard-to-borrow names.
- **Capacity.** The 20-slot portfolio holds roughly one in ten candidate trades, so portfolio statistics are noisier than trade-level statistics.

## References

- Engle, R. F., and Granger, C. W. J. (1987). Co-integration and error correction: representation, estimation, and testing. *Econometrica* 55(2), 251–276.
- MacKinnon, J. G. (1994). Approximate asymptotic distribution functions for unit-root and cointegration tests. *Journal of Business & Economic Statistics* 12(2), 167–176.
- MacKinnon, J. G. (2010). Critical values for cointegration tests. Queen's Economics Department Working Paper No. 1227.
- Gatev, E., Goetzmann, W. N., and Rouwenhorst, K. G. (2006). Pairs trading: performance of a relative-value arbitrage rule. *Review of Financial Studies* 19(3), 797–827.
- Do, B., and Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal* 66(4), 83–95.
- Khandani, A. E., and Lo, A. W. (2011). What happened to the quants in August 2007? Evidence from factors and transactions data. *Journal of Financial Markets* 14(1), 1–46.
- Vidyamurthy, G. (2004). *Pairs Trading: Quantitative Methods and Analysis*. Wiley.
