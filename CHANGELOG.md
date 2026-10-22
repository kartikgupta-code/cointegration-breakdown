# Changelog

## 1.1.0 (22 October 2026)

- Walk-forward validation (notebook 06): the breakdown model is refitted every January
  from 2012 on events resolved before that date. Out-of-sample AUC stays above 0.5 in all
  15 years; strategy C keeps a positive 2017–2026 Sharpe (+0.27, single split +0.38).
- Look-ahead tests: features and backtest trades are checked to be unchanged when future
  data is removed or shocked. Added tests for the breakdown model, walk-forward purging
  and performance metrics (22 → 35 tests).
- Vectorized MacKinnon p-values; the batched Engle-Granger test is now about 20× faster than a
  `statsmodels` loop, with identical p-values. Added `scripts/benchmark_cointegration.py`
  and corrected the earlier speed claim.
- Corrected the p-value citation: MacKinnon (1994) response surfaces.

## 1.0.0 (21 October 2026)

- 600-pair cross-sectional study, breakdown model, portfolio backtest, robustness tests,
  case studies, methodology document and interactive results page.
