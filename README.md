# Marketing Mix Model & Budget Optimizer

Category: **Marketing analytics / econometrics**

> **All data in this repository is synthetic.** It is generated locally with a fixed random seed
> from known ground-truth parameters, for a fictional client. No real company, brand or customer
> data is used. The numbers below show how the method behaves on synthetic data; they are not
> claims about any real business.

## Client problem

**Velvetfern Skincare (fictional)** is a direct-to-consumer skincare brand. It spends about
**$76k per week** across five channels: Search ads, Social ads, TV, Email and Influencer. Each
channel's own dashboard reports its own "ROI", the numbers add up to more than total revenue, and
nobody can say:

* how much revenue each channel *really* drives once baseline demand, seasonality and promotions are taken out,
* which channels are saturated (the next dollar earns little) and which still have headroom,
* how to move the same budget between channels to earn more, and how sure we are of that.

## Solution

A small, dependency-light Python package (`mmm/`) with a CLI that:

1. **Generates synthetic data with a known answer.** It produces 156 weeks (3 years) of weekly spend and revenue from
   known parameters: geometric adstock decay, Hill saturation, baseline + linear trend + yearly
   seasonality + promo weeks + Gaussian noise. Because the true ROI is known, the model can be
   *checked* rather than just believed.
2. **Fits a marketing mix model.**
   * Media transform per channel: normalized geometric adstock, then a Hill curve on spend scaled by the mean.
   * Outer search over (decay, half-saturation K, slope) for 5 channels, so 15 non-linear parameters. It runs a grid-based
     coordinate descent (9 x 7 x 4 grid per channel, 3 sweeps), then a bounded Powell polish.
   * Inner regression: ridge with **non-negative media coefficients**, solved as bounded least
     squares (`scipy.optimize.lsq_linear`). Controls: intercept, trend, yearly Fourier terms, promo.
   * Ridge strength chosen by **expanding-window time-series cross-validation** (4 folds, no
     look-ahead), plus a final **26-week holdout** that the model never sees.
3. **Decomposes revenue** into baseline + per-channel contributions and computes **ROI** and
   **marginal ROI** (revenue from the next +1% of spend).
4. **Draws response curves** (weekly spend to weekly revenue) per channel.
5. **Optimizes the budget** with `scipy.optimize.minimize` (SLSQP, analytic gradient, 8
   multi-starts, greedy fallback). The total budget is held fixed (or set with `--budget`), with per-channel min/max
   (default 0.5x to 1.75x of current spend). It reports the predicted uplift two ways: steady state and a
   replay of the real 3-year history.
6. **Bootstrap confidence intervals.** A moving-block residual bootstrap (block = 8 weeks) gives 90%
   intervals for ROI and marginal ROI. By default it **re-runs the hyper-parameter search on every
   resample**, so adstock/saturation uncertainty is included.
7. **Exports** CSVs, a multi-sheet Excel report (`mmm_report.xlsx`), `metrics.json` and PNG charts.

## Architecture

```
                 +-----------------------+
  python -m mmm  |  cli.py (argparse)    |  generate | fit | optimize | demo | robustness
                 +-----------+-----------+
                             |
        +--------------------+---------------------+
        v                                          v
+---------------+   weekly CSV        +-------------------------------+
|  data.py      | ------------------> |  pipeline.py  (orchestration) |
|  synthetic    |   ground_truth.csv  +---------------+---------------+
|  generator    |                                     |
+-------+-------+                                     v
        |                    +------------------------------------------+
        |                    | model.py  MMM.fit                        |
        |                    |  outer: grid coord-descent + Powell      |
        +--> transforms.py <-|         over (decay, K, slope) x 5       |
             adstock, Hill   |  inner: ridge + NNLS (lsq_linear, bvls)  |
                             |  alpha: expanding-window TS-CV           |
                             |  eval : 26-week holdout (R2, MAPE)       |
                             +--------------------+---------------------+
                                                  v
                             +------------------------------------------+
                             | analysis.py                              |
                             |  decomposition, ROI, marginal ROI        |
                             |  response curves, SLSQP budget optimizer |
                             |  block bootstrap CIs, truth comparison   |
                             +--------------------+---------------------+
                                                  v
                     outputs/*.csv  outputs/mmm_report.xlsx  metrics.json  docs/*.png (plots.py)
```

## How to run

```bash
python3 -m pip install -r requirements.txt

# everything at once: data -> fit -> bootstrap -> optimizer -> CSV/Excel -> charts (about 70 s)
python3 -m mmm demo

# or step by step
python3 -m mmm generate --out data --seed 42
python3 -m mmm fit --data data/weekly_marketing.csv --truth data/ground_truth.csv \
                   --out outputs --charts docs --boot 200
python3 -m mmm optimize --data data/weekly_marketing.csv --params outputs/parameters.csv \
                        --budget 85000 --min-mult 0.5 --max-mult 2.0

# repeat the whole experiment on 5 other seeds (about 3 min)
python3 -m mmm robustness --seeds 1 2 3 4 5

# tests
python3 -m pytest -q
```

To use your own data, give `fit` a CSV with columns `date, revenue, promo, search_ads,
social_ads, tv, email, influencer` (weekly rows). `--truth` is optional and only exists for
synthetic validation. Add `--fast-boot` to bootstrap only the regression stage. It is faster, but
the intervals come out too narrow (see below).

## Measured results (actual demo run, seed 42, synthetic data)

Full log: `outputs/demo_log.txt`; metrics: `outputs/metrics.json`.

**Fit** (130 training weeks, 26-week holdout):

| metric | value |
|---|---|
| Train R² / MAPE | 0.956 / 1.69% |
| Time-series CV MAPE (4 expanding folds) | 1.79% |
| **Holdout R² / MAPE** | **0.912 / 2.09%** |
| Ridge alpha chosen by CV | 0 (no shrinkage helped on this data) |

**Recovered vs true ROI** (revenue per $1, whole 3-year period, 90% bootstrap CI with hyper-parameter refit):

| channel | recovered ROI | 90% CI | **true ROI** | recovered mROI | true mROI |
|---|---|---|---|---|---|
| Search ads | 1.40 | 1.21 – 1.67 | **1.53** | 1.41 | 1.42 |
| Social ads | 1.43 | 0.73 – 2.03 | **1.28** | 0.69 | 0.75 |
| TV | 1.16 | 1.00 – 1.42 | **1.16** | 0.55 | 0.50 |
| Email | 3.80 | 1.33 – 6.95 | **2.76** | 2.43 | 1.05 |
| Influencer | 0.74 | 0.57 – 1.01 | **0.85** | 0.40 | 0.48 |

All 5 true ROIs fall inside their 90% intervals. TV's adstock decay was recovered as 0.70 (true 0.70),
Social's as 0.41 (true 0.40). **Email is the weak spot:** it is small (4% of spend) and the
model overstates its marginal ROI by more than 2x. The wide interval flags this.

**Budget optimizer** (same $76k/week total, each channel between 0.5x and 1.75x of current):

| channel | current $/wk | optimized $/wk | change |
|---|---|---|---|
| Search ads | 20,000 | 30,766 | +54% |
| Social ads | 15,000 | 10,445 | -30% |
| TV | 30,000 | 23,034 | -23% |
| Email | 3,000 | 5,250 | +75% (at cap) |
| Influencer | 8,000 | 6,505 | -19% |

* Uplift predicted by the fitted model: **+$7,424/week (+6.6% of media-driven revenue)**; historical replay: +$1.16M over 3 years.
* **The same plan scored against the TRUE curves: +$5,400/week.** The best plan possible with
  perfect knowledge (the oracle) gives +$6,261/week, so the recommended plan captures **86% of the achievable gain**.
  The model's own forecast is about 37% too optimistic, mostly because of Email.

**Robustness over 5 other seeds** (`outputs/robustness/robustness.csv`): mean holdout R² 0.917,
mean holdout MAPE 1.79%, ROI 90%-CI coverage of the truth **92%** (23/25 channels). The recommended plan
captured on average $4,309 of the $6,261/week oracle gain (69%), and was positive on every seed. Email ROI
was underestimated on all 5 seeds (mean error -1.78), so small channels need experiments to confirm them.

Charts (in `docs/`):

| | |
|---|---|
| ![waterfall](docs/contribution_waterfall.png) | ![roi](docs/roi_recovered_vs_true.png) |
| ![curves](docs/response_curves.png) | ![budget](docs/budget_reallocation.png) |

![fit](docs/actual_vs_fitted.png)

## What is tested / not tested

`python3 -m pytest -q` runs **38 tests** in about 5 seconds:

* **Transforms:** adstock identity at decay 0, geometric impulse response, normalization (steady
  state and mass preservation), invalid input, Hill half-saturation point, bounds and monotonicity,
  analytic derivative vs finite differences.
* **Data:** reproducibility by seed, schema, non-negative spend, weekly dates, revenue equals the sum of
  the true components exactly, true ROI sanity.
* **Model:** metric functions, time-series splits never leak the future, the NNLS solver enforces
  non-negativity and recovers an exact linear model, holdout R² > 0.8 and MAPE < 4%, TV decay
  recovered within ±0.15, ROI recovered within 25% for the three largest channels, the decomposition
  adds up, and a **placebo test**: when revenue does not depend on media, media gets < 5% of revenue.
* **Optimizer:** budget and bounds respected, never worse than current, identical channels get equal
  shares, equal marginal returns at an interior optimum (KKT), infeasible bounds raise an error, more budget
  gives more revenue, and **the fitted model's plan improves revenue under the true curves**.
* **Bootstrap:** intervals bracket the point estimate; refitting hyper-parameters widens them.
* **CLI end to end:** generate, fit, optimize; all CSV/Excel/PNG/JSON outputs exist; Excel sheets present.

**Not tested / limitations (honest list):**

* Validated **only on synthetic data generated with the same model family it fits** (geometric
  adstock + Hill). Real data can break that assumption: lagged peaks (Weibull adstock), channel
  interactions, competitor activity, price changes and data quality problems are not modelled.
* No Bayesian priors and no lift-test calibration. Small, always-on channels (Email here) are
  weakly identified: across the 6 seeds run, Email ROI was off by roughly 25–90%.
* The optimizer uses the steady-state response and ignores flighting/timing effects. Its predicted
  uplift was about 37% too optimistic in the demo.
* The bootstrap holds the chosen ridge alpha fixed and resamples residuals only. It does not
  model structural uncertainty in the controls.
* Charts are checked by eye, not by image-comparison tests. Performance on longer or wider data
  (more channels, daily data) has not been benchmarked.

## Project layout

```
mmm/            transforms.py data.py model.py analysis.py pipeline.py plots.py metrics.py cli.py
tests/          38 pytest tests
data/           synthetic weekly data (seed 42) + ground truth + true contributions
outputs/        CSVs, mmm_report.xlsx, metrics.json, demo and robustness logs
docs/           PNG charts from the demo run
```
