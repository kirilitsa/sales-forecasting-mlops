# Sales forecasting MLOps

[![ci](https://github.com/kirilitsa/sales-forecasting-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/kirilitsa/sales-forecasting-mlops/actions/workflows/ci.yml)

An end-to-end forecasting system for weekly store sales, from trend analysis to a served model, built the way a production ML service should be: backtested, versioned, tested, containerized and released through CI/CD.

It covers four areas:
- **Trend analysis** with statsmodels: STL decomposition, HAC-robust growth rates, a sup-F structural break test and robust anomaly detection.
- **Five forecasting models**: a seasonal naive baseline, Holt-Winters (statsmodels), gradient boosting with conformal prediction intervals (scikit-learn), a neural network (TensorFlow/Keras) and an ensemble, all compared on rolling-origin backtests.
- **Production pieces**: a file-based model registry with champion promotion, a FastAPI service and a multi-stage Docker image.
- **Software lifecycle**: linting, tests on two Python versions, smoke training and an image build on every push, plus tag-driven releases that publish the package, the trained model and the image.

The data is synthetic: 24 stores in 6 states over 4 years, with known trends, a planted level shift and planted anomalies. That means every finding below can be checked against the truth.

## Results

### Trends

| State | Growth per year | 95% CI (HAC) | Structural break | Level shift | Growth net of break |
| --- | --- | --- | --- | --- | --- |
| MO | +7.40% | 7.13 to 7.67 | none (F 9.5) | | +7.40% |
| CO | +9.27% | 8.62 to 9.92 | **2024-06-24** (F 71.1) | **+12.6%** | **+5.04%** |
| WI | +3.65% | 3.29 to 4.01 | none (F 6.2) | | +3.65% |
| OK | +2.26% | 2.19 to 2.33 | none (F 4.2) | | +2.26% |
| IA | +0.93% | 0.86 to 1.00 | none (F 3.7) | | +0.93% |
| AR | −3.08% | −3.16 to −3.00 | none (F 5.6) | | −3.08% |

The generator planted a 12% Colorado level shift on 2024-07-01 on top of 5% underlying growth. The break test finds it one week early, and splitting the trend from the jump recovers both: +12.6% and +5.04%. A naive trend line would have reported Colorado growing 9.3% a year. The anomaly detector flags exactly the 3 planted data-entry spikes out of 4,992 store-weeks, with no false positives.

![State trends](reports/trends.png)

### Forecast accuracy

Four rolling origins, each forecasting 13 weeks ahead, so every season of the final year is tested:

| Model | WAPE | MASE | Bias | 80% interval coverage |
| --- | --- | --- | --- | --- |
| **Ensemble (champion)** | **6.78%** | **0.73** | −2.4% | 82.1% |
| Neural net (TensorFlow) | 6.99% | 0.75 | −2.9% | |
| Gradient boosting (scikit-learn) | 7.11% | 0.77 | −2.0% | 82.5% |
| Holt-Winters (statsmodels) | 7.44% | 0.80 | −0.8% | |
| Seasonal naive baseline | 9.74% | 1.05 | −3.9% | |

The champion cuts forecast error by 30% against last year's same week. Its 80% intervals contain 82% of actual outcomes. In the first backtest, before conformal calibration, the raw quantile intervals covered only 66%, because recursive forecasting compounds error the quantile models never saw.

![Backtest](reports/backtest.png)
![Forecast](reports/forecast_store17.png)

Full output: [`reports/model_report.md`](reports/model_report.md).

## How it works

```
data.py        synthetic weekly sales with trend, breaks, seasonality, holidays, promos, anomalies
trends.py      STL + HAC OLS growth + sup-F break test + robust anomaly scores (statsmodels)
features.py    leakage-safe lags, rolling means, Fourier seasonality, calendar and promo flags
models.py      seasonal naive · Holt-Winters · HistGradientBoosting + CQR · Keras MLP · ensemble
backtest.py    rolling-origin evaluation: WAPE, MASE, bias, interval coverage
registry.py    versioned models with metadata; promote only if the new model beats the champion
drift.py       population stability index between training and recent feature distributions
train.py       the pipeline: trends → backtest → champion → register → report
serve.py       FastAPI: /health, /model, /forecast with input validation
```

The details that matter:
- **No leakage.** Every feature for week *t* uses only weeks before *t*, and a test proves it: changing a week's sales leaves every feature for that week and the weeks before it unchanged.
- **Global models, recursive forecasts.** One model learns from all stores. Each forecast week is fed back as history for the next, for every store in one pass.
- **Conformalized quantile regression.** The last 13 weeks are held out, forecast recursively exactly as in production, and the intervals are widened by the observed misses. That is what brings coverage from 66% to the nominal 80%.
- **The ensemble** is the geometric mean of the tree model and the network. They err differently, so averaging beats both.
- **Structural break test.** Every candidate week is scanned for a shift in level and slope, and the largest Chow F is compared to the Andrews (1993) 5% critical value. That avoids the false positives you would get from testing each week as if it were the only one.

## The software lifecycle

| Stage | What runs | Where |
| --- | --- | --- |
| Commit | ruff lint and format checks | `.pre-commit-config.yaml` |
| Pull request / push | lint → tests on Python 3.11 and 3.12 → smoke training (report uploaded as an artifact) → Docker build | `.github/workflows/ci.yml` |
| Release (`git tag v0.2.0`) | check the tag matches the package version → tests → build wheel and sdist → full training → GitHub Release with package, model and report → push the image to GHCR (`:0.2.0`, `:latest`) | `.github/workflows/release.yml` |
| Deploy | multi-stage image: build wheel → train champion → slim non-root runtime with a health check | `Dockerfile` |

The model registry is the guardrail between training and serving. A retrained model only becomes champion if its backtest WAPE beats the current one, and each version records its data fingerprint, git commit and library versions.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,tf]"      # drop ,tf to skip TensorFlow (the neural net and ensemble are then skipped)
pytest                          # 10 tests
salescast-train                 # about 2 minutes; writes reports/ and models/
salescast-serve                 # http://localhost:8000/docs
curl -X POST localhost:8000/forecast -H 'content-type: application/json' -d '{"store_ids":[17],"horizon":13}'
```

Or with Docker: `docker build -t salescast . && docker run -p 8000:8000 salescast`.
