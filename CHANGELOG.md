# Changelog

All notable changes to this project are documented here. Versions follow [Semantic Versioning](https://semver.org).

## [0.1.0] - 2026-12-08
### Added
- Synthetic weekly sales generator with state trends, a Colorado level shift, tire seasonality, holidays, promotions and planted anomalies.
- Trend analysis: STL decomposition, HAC-robust growth rates, sup-F structural break test, robust anomaly detection.
- Models: seasonal naive, Holt-Winters (statsmodels), HistGradientBoosting with conformalized quantile intervals (scikit-learn), Keras MLP (TensorFlow) and an ensemble.
- Rolling-origin backtesting with WAPE, MASE, bias and interval coverage.
- File-based model registry with champion promotion, data fingerprints and library versions.
- FastAPI serving, multi-stage Docker image, CI (lint, tests on 3.11 and 3.12, smoke training, image build) and tag-driven releases.
