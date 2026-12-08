# Model report

Data: 24 stores, 208 weeks, fingerprint `7aae9d6656b92df7`.

## State trends (STL + HAC OLS + sup-F break test)

| state | annual_growth_pct | growth_ci_low | growth_ci_high | break_week | break_f | level_shift_pct | growth_ex_break_pct | p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AR | -3.08 | -3.16 | -3.00 |  | 5.60 |  | -3.08 | 0.0e+00 |
| CO | 9.27 | 8.62 | 9.92 | 2024-06-24 | 71.10 | 12.60 | 5.04 | 1.1e-186 |
| IA | 0.93 | 0.86 | 1.00 |  | 3.70 |  | 0.93 | 2.3e-135 |
| MO | 7.40 | 7.13 | 7.67 |  | 9.50 |  | 7.40 | 0.0e+00 |
| OK | 2.26 | 2.19 | 2.33 |  | 4.20 |  | 2.26 | 0.0e+00 |
| WI | 3.65 | 3.29 | 4.01 |  | 6.20 |  | 3.65 | 6.9e-91 |

![trends](trends.png)

## Anomalies (robust z > 6 after level, season and promotions): 3

| store_id | state | week | sales | robust_z |
| --- | --- | --- | --- | --- |
| 7 | MO | 2023-03-13 | 142105.2 | 12.1 |
| 15 | AR | 2024-09-23 | 10882.9 | -21.8 |
| 21 | IA | 2025-05-12 | 112653.2 | 11.4 |

## Backtest (4 rolling folds x 13 weeks)

| model | wape | mase | bias | seconds | coverage_80 |
| --- | --- | --- | --- | --- | --- |
| ensemble | 0.068 | 0.732 | -0.024 | 51.700 | 0.821 |
| neural_net | 0.070 | 0.754 | -0.029 | 19.500 |  |
| gradient_boosting | 0.071 | 0.766 | -0.020 | 30.400 | 0.825 |
| ets | 0.074 | 0.803 | -0.008 | 8.700 |  |
| seasonal_naive | 0.097 | 1.049 | -0.039 | 0.000 |  |

![backtest](backtest.png)

Champion: **ensemble**, version `20261208051103`.

## Forward forecast, store 17 (Colorado)

![forecast](forecast_store17.png)

## Feature drift, 2025 vs 2022-2024 (PSI)

| feature | psi | status |
| --- | --- | --- |
| roll_13 | 0.212 | watch |
| lag_1 | 0.098 | stable |
| yoy_ratio | 0.015 | stable |
| promo | 0.000 | stable |
