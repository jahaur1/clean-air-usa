## The problem and who it serves

Accurate daily site-level PM2.5 concentration forecasts help air quality agencies issue timely health advisories, public health officials protect sensitive populations (children, older adults, and people with respiratory or cardiovascular conditions), and state or local environmental regulators plan episode interventions. Overestimating PM2.5 triggers unnecessary public alerts and compliance disruptions, while underestimating it—especially during wildfire smoke plumes or winter stagnation events—leaves vulnerable communities unwarned against hazardous fine-particulate exposure. Across three 3-month chronological forward-validation windows (`W1–W3`), my final pipeline lowers equal-window MAE from `3.6042` µg/m³ (monthly mean baseline) and `3.1533` µg/m³ (site-month median baseline) to `2.4194` µg/m³, and on the 9-month `Apr–Dec 2024` holdout matching the test horizon it lowers MAE from `4.1173` and `3.3895` µg/m³ to `2.6571` µg/m³, reaching **`2.444126`** µg/m³ on the public leaderboard.

## Data and validation

The pipeline uses strictly the shipped competition dataset: 199,231 training rows (`2023-01-01` to `2025-03-31`) and 66,699 test rows (`2025-04-01` to `2025-12-31`) covering 250 U.S. monitoring sites across 9 Census divisions, with 100% site overlap between train and test, zero missing cells, and zero duplicate `(site, date)` rows. Each record includes 8 daily meteorological variables (`temp_c`, `temp_max_c`, `temp_min_c`, `rh_pct`, `wind_ms`, `precip_mm`, `pressure_kpa`, `ghi_kwh_m2`) and rounded station coordinates (`lat_r`, `lon_r`).

Exploratory analysis revealed three structural properties that shaped the pipeline:
1. **Heavy-tailed, right-skewed target with negative sensor readings**: `pm25` has mean `7.65` µg/m³, median `6.3` µg/m³, 95th percentile `17.0` µg/m³, and maximum `372.1` µg/m³ (skewness `8.89`), alongside `760` negative observations (`0.38%`, minimum `−4.3` µg/m³) from instrument zero-drift. This motivated L1 (`regression_l1` / `reg:absoluteerror`) training objectives rather than squared error and avoiding hard-clipping raw target history.
2. **Irregular station reporting cadence**: `1,680` training intervals (`0.84%`, max gap `58` days) and `521` test intervals (`0.78%`, max gap `45` days) span more than 1 day, requiring an explicit inter-observation `gap` channel in sequence models and rolling-window lookups (`±3` and `±7` days) for prior-year PM2.5 matching.
3. **Long-horizon recursive drift vs. 3-month validation blind spots**: Because `test.csv` spans **9 consecutive months** (`April–December 2025`, including the June wildfire-smoke peak) without observed PM2.5 updates, evaluating only on 3-month windows understates multi-month recursive drift in `pm_roll*` features and teacher-forced sequence models, while `year_trend` extrapolates `2025` winter training data onto `2025` summer test rows.

Local validation therefore pairs the three expanding-origin 3-month windows (`W1`: Jul–Sep 2024, `W2`: Oct–Dec 2024, `W3`: Jan–Mar 2025) with a full **9-month `AprDec` holdout** (`fit <= 2024-03-31`, `score 2024-04-01..2024-12-31`) that mirrors the exact seasonal span and rollout length of `test.csv`. To prevent leakage, no external data or opaque IDs are used; all recursive `pm25` features append only the model's own prior predictions day by day; and prior-year climatology (`pm_ly`, `pm_ly_win7`, `site_doy_win15_med`) and expanding site/month medians strictly restrict lookups to past observations (`>= 358` days earlier for DOY features).

Iterative development improved both local validation suites alongside public leaderboard submissions, progressing from **`2.508661`** (`W1–W3` `2.4724`, `AprDec` `2.7281`) to **`2.465157`** (`W1–W3` `2.4312`, `AprDec` `2.6876`) and **`2.444126`** (`W1–W3` `2.4194`, `AprDec` `2.6571`).

## Method

The final pipeline blends five complementary models trained under L1 loss (`clip(0, None)` applied to final output):
- **Recursive spatial LightGBM (35%) & Recursive spatial XGBoost (35%)**: Both train on the same drift-hardened recursive feature set (`year_trend` and multi-month `pm_roll7/30/60/90` removed, `fillna` bug fixed so weather/anomaly `NaN`s remain native). Features combine daily meteorology, physical interactions (`temp_range`, `dewpoint_proxy`, `wind_precip`, `dry_windy`), cyclic calendar encodings, multi-scale weather memory (`lag1`, `roll3`, `roll7`, `roll14`, `precip_3d_sum`, `*_vs_r7`), regime variables (`dry_run`, `temp_delta1`, `pressure_delta1`, `temp_anom`, `wind_anom`), same-day spatial meteorology (Census `division` means/anomalies, `5-NN` and `15-NN` means, `10-NN` inverse-distance-weighted means), prior-year smoothed DOY climatology (`pm_ly`, `pm_ly_win7`, `site_doy_win15_med`, `knn5/15_pm_ly_win15`), causal site/site-month medians, and pruned recursive history (`pm_lag1`, `pm_expanding`, `pm_roll30_std`, `site_month_past_mean`). LightGBM uses `650` trees (`num_leaves=93`, `lr=0.0759`); XGBoost uses `reg:absoluteerror` (`700` trees, `max_depth=7`, `lr=0.04`, `min_child_weight=80`).
- **Direct non-recursive spatial LightGBM (10%) & Direct spatial XGBoost (10%)**: Trained on the identical weather, spatial, and prior-year DOY features **without** recursive `pm25` lags, providing zero rollout drift over the 9-month forecast horizon.
- **Non-recursive `SiteWeatherTCN` (10%)**: A 5-block dilated causal 1D residual network (`channels=16`, `dilations=[1, 2, 4, 8, 16]` covering the full `60`-day context, `dropout=0.1`, `epochs=60`, AdamW `lr=1e-3`, `weight_decay=3e-4`) consuming 15 daily sequence channels (8 site weather variables, 6 division weather means, and `gap`) plus static `doy_sin/cos`, `lat_r/lon_r`, and a 4-dim `site` embedding. Removing the recursive `pm25` channel eliminated sequence rollout drift (`W1–W3` improved from `2.9045` to `2.6751`; `AprDec` improved from `3.1200` to `2.9036`).

Evaluated across all four forward splits, each structural change produced consistent gains:

| Local model / stage (MAE in µg/m³) | W1 (Jul–Sep 2024) | W2 (Oct–Dec 2024) | W3 (Jan–Mar 2025) | W1–W3 mean | Apr–Dec 2024 (9 mo) | Public LB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monthly mean baseline | 3.7825 | 3.5935 | 3.4367 | 3.6042 | 4.1173 | — |
| Site-month median baseline | 3.3587 | 3.0616 | 3.0395 | 3.1533 | 3.3895 | — |
| Initial `2.508661` blend (`0.90` LGBM + `0.10` PM-TCN) | 2.8060 | 2.3530 | **2.2581** | 2.4724 | 2.7281 | 2.508661 |
| v2 Spatial + drift-fixed LGBM + TCN (`70/20/10`) | 2.7346 | **2.3024** | 2.2567 | 2.4312 | 2.6876 | 2.465157 |
| **Final v4 ensemble (`35` XGB + `35` LGB + `20` Direct + `10` SW-TCN)** | **2.6899** | 2.3040 | 2.2644 | **2.4194** | **2.6571** | **2.444126** |

Component breakdown of the final v4 pipeline on `W1–W3 mean` / `AprDec`: `xgb_recursive` (`2.4988` / `2.6459`), `lgbm_recursive` (`2.4543` / `2.6943`), `xgb_direct` (`2.4708` / `2.8329`), `lgbm_direct` (`2.4721` / `2.8377`), and `site_weather_tcn` (`2.6751` / `2.9036`).

Additions that failed to generalise were discarded: re-running Optuna on `W1` alone overfit tree depth/count and degraded `AprDec` (`2.7055 -> 2.7780` for LightGBM; `2.6460 -> 2.6585` for `depth=9` XGBoost); CatBoost (`MAE` loss) underperformed on 250-site categoricals (`W1–W3` `2.6493`, `AprDec` `2.9412`) and hurt blends; high-PM (`>= 15`) sample weighting and upper-tail blending worsened W2/W3 forward MAE; and a 64-hidden LSTM underperformed TCN blends.

## Error analysis and limitations

Residual diagnostics on the final ensemble across `W1–W3` (66,667 rows, MAE `2.4204`) and `AprDec` (66,904 rows, MAE `2.6571`) show heavy-tailed episode errors:
- **Extreme-event concentration and high-PM negative bias**: Days with `pm25 >= 15` µg/m³ represent `6.11%` of `W1–W3` rows (`5.47%` in `AprDec`) yet generate `28.57%` (`22.00%` in `AprDec`) of total absolute error; the worst `5%` of rows account for `28.07%` (`W1–W3`) and `25.45%` (`AprDec`) of total absolute error, with extreme spikes reaching `368.75` µg/m³ (`W1–W3`) and `369.01` µg/m³ (`AprDec`). Across concentration regimes on `W1–W3`, low values (`< 5` µg/m³) have slight overprediction (MAE `1.330`, bias `+0.956`), whereas higher regimes exhibit sharp underprediction: `5–10` (MAE `1.644`, bias `−0.584`), `10–15` (MAE `3.657`, bias `−3.404`), `15–25` (MAE `8.314`, bias `−8.224`), and `>= 25` (MAE `26.109`, bias `−26.092`).
- **Meteorological and seasonal failure modes**: Dry days remain harder than wet days (`2.647` vs `2.290` MAE on `W1–W3`; `2.863` vs `2.552` on `AprDec`), and low-wind stagnation quartiles (`<= 3.04` m/s: `2.549` and `2.599` MAE) exceed windy days (`> 4.37` m/s: `2.221` MAE). On `AprDec 2024`, June exhibits the largest monthly error (`4.148` MAE, bias `+2.870`), driven by `pm_ly` echoing June 2023 wildfire smoke into a cleaner June 2024, whereas July shows negative bias (`3.407` MAE, bias `−0.369`) from unmodeled local smoke plumes.

Deploying these site-level point forecasts carries clear operational risks. For **safety**, severe underprediction during `>= 25` µg/m³ smoke or stagnation spikes (mean bias `−25` to `−26` µg/m³) risks failing to trigger timely public health advisories. For **fairness**, the 250 monitors are unevenly distributed across the 9 Census divisions and use rounded coordinates (`lat_r`, `lon_r`), leaving unmonitored rural, tribal, or urban microclimate areas unrepresented. For **over-trust**, treating multi-month recursive point estimates as metered truth—without prediction intervals or live assimilation of real lagged PM2.5 readings—can accumulate prior-year echoes and multi-month drift in operational use.

## Reproducibility

The repository contains the self-contained pipeline (`code/v4_pipeline.py`), frozen recipe (`code/frozen_recipe.json`), submission runner (`code/reproduce_submission.py`), validation & residual script (`code/validate_windows.py`), and pinned dependencies (`code/requirements.txt`).

The verified environment uses Python `3.11.16`, NumPy `1.26.4`, Pandas `2.1.4`, scikit-learn `1.5.2`, LightGBM `4.7.0`, XGBoost `3.2.0`, and PyTorch `2.11.0+cu128`. Place the unchanged competition CSVs at `data/train.csv`, `data/test.csv`, and `data/sample_submission.csv`, and run from the repository root:

```bash
python -m pip install -r code/requirements.txt
python code/reproduce_submission.py --train data/train.csv --test data/test.csv --sample data/sample_submission.csv --out run/submission.csv
```

This regenerates the exact `2.444126` submission byte-for-byte (`66,699` rows, `sha256` prefix `af9942cfb3d2ffc3`, `min=0.0039`, `median=6.2752`, `mean=6.5388`, `max=36.3058`) while verifying all IDs, finiteness, and non-negativity.

AI-use declaration: AI-assisted. I designed the overall modelling approach, validation scheme, and feature engineering, and directed all experiments. AI tools assisted with code implementation, experiment execution, residual analysis, and drafting this report.
