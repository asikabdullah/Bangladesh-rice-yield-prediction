# Predicting District Rice Yield in Bangladesh from Weather and Satellite NDVI (2015–2024)

Can growing-season weather predict district rice yield in Bangladesh, and does adding satellite NDVI make the prediction better?

This project predicts Aus, Aman and Boro rice yield for all 64 districts over nine crop years (2015-16 to 2023-24) and tests each model on a year it has never seen.

## Key findings

- **Weather helps.** Adding growing-season weather cut prediction error by about 18% compared with using each district's average yield alone (RMSE 0.273 → 0.225 t/ha, Ridge regression).
- **District-level MODIS NDVI did not help.** Adding cropland NDVI to the weather models changed RMSE by 0.002 t/ha or less for every model and every season. NDVI does track yield weakly (within-district r = 0.17–0.33), but weather already carries that information.
- **Temperature mattered more than rainfall.** After each district's own average yield, mean and minimum temperature were the most useful predictors; NDVI ranked near zero.
- **Aman is the easiest season to predict, Aus the hardest.** Season-level R² was 0.87 for Aman, 0.74 for Boro and 0.68 for Aus.

## Data

| Source | What it gives | Resolution |
|---|---|---|
| BRRI district-wise area, production and yield (compiled from BBS Yearbooks), via the replication package below | Rice area, production and yield for Aus, Aman, Boro | 64 districts × 9 crop years |
| CHIRPS | Rainfall total, anomaly, heavy-rain days, max 1-day rain | Growing-season window |
| ERA5-Land | Temperature (mean, min, max, anomaly), humidity, runoff, evaporation, soil moisture | Growing-season window |
| MODIS Terra MOD13Q1 (`MODIS/061/MOD13Q1`) | 16-day NDVI, good and marginal quality pixels only | 250 m |
| ESA WorldCover v200 (2021), class 40 | Cropland mask for NDVI | 10 m |
| FAO GAUL 2015 level 2 | District boundaries, joined on `adm2_code` | 64 districts |

The yield and weather table (`data/Phase5_Final_Merged_Primary_2015_2024.csv`, 1,728 rows × 66 columns) comes from:

> Islam, M. M. (2026). *Replication Materials for "Growing-Season Climate Anomalies and Regional Rice Productivity in Bangladesh"* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/h94z4ftts2.1 — licensed CC BY 4.0.

**Season windows** (6 months, matching the weather windows in the source table): Aus = Mar–Aug, Aman = Jul–Dec, Boro = Dec–May.

## Method

1. **NDVI extraction (Google Earth Engine).** For each crop season and year (27 combinations), mean and peak NDVI were averaged over cropland pixels in each district.
2. **Merge.** NDVI joined to the yield and weather table on district code, crop and year. All 1,728 rows got NDVI; the only name differences were older GAUL spellings (Nawabganj, Comilla, Jessore, Maulvibazar).
3. **Leave-one-year-out validation.** Each model was trained on eight crop years and tested on the ninth, repeated for all nine years. Each district's average yield was recalculated from training years only, so the test year never leaks into the features.
4. **Three feature sets compared:**
   - *Baseline:* the district-season's average yield from training years
   - *Weather:* baseline + 13 weather variables + crop dummies + year trend
   - *Weather + NDVI:* the same plus `ndvi_mean` and `ndvi_max`
5. **Three models:** Ridge regression, Random Forest, XGBoost.

## Results

### All seasons pooled (leave-one-year-out, t/ha)

| Features | Model | RMSE | MAE |
|---|---|---|---|
| Baseline (district average) | — | 0.273 | 0.209 |
| Weather | Ridge | **0.225** | 0.168 |
| Weather + NDVI | Ridge | **0.225** | 0.169 |
| Weather | Random Forest | 0.235 | 0.175 |
| Weather + NDVI | Random Forest | 0.234 | 0.174 |
| Weather | XGBoost | 0.240 | 0.179 |
| Weather + NDVI | XGBoost | 0.239 | 0.177 |

Pooled R² is above 0.9 for every model, but most of that comes from Boro yields (about 4.1 t/ha on average) being much higher than Aus and Aman (about 2.4–2.5 t/ha). The season-level figures below are the fairer measure.

### RMSE by season (t/ha)

| Features | Model | Aman | Aus | Boro |
|---|---|---|---|---|
| Baseline | — | 0.225 | 0.328 | 0.253 |
| Weather | Ridge | 0.176 | 0.269 | 0.219 |
| Weather | Random Forest | 0.183 | 0.280 | 0.232 |
| Weather | XGBoost | 0.180 | 0.293 | 0.234 |
| Weather + NDVI | Ridge | 0.176 | 0.269 | 0.219 |
| Weather + NDVI | Random Forest | 0.182 | 0.279 | 0.231 |
| Weather + NDVI | XGBoost | 0.180 | 0.291 | 0.232 |

Best model with NDVI (Ridge), season-level fit: Aman R² 0.87, Boro R² 0.74, Aus R² 0.68.

![Weather vs Weather + NDVI RMSE](figures/rmse_weather_vs_ndvi.png)

![Predicted vs actual yield](figures/pred_vs_actual.png)

### Which variables mattered

Permutation importance (RMSE increase when a variable is shuffled, averaged over held-out years, Ridge with weather + NDVI):

| Variable | RMSE increase (t/ha) |
|---|---|
| District average yield | 1.015 |
| Mean temperature | 0.049 |
| Minimum temperature | 0.035 |
| Maximum temperature | 0.009 |
| Total rainfall (CHIRPS) | 0.007 |
| NDVI mean | 0.0004 |
| NDVI max | 0.0001 |

The three temperature variables move together, so their importance is shared between them; the result supports "temperature mattered", not a ranking among mean, minimum and maximum. This is a prediction model, not a causal estimate.

![Feature importance](figures/feature_importance.png)

### Error by held-out year (Ridge, weather + NDVI)

| Year | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|---|---|
| RMSE (t/ha) | 0.255 | 0.211 | 0.206 | 0.221 | 0.210 | 0.248 | 0.199 | 0.217 | 0.248 |

2015 and 2023 are the first and last years, so the model has to extrapolate the trend from one side only.

## Does NDVI carry any yield signal?

Yes, a weak one. Within each district (comparing a district's greener years with its own average), NDVI and yield move together:

| Season | Raw r (peak NDVI, yield) | Within-district r (peak NDVI) | Within-district r (mean NDVI) |
|---|---|---|---|
| Aman | 0.187 | 0.191 | 0.269 |
| Aus | 0.189 | 0.327 | 0.241 |
| Boro | 0.344 | 0.167 | 0.233 |

So NDVI is not pure noise, but the weather variables already capture what it adds to the prediction.

![NDVI vs yield](figures/ndvi_vs_yield.png)

## Why NDVI may not have helped

- **Not a rice mask.** WorldCover cropland includes jute and other kharif crops, so district NDVI is a noisy rice signal, especially for Aus and Aman.
- **Monsoon clouds.** Aus and Aman fall in the cloudiest months; the quality mask removes many observations.
- **District averaging.** One number per district at 250 m smooths out the local differences that drive yield.
- **The district average already explains most of the variation**, leaving little for any extra variable to add.

## Limitations

- Only nine crop years, so differences of a few thousandths of a t/ha between models are within year-to-year noise.
- Fixed calendar season windows; transplanting dates vary by district and year.
- BBS district statistics have their own reporting errors (see the `qa_*` columns in the data).

## Possible next steps

- Use a rice-specific map (e.g., a Sentinel-1 radar rice map) instead of the general cropland mask.
- Use Sentinel-2 or Sentinel-1 for finer detail and cloud-free radar observations in the monsoon.
- Use NDVI anomalies relative to each district's own average.
- Estimate causal weather effects with a fixed-effects panel regression.

## Repository structure

```
bangladesh-rice-yield-prediction/
├── Rice_Yield_Prediction_NDVI_Weather.ipynb   # full workflow, run in Google Colab
├── data/
│   └── Phase5_Final_Merged_Primary_2015_2024.csv   # yield + weather (CC BY 4.0, see Data)
├── figures/
│   ├── ndvi_vs_yield.png
│   ├── rmse_weather_vs_ndvi.png
│   ├── feature_importance.png
│   └── pred_vs_actual.png
├── requirements.txt
└── LICENSE
```

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com/).
2. You need a Google Earth Engine account and a Cloud project registered for Earth Engine. Replace the project ID in the `ee.Initialize(...)` line with yours.
3. Run the cells in order and upload `data/Phase5_Final_Merged_Primary_2015_2024.csv` when asked.
4. NDVI extraction sends 27 requests and takes a few minutes. The result is cached to `ndvi_by_district_season.csv`.

## Tools

Python, Google Earth Engine, pandas, scikit-learn, XGBoost, matplotlib, Google Colab.

## Author

**Abdullah Al Jubair** — M.S. in Plant Pathology, Sher-e-Bangla Agricultural University
GitHub: [asikabdullah](https://github.com/asikabdullah) · ORCID: [0009-0001-8443-2104](https://orcid.org/0009-0001-8443-2104)

## License

Code: MIT (see `LICENSE`). The yield and weather data in `data/Phase5_Final_Merged_Primary_2015_2024.csv` are by Islam (2026), CC BY 4.0.
