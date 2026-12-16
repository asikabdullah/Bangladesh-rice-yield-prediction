from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Phase5_Final_Merged_Primary_2015_2024.csv"
FIG_DIR = BASE_DIR / "figures"

WEATHER_COLS = [
    "chirps_rain_total_mm",
    "chirps_rain_anom_mm",
    "chirps_heavy20_days",
    "chirps_max1d_mm",
    "era_precip_total_mm",
    "era_runoff_total_mm",
    "era_evap_total_mm",
    "era_temp_mean_c",
    "era_temp_min_mean_c",
    "era_temp_max_mean_c",
    "era_temp_anom_c",
    "era_rh_mean_pct",
    "era_sm_0_28_mean",
]

st.set_page_config(
    page_title="Bangladesh Rice Yield Predictor (64 Districts)",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Bangladesh District Rice Yield Predictor & Climate Explorer (2015–2024)")
st.caption(
    "Predicting Aus, Aman & Boro rice yields across all 64 districts using CHIRPS & ERA5-Land weather "
    "(Leave-One-Year-Out Ridge RMSE: 0.225 t/ha) | Abdullah Al Jubair"
)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["yield_t_ha"] + WEATHER_COLS).copy()
    return df


@st.cache_resource
def train_ridge_model(df: pd.DataFrame):
    work = df.copy()
    dist_crop_mean = work.groupby(["district", "crop"])["yield_t_ha"].transform("mean")
    work["dist_crop_avg"] = dist_crop_mean

    X = pd.get_dummies(
        work[["dist_crop_avg", "year_start", "crop"] + WEATHER_COLS],
        columns=["crop"],
        drop_first=False,
    )
    y = work["yield_t_ha"].values

    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    pipe.fit(X, y)
    return pipe, list(X.columns)


df = load_data()
model, feature_cols = train_ridge_model(df)

tab1, tab2, tab3 = st.tabs(
    [
        "🌾 Live Yield Simulator (64 Districts)",
        "📊 64-District Historical Explorer",
        "🔬 Model Benchmarks & Findings",
    ]
)

# ========================= TAB 1: LIVE SIMULATOR =========================
with tab1:
    st.subheader("What-If Climate Scenario Rice Yield Predictor")
    c_sel1, c_sel2, c_sel3 = st.columns(3)
    districts = sorted(df["district"].unique())
    default_idx = districts.index("Bogura") if "Bogura" in districts else 0

    with c_sel1:
        sel_dist = st.selectbox("Select District (64 Districts):", districts, index=default_idx)
    with c_sel2:
        sel_crop = st.selectbox("Select Rice Season:", ["Boro", "Aman", "Aus"])
    with c_sel3:
        target_year = st.slider("Forecast Year:", min_value=2024, max_value=2027, value=2024)

    sub = df[(df["district"] == sel_dist) & (df["crop"] == sel_crop)].sort_values("year_start")
    if sub.empty:
        st.warning("No records found for this district and season.")
        st.stop()

    hist_avg_yield = float(sub["yield_t_ha"].mean())
    latest_area_ha = float(sub["area_ha"].iloc[-1])
    base_weather = sub[WEATHER_COLS].mean()

    st.markdown("#### Adjust Growing-Season Weather Scenario (Relative to District Normal)")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        delta_temp = st.slider("Temperature Anomaly (Δ °C)", -2.0, 2.5, 0.0, 0.1)
    with s2:
        rain_pct = st.slider("Total Rainfall (% of Normal)", 50, 160, 100, 5)
    with s3:
        delta_rh = st.slider("Relative Humidity (Δ %)", -10.0, 10.0, 0.0, 0.5)
    with s4:
        delta_sm = st.slider("Soil Moisture (Δ m³/m³)", -0.08, 0.08, 0.0, 0.01)

    # Build feature vector matching exact training columns
    row_dict = {col: 0.0 for col in feature_cols}
    row_dict["dist_crop_avg"] = hist_avg_yield
    row_dict["year_start"] = float(target_year)
    if f"crop_{sel_crop}" in row_dict:
        row_dict[f"crop_{sel_crop}"] = 1.0

    for col in WEATHER_COLS:
        row_dict[col] = float(base_weather[col])

    # Apply user climate perturbations
    row_dict["era_temp_mean_c"] += delta_temp
    row_dict["era_temp_min_mean_c"] += delta_temp
    row_dict["era_temp_max_mean_c"] += delta_temp
    row_dict["era_temp_anom_c"] += delta_temp
    row_dict["chirps_rain_total_mm"] *= rain_pct / 100.0
    row_dict["era_precip_total_mm"] *= rain_pct / 100.0
    row_dict["chirps_rain_anom_mm"] += base_weather["chirps_rain_total_mm"] * (rain_pct / 100.0 - 1.0)
    row_dict["era_rh_mean_pct"] = float(np.clip(row_dict["era_rh_mean_pct"] + delta_rh, 20.0, 99.0))
    row_dict["era_sm_0_28_mean"] = float(np.clip(row_dict["era_sm_0_28_mean"] + delta_sm, 0.05, 0.60))

    X_pred = pd.DataFrame([row_dict])[feature_cols]
    pred_yield = float(model.predict(X_pred)[0])
    diff_yield = pred_yield - hist_avg_yield
    est_prod_mt = pred_yield * latest_area_ha

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Yield", f"{pred_yield:.3f} t/ha", delta=f"{diff_yield:+.3f} t/ha vs 9-yr avg")
    m2.metric("District 9-Year Average", f"{hist_avg_yield:.3f} t/ha")
    m3.metric("Estimated Production", f"{est_prod_mt:,.0f} MT", delta=f"Area: {latest_area_ha:,.0f} ha")
    m4.metric("Scenario Mean Temp", f"{row_dict['era_temp_mean_c']:.1f} °C", delta=f"Rain: {row_dict['chirps_rain_total_mm']:.0f} mm")

    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Scatter(
            x=sub["year_start"],
            y=sub["yield_t_ha"],
            mode="lines+markers",
            name="Historical Yield (BRRI/BBS)",
            line=dict(color="#2e7d32", width=2.5),
        )
    )
    fig_hist.add_trace(
        go.Scatter(
            x=[target_year],
            y=[pred_yield],
            mode="markers+text",
            name="Predicted Scenario",
            marker=dict(color="#d32f2f", size=14, symbol="star"),
            text=[f"{pred_yield:.2f} t/ha"],
            textposition="top center",
        )
    )
    fig_hist.add_hline(y=hist_avg_yield, line_dash="dash", line_color="gray", annotation_text="9-Year Avg")
    fig_hist.update_layout(
        title=f"{sel_dist} ({sel_crop}) — Historical Yield & Scenario Forecast",
        xaxis_title="Crop Year Start",
        yaxis_title="Yield (t/ha)",
        height=380,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

# ========================= TAB 2: HISTORICAL EXPLORER =========================
with tab2:
    st.subheader("64-District Rice Yield & Climate Explorer (2015-16 to 2023-24)")
    f1, f2 = st.columns(2)
    with f1:
        exp_crop = st.selectbox("Crop Season:", ["Boro", "Aman", "Aus"], key="exp_crop")
    with f2:
        exp_yr = st.selectbox("Crop Year:", sorted(df["cropyr"].unique(), reverse=True), key="exp_yr")

    yr_df = df[(df["crop"] == exp_crop) & (df["cropyr"] == exp_yr)].sort_values("yield_t_ha", ascending=False)

    col_top, col_bot = st.columns(2)
    with col_top:
        fig_top = px.bar(
            yr_df.head(10),
            x="yield_t_ha",
            y="district",
            orientation="h",
            title=f"Top 10 Highest-Yielding Districts ({exp_crop}, {exp_yr})",
            labels={"yield_t_ha": "Yield (t/ha)", "district": "District"},
            color="yield_t_ha",
            color_continuous_scale="Greens",
        )
        fig_top.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False, height=380)
        st.plotly_chart(fig_top, use_container_width=True)

    with col_bot:
        fig_bot = px.bar(
            yr_df.tail(10),
            x="yield_t_ha",
            y="district",
            orientation="h",
            title=f"Bottom 10 Districts ({exp_crop}, {exp_yr})",
            labels={"yield_t_ha": "Yield (t/ha)", "district": "District"},
            color="yield_t_ha",
            color_continuous_scale="YlOrRd_r",
        )
        fig_bot.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False, height=380)
        st.plotly_chart(fig_bot, use_container_width=True)

    multi_dists = st.multiselect(
        "Compare District Yield Trends (2015–2024):",
        options=districts,
        default=[d for d in ["Bogura", "Dinajpur", "Munshiganj", "Jessore", "Sylhet"] if d in districts][:4],
    )
    if multi_dists:
        cmp_df = df[(df["crop"] == exp_crop) & (df["district"].isin(multi_dists))]
        fig_cmp = px.line(
            cmp_df,
            x="cropyr",
            y="yield_t_ha",
            color="district",
            markers=True,
            title=f"{exp_crop} Rice Yield Trajectory Across Selected Districts",
            labels={"cropyr": "Crop Year", "yield_t_ha": "Yield (t/ha)"},
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

# ========================= TAB 3: BENCHMARKS & FINDINGS =========================
with tab3:
    st.subheader("Leave-One-Year-Out Validation Results (Weather vs. Weather + MODIS NDVI)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Pooled RMSE (Ridge)", "0.225 t/ha", delta="-18% vs Baseline (0.273)")
    k2.metric("Aman Season R²", "0.87", delta="RMSE 0.176 t/ha")
    k3.metric("Boro Season R²", "0.74", delta="RMSE 0.219 t/ha")
    k4.metric("Aus Season R²", "0.68", delta="RMSE 0.269 t/ha")

    bench = pd.DataFrame(
        [
            {"Features": "Baseline (District Average)", "Model": "—", "Pooled RMSE (t/ha)": 0.273, "MAE (t/ha)": 0.209},
            {"Features": "Weather (13 variables)", "Model": "Ridge", "Pooled RMSE (t/ha)": 0.225, "MAE (t/ha)": 0.168},
            {"Features": "Weather + MODIS NDVI", "Model": "Ridge", "Pooled RMSE (t/ha)": 0.225, "MAE (t/ha)": 0.169},
            {"Features": "Weather + MODIS NDVI", "Model": "Random Forest", "Pooled RMSE (t/ha)": 0.234, "MAE (t/ha)": 0.174},
            {"Features": "Weather + MODIS NDVI", "Model": "XGBoost", "Pooled RMSE (t/ha)": 0.239, "MAE (t/ha)": 0.177},
        ]
    )
    st.dataframe(bench, use_container_width=True, hide_index=True)

    fig_cols = st.columns(2)
    figs = [
        ("rmse_weather_vs_ndvi.png", "Weather vs. Weather + MODIS NDVI RMSE"),
        ("pred_vs_actual.png", "Predicted vs. Actual Yield (Leave-One-Year-Out)"),
        ("feature_importance.png", "Permutation Feature Importance (Ridge)"),
        ("ndvi_vs_yield.png", "MODIS Cropland NDVI vs. District Rice Yield"),
    ]
    for i, (fname, cap) in enumerate(figs):
        fpath = FIG_DIR / fname
        if fpath.exists():
            with fig_cols[i % 2]:
                st.image(str(fpath), caption=cap, use_container_width=True)
