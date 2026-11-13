"""
Rain Prediction Interactive Application — Australia
Powered by XGBoost, Streamlit, and Plotly
"""

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Rain Predictor — Australia",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS STYLING
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --rain-blue: #1a6fe0;
    --rain-dark: #0d1b2a;
    --rain-mid: #1b2d45;
    --rain-light: #e8f1fb;
    --sun-yellow: #f5c842;
    --danger-red: #e8455a;
    --success-green: #22c55e;
    --text-primary: #f0f4ff;
    --text-secondary: #8fa8cc;
    --card-bg: rgba(27, 45, 69, 0.85);
    --border: rgba(100, 150, 220, 0.2);
}

.stApp {
    background: linear-gradient(135deg, #0d1b2a 0%, #0f2340 50%, #0a1628 100%);
    font-family: 'DM Sans', sans-serif;
}

.main-header {
    text-align: center;
    padding: 2rem 0 1rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.main-header h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    color: var(--text-primary);
    letter-spacing: -1px;
    margin: 0;
}
.main-header p {
    color: var(--text-secondary);
    font-size: 1rem;
    margin-top: 0.4rem;
}

.metric-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    backdrop-filter: blur(10px);
}

.proba-display {
    font-family: 'Space Mono', monospace;
    font-size: 3.5rem;
    font-weight: 700;
    text-align: center;
    padding: 1rem 0;
}

.result-badge {
    display: inline-block;
    padding: 0.5rem 1.5rem;
    border-radius: 50px;
    font-weight: 600;
    font-size: 1.1rem;
    letter-spacing: 0.5px;
}
.result-rain {
    background: rgba(26, 111, 224, 0.25);
    color: #74b3ff;
    border: 1px solid rgba(26, 111, 224, 0.5);
}
.result-sun {
    background: rgba(245, 200, 66, 0.2);
    color: #f5c842;
    border: 1px solid rgba(245, 200, 66, 0.4);
}

.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 1rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
}

section[data-testid="stSidebar"] {
    background: var(--rain-mid) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stNumberInput label {
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
}

.stSlider > div > div > div > div {
    background: var(--rain-blue) !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: transparent;
    border-bottom: 1px solid var(--border);
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-secondary);
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 1px;
    padding: 0.75rem 1.5rem;
    border-radius: 0;
}
.stTabs [aria-selected="true"] {
    color: var(--text-primary) !important;
    border-bottom: 2px solid var(--rain-blue) !important;
    background: transparent !important;
}

[data-testid="stMetric"] {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
}
[data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace;
    color: var(--text-primary) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-secondary) !important;
}

.info-box {
    background: rgba(26, 111, 224, 0.1);
    border: 1px solid rgba(26, 111, 224, 0.3);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #a8c8ff;
    font-size: 0.9rem;
    margin: 0.5rem 0;
}
.warn-box {
    background: rgba(245, 200, 66, 0.1);
    border: 1px solid rgba(245, 200, 66, 0.3);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #f5d980;
    font-size: 0.9rem;
    margin: 0.5rem 0;
}

p, li, span { color: var(--text-primary); }
label { color: var(--text-secondary) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MODEL LOADING WITH ROBUST PATH RESOLUTION
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    candidates = [
        Path("models"),
        Path(__file__).parent.parent / "models" if "__file__" in globals() else Path("models"),
        Path("."),
    ]
    for p in candidates:
        model_file = p / "weather_model.pkl"
        scaler_file = p / "scaler.pkl"
        medians_file = p / "medians.csv"
        if model_file.exists() and scaler_file.exists() and medians_file.exists():
            try:
                model = joblib.load(model_file)
                scaler = joblib.load(scaler_file)
                medians = pd.read_csv(medians_file, index_col=0).squeeze()
                return model, scaler, medians, True
            except Exception:
                pass
    return None, None, None, False

model, scaler, medians, model_loaded = load_model()


# ─────────────────────────────────────────────
# CONSTANTS & FEATURE ENCODINGS
# ─────────────────────────────────────────────
WIND_DIRS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
             'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
WIND_TO_ANGLE = {d: i * (360 / 16) for i, d in enumerate(WIND_DIRS)}

LOCATIONS = [
    'Adelaide', 'Albany', 'Albury', 'AliceSprings', 'BadgerysCreek',
    'Ballarat', 'Bendigo', 'Brisbane', 'Cairns', 'Canberra',
    'Cobar', 'CoffsHarbour', 'Dartmoor', 'Darwin', 'GoldCoast',
    'Hobart', 'Katherine', 'Launceston', 'Melbourne', 'MelbourneAirport',
    'Mildura', 'Moree', 'MountGambier', 'MountGinini', 'Newcastle',
    'Nhil', 'NorahHead', 'NorfolkIsland', 'Nuriootpa', 'PearceRAAF',
    'Penrith', 'Perth', 'PerthAirport', 'Portland', 'Richmond',
    'Sale', 'SalmonGums', 'Sydney', 'SydneyAirport', 'Townsville',
    'Tuggeranong', 'Uluru', 'WaggaWagga', 'Walpole', 'Watsonia',
    'Williamtown', 'Witchcliffe', 'Wollongong', 'Woomera'
]

SEASONS = {'Summer': 0, 'Autumn': 1, 'Winter': 2, 'Spring': 3}


def get_season(month: int) -> str:
    if month in [12, 1, 2]:
        return 'Summer'
    elif month in [3, 4, 5]:
        return 'Autumn'
    elif month in [6, 7, 8]:
        return 'Winter'
    return 'Spring'


def encode_wind(direction: str):
    angle = WIND_TO_ANGLE.get(direction, 0)
    return np.sin(np.radians(angle)), np.cos(np.radians(angle))


def build_feature_vector(params: dict) -> pd.DataFrame:
    """Builds model input feature DataFrame matching preprocessing pipeline."""
    month = params['month']
    season = get_season(month)

    wind_gust_sin, wind_gust_cos = encode_wind(params['wind_gust_dir'])
    wind_9am_sin, wind_9am_cos = encode_wind(params['wind_dir_9am'])
    wind_3pm_sin, wind_3pm_cos = encode_wind(params['wind_dir_3pm'])

    features = {
        'MinTemp': params['min_temp'],
        'MaxTemp': params['max_temp'],
        'Rainfall': params['rainfall'],
        'Evaporation': params['evaporation'],
        'Sunshine': params['sunshine'],
        'WindGustSpeed': params['wind_gust_speed'],
        'WindSpeed9am': params['wind_speed_9am'],
        'WindSpeed3pm': params['wind_speed_3pm'],
        'Humidity9am': params['humidity_9am'],
        'Humidity3pm': params['humidity_3pm'],
        'Pressure9am': params['pressure_9am'],
        'Pressure3pm': params['pressure_3pm'],
        'Cloud9am': params['cloud_9am'],
        'Cloud3pm': params['cloud_3pm'],
        'Temp9am': params['temp_9am'],
        'Temp3pm': params['temp_3pm'],
        'RainToday_bin': 1 if params['rain_today'] == 'Yes' else 0,
        'Year': params['year'],
        'Month': month,
        'Day': params['day'],
        'DayOfWeek': params['day_of_week'],
        'WeekOfYear': params['week_of_year'],
        'TempRange': params['max_temp'] - params['min_temp'],
        'TempDiff_9am_3pm': params['temp_3pm'] - params['temp_9am'],
        'HumidityDiff': params['humidity_9am'] - params['humidity_3pm'],
        'PressureDiff': params['pressure_9am'] - params['pressure_3pm'],
        'WindSpeedDiff': params['wind_speed_3pm'] - params['wind_speed_9am'],
        'AvgTemp': (params['temp_9am'] + params['temp_3pm']) / 2,
        'AvgHumidity': (params['humidity_9am'] + params['humidity_3pm']) / 2,
        'AvgPressure': (params['pressure_9am'] + params['pressure_3pm']) / 2,
        'AvgWindSpeed': (params['wind_speed_9am'] + params['wind_speed_3pm']) / 2,
        'Location_encoded': LOCATIONS.index(params['location']) if params['location'] in LOCATIONS else 0,
        'Season_encoded': SEASONS.get(season, 0),
        'WindGustDir_sin': wind_gust_sin,
        'WindGustDir_cos': wind_gust_cos,
        'WindDir9am_sin': wind_9am_sin,
        'WindDir9am_cos': wind_9am_cos,
        'WindDir3pm_sin': wind_3pm_sin,
        'WindDir3pm_cos': wind_3pm_cos,
    }

    if medians is not None:
        ordered = {col: features.get(col, medians.get(col, 0)) for col in medians.index}
        return pd.DataFrame([ordered])
    return pd.DataFrame([features])


def predict(params: dict) -> float:
    """Returns predicted probability of rain tomorrow."""
    if not model_loaded:
        return float(np.random.uniform(0.15, 0.85))
    X = build_feature_vector(params)
    proba = model.predict_proba(X)[0][1]
    return float(proba)


# ─────────────────────────────────────────────
# MAIN STREAMLIT APPLICATION
# ─────────────────────────────────────────────
def main():

    st.markdown("""
    <div class="main-header">
        <h1>RAIN PREDICTOR</h1>
        <p>Machine Learning Meteorological Forecasting · Australian Bureau of Meteorology · XGBoost</p>
    </div>
    """, unsafe_allow_html=True)

    if not model_loaded:
        st.markdown("""
        <div class="warn-box">
        ⚠️ <strong>Demonstration Mode</strong> — Pretrained models (<code>weather_model.pkl</code>, 
        <code>scaler.pkl</code>, <code>medians.csv</code>) were not found in <code>models/</code>.
        Simulated probabilities are being displayed.
        </div>
        """, unsafe_allow_html=True)


    # ─────────────────────────────────────────────
    # SIDEBAR CONTROLS
    # ─────────────────────────────────────────────
    with st.sidebar:
        st.markdown('<p class="section-title">📍 Location & Date</p>', unsafe_allow_html=True)
        location = st.selectbox("Location", LOCATIONS, index=LOCATIONS.index('Sydney'))
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            day = st.number_input("Day", 1, 31, 15)
        with col_d2:
            month = st.number_input("Month", 1, 12, 6)
        with col_d3:
            year = st.number_input("Year", 2008, 2026, 2024)

        timestamp = pd.Timestamp(year=year, month=month, day=day)
        day_of_week = timestamp.dayofweek
        week_of_year = timestamp.isocalendar()[1]

        st.markdown('<p class="section-title" style="margin-top:1.5rem;">🌡️ Temperatures (°C)</p>', unsafe_allow_html=True)
        min_temp = st.slider("Min Temperature", -10.0, 35.0, 12.0, 0.5)
        max_temp = st.slider("Max Temperature", -5.0, 50.0, 23.0, 0.5)
        temp_9am = st.slider("Temperature at 9 AM", -10.0, 40.0, 15.0, 0.5)
        temp_3pm = st.slider("Temperature at 3 PM", -5.0, 45.0, 21.0, 0.5)

        st.markdown('<p class="section-title" style="margin-top:1.5rem;">💧 Precipitation & Moisture</p>', unsafe_allow_html=True)
        rainfall = st.slider("Rainfall Today (mm)", 0.0, 200.0, 0.0, 0.5)
        rain_today = st.radio("Did it rain today?", ['No', 'Yes'], horizontal=True)
        humidity_9am = st.slider("Humidity 9 AM (%)", 0, 100, 70)
        humidity_3pm = st.slider("Humidity 3 PM (%)", 0, 100, 55)
        evaporation = st.slider("Evaporation (mm)", 0.0, 30.0, 5.0, 0.5)

        st.markdown('<p class="section-title" style="margin-top:1.5rem;">🌬️ Wind Dynamics</p>', unsafe_allow_html=True)
        wind_gust_speed = st.slider("Max Wind Gust (km/h)", 0, 150, 35)
        wind_speed_9am = st.slider("Wind Speed 9 AM (km/h)", 0, 100, 15)
        wind_speed_3pm = st.slider("Wind Speed 3 PM (km/h)", 0, 100, 20)
        wind_gust_dir = st.selectbox("Gust Direction", WIND_DIRS, index=8)
        wind_dir_9am = st.selectbox("Wind Direction 9 AM", WIND_DIRS, index=8)
        wind_dir_3pm = st.selectbox("Wind Direction 3 PM", WIND_DIRS, index=6)

        st.markdown('<p class="section-title" style="margin-top:1.5rem;">🌤️ Atmosphere & Sky</p>', unsafe_allow_html=True)
        pressure_9am = st.slider("Pressure 9 AM (hPa)", 980.0, 1040.0, 1015.0, 0.5)
        pressure_3pm = st.slider("Pressure 3 PM (hPa)", 980.0, 1040.0, 1012.0, 0.5)
        cloud_9am = st.slider("Cloud Cover 9 AM (oktas)", 0, 8, 4)
        cloud_3pm = st.slider("Cloud Cover 3 PM (oktas)", 0, 8, 5)
        sunshine = st.slider("Sunshine Duration (h)", 0.0, 14.0, 6.0, 0.5)


    # ─────────────────────────────────────────────
    # BASELINE EVALUATION
    # ─────────────────────────────────────────────
    base_params = dict(
        location=location, year=year, month=month, day=day,
        day_of_week=day_of_week, week_of_year=week_of_year,
        min_temp=min_temp, max_temp=max_temp, temp_9am=temp_9am, temp_3pm=temp_3pm,
        rainfall=rainfall, rain_today=rain_today,
        humidity_9am=humidity_9am, humidity_3pm=humidity_3pm,
        evaporation=evaporation, sunshine=sunshine,
        wind_gust_speed=wind_gust_speed, wind_speed_9am=wind_speed_9am,
        wind_speed_3pm=wind_speed_3pm, wind_gust_dir=wind_gust_dir,
        wind_dir_9am=wind_dir_9am, wind_dir_3pm=wind_dir_3pm,
        pressure_9am=pressure_9am, pressure_3pm=pressure_3pm,
        cloud_9am=cloud_9am, cloud_3pm=cloud_3pm,
    )

    base_proba = predict(base_params)


    # ─────────────────────────────────────────────
    # PRIMARY DASHBOARD TABS
    # ─────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📊  PREDICTION",
        "🔁  WHAT-IF SCENARIOS",
        "📈  SENSITIVITY ANALYSIS"
    ])


    # ══════════════════════════════════════════════
    # TAB 1 — PREDICTION
    # ══════════════════════════════════════════════
    with tab1:
        col_gauge, col_details = st.columns([1, 1.8], gap="large")

        with col_gauge:
            st.markdown('<p class="section-title">Rain Probability Tomorrow</p>', unsafe_allow_html=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=base_proba * 100,
                number={'suffix': "%", 'font': {'size': 48, 'color': '#f0f4ff', 'family': 'Space Mono'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#8fa8cc', 'tickfont': {'color': '#8fa8cc', 'size': 11}},
                    'bar': {'color': '#1a6fe0' if base_proba > 0.5 else '#f5c842', 'thickness': 0.3},
                    'bgcolor': 'rgba(27,45,69,0.5)',
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 30], 'color': 'rgba(245,200,66,0.15)'},
                        {'range': [30, 60], 'color': 'rgba(100,150,220,0.1)'},
                        {'range': [60, 100], 'color': 'rgba(26,111,224,0.2)'},
                    ],
                    'threshold': {
                        'line': {'color': '#e8455a', 'width': 3},
                        'thickness': 0.85,
                        'value': 50
                    }
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=280,
                margin=dict(l=20, r=20, t=20, b=10)
            )
            st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})

            if base_proba >= 0.5:
                verdict = "🌧️ RAIN LIKELY"
                badge_class = "result-rain"
            else:
                verdict = "☀️ NO RAIN"
                badge_class = "result-sun"

            st.markdown(f"""
            <div style="text-align:center; margin-top:-0.5rem;">
                <span class="result-badge {badge_class}">{verdict}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            confidence = abs(base_proba - 0.5) * 2 * 100
            conf_label = "Very High" if confidence > 70 else ("High" if confidence > 40 else ("Moderate" if confidence > 20 else "Low"))
            st.metric("Model Confidence", f"{confidence:.0f}%", help=conf_label)
            st.caption(f"Confidence Level: **{conf_label}**")

        with col_details:
            st.markdown('<p class="section-title">Key Meteorological Drivers</p>', unsafe_allow_html=True)

            season = get_season(month)
            season_emoji = {'Summer': '☀️', 'Autumn': '🍂', 'Winter': '❄️', 'Spring': '🌸'}

            data_summary = {
                "Variable": [
                    "📍 Location", "📅 Season", "🌡️ Min / Max Temp",
                    "💧 Humidity (3 PM)", "🌧️ Rain Today", "💨 Peak Wind Gust",
                    "🔵 Pressure (9 AM → 3 PM)", "☁️ Cloud Cover (3 PM)", "☀️ Sunshine"
                ],
                "Value": [
                    f"{location}",
                    f"{season_emoji.get(season,'')} {season}",
                    f"{min_temp}°C / {max_temp}°C",
                    f"{humidity_3pm}%",
                    rain_today,
                    f"{wind_gust_speed} km/h ({wind_gust_dir})",
                    f"{pressure_9am} → {pressure_3pm} hPa",
                    f"{cloud_3pm}/8 oktas",
                    f"{sunshine} h"
                ],
                "Impact": [
                    "Baseline", "Moderate", "Moderate",
                    "⚠️ High" if humidity_3pm > 70 else "Low",
                    "⚠️ High" if rain_today == 'Yes' else "Low",
                    "⚠️ High" if wind_gust_speed > 60 else "Moderate",
                    "⚠️ High" if abs(pressure_9am - pressure_3pm) > 2 else "Low",
                    "Moderate",
                    "Moderate"
                ]
            }
            df_summary = pd.DataFrame(data_summary)

            for _, row in df_summary.iterrows():
                color = "#e8455a" if "⚠️" in str(row["Impact"]) else "#8fa8cc"
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between; align-items:center;
                            padding: 0.55rem 0.8rem; border-bottom: 1px solid rgba(100,150,220,0.1);
                            font-size:0.9rem;">
                    <span style="color:#c8d8f0">{row['Variable']}</span>
                    <span style="color:#f0f4ff; font-weight:500">{row['Value']}</span>
                    <span style="color:{color}; font-size:0.8rem">{row['Impact']}</span>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown('<p class="section-title">Engineered Atmospheric Features</p>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Diurnal Temp Range", f"{max_temp - min_temp:.1f}°C")
            with c2:
                st.metric("Barometric Pressure Drop", f"{pressure_9am - pressure_3pm:.1f} hPa",
                          delta=f"{'⬆ Rising' if pressure_9am < pressure_3pm else '⬇ Falling'}")
            with c3:
                st.metric("Relative Humidity Shift", f"{humidity_9am - humidity_3pm:+.0f}%")


    # ══════════════════════════════════════════════
    # TAB 2 — WHAT-IF SCENARIOS
    # ══════════════════════════════════════════════
    with tab2:
        st.markdown('<p class="section-title">Hypothetical Scenario Exploration</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        Explore how precipitation likelihood responds when perturbing specific atmospheric variables
        while keeping all other conditions constant.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        with st.expander("🌡️ Scenario 1 — Max Temperature Response", expanded=True):
            col_s1, col_chart1 = st.columns([1, 2])
            with col_s1:
                st.markdown("**Varying maximum daily temperature** across plausible ranges.")
                temp_range_vals = np.arange(-5, 50.1, 2.5)

            with col_chart1:
                probas_temp = []
                for t in temp_range_vals:
                    p = base_params.copy()
                    p['max_temp'] = t
                    p['temp_3pm'] = t - 3
                    probas_temp.append(predict(p) * 100)

                fig_temp = go.Figure()
                fig_temp.add_trace(go.Scatter(
                    x=temp_range_vals, y=probas_temp,
                    mode='lines+markers',
                    line=dict(color='#e8455a', width=2.5),
                    marker=dict(size=6, color='#e8455a'),
                    fill='tozeroy', fillcolor='rgba(232,69,90,0.1)',
                    name='Rain Probability'
                ))
                fig_temp.add_hline(y=50, line_dash="dash", line_color="#f5c842",
                                   annotation_text="50% Threshold", annotation_font_color="#f5c842")
                fig_temp.add_vline(x=max_temp, line_dash="dot", line_color="#74b3ff",
                                   annotation_text=f"Current: {max_temp}°C",
                                   annotation_font_color="#74b3ff")
                fig_temp.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                    xaxis=dict(title='Max Temperature (°C)', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)'),
                    yaxis=dict(title='P(Rain) %', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)', range=[0, 100]),
                    showlegend=False, height=280, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(fig_temp, use_container_width=True, config={'displayModeBar': False})

        with st.expander("💧 Scenario 2 — 3 PM Humidity Response", expanded=True):
            col_s2, col_chart2 = st.columns([1, 2])
            with col_s2:
                st.markdown("**Varying afternoon relative humidity**, one of the strongest predictive indicators.")

            with col_chart2:
                humidity_range = np.arange(0, 101, 5)
                probas_hum = []
                for h in humidity_range:
                    p = base_params.copy()
                    p['humidity_3pm'] = h
                    probas_hum.append(predict(p) * 100)

                fig_hum = go.Figure()
                fig_hum.add_trace(go.Scatter(
                    x=humidity_range, y=probas_hum,
                    mode='lines+markers',
                    line=dict(color='#1a6fe0', width=2.5),
                    marker=dict(size=6, color='#1a6fe0'),
                    fill='tozeroy', fillcolor='rgba(26,111,224,0.12)',
                    name='Rain Probability'
                ))
                fig_hum.add_hline(y=50, line_dash="dash", line_color="#f5c842",
                                  annotation_text="50% Threshold", annotation_font_color="#f5c842")
                fig_hum.add_vline(x=humidity_3pm, line_dash="dot", line_color="#74b3ff",
                                  annotation_text=f"Current: {humidity_3pm}%",
                                  annotation_font_color="#74b3ff")
                fig_hum.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                    xaxis=dict(title='Relative Humidity at 3 PM (%)', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)'),
                    yaxis=dict(title='P(Rain) %', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)', range=[0, 100]),
                    showlegend=False, height=280, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(fig_hum, use_container_width=True, config={'displayModeBar': False})

        with st.expander("📉 Scenario 3 — Barometric Pressure Dynamics", expanded=True):
            col_s3, col_chart3 = st.columns([1, 2])
            with col_s3:
                st.markdown("**Varying barometric pressure at 3 PM** (rapid pressure drop signals cyclonic instability).")

            with col_chart3:
                pressure_range = np.arange(985, 1040, 1.5)
                probas_press = []
                for pr in pressure_range:
                    p = base_params.copy()
                    p['pressure_3pm'] = pr
                    probas_press.append(predict(p) * 100)

                fig_press = go.Figure()
                fig_press.add_trace(go.Scatter(
                    x=pressure_range, y=probas_press,
                    mode='lines+markers',
                    line=dict(color='#22c55e', width=2.5),
                    marker=dict(size=6, color='#22c55e'),
                    fill='tozeroy', fillcolor='rgba(34,197,94,0.1)',
                    name='Rain Probability'
                ))
                fig_press.add_hline(y=50, line_dash="dash", line_color="#f5c842",
                                    annotation_text="50% Threshold", annotation_font_color="#f5c842")
                fig_press.add_vline(x=pressure_3pm, line_dash="dot", line_color="#74b3ff",
                                    annotation_text=f"Current: {pressure_3pm} hPa",
                                    annotation_font_color="#74b3ff")
                fig_press.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                    xaxis=dict(title='Atmospheric Pressure at 3 PM (hPa)', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)'),
                    yaxis=dict(title='P(Rain) %', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)', range=[0, 100]),
                    showlegend=False, height=280, margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(fig_press, use_container_width=True, config={'displayModeBar': False})

        with st.expander("🗺️ Scenario 4 — Regional Micro-Climate Comparison", expanded=False):
            st.markdown("**Identical meteorological readings applied across Australian cities** to isolate regional baseline prior effects.")
            cities_to_compare = st.multiselect(
                "Select cities to compare",
                LOCATIONS,
                default=['Sydney', 'Melbourne', 'Darwin', 'Hobart', 'Perth', 'Brisbane', 'Adelaide', 'Canberra']
            )

            if cities_to_compare:
                city_probas = []
                for city in cities_to_compare:
                    p = base_params.copy()
                    p['location'] = city
                    city_probas.append({
                        'City': city,
                        'Probability (%)': round(predict(p) * 100, 1)
                    })

                df_cities = pd.DataFrame(city_probas).sort_values('Probability (%)', ascending=True)
                colors_bar = ['#1a6fe0' if v >= 50 else '#f5c842' for v in df_cities['Probability (%)']]

                fig_cities = go.Figure(go.Bar(
                    x=df_cities['Probability (%)'],
                    y=df_cities['City'],
                    orientation='h',
                    marker_color=colors_bar,
                    text=[f"{v}%" for v in df_cities['Probability (%)']],
                    textposition='outside',
                    textfont=dict(color='#f0f4ff', size=11)
                ))
                fig_cities.add_vline(x=50, line_dash="dash", line_color="#e8455a",
                                     annotation_text="50% Threshold", annotation_font_color="#e8455a")
                fig_cities.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                    xaxis=dict(title='Rain Probability (%)', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)', range=[0, 105]),
                    yaxis=dict(color='#8fa8cc'),
                    height=max(300, len(cities_to_compare) * 38),
                    margin=dict(l=10, r=60, t=20, b=10),
                    showlegend=False
                )
                st.plotly_chart(fig_cities, use_container_width=True, config={'displayModeBar': False})


    # ══════════════════════════════════════════════
    # TAB 3 — SENSITIVITY ANALYSIS
    # ══════════════════════════════════════════════
    with tab3:
        st.markdown('<p class="section-title">Global Feature Perturbation Analysis</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
        This sensitivity diagnostic computes the marginal change in predicted rain likelihood when
        perturbing each feature by ±30% around its current operating setpoint.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        sensitivity_vars = {
            'Humidity (3 PM)': ('humidity_3pm', 0, 100, humidity_3pm),
            'Pressure (3 PM)': ('pressure_3pm', 985, 1040, pressure_3pm),
            'Humidity (9 AM)': ('humidity_9am', 0, 100, humidity_9am),
            'Peak Wind Gust': ('wind_gust_speed', 0, 150, wind_gust_speed),
            'Max Temperature': ('max_temp', -5, 50, max_temp),
            'Min Temperature': ('min_temp', -10, 35, min_temp),
            'Sunshine Hours': ('sunshine', 0, 14, sunshine),
            'Rainfall (mm)': ('rainfall', 0, 100, rainfall),
            'Cloud Cover (3 PM)': ('cloud_3pm', 0, 8, cloud_3pm),
            'Pressure (9 AM)': ('pressure_9am', 985, 1040, pressure_9am),
        }

        sensitivity_results = []
        for label, (key, vmin, vmax, vcur) in sensitivity_vars.items():
            val_low = max(vmin, vcur * 0.7 if vcur > 0 else vmin)
            val_high = min(vmax, vcur * 1.3 + 5)

            p_low = base_params.copy()
            p_low[key] = val_low
            p_high = base_params.copy()
            p_high[key] = val_high

            delta = (predict(p_high) - predict(p_low)) * 100
            sensitivity_results.append({'Variable': label, 'Impact (pts %)': round(delta, 1)})

        df_sens = pd.DataFrame(sensitivity_results).sort_values('Impact (pts %)', key=abs, ascending=True)

        col_sa, col_sb = st.columns([2, 1])

        with col_sa:
            colors_sens = ['#1a6fe0' if v > 0 else '#e8455a' for v in df_sens['Impact (pts %)']]
            fig_sens = go.Figure(go.Bar(
                x=df_sens['Impact (pts %)'],
                y=df_sens['Variable'],
                orientation='h',
                marker_color=colors_sens,
                text=[f"{v:+.1f} pts" for v in df_sens['Impact (pts %)']],
                textposition='outside',
                textfont=dict(color='#f0f4ff', size=11)
            ))
            fig_sens.add_vline(x=0, line_color='#8fa8cc', line_width=1)
            fig_sens.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                xaxis=dict(title='Marginal Shift in P(Rain) [Percentage Points]', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)'),
                yaxis=dict(color='#8fa8cc'),
                height=420, margin=dict(l=10, r=80, t=20, b=10), showlegend=False
            )
            st.plotly_chart(fig_sens, use_container_width=True, config={'displayModeBar': False})

        with col_sb:
            st.markdown('<p class="section-title">Interpretation</p>', unsafe_allow_html=True)
            st.markdown("""
            <div style="font-size:0.88rem; color:#a8c8ff; line-height:1.7;">
            <b style="color:#1a6fe0">■ Blue</b> — Increasing feature <b>increases</b> rain probability.<br><br>
            <b style="color:#e8455a">■ Red</b> — Increasing feature <b>decreases</b> rain probability.<br><br>
            Bar length reflects <b>sensitivity magnitude</b>.
            </div>
            """, unsafe_allow_html=True)

            df_top = df_sens.copy()
            df_top['abs'] = df_top['Impact (pts %)'].abs()
            df_top = df_top.nlargest(3, 'abs')

            st.markdown('<p class="section-title" style="margin-top:1rem;">Top 3 Drivers</p>', unsafe_allow_html=True)
            for _, row in df_top.iterrows():
                direction = "↑ Increases" if row['Impact (pts %)'] > 0 else "↓ Decreases"
                color = "#74b3ff" if row['Impact (pts %)'] > 0 else "#ff8a9a"
                st.markdown(f"""
                <div style="background:rgba(27,45,69,0.7); border:1px solid rgba(100,150,220,0.2);
                            border-radius:10px; padding:0.8rem; margin-bottom:0.5rem;">
                    <div style="font-weight:600; color:#f0f4ff; font-size:0.95rem">{row['Variable']}</div>
                    <div style="color:{color}; font-size:0.85rem">{direction} P(Rain)</div>
                    <div style="color:#8fa8cc; font-size:0.8rem">Impact: {row['Impact (pts %)']:+.1f} pts</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown('<p class="section-title">Seasonal Climatology (Monthly)</p>', unsafe_allow_html=True)
            monthly_probas = []
            months_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                             'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            for m in range(1, 13):
                p = base_params.copy()
                p['month'] = m
                monthly_probas.append(predict(p) * 100)

            fig_month = go.Figure(go.Bar(
                x=months_labels, y=monthly_probas,
                marker_color=['#1a6fe0' if v >= 50 else '#74b3ff' for v in monthly_probas],
                text=[f"{v:.0f}%" for v in monthly_probas],
                textposition='outside', textfont=dict(color='#f0f4ff', size=9)
            ))
            fig_month.add_hline(y=50, line_dash="dash", line_color="#f5c842")
            fig_month.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                xaxis=dict(color='#8fa8cc', tickfont=dict(size=9)),
                yaxis=dict(color='#8fa8cc', range=[0, 105], tickfont=dict(size=9)),
                height=220, margin=dict(l=5, r=5, t=5, b=5), showlegend=False
            )
            st.plotly_chart(fig_month, use_container_width=True, config={'displayModeBar': False})


if __name__ == '__main__':
    main()
