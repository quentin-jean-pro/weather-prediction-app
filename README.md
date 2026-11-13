# 🌧️ Australian Weather Prediction & Explainability App

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Plotly](https://img.shields.io/badge/Interactive%20Charts-Plotly-blue.svg)](https://plotly.com/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-brightgreen.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **End-to-End Machine Learning application** predicting next-day rainfall across Australia using 10+ years of daily meteorological observations from the Australian Commonwealth Bureau of Meteorology. Features robust location-stratified preprocessing, XGBoost classification, SHAP tree explainability, and an interactive Streamlit dashboard.

---

## 📌 Architecture & Key Engineering Highlights

- **Micro-Climate Stratified Imputation:** Imputes missing sensor readings using station-specific medians and modes across 49 meteorological stations, avoiding regional distortion.
- **Cyclical & Atmospheric Feature Engineering:** Converts wind bearings to sinusoidal $(\sin, \cos)$ angular components and derives atmospheric indicators (diurnal temperature amplitude, barometric pressure drop, 9 AM to 3 PM humidity shift).
- **Model Benchmark & Diagnostics:** Evaluates Logistic Regression, Random Forests, XGBoost, and Multilayer Perceptrons with ROC-AUC, PR curves, and confusion matrix calibration.
- **Explainable AI (SHAP):** Decomposes individual predictions via SHAP waterfall plots and global feature attribution summaries.
- **Interactive Streamlit Dashboard:** Real-time gauge metrics, what-if perturbation scenarios, regional city comparisons, and sensitivity waterfall plots.

```mermaid
flowchart TD
    Raw["Australian BOM Weather Scans<br>(140,000+ Observations)"] --> Impute["Station-Stratified Imputation<br>(Location medians & modes)"]
    Impute --> Feat["Atmospheric Feature Engineering<br>(Wind sin/cos, pressure drop, temp range)"]
    Feat --> Model["Trained XGBoost Classifier<br>(Precision-Recall optimized)"]
    
    subgraph Dashboard["Streamlit Interactive UI"]
        Model --> Gauge["Precipitation Probability Gauge"]
        Model --> WhatIf["What-If Scenarios (Temp, Humidity, Pressure)"]
        Model --> Sens["Global Sensitivity Perturbations"]
        Model --> Geo["49 Australian Cities Comparison"]
    end
```

---

## 📂 Repository Structure

```text
├── src/
│   └── app.py                             # Interactive Streamlit application
├── models/
│   ├── weather_model.pkl                  # Serialized XGBoost model
│   ├── scaler.pkl                         # Fitted numerical scaler
│   └── medians.csv                        # Location-specific imputation medians
├── notebooks/
│   └── weather_prediction_analysis.ipynb  # Documented EDA, benchmarks & SHAP analysis
├── requirements.txt                       # Application and data science dependencies
├── .gitignore                             # Excludes raw datasets and caches
└── README.md                              # Project documentation
```

---

## 🚀 Quickstart

### 1. Installation
```bash
git clone https://github.com/quentin-jean-pro/weather-prediction-app.git
cd weather-prediction-app

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Launch Streamlit Dashboard
```bash
streamlit run src/app.py
```

### 3. Notebook Exploration
```bash
jupyter lab notebooks/weather_prediction_analysis.ipynb
```

---

## 👤 Author

**Quentin JEAN**  
- AI Engineer & Researcher (CY Tech / Reykjavik University)  
- Specialization: Predictive Control (MPC), Agentic Systems (MCP), MLOps  
- LinkedIn: [linkedin.com/in/quentin-jean-9279a82a8](https://www.linkedin.com/in/quentin-jean-9279a82a8)  
- Email: `quent.jr@free.fr`
