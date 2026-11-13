"""
Unit tests for weather feature engineering and model prediction routines.
"""

from pathlib import Path
import sys
from unittest.mock import MagicMock

# Mock streamlit before importing app so tests can run headlessly without streamlit installed
if "streamlit" not in sys.modules:
    mock_st = MagicMock()
    mock_st.cache_resource = lambda f: f
    sys.modules["streamlit"] = mock_st

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from app import encode_wind, get_season, build_feature_vector, predict


def test_encode_wind():
    sin_n, cos_n = encode_wind("N")
    assert round(sin_n, 4) == 0.0
    assert round(cos_n, 4) == 1.0

    sin_e, cos_e = encode_wind("E")
    assert round(sin_e, 4) == 1.0
    assert round(cos_e, 4) == 0.0


def test_get_season():
    assert get_season(1) == "Summer"
    assert get_season(7) == "Winter"
    assert get_season(4) == "Autumn"
    assert get_season(10) == "Spring"


def test_build_feature_vector():
    sample_params = dict(
        location="Sydney", year=2024, month=6, day=15,
        day_of_week=5, week_of_year=24,
        min_temp=10.0, max_temp=20.0, temp_9am=12.0, temp_3pm=18.0,
        rainfall=0.0, rain_today="No",
        humidity_9am=70, humidity_3pm=50,
        evaporation=4.0, sunshine=8.0,
        wind_gust_speed=30, wind_speed_9am=10,
        wind_speed_3pm=15, wind_gust_dir="W",
        wind_dir_9am="W", wind_dir_3pm="S",
        pressure_9am=1018.0, pressure_3pm=1015.0,
        cloud_9am=3, cloud_3pm=4,
    )
    df = build_feature_vector(sample_params)
    assert len(df) == 1
    assert "MinTemp" in df.columns
    assert "TempRange" in df.columns
    assert df["TempRange"].iloc[0] == 10.0

    proba = predict(sample_params)
    assert 0.0 <= proba <= 1.0
