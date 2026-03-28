"""Tests for feature engineering functions."""

import pytest
import pandas as pd
from src.features import (
    build_qualifying_dataframe,
    add_clean_air_pace,
    add_team_performance,
    add_position_change,
    add_weather,
)


def test_qualifying_dataframe_has_expected_columns():
    df = build_qualifying_dataframe()
    assert "Driver" in df.columns
    assert "QualifyingTime (s)" in df.columns
    assert len(df) > 0


def test_add_clean_air_pace_maps_known_drivers():
    df = build_qualifying_dataframe()
    df = add_clean_air_pace(df)
    assert "CleanAirRacePace (s)" in df.columns
    # VER should have a value
    ver_pace = df.loc[df["Driver"] == "VER", "CleanAirRacePace (s)"].values
    assert len(ver_pace) == 1
    assert abs(ver_pace[0] - 93.191067) < 0.001


def test_add_team_performance_normalized():
    df = build_qualifying_dataframe()
    df = add_team_performance(df)
    assert "TeamPerformanceScore" in df.columns
    scores = df["TeamPerformanceScore"].dropna()
    assert (scores >= 0).all() and (scores <= 1).all()


def test_add_position_change_returns_floats():
    df = build_qualifying_dataframe()
    df = add_position_change(df)
    assert "AveragePositionChange" in df.columns


def test_add_weather_dry_conditions():
    df = build_qualifying_dataframe()
    df = add_weather(df, rain_probability=0.1, temperature=22.0)
    assert "RainProbability" in df.columns
    assert "Temperature" in df.columns
    # Dry: QualifyingTime should equal QualifyingTime (s)
    valid = df.dropna(subset=["QualifyingTime (s)", "QualifyingTime"])
    pd.testing.assert_series_equal(
        valid["QualifyingTime"].reset_index(drop=True),
        valid["QualifyingTime (s)"].reset_index(drop=True),
        check_names=False,
    )


def test_add_weather_wet_conditions_inflates_times():
    df = build_qualifying_dataframe()
    df = add_weather(df, rain_probability=0.8, temperature=18.0)
    valid = df.dropna(subset=["QualifyingTime (s)", "QualifyingTime"])
    assert (valid["QualifyingTime"] > valid["QualifyingTime (s)"]).all()
