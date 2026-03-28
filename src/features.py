"""
features.py
Assembles the model-ready feature matrix from qualifying data,
clean air race pace, team performance scores, and weather conditions.
"""

import logging
import pandas as pd
import numpy as np
import config

logger = logging.getLogger(__name__)


def build_qualifying_dataframe() -> pd.DataFrame:
    """
    Construct a DataFrame from the 2025 Monaco GP qualifying times.

    Returns:
        DataFrame with columns: Driver, QualifyingTime (s)
    """
    df = pd.DataFrame(
        list(config.QUALIFYING_2025.items()),
        columns=["Driver", "QualifyingTime (s)"],
    )
    logger.info(f"Qualifying data loaded for {len(df)} drivers.")
    return df


def add_clean_air_pace(df: pd.DataFrame) -> pd.DataFrame:
    """Map clean air race pace onto the driver DataFrame."""
    df = df.copy()
    df["CleanAirRacePace (s)"] = df["Driver"].map(config.CLEAN_AIR_RACE_PACE)
    return df


def add_team_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and attach normalized team performance scores."""
    df = df.copy()
    max_pts = max(config.TEAM_POINTS.values())
    perf_score = {team: pts / max_pts for team, pts in config.TEAM_POINTS.items()}

    df["Team"] = df["Driver"].map(config.DRIVER_TO_TEAM)
    df["TeamPerformanceScore"] = df["Team"].map(perf_score)
    return df


def add_position_change(df: pd.DataFrame) -> pd.DataFrame:
    """Attach historical average position change at Monaco per driver."""
    df = df.copy()
    df["AveragePositionChange"] = df["Driver"].map(config.AVG_POSITION_CHANGE_MONACO)
    return df


def add_weather(df: pd.DataFrame, rain_probability: float, temperature: float) -> pd.DataFrame:
    """
    Attach weather features and apply wet-conditions qualifying adjustment.

    If rain_probability >= 0.75, qualifying times are scaled by a wet performance
    factor (currently a uniform 1.05 placeholder — replace with driver-specific
    values if available).
    """
    df = df.copy()
    df["RainProbability"] = rain_probability
    df["Temperature"] = temperature

    if rain_probability >= 0.75:
        logger.info("Wet conditions detected — applying qualifying time adjustment.")
        wet_factor = 1.05  # Uniform fallback; extend per-driver if data is available
        df["QualifyingTime"] = df["QualifyingTime (s)"] * wet_factor
    else:
        df["QualifyingTime"] = df["QualifyingTime (s)"]

    return df


def assemble_features(
    sector_times: pd.DataFrame,
    lap_times: pd.Series,
    rain_probability: float,
    temperature: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Full feature engineering pipeline.

    Args:
        sector_times:     Per-driver sector time DataFrame (from telemetry.py).
        lap_times:        Per-driver mean lap time Series (from telemetry.py).
        rain_probability: Forecasted rain probability (0–1).
        temperature:      Track temperature in °C.

    Returns:
        merged_data: Full feature DataFrame.
        X:           Feature matrix (columns = config.FEATURES).
        y:           Target Series (mean lap time per driver).
    """
    df = build_qualifying_dataframe()
    df = add_clean_air_pace(df)
    df = add_team_performance(df)
    df = add_position_change(df)
    df = add_weather(df, rain_probability, temperature)

    # Merge with sector times; keep only drivers present in telemetry data
    merged = df.merge(
        sector_times[["Driver", "TotalSectorTime (s)"]],
        on="Driver",
        how="left",
    )
    valid_mask = merged["Driver"].isin(lap_times.index)
    merged = merged[valid_mask].reset_index(drop=True)

    X = merged[config.FEATURES]
    y = lap_times.reindex(merged["Driver"])

    logger.info(f"Feature matrix assembled: {X.shape[0]} drivers × {X.shape[1]} features.")
    return merged, X, y
