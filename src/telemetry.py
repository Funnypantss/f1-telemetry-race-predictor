"""
telemetry.py
Loads FastF1 race sessions and extracts per-driver sector and lap time statistics.
"""

import os
import logging
import fastf1
import pandas as pd
import config

logger = logging.getLogger(__name__)


def enable_cache() -> None:
    """Create and register the FastF1 local data cache."""
    os.makedirs(config.CACHE_PATH, exist_ok=True)
    fastf1.Cache.enable_cache(config.CACHE_PATH)
    logger.info(f"FastF1 cache enabled at: {config.CACHE_PATH}")


def load_session(year: int, race: str, session_type: str) -> fastf1.core.Session:
    """
    Load a FastF1 race session.

    Args:
        year:         Championship year (e.g. 2024).
        race:         Full race name (e.g. 'Monaco Grand Prix').
        session_type: 'R' for Race, 'Q' for Qualifying, etc.

    Returns:
        Loaded FastF1 Session object.
    """
    logger.info(f"Loading {year} {race} [{session_type}] from FastF1…")
    session = fastf1.get_session(year, race, session_type)
    session.load()
    logger.info(f"Session loaded — {len(session.drivers)} drivers.")
    return session


def extract_sector_times(session: fastf1.core.Session) -> pd.DataFrame:
    """
    Compute per-driver mean sector times and total sector time from a session.

    Args:
        session: A loaded FastF1 Session object.

    Returns:
        DataFrame with columns:
            Driver, Sector1Time (s), Sector2Time (s), Sector3Time (s), TotalSectorTime (s)
    """
    cols = ["Driver", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]
    laps = session.laps[cols].copy().dropna()

    for col in ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]:
        laps[f"{col} (s)"] = laps[col].dt.total_seconds()

    sector_agg = laps.groupby("Driver").agg(
        **{
            "Sector1Time (s)": ("Sector1Time (s)", "mean"),
            "Sector2Time (s)": ("Sector2Time (s)", "mean"),
            "Sector3Time (s)": ("Sector3Time (s)", "mean"),
        }
    ).reset_index()

    sector_agg["TotalSectorTime (s)"] = (
        sector_agg["Sector1Time (s)"]
        + sector_agg["Sector2Time (s)"]
        + sector_agg["Sector3Time (s)"]
    )

    logger.info(f"Sector times computed for {len(sector_agg)} drivers.")
    return sector_agg


def extract_lap_times(session: fastf1.core.Session) -> pd.Series:
    """
    Compute per-driver mean lap time from a session.

    Args:
        session: A loaded FastF1 Session object.

    Returns:
        Series indexed by Driver abbreviation with mean LapTime in seconds.
    """
    laps = session.laps[["Driver", "LapTime"]].copy().dropna()
    laps["LapTime (s)"] = laps["LapTime"].dt.total_seconds()
    return laps.groupby("Driver")["LapTime (s)"].mean()
