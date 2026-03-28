"""
config.py
Central configuration for the F1 Race Pace & Podium Predictor.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API ──────────────────────────────────────────────────────────────────────
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
WEATHER_URL = "http://api.openweathermap.org/data/2.5/forecast"

# Monaco GP coordinates
MONACO_LAT = 43.7384
MONACO_LON = 7.4246

# Forecast datetime for race start (UTC equivalent of 15:00 CEST)
FORECAST_TIME = "2025-05-25 13:00:00"

# ── FastF1 ───────────────────────────────────────────────────────────────────
CACHE_PATH = os.path.expanduser("~/.fastf1_cache")
REFERENCE_YEAR = 2024
RACE_NAME = "Monaco Grand Prix"
SESSION_TYPE = "R"

# ── Model ─────────────────────────────────────────────────────────────────────
FEATURES = [
    "QualifyingTime",
    "RainProbability",
    "Temperature",
    "TeamPerformanceScore",
    "CleanAirRacePace (s)",
    "AveragePositionChange",
]
TARGET = "LapTime (s)"
TEST_SIZE = 0.3
RANDOM_STATE = 37
N_ESTIMATORS = 100
LEARNING_RATE = 0.7
MAX_DEPTH = 3

# ── Domain Data ───────────────────────────────────────────────────────────────

# Clean air race pace (seconds) — extracted from racepace analysis
CLEAN_AIR_RACE_PACE = {
    "VER": 93.191067,
    "HAM": 94.020622,
    "LEC": 93.418667,
    "NOR": 93.428600,
    "ALO": 94.784333,
    "PIA": 93.232111,
    "RUS": 93.833378,
    "SAI": 94.497444,
    "STR": 95.318250,
    "HUL": 95.345455,
    "OCO": 95.682128,
}

# 2025 Monaco GP qualifying times (seconds); None = DNF
QUALIFYING_2025 = {
    "VER": 70.669,
    "NOR": 69.954,
    "PIA": 70.129,
    "RUS": None,
    "SAI": 71.362,
    "ALB": 71.213,
    "LEC": 70.063,
    "OCO": 70.942,
    "HAM": 70.382,
    "STR": 72.563,
    "GAS": 71.994,
    "ALO": 70.924,
    "HUL": 71.596,
}

# Constructor standings points (mid-season 2025 snapshot)
TEAM_POINTS = {
    "McLaren": 279,
    "Mercedes": 147,
    "Red Bull": 131,
    "Williams": 51,
    "Ferrari": 114,
    "Haas": 20,
    "Aston Martin": 14,
    "Kick Sauber": 6,
    "Racing Bulls": 10,
    "Alpine": 7,
}

# Driver → Constructor mapping
DRIVER_TO_TEAM = {
    "VER": "Red Bull",
    "NOR": "McLaren",
    "PIA": "McLaren",
    "LEC": "Ferrari",
    "RUS": "Mercedes",
    "HAM": "Mercedes",
    "GAS": "Alpine",
    "ALO": "Aston Martin",
    "TSU": "Racing Bulls",
    "SAI": "Ferrari",
    "HUL": "Kick Sauber",
    "OCO": "Alpine",
    "STR": "Aston Martin",
    "ALB": "Williams",
}

# Historical avg position change at Monaco (negative = gains positions)
AVG_POSITION_CHANGE_MONACO = {
    "VER": -1.0,
    "NOR":  1.0,
    "PIA":  0.2,
    "RUS":  0.5,
    "SAI": -0.3,
    "ALB":  0.8,
    "LEC": -1.5,
    "OCO": -0.2,
    "HAM":  0.3,
    "STR":  1.1,
    "GAS": -0.4,
    "ALO": -0.6,
    "HUL":  0.0,
}
