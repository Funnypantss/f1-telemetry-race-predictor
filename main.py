"""
main.py
Entry point for the F1 Race Pace & Podium Predictor.

Pipeline:
  1. Load FastF1 telemetry for the reference season
  2. Fetch race-day weather forecast
  3. Engineer features
  4. Train & evaluate GradientBoostingRegressor
  5. Predict full grid lap times
  6. Print podium & save visualizations
"""

import logging
import config
from src.telemetry import enable_cache, load_session, extract_sector_times, extract_lap_times
from src.weather import fetch_forecast
from src.features import assemble_features
from src.model import F1PodiumPredictor
from src.visualizer import plot_pace_vs_prediction, plot_feature_importance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def run() -> None:
    logger.info("═══ F1 Race Pace & Podium Predictor ═══")

    # ── 1. Telemetry ─────────────────────────────────────────────────────────
    enable_cache()
    session = load_session(config.REFERENCE_YEAR, config.RACE_NAME, config.SESSION_TYPE)
    sector_times = extract_sector_times(session)
    lap_times = extract_lap_times(session)

    # ── 2. Weather ───────────────────────────────────────────────────────────
    weather = fetch_forecast()
    rain_prob = weather["rain_probability"]
    temperature = weather["temperature"]

    # ── 3. Feature Engineering ───────────────────────────────────────────────
    merged_data, X, y = assemble_features(sector_times, lap_times, rain_prob, temperature)

    # ── 4. Model Training ────────────────────────────────────────────────────
    predictor = F1PodiumPredictor()
    metrics = predictor.train(X, y)
    print(f"\nModel Error (MAE): {metrics['mae']:.2f} seconds")

    # ── 5. Full-Grid Prediction ──────────────────────────────────────────────
    merged_data["PredictedRaceTime (s)"] = predictor.predict_all(X)
    final_results = merged_data.sort_values("PredictedRaceTime (s)").reset_index(drop=True)

    # ── 6. Results ───────────────────────────────────────────────────────────
    print("\n🏁 Predicted 2025 Monaco GP Results 🏁\n")
    print(final_results[["Driver", "PredictedRaceTime (s)"]].to_string(index=False))

    podium = final_results.head(3)
    print("\n🏆 Predicted Podium 🏆")
    print(f"🥇 P1: {podium.iloc[0]['Driver']}  ({podium.iloc[0]['PredictedRaceTime (s)']:.3f}s)")
    print(f"🥈 P2: {podium.iloc[1]['Driver']}  ({podium.iloc[1]['PredictedRaceTime (s)']:.3f}s)")
    print(f"🥉 P3: {podium.iloc[2]['Driver']}  ({podium.iloc[2]['PredictedRaceTime (s)']:.3f}s)")

    # ── 7. Visualizations ────────────────────────────────────────────────────
    plot_pace_vs_prediction(final_results)
    plot_feature_importance(metrics["feature_importances"])
    logger.info("Charts saved. Pipeline complete.")


if __name__ == "__main__":
    run()
