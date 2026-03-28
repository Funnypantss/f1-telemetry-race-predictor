"""
visualizer.py
Generates Matplotlib visualizations:
  1. Clean air race pace vs. predicted race time (annotated scatter)
  2. Feature importance horizontal bar chart
"""

import logging
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")  # Non-interactive backend; change to 'TkAgg' for live display
logger = logging.getLogger(__name__)

TEAM_COLORS = {
    "Red Bull":     "#3671C6",
    "McLaren":      "#FF8000",
    "Ferrari":      "#E8002D",
    "Mercedes":     "#27F4D2",
    "Williams":     "#64C4FF",
    "Alpine":       "#FF87BC",
    "Aston Martin": "#229971",
    "Haas":         "#B6BABD",
    "Kick Sauber":  "#52E252",
    "Racing Bulls":  "#6692FF",
}
DEFAULT_COLOR = "#AAAAAA"


def plot_pace_vs_prediction(
    results: pd.DataFrame,
    save_path: str = "clean_air_pace_vs_prediction.png",
) -> str:
    """
    Scatter plot: clean air race pace (x) vs. predicted lap time (y), annotated by driver.

    Args:
        results:   DataFrame with columns Driver, CleanAirRacePace (s),
                   PredictedRaceTime (s), and optionally Team.
        save_path: File path for the saved PNG.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    for _, row in results.iterrows():
        team = row.get("Team", "Unknown")
        color = TEAM_COLORS.get(team, DEFAULT_COLOR)
        ax.scatter(
            row["CleanAirRacePace (s)"],
            row["PredictedRaceTime (s)"],
            color=color,
            s=120,
            zorder=3,
            edgecolors="white",
            linewidths=0.5,
        )
        ax.annotate(
            row["Driver"],
            (row["CleanAirRacePace (s)"], row["PredictedRaceTime (s)"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            color="white",
            fontweight="bold",
        )

    ax.set_xlabel("Clean Air Race Pace (s)", color="white", fontsize=11)
    ax.set_ylabel("Predicted Race Time (s)", color="white", fontsize=11)
    ax.set_title("Effect of Clean Air Race Pace on Predicted Race Results", color="white", fontsize=13)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Pace vs prediction chart saved to {save_path}")
    return save_path


def plot_feature_importance(
    feature_importances: dict,
    save_path: str = "feature_importance.png",
) -> str:
    """
    Horizontal bar chart of feature importances from the trained model.

    Args:
        feature_importances: dict mapping feature name → importance score.
        save_path:           File path for the saved PNG.

    Returns:
        Path to the saved figure.
    """
    sorted_fi = dict(sorted(feature_importances.items(), key=lambda x: x[1]))

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    bars = ax.barh(
        list(sorted_fi.keys()),
        list(sorted_fi.values()),
        color="#FF8000",
        edgecolor="#FF8000",
        alpha=0.85,
    )

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            va="center",
            color="white",
            fontsize=8,
        )

    ax.set_xlabel("Importance", color="white", fontsize=11)
    ax.set_title("Feature Importance in Race Time Prediction", color="white", fontsize=13)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Feature importance chart saved to {save_path}")
    return save_path
