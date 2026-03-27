# F1 Race Pace & Podium Predictor 🏎️🏁

## 📌 Project Overview
This project is an advanced machine learning model designed to forecast Formula 1 race outcomes—specifically focusing on the Monaco Grand Prix. Moving beyond basic historical standings, this pipeline fuses official F1 telemetry data, custom team performance metrics, and live environmental factors to predict average race lap times and the final podium using a Gradient Boosting Regressor.

## 🚀 Key Features
* **Official Telemetry Integration:** Leverages the `fastf1` library to extract granular sector times and historical lap data directly from F1's timing systems.
* **Live Environmental Data:** Integrates the OpenWeather API to dynamically adjust qualifying times based on forecasted rain probabilities and track temperatures.
* **Advanced Feature Engineering:** Calculates specialized metrics including "Clean Air Race Pace," scaled Team Performance Scores, and historical track-specific average position changes.
* **Gradient Boosting Model:** Utilizes `Scikit-learn`'s `GradientBoostingRegressor` to handle non-linear racing variables, paired with median imputation for robust handling of missing data.
* **Data Visualization:** Automatically generates Matplotlib visualizations for Feature Importance and the effect of clean air pace on predicted race times.

## 🛠️ Tech Stack
* **Language:** Python
* **APIs & Telemetry:** `fastf1`, OpenWeather API (`requests`)
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (`GradientBoostingRegressor`, `SimpleImputer`)
* **Visualization:** Matplotlib
* **Environment Management:** `python-dotenv`

## ⚙️ Installation & Setup
To run this project locally, follow these steps:

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/f1-gradient-boosting-predictor.git](https://github.com/yourusername/f1-gradient-boosting-predictor.git)
   cd f1-gradient-boosting-predictor
