"""
weather.py
Fetches race-day weather forecast from the OpenWeather API and
returns rain probability and temperature for a given datetime.
"""

import logging
import requests
import config

logger = logging.getLogger(__name__)

# Fallback values used when the API is unavailable or the forecast slot is missing
DEFAULT_RAIN_PROBABILITY = 0.0
DEFAULT_TEMPERATURE = 20.0


def fetch_forecast(
    lat: float = config.MONACO_LAT,
    lon: float = config.MONACO_LON,
    forecast_time: str = config.FORECAST_TIME,
    api_key: str = config.OPENWEATHER_API_KEY,
) -> dict:
    """
    Retrieve rain probability and temperature for a specific forecast slot.

    Args:
        lat:           Latitude of the race venue.
        lon:           Longitude of the race venue.
        forecast_time: Target datetime string in 'YYYY-MM-DD HH:MM:SS' format (UTC).
        api_key:       OpenWeather API key.

    Returns:
        dict with keys:
            rain_probability (float 0–1)
            temperature      (float, °C)
    """
    if not api_key:
        logger.warning("No OpenWeather API key found. Using default weather values.")
        return {
            "rain_probability": DEFAULT_RAIN_PROBABILITY,
            "temperature": DEFAULT_TEMPERATURE,
        }

    url = config.WEATHER_URL
    params = {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"Weather API request failed: {e}. Using defaults.")
        return {
            "rain_probability": DEFAULT_RAIN_PROBABILITY,
            "temperature": DEFAULT_TEMPERATURE,
        }

    if "list" not in data:
        logger.warning(f"Unexpected API response: {data.get('message', 'Unknown error')}. Using defaults.")
        return {
            "rain_probability": DEFAULT_RAIN_PROBABILITY,
            "temperature": DEFAULT_TEMPERATURE,
        }

    slot = next((f for f in data["list"] if f["dt_txt"] == forecast_time), None)

    if slot is None:
        logger.warning(
            f"No forecast found for '{forecast_time}'. "
            f"Available slots: {[f['dt_txt'] for f in data['list'][:5]]}…"
        )
        return {
            "rain_probability": DEFAULT_RAIN_PROBABILITY,
            "temperature": DEFAULT_TEMPERATURE,
        }

    result = {
        "rain_probability": slot.get("pop", DEFAULT_RAIN_PROBABILITY),
        "temperature": slot["main"]["temp"],
    }
    logger.info(
        f"Weather @ {forecast_time}: "
        f"rain={result['rain_probability']:.0%}, temp={result['temperature']}°C"
    )
    return result
