"""
Weather tools: get_weather (now/today) and get_forecast (tomorrow onward).
Data from Open-Meteo (https://open-meteo.com) - free, no API key.

Implementation only. What the model is told about these tools lives in
tools/definitions.py. This file imports nothing model-related.

    python -m tools.weather Tokyo
"""

import datetime

from tools.common import ToolError, geocode, http_get_json, place_label

# WMO weather codes -> readable text (subset covering all codes Open-Meteo returns)
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle",
    55: "heavy drizzle", 56: "freezing drizzle", 57: "heavy freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain",
    67: "heavy freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow",
    77: "snow grains", 80: "light showers", 81: "showers", 82: "violent showers",
    85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}


def get_weather(location: str, units: str = "celsius") -> dict:
    # Step 1: turn the place name into coordinates.
    place = geocode(location)

    # Step 2: fetch current conditions + today's forecast.
    data = http_get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                       "weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": 1,
            "timezone": "auto",
            "temperature_unit": units,
            "wind_speed_unit": "mph" if units == "fahrenheit" else "kmh",
        },
    )
    cur, day = data["current"], data["daily"]
    deg = "°F" if units == "fahrenheit" else "°C"
    wind = "mph" if units == "fahrenheit" else "km/h"

    # Step 3: return ONLY what the model needs - readable, compact, with units.
    return {
        "location": place_label(place),
        "local_time": cur["time"],
        "conditions": WMO_CODES.get(cur["weather_code"], f"code {cur['weather_code']}"),
        "temperature": f"{cur['temperature_2m']}{deg}",
        "feels_like": f"{cur['apparent_temperature']}{deg}",
        "humidity": f"{cur['relative_humidity_2m']}%",
        "wind": f"{cur['wind_speed_10m']} {wind}",
        "today_high": f"{day['temperature_2m_max'][0]}{deg}",
        "today_low": f"{day['temperature_2m_min'][0]}{deg}",
        "rain_chance_today": f"{day['precipitation_probability_max'][0]}%",
    }


def get_forecast(location: str, days: int, units: str = "celsius") -> dict:
    # Validated here too (not only by the schema), so the error message tells
    # the model exactly how to fix the call.
    if not 1 <= days <= 14:
        raise ToolError(
            f"days must be between 1 and 14 (got {days}). The forecast cannot see "
            "further than 14 days ahead; tell the user that if they asked for later dates."
        )
    place = geocode(location)
    data = http_get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                     "precipitation_probability_max,precipitation_sum",
            "forecast_days": days + 1,  # +1 because index 0 is today, which we skip
            "timezone": "auto",
            "temperature_unit": units,
        },
    )
    d = data["daily"]
    deg = "°F" if units == "fahrenheit" else "°C"
    forecast = []
    for i in range(1, len(d["time"])):  # start at 1 = tomorrow
        date = d["time"][i]
        forecast.append({
            "date": date,
            "weekday": datetime.date.fromisoformat(date).strftime("%A"),
            "conditions": WMO_CODES.get(d["weather_code"][i], f"code {d['weather_code'][i]}"),
            "high": f"{d['temperature_2m_max'][i]}{deg}",
            "low": f"{d['temperature_2m_min'][i]}{deg}",
            "rain_chance": f"{d['precipitation_probability_max'][i]}%",
            "rain_mm": d["precipitation_sum"][i],
        })
    return {"location": place_label(place), "days": forecast}


MAX_DAYS_AHEAD = 14


def get_weather_days(location: str, day_offset: int = 0, days: int = 1, units: str = "celsius") -> dict:
    """Qwen version: ONE weather tool instead of get_weather + get_forecast.

    day_offset = first day (0 = today, 1 = tomorrow ... 14), days = how many
    consecutive days. The Phase 4 eval showed qwen3:8b picks a start day plus
    a length far more reliably than 'days counted from tomorrow' (see MODELS.md).
    Current conditions are included when the range starts today."""
    if not 0 <= day_offset <= MAX_DAYS_AHEAD:
        raise ToolError(
            f"day_offset must be between 0 (today) and {MAX_DAYS_AHEAD} (got {day_offset}). "
            f"The forecast cannot see further than {MAX_DAYS_AHEAD} days ahead and has no past "
            "weather; tell the user that if they asked for other dates."
        )
    if days < 1:
        raise ToolError(f"days must be at least 1 (got {days}).")
    last = day_offset + days - 1
    clipped = last > MAX_DAYS_AHEAD
    last = min(last, MAX_DAYS_AHEAD)

    place = geocode(location)
    params = {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                 "precipitation_probability_max,precipitation_sum",
        "forecast_days": last + 1,
        "timezone": "auto",
        "temperature_unit": units,
        "wind_speed_unit": "mph" if units == "fahrenheit" else "kmh",
    }
    if day_offset == 0:
        params["current"] = ("temperature_2m,apparent_temperature,relative_humidity_2m,"
                             "weather_code,wind_speed_10m")
    data = http_get_json("https://api.open-meteo.com/v1/forecast", params)
    deg = "°F" if units == "fahrenheit" else "°C"
    d = data["daily"]

    result = {"location": place_label(place)}
    if day_offset == 0:
        cur = data["current"]
        wind = "mph" if units == "fahrenheit" else "km/h"
        result["now"] = {
            "local_time": cur["time"],
            "conditions": WMO_CODES.get(cur["weather_code"], f"code {cur['weather_code']}"),
            "temperature": f"{cur['temperature_2m']}{deg}",
            "feels_like": f"{cur['apparent_temperature']}{deg}",
            "humidity": f"{cur['relative_humidity_2m']}%",
            "wind": f"{cur['wind_speed_10m']} {wind}",
        }
    result["days"] = [
        {
            "date": d["time"][i],
            "weekday": datetime.date.fromisoformat(d["time"][i]).strftime("%A"),
            "conditions": WMO_CODES.get(d["weather_code"][i], f"code {d['weather_code'][i]}"),
            "high": f"{d['temperature_2m_max'][i]}{deg}",
            "low": f"{d['temperature_2m_min'][i]}{deg}",
            "rain_chance": f"{d['precipitation_probability_max'][i]}%",
            "rain_mm": d["precipitation_sum"][i],
        }
        for i in range(day_offset, min(last + 1, len(d["time"])))
    ]
    if clipped:
        result["note"] = f"Only {MAX_DAYS_AHEAD} days ahead are available; later days were left out."
    return result


if __name__ == "__main__":
    import json
    import sys

    place = " ".join(sys.argv[1:]) or "Tokyo"
    print(json.dumps(
        {"get_weather": get_weather(place), "get_forecast": get_forecast(place, 3)},
        indent=2, ensure_ascii=False,
    ))
