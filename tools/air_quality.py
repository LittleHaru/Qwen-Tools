"""
Air-quality tool: get_air_quality (US EPA AQI, today only).
Data from Open-Meteo's air-quality API - free, no API key.

Implementation only. The tool definition (AIR_QUALITY_TOOL, with the T1-T12
checklist comments) lives in tools/definitions.py. This file adds T13-T16:
readable output, units in field names, interpreted values, actionable errors.

    python -m tools.air_quality Delhi
"""

from tools.common import ToolError, geocode, http_get_json, place_label

# US EPA AQI bands: (upper bound, category, advice). Interpreting the number
# inside the tool means the model doesn't have to remember the scale. [T15]
AQI_BANDS = [
    (50, "good", "Air quality is fine for everyone."),
    (100, "moderate", "Acceptable; unusually sensitive people should limit long or intense outdoor exertion."),
    (150, "unhealthy for sensitive groups",
     "Children, older adults, and people with asthma or heart/lung conditions should reduce outdoor exertion."),
    (200, "unhealthy", "Everyone should reduce prolonged outdoor exertion; sensitive groups should avoid it."),
    (300, "very unhealthy", "Everyone should avoid prolonged outdoor exertion; consider staying indoors."),
    (10_000, "hazardous", "Health warning: everyone should avoid outdoor activity and stay indoors."),
]

# Open-Meteo field -> readable pollutant name.
POLLUTANTS = {
    "pm2_5": "PM2.5 (fine particles)",
    "pm10": "PM10 (coarse particles)",
    "ozone": "ozone",
    "nitrogen_dioxide": "nitrogen dioxide",
    "sulphur_dioxide": "sulphur dioxide",
    "carbon_monoxide": "carbon monoxide",
}


def _aqi_band(aqi: float) -> tuple[str, str]:
    for upper, category, advice in AQI_BANDS:
        if aqi <= upper:
            return category, advice
    return AQI_BANDS[-1][1], AQI_BANDS[-1][2]


def get_air_quality(location: str, detail: str = "summary") -> dict:
    place = geocode(location)
    data = http_get_json(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": ",".join(
                ["us_aqi"] + [f"us_aqi_{p}" for p in POLLUTANTS] + list(POLLUTANTS)
            ),
            "hourly": "us_aqi",
            "forecast_days": 1,
            "timezone": "auto",
        },
    )
    cur = data["current"]
    if cur.get("us_aqi") is None:
        # [T16] Actionable error: says what happened and what the model can do next.
        raise ToolError(
            f"No air-quality data available for {place_label(place)} right now. "
            "Tell the user it's unavailable; try a nearby larger city if they agree."
        )

    aqi = cur["us_aqi"]
    category, advice = _aqi_band(aqi)
    main = max(POLLUTANTS, key=lambda p: cur.get(f"us_aqi_{p}") or -1)

    # Worst AQI still ahead today. Decision: "rest of today" INCLUDES the hour
    # in progress (it is still happening). A peak that already ended is skipped.
    # ISO strings compare correctly, so plain string comparison works.
    this_hour = cur["time"][:13]  # e.g. "2026-11-30T12"
    hours = [
        (t, v) for t, v in zip(data["hourly"]["time"], data["hourly"]["us_aqi"])
        if v is not None and t[:13] >= this_hour
    ]
    peak_time, peak_aqi = max(hours, key=lambda h: h[1]) if hours else (None, None)
    # If the peak is the hour in progress, its slot starts before local_time
    # (12:00 vs 12:15). Report it as "now" so it never looks like the past.
    if peak_time is not None and peak_time[:13] == this_hour:
        peak_time = f"{cur['time']} (now)"

    # [T13] Readable output: names not codes, stable field names, only what's needed.
    result = {
        "location": place_label(place),
        "local_time": cur["time"],
        "scale": "US EPA AQI (0-500, higher is worse)",
        "aqi": aqi,
        "category": category,                    # [T15] interpreted, not just a number
        "health_advice": advice,
        "main_pollutant": POLLUTANTS[main],
        "rest_of_today_peak_aqi": peak_aqi,
        "rest_of_today_peak_time": peak_time,
        "rest_of_today_peak_category": _aqi_band(peak_aqi)[0] if peak_aqi is not None else None,
    }
    if detail == "full":
        # [T14] Units in the field names, so values can't be misread.
        result["concentrations_ugm3"] = {
            POLLUTANTS[p]: cur.get(p) for p in POLLUTANTS if cur.get(p) is not None
        }
    return result


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(get_air_quality(" ".join(sys.argv[1:]) or "Kuala Lumpur"), indent=2, ensure_ascii=False))
