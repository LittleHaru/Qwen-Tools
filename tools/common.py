"""
Shared helpers for every tool in this project: HTTP, place lookup, and the
error type whose message is written for the model to read.

Tool modules (weather.py, air_quality.py, ...) import from here and never
from each other, so each tool can live in its own file without circular imports.
"""

import json
import urllib.parse
import urllib.request


class ToolError(Exception):
    """An anticipated tool failure. Its message goes back to the model, so write
    it as an instruction: what went wrong and what to try next."""


def http_get_json(url: str, params: dict) -> dict:
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(full_url, headers={"User-Agent": "weather-agent-demo"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())
    except Exception as e:
        raise ToolError(f"Data service (Open-Meteo) unreachable ({e}). Try again shortly.") from e


def geocode(location: str) -> dict:
    """Turn a place name into an Open-Meteo place record (name, lat/lon, region, country).

    Open-Meteo's geocoder matches on the place name only, so try the full
    string first, then just the part before the first comma ("Paris, France" -> "Paris").
    """
    candidates = [location.strip()]
    if "," in location:
        candidates.append(location.split(",")[0].strip())
    for name in candidates:
        geo = http_get_json(
            "https://geocoding-api.open-meteo.com/v1/search",
            {"name": name, "count": 1, "language": "en", "format": "json"},
        )
        if geo.get("results"):
            return geo["results"][0]
    raise ToolError(
        f"No place found matching '{location}'. Try a different spelling or just "
        "the city name (e.g. 'Springfield' instead of 'Springfield, IL')."
    )


def place_label(place: dict) -> str:
    """'Shah Alam, Selangor, Malaysia' - lets the model check it got the right place."""
    return ", ".join(p for p in (place.get("name"), place.get("admin1"), place.get("country")) if p)
