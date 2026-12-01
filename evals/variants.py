"""
Description variants for the tool-choice eval. Every variant uses the SAME
parameter schemas (tools/definitions.py), so scores compare descriptions and
prompts only - except 'merged', which deliberately changes the tool set.

  claude_baseline  the Claude repo's text, unchanged (frozen copy - never edit)
  vague            same names and schemas, one-line descriptions
  (Phase 4 variants are added below the baseline, one change at a time.)
"""

from dataclasses import dataclass, field

from tools import definitions
from tools.definitions import FORECAST_PARAMS, build_tools, function_tool


@dataclass
class Variant:
    tools: list[dict]
    system: str
    with_date: bool = False                   # append today's date + day table to the system prompt
    date_label: str | None = None             # how the day table labels N, e.g. 'days={n}'
    classify: callable = None                 # maps calls -> tool-name set (for non-standard tool sets)
    notes: str = ""


# ---------------------------------------------------------------------------
# claude_baseline: frozen copy of the Claude repo's descriptions + system prompt
# ---------------------------------------------------------------------------
CLAUDE_DESCRIPTIONS = {
    "get_weather": (
        "Get the current weather and today's forecast for a place. "
        "Call this when the user asks about weather right now, tonight, or later today - "
        "temperature, rain, wind, or what to wear or bring today. Do not guess weather from memory. "
        "Accepts a city name (optionally with country, e.g. 'Paris, France'). "
        "Returns JSON with the resolved location name (check it matches what the "
        "user meant), current conditions, and today's high/low and rain chance. "
        "Covers today only: for tomorrow or any later day use get_forecast instead. "
        "For haze, pollution, or air quality use get_air_quality. "
        "Neither weather tool has historical weather."
    ),
    "get_forecast": (
        "Get a day-by-day weather forecast for a place, starting TOMORROW, up to 14 days ahead. "
        "Call this when the user asks about tomorrow, a specific future date or weekday, "
        "'this weekend', 'next week', or what to pack for an upcoming trip. "
        "Does NOT include today or current conditions - use get_weather for those "
        "(call both if the user asks about today and later days). "
        "Cannot see further than 14 days ahead and has no historical weather. "
        "Returns JSON with the resolved location name and one entry per day: date, weekday, "
        "conditions, high/low, rain chance, and expected rainfall."
    ),
    "get_air_quality": (
        "Get current air quality and the worst air quality expected for the rest of today for a place. "
        "Call this when the user asks about air quality, pollution, haze, smog, "
        "or whether it is safe to exercise, jog, or let children play outside because of the air. "
        "It does not cover rain, temperature, or wind - use get_weather for those "
        "(call both if the user's decision depends on weather and air, e.g. 'can I go for a run?'). "
        "Covers today only. Scores use the US EPA AQI scale (0-500, higher is worse), "
        "which is not the same as Malaysia's API index or other national scales - "
        "say which scale you are quoting. Values are modelled estimates, not station readings. "
        "Returns the resolved location (check it matches what the user meant), the AQI with a "
        "plain-language category and health advice, the main pollutant, and the peak AQI and hour "
        "for the rest of today."
    ),
}

CLAUDE_SYSTEM = (
    "You are a helpful weather and air-quality assistant. Use the tools for any weather "
    "or air-quality question rather than relying on memory. If a tool resolves a location that "
    "doesn't seem to match what the user meant, say so. Keep answers short and practical."
)

VAGUE_DESCRIPTIONS = {
    "get_weather": "Gets weather.",
    "get_forecast": "Gets forecast.",
    "get_air_quality": "Gets air quality.",
}

# ---------------------------------------------------------------------------
# Phase 4: Qwen-specific descriptions (style rules Q1-Q6 in the README).
# Each step adds ONE change to the previous one, so its effect can be measured.
# ---------------------------------------------------------------------------
# Step 1 - Q1 USE FOR / NOT FOR first, Q3 short (< 60 words), Q6 name neighbours.
QWEN_STYLE = {
    "get_weather": (
        "USE FOR: weather right now, tonight, or later TODAY - temperature, rain, wind, what to wear. "
        "NOT FOR: tomorrow or any later day (use get_forecast); air quality or haze (use get_air_quality); "
        "past weather (no tool has it). "
        "Returns current conditions plus today's high/low and rain chance for the resolved location."
    ),
    "get_forecast": (
        "USE FOR: tomorrow up to 14 days ahead - a weekday, a date, 'this weekend', 'next week', "
        "packing for a trip. "
        "NOT FOR: today or now (use get_weather; call both for 'today and tomorrow'); past weather or "
        "more than 14 days ahead (no tool has it - tell the user). "
        "Returns one entry per day, starting tomorrow."
    ),
    "get_air_quality": (
        "USE FOR: air quality, pollution, haze, smog, PM2.5, or whether the air is safe for exercise "
        "or children outdoors. "
        "NOT FOR: rain, temperature, wind (use get_weather; call BOTH for 'can I go for a run now?'). "
        "Today only. US EPA AQI (0-500), not Malaysia's API index - say which scale you quote."
    ),
}

# Step 2 - Q2: one example call per description.
EXAMPLES = {
    "get_weather": " Example: 'Is it raining in Ipoh?' -> get_weather(location='Ipoh')",
    "get_forecast": " Example: 'Rain in Penang on Saturday?' -> get_forecast(location='Penang', "
                    "days=<days until Saturday>)",
    "get_air_quality": " Example: 'Is the haze bad in Klang?' -> get_air_quality(location='Klang')",
}
QWEN_STYLE_EXAMPLE = {n: d + EXAMPLES[n] for n, d in QWEN_STYLE.items()}

# Step 4 - worked examples in the system prompt. Deliberately NOT the eval's own
# questions (different cities and phrasing), so this tests generalisation.
FEWSHOT = (
    " Examples of choosing tools:"
    " 'Ipoh now and on Friday?' -> get_weather(location='Ipoh') AND get_forecast(location='Ipoh', days=<days until Friday>)."
    " 'Going to Bali next Monday for 3 days' -> ONLY get_forecast, with days reaching the LAST day of the trip."
    " 'Was it hot in Melaka yesterday?' -> no tool; say past weather is not available."
)


# Experiment - Q4/Q5: merge get_weather + get_forecast into one tool, so the
# model no longer has to choose between them. Removes a choice instead of
# describing it better.
MERGED_WEATHER = function_tool(
    "get_weather",
    "USE FOR: any weather from now up to 14 days ahead - temperature, rain, wind, what to wear or pack. "
    "NOT FOR: air quality or haze (use get_air_quality); past weather or more than 14 days ahead "
    "(no tool has it - tell the user). "
    "Example: 'Rain in Ipoh tomorrow?' -> get_weather(location='Ipoh', day_offset=1)",
    {
        "location": FORECAST_PARAMS["location"],
        "day_offset": {
            "type": "integer", "minimum": 0, "maximum": 14,
            "description": "First day to return: 0 = today (includes current conditions, default), "
                           "1 = tomorrow, up to 14.",
        },
        "days": {
            "type": "integer", "minimum": 1, "maximum": 14,
            "description": "How many consecutive days to return from day_offset. Default 1.",
        },
        "units": FORECAST_PARAMS["units"],
    },
    ["location"],
)


def classify_merged(calls) -> frozenset:
    """Map merged calls back onto the eval's tool names: a call covering today
    counts as get_weather, one covering later days as get_forecast."""
    names = set()
    for n, a in calls:
        if n != "get_weather" or not isinstance(a, dict):
            names.add(n)
            continue
        offset, days = a.get("day_offset", 0) or 0, a.get("days", 1) or 1
        if offset == 0:
            names.add("get_weather")
        if offset > 0 or days > 1:
            names.add("get_forecast")
    return frozenset(names)


# Step 6 - same merged tool, but the start day is a DATE the model copies from
# the day table, not a count it has to work out.
MERGED_DATES_WEATHER = function_tool(
    "get_weather",
    "USE FOR: any weather from now up to 14 days ahead - temperature, rain, wind, what to wear or pack. "
    "NOT FOR: air quality or haze (use get_air_quality); past weather or more than 14 days ahead "
    "(no tool has it - tell the user). "
    "Example: 'Rain in Ipoh on Saturday?' -> get_weather(location='Ipoh', start_date=<Saturday's date>)",
    {
        "location": FORECAST_PARAMS["location"],
        "start_date": {
            "type": "string", "format": "date",
            "description": "First day to return, YYYY-MM-DD. Omit for today (includes current conditions). "
                           "Take the date from the calendar in the system prompt.",
        },
        "days": {
            "type": "integer", "minimum": 1, "maximum": 14,
            "description": "How many consecutive days to return from start_date. Default 1.",
        },
        "units": FORECAST_PARAMS["units"],
    },
    ["location"],
)


def dates_to_offsets(calls):
    """start_date -> day_offset, so the merged classifier and checks apply."""
    import datetime
    out = []
    for n, a in calls:
        if isinstance(a, dict) and "start_date" in a:
            a = dict(a)
            try:
                d = datetime.date.fromisoformat(str(a.pop("start_date")))
                a["day_offset"] = (d - datetime.date.today()).days
            except ValueError:
                a["day_offset"] = -99
        out.append((n, a))
    return out


def _merged_tools(descriptions):
    air = [t for t in build_tools(descriptions) if t["function"]["name"] == "get_air_quality"]
    return [MERGED_WEATHER] + air


VARIANTS: dict[str, Variant] = {
    "claude_baseline": Variant(build_tools(CLAUDE_DESCRIPTIONS), CLAUDE_SYSTEM,
                               notes="Claude repo text, unchanged"),
    "vague": Variant(build_tools(VAGUE_DESCRIPTIONS), CLAUDE_SYSTEM,
                     notes="one-line descriptions"),
    # Control: baseline + date only, to separate the date's effect from the description changes.
    "claude_baseline_date": Variant(build_tools(CLAUDE_DESCRIPTIONS), CLAUDE_SYSTEM, with_date=True,
                                    notes="baseline + today's date and day table"),
    "qwen_style": Variant(build_tools(QWEN_STYLE), CLAUDE_SYSTEM,
                          notes="step 1: Q1 USE FOR/NOT FOR, Q3 short, Q6 neighbours"),
    "qwen_style_example": Variant(build_tools(QWEN_STYLE_EXAMPLE), CLAUDE_SYSTEM,
                                  notes="step 2: + Q2 example call"),
    "qwen_style_example_date": Variant(build_tools(QWEN_STYLE_EXAMPLE), CLAUDE_SYSTEM, with_date=True,
                                       notes="step 3: + date and day table"),
    "qwen_fewshot": Variant(build_tools(QWEN_STYLE_EXAMPLE), CLAUDE_SYSTEM + FEWSHOT, with_date=True,
                            notes="step 4: + worked examples in system prompt"),
    "merged": Variant(_merged_tools(QWEN_STYLE_EXAMPLE), CLAUDE_SYSTEM, with_date=True,
                      classify=classify_merged,
                      notes="experiment: get_weather(location, day_offset, days) replaces both weather tools"),
    "merged_dates": Variant([MERGED_DATES_WEATHER] + _merged_tools(QWEN_STYLE_EXAMPLE)[1:], CLAUDE_SYSTEM,
                            with_date=True, classify=lambda calls: classify_merged(dates_to_offsets(calls)),
                            notes="step 6: merged with start_date (copied from the day table) instead of day_offset"),
    # Whatever is live in tools/definitions.py right now (what the agent uses).
    "active": Variant(definitions.TOOLS, definitions.SYSTEM_PROMPT, with_date=True, classify=classify_merged,
                      notes="the promoted tool set in tools/definitions.py"),
    # Step 5 - the day table names the tool parameter ('days=4') instead of 'in 4 days'.
    "qwen_daytable": Variant(build_tools(QWEN_STYLE_EXAMPLE), CLAUDE_SYSTEM, with_date=True,
                             date_label="get_forecast days={n}",
                             notes="step 5: day table labelled with get_forecast's days value"),
    "merged_daytable": Variant(_merged_tools(QWEN_STYLE_EXAMPLE), CLAUDE_SYSTEM, with_date=True,
                               date_label="day_offset={n}", classify=classify_merged,
                               notes="merged + day table labelled with day_offset"),
}
