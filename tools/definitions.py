"""
What the model knows about each tool, in OpenAI function format
({"type": "function", "function": {...}}), which Ollama's /api/chat accepts natively.
Also the dispatch table (TOOL_FUNCTIONS) and run_tool().

This is the ACTIVE tool set: the agent (agent/qwen_agent.py) and the MCP server
(mcp_server.py) both read from here. Description variants for experiments live in
evals/variants.py; the winner of the Phase 4 eval gets promoted into this file.

Rule: nothing under tools/ imports from agent/, evals/ or any model SDK.

Tool-writing checklist (from the Claude repo):
  T1 clear verb_noun name     T5 limits & quirks          T9  optional + stated default
  T2 one-line summary         T6 describes the output     T10 output-size control
  T3 when to call (triggers)  T7 param descriptions+eg    T11 minimal 'required'
  T4 when NOT to call         T8 enums for fixed choices  T12 no extra fields (validated
                                                              by agent/guards.py here, since
                                                              Ollama has no strict mode)
  Implementation side (tools/*.py): T13 readable output, T14 units in field names,
  T15 interpreted values, T16 actionable errors.

Qwen additions (each one a hypothesis until the eval confirms it - see README):
  Q1 lead with USE FOR / NOT FOR     Q4 fewer params, enums, defaults
  Q2 one example call                Q5 show as few tools as possible
  Q3 short (< ~60 words)             Q6 name neighbouring tools explicitly
"""

import json

from tools.air_quality import get_air_quality
from tools.common import ToolError
from tools.weather import get_weather_days


def function_tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Build one tool in OpenAI function format. additionalProperties=False is
    enforced by our own validator (agent/guards.py), not by Ollama."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


# ---------------------------------------------------------------------------
# Parameter schemas for the ORIGINAL two-tool shape (get_weather + get_forecast).
# Shared by every description variant, so an eval compares
# descriptions only. Unlike Claude's strict mode, jsonschema can enforce
# minimum/maximum, so days gets a real 1-14 range.
# ---------------------------------------------------------------------------
UNITS = {
    "type": "string",
    "enum": ["celsius", "fahrenheit"],
    "description": "Temperature units. Default 'celsius'; use 'fahrenheit' for US users or if asked.",
}

WEATHER_PARAMS = {
    "location": {
        "type": "string",
        "description": "City name, optionally with country or region, e.g. 'Seattle' or 'Sydney, Australia'.",
    },
    "units": UNITS,
}

FORECAST_PARAMS = {
    "location": {
        "type": "string",
        "description": "City name, optionally with country or region, e.g. 'Penang' or 'Kyoto, Japan'.",
    },
    "days": {
        "type": "integer",
        "minimum": 1,
        "maximum": 14,
        "description": (
            "How many days to return, starting tomorrow, from 1 to 14. "
            "Use 1 for 'tomorrow'; use enough days to reach the latest date the user mentions."
        ),
    },
    "units": UNITS,
}

AIR_QUALITY_PARAMS = {
    "location": {
        "type": "string",
        # [T7] Every parameter has a description WITH an example value.
        "description": "City name, optionally with country or region, e.g. 'Kuala Lumpur' or 'Delhi, India'.",
    },
    "detail": {
        "type": "string",
        # [T8] enum for a fixed set of choices. [T9] default stated. [T10] output-size control.
        "enum": ["summary", "full"],
        "description": (
            "How much detail to return. 'summary' (default): AQI, category, advice, main pollutant, "
            "and the peak for the rest of today. 'full': also per-pollutant concentrations in µg/m³. "
            "Use 'full' only if the user asks about specific pollutants such as PM2.5 or ozone."
        ),
    },
}

# [T11] Only truly required inputs are required.
REQUIRED = {
    "get_weather": ["location"],
    "get_forecast": ["location", "days"],
    "get_air_quality": ["location"],
}
PARAMS = {
    "get_weather": WEATHER_PARAMS,
    "get_forecast": FORECAST_PARAMS,
    "get_air_quality": AIR_QUALITY_PARAMS,
}


def build_tools(descriptions: dict[str, str]) -> list[dict]:
    """Tool list for a {tool_name: description} mapping (same schemas every time)."""
    return [function_tool(n, d, PARAMS[n], REQUIRED[n]) for n, d in descriptions.items()]


# Merged weather tool (Phase 4 winner): one tool for now .. 14 days ahead.
WEATHER_DAYS_PARAMS = {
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
    "units": UNITS,
}


# ---------------------------------------------------------------------------
# ACTIVE tool set - what the agent and the MCP server use.
# Started as the Claude text unchanged (now frozen as evals/variants.py
# 'claude_baseline'). Phase 4 winner promoted 2026-12-01: the 'merged' variant
# (get_weather + get_forecast -> one get_weather(location, day_offset, days))
# with Qwen-style descriptions (Q1 USE FOR/NOT FOR, Q2 example, Q3 short,
# Q6 neighbours). Scores in MODELS.md. Re-measure with --variant active.
# ---------------------------------------------------------------------------
DESCRIPTIONS = {
    # [T1] name  [T3] triggers  [T4] when not  [T5] limits  + Q1/Q2/Q3/Q6
    "get_weather": (
        "USE FOR: any weather from now up to 14 days ahead - temperature, rain, wind, what to wear or pack. "
        "NOT FOR: air quality or haze (use get_air_quality); past weather or more than 14 days ahead "
        "(no tool has it - tell the user). "
        "Example: 'Rain in Ipoh tomorrow?' -> get_weather(location='Ipoh', day_offset=1)"
    ),
    "get_air_quality": (
        "USE FOR: air quality, pollution, haze, smog, PM2.5, or whether the air is safe for exercise "
        "or children outdoors. "
        "NOT FOR: rain, temperature, wind (use get_weather; call BOTH for 'can I go for a run now?'). "
        "Today only. US EPA AQI (0-500), not Malaysia's API index - say which scale you quote. "
        "Example: 'Is the haze bad in Klang?' -> get_air_quality(location='Klang')"
    ),
}
ACTIVE_PARAMS = {"get_weather": WEATHER_DAYS_PARAMS, "get_air_quality": AIR_QUALITY_PARAMS}
ACTIVE_REQUIRED = {"get_weather": ["location"], "get_air_quality": ["location"]}

SYSTEM_PROMPT = (
    "You are a helpful weather and air-quality assistant. Use the tools for any weather "
    "or air-quality question rather than relying on memory. If a tool resolves a location that "
    "doesn't seem to match what the user meant, say so. Keep answers short and practical."
)

TOOLS = [function_tool(n, d, ACTIVE_PARAMS[n], ACTIVE_REQUIRED[n]) for n, d in DESCRIPTIONS.items()]

# Dispatch table: tool name -> Python function. (tools.weather.get_weather and
# get_forecast - the copied two-tool versions - stay importable but unused.)
TOOL_FUNCTIONS = {
    "get_weather": get_weather_days,
    "get_air_quality": get_air_quality,
}


def run_tool(name: str, arguments: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (content, is_error). Arguments should already
    be validated (agent/guards.py); this is the last line of defence."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"ERROR: no tool named '{name}'. Available: {', '.join(TOOL_FUNCTIONS)}.", True
    try:
        # ensure_ascii=False: the model sees '°C', not '°C'.
        return json.dumps(func(**arguments), ensure_ascii=False), False
    except ToolError as e:
        return f"ERROR: {e}", True  # actionable message written for the model
    except Exception as e:
        return f"ERROR: unexpected failure in {name} ({type(e).__name__}). Try again or tell the user.", True
