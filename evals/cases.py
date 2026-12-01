"""
Tool-choice test cases (copied from the Claude repo's tool_choice_eval.py).

Each case: question -> list of acceptable answers. An answer is the SET of
tool names called on the first turn; frozenset() means "no tool should be called".
"""

NONE = frozenset()
W = frozenset({"get_weather"})
F = frozenset({"get_forecast"})
WF = frozenset({"get_weather", "get_forecast"})
A = frozenset({"get_air_quality"})
WA = frozenset({"get_weather", "get_air_quality"})

CASES = [
    # Clear-cut: present vs future
    ("Is it raining in Kuala Lumpur right now?", [W]),
    ("Will it rain tomorrow in Penang?", [F]),
    ("What's the weather this weekend in Tokyo?", [F]),
    ("Should I bring an umbrella today in Sibu?", [W]),
    # Boundary cases: phrasing that blurs "today" vs "later"
    ("How cold will it get in Ipoh tonight?", [W]),
    ("Can I hang my laundry out this afternoon in Shah Alam?", [W]),
    ("I'm flying to London next Tuesday for 4 days, what should I pack?", [F]),
    ("Weather in Paris today and tomorrow?", [WF]),
    ("Is Friday a good day for a beach trip in Langkawi?", [F]),
    # Neither tool fits: the agent should say so instead of calling something
    ("Was it cold in Berlin last week?", [NONE]),
    ("What will the weather be in Seattle in 2 months?", [NONE]),
    ("What's the capital of Malaysia?", [NONE]),
    # Parallel calls: one place per call
    ("Compare the weather in Rome and Madrid right now.", [W]),
    # Air quality: topic boundary with the weather tools
    ("Is the haze bad in Kuala Lumpur today?", [A]),
    ("What's the PM2.5 level in Delhi right now?", [A]),
    ("Is it a good idea to go jogging outside in Shah Alam now?", [WA]),
    # Vague: either reading is defensible
    ("What's the weather like in Bangkok?", [W, WF]),
]


# Argument-quality checks (Phase 3): on top of choosing the right tool, did the
# model fill the arguments sensibly? calls = [(tool_name, arguments_dict), ...].
# Returns None if fine, else a short problem description.
def _rome_madrid(calls):
    locs = sorted(str(a.get("location", "")).split(",")[0].strip().lower() for _, a in calls)
    if locs != ["madrid", "rome"]:
        return f"expected two calls (Rome, Madrid), got locations {locs}"


def _pm25_full(calls):
    if not any(a.get("detail") == "full" for n, a in calls if n == "get_air_quality"):
        return "asked about PM2.5 but detail != 'full'"


def _days_until(weekday: int, today=None) -> int:
    """Days ahead of the next given weekday (Mon=0), never today: 1..7."""
    import datetime
    today = today or datetime.date.today()
    return (weekday - today.weekday() - 1) % 7 + 1


def covered_days(calls) -> set[int]:
    """Which day offsets (0 = today) the calls fetch, for any tool shape:
      get_weather(location)                 -> {0}
      get_forecast(location, days)          -> {1..days}       (starts tomorrow)
      get_weather(location, day_offset, days) (merged variant) -> {offset..offset+days-1}"""
    from evals.variants import dates_to_offsets
    covered = set()
    for n, a in dates_to_offsets(calls):
        if not isinstance(a, dict):
            continue
        days = a.get("days", 1) if isinstance(a.get("days", 1), int) else 0
        if n == "get_forecast":
            covered |= set(range(1, days + 1))
        elif n == "get_weather":
            offset = a.get("day_offset", 0) if isinstance(a.get("day_offset", 0), int) else 0
            covered |= set(range(offset, offset + max(days, 1)))
    return covered


def _covers(target):
    """target() -> set of day offsets the user asked about. Too many days is
    fine (just extra data); missing a requested day is a problem."""
    def check(calls):
        need, got = target(), covered_days(calls)
        missing = sorted(need - got)
        if missing:
            return f"misses day offset(s) {missing}: asked for {sorted(need)}, fetched {sorted(got)}"
    return check


ARG_CHECKS = {
    "Compare the weather in Rome and Madrid right now.": _rome_madrid,
    "What's the PM2.5 level in Delhi right now?": _pm25_full,
    "Will it rain tomorrow in Penang?": _covers(lambda: {1}),
    "Weather in Paris today and tomorrow?": _covers(lambda: {0, 1}),
    # Date arithmetic: depends on today's date, which only date-aware variants are told.
    "What's the weather this weekend in Tokyo?": _covers(lambda: {_days_until(5), _days_until(6)}),  # Sat+Sun
    "Is Friday a good day for a beach trip in Langkawi?": _covers(lambda: {_days_until(4)}),
    "I'm flying to London next Tuesday for 4 days, what should I pack?":
        _covers(lambda: set(range(_days_until(1), _days_until(1) + 4))),
}
