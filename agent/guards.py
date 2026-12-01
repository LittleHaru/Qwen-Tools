"""
The guard layer: code that rebuilds what Claude's API guaranteed for free.

| Guard                  | Replaces (Claude)            | Here                                   |
|------------------------|------------------------------|----------------------------------------|
| validate_arguments     | strict: true                 | jsonschema check + actionable error    |
| parse_text_tool_calls  | reliable tool_use blocks     | recover calls written as plain text    |
| unknown tool           | (rare with Claude)           | handled inside validate_arguments      |
| truncation check       | stop_reason: max_tokens      | in the loop: done_reason == "length"   |
| ContextBudget          | context-too-long errors      | Ollama silently drops old messages!    |
| RepeatTracker          | Claude rarely loops          | same call 3x -> stop                   |
| RetryTracker           | strict: true (no retries)    | <= 2 retries of invalid args per tool  |
| CallIds                | tool_use_id                  | our own IDs for tracing                |
| max turns              | same                         | in the loop: 10 rounds                 |
"""

import itertools
import json
import re

from jsonschema import Draft202012Validator

MAX_TURNS = 10
MAX_ARG_RETRIES = 2       # invalid arguments allowed to be retried this many times per tool
REPEAT_LIMIT = 3          # same tool + same arguments this many times -> stop
CONTEXT_WARN = 0.80
CONTEXT_STOP = 0.95


# ---------------------------------------------------------------------------
# Schema validation (replaces strict: true)
# ---------------------------------------------------------------------------
def _schema_hint(schema: dict) -> str:
    """Short 'what we expected' text for one property schema."""
    parts = [schema.get("type", "value")]
    if "enum" in schema:
        parts = ["one of " + ", ".join(repr(v) for v in schema["enum"])]
    if "minimum" in schema or "maximum" in schema:
        parts.append(f"from {schema.get('minimum', '-inf')} to {schema.get('maximum', 'inf')}")
    if "description" in schema:
        parts.append(f"({schema['description']})")
    return " ".join(str(p) for p in parts)


def normalise_arguments(arguments) -> dict | str:
    """Qwen sometimes sends arguments as a JSON string instead of an object.
    Returns a dict, or an error string if it can't be turned into one."""
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            return "ERROR: arguments are not valid JSON. Send them as a JSON object."
    if not isinstance(arguments, dict):
        return f"ERROR: arguments must be a JSON object, got {type(arguments).__name__}."
    return arguments


def validate_arguments(name: str, arguments: dict, tools: list[dict]) -> str | None:
    """None if the call is valid, else an ERROR message written for the model."""
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    if name not in by_name:
        return f"ERROR: no tool named '{name}'. Available: {', '.join(by_name)}."
    schema = by_name[name]["parameters"]
    errors = sorted(Draft202012Validator(schema).iter_errors(arguments), key=lambda e: list(e.path))
    if not errors:
        return None
    props = schema.get("properties", {})
    lines = []
    for err in errors:
        if err.validator == "required":
            field = err.message.split("'")[1]
            problem = "is required but missing"
        elif err.validator == "additionalProperties":
            extra = sorted(set(err.instance) - set(props))
            field = ", ".join(extra)
            problem = f"is not a parameter of {name}. Allowed: {', '.join(props)}"
            lines.append(f"{field} {problem}.")
            continue
        else:
            field = ".".join(str(p) for p in err.path) or "arguments"
            problem = f"has invalid value {err.instance!r} ({err.message})"
        hint = _schema_hint(props[field]) if field in props else ""
        lines.append(f"{field} {problem}." + (f" Expected: {hint}" if hint else ""))
    return "ERROR: " + " ".join(lines) + " Fix the arguments and call again."


# ---------------------------------------------------------------------------
# Text tool-call parser (replaces reliable tool_use blocks)
# ---------------------------------------------------------------------------
_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_THINK_TAG = re.compile(r"<think>.*?</think>", re.DOTALL)


def _json_objects(text: str):
    """Yield every top-level JSON object found anywhere in text."""
    decoder = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            yield obj
        i = text.find("{", end)


def parse_text_tool_calls(content: str, known_tools: set[str]) -> list[dict]:
    """If the model wrote its tool call as text instead of a tool_calls entry,
    recover it. Accepts <tool_call>{...}</tool_call> or a bare
    {"name": ..., "arguments": ...}. Only names of real tools count, so normal
    JSON in an answer isn't mistaken for a call. Returns [{"name", "arguments"}]."""
    if not content:
        return []
    content = _THINK_TAG.sub("", content)
    tagged = _TOOL_CALL_TAG.findall(content)
    sources = tagged if tagged else [content]
    calls = []
    for src in sources:
        for obj in _json_objects(src):
            name = obj.get("name") or obj.get("function", {}).get("name")
            args = obj.get("arguments", obj.get("parameters", obj.get("function", {}).get("arguments", {})))
            if name in known_tools:
                calls.append({"name": name, "arguments": args})
    return calls


def strip_thinking(content: str) -> str:
    """Remove any <think>...</think> block that leaked into the answer."""
    return _THINK_TAG.sub("", content or "").strip()


# ---------------------------------------------------------------------------
# Context budget (Ollama drops old messages silently past num_ctx)
# ---------------------------------------------------------------------------
class ContextBudget:
    def __init__(self, num_ctx: int):
        self.num_ctx = num_ctx
        self.warned = False

    def check(self, response: dict) -> str:
        """'ok', 'warn' (first time past 80%) or 'stop' (past 95%).
        Uses prompt_eval_count + eval_count: what the NEXT request will carry."""
        used = response.get("prompt_eval_count", 0) + response.get("eval_count", 0)
        self.used = used
        if used >= CONTEXT_STOP * self.num_ctx:
            return "stop"
        if used >= CONTEXT_WARN * self.num_ctx and not self.warned:
            self.warned = True
            return "warn"
        return "ok"


# ---------------------------------------------------------------------------
# Loop protection
# ---------------------------------------------------------------------------
class RepeatTracker:
    """Counts identical calls (same tool + same arguments) in one conversation."""

    def __init__(self, limit: int = REPEAT_LIMIT):
        self.limit = limit
        self.counts: dict[str, int] = {}

    def record(self, name: str, arguments: dict) -> int:
        key = name + json.dumps(arguments, sort_keys=True)
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    def exceeded(self, count: int) -> bool:
        return count >= self.limit


class RetryTracker:
    """Counts invalid-argument attempts per tool. The first invalid call isn't
    a retry; after MAX_ARG_RETRIES more invalid attempts we give up."""

    def __init__(self, max_retries: int = MAX_ARG_RETRIES):
        self.max_retries = max_retries
        self.failures: dict[str, int] = {}

    def fail(self, name: str) -> bool:
        """Record a failure. True if the tool has now used up its retries."""
        self.failures[name] = self.failures.get(name, 0) + 1
        return self.failures[name] > self.max_retries


class CallIds:
    """Our own call IDs for tracing (Ollama matches results by order + tool_name)."""

    def __init__(self):
        self._n = itertools.count(1)

    def next(self) -> str:
        return f"call_{next(self._n)}"
