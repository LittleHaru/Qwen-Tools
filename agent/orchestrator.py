"""
The orchestrator: decides which model answers each question. It tries the
fast model first and escalates only when the answer looks unreliable.

    0. date arithmetic needed (weekday names, 'weekend', 'next ...')?
       -> go straight to the fallback: the Phase 4 eval showed qwen3:8b gets
          relative dates wrong whatever the descriptions say, and a wrong
          day_offset can't be detected afterwards (it's valid, just wrong).
    1. try qwen3:8b (think off)
      -> escalate to the fallback (default qwen3:30b-a3b, thinking on) if:
         - no tool call although the question looks like a weather/air question
         - invalid arguments after the guard's retries (or, first turn: invalid at all)
         - any other error / guard stop

The fallback's answer is accepted as is (no second escalation).

    python -m agent.orchestrator "Is Friday good for the beach in Langkawi?"
    python -m agent.orchestrator --fallback qwen3:8b --fallback-think "..."   # same model, thinking on
"""

"PS, this is not a full orchestrator it is merely a small one to determine which qwen model will be used"

import argparse
import re
import sys

from agent import guards
from agent.ollama_client import OllamaError
from agent.qwen_agent import AgentResult, ask

PRIMARY = ("qwen3:8b", False)
FALLBACK = ("qwen3:30b-a3b", True)   # always thinks: see ollama_client.ALWAYS_THINK

# Cheap "is this a question for our tools?" check. Deliberately broad: a false
# positive only costs one escalation; a false negative skips a needed one.
_TOOL_WORDS = re.compile(
    r"\b(weather|forecast|rain\w*|umbrella|temperature|hot|cold|warm|wind\w*|snow\w*|sunny|cloud\w*|storm\w*|"
    r"humid\w*|degrees?|wear|pack|laundry|beach|tonight|tomorrow|weekend|haze|hazy|smog|pollution|"
    r"air|aqi|pm2\.?5|pm10|ozone|jog\w*|run|running|exercise|outside|outdoors?)\b",
    re.IGNORECASE,
)


def looks_like_tool_question(question: str) -> bool:
    return bool(_TOOL_WORDS.search(question))


_DATE_WORDS = re.compile(
    # 'may' left out on purpose: "May I go jogging?" is not a date.
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend|next|"
    r"in \d+ days|\d{1,2}(st|nd|rd|th)|january|february|march|april|june|july|"
    r"august|september|october|november|december)\b",
    re.IGNORECASE,
)


def needs_date_reasoning(question: str) -> bool:
    """Relative dates beyond 'today/tonight/tomorrow' - where 8b miscounts."""
    return bool(_DATE_WORDS.search(question))


def _why_escalate(question: str, calls: list, invalid: bool, failed: bool) -> str | None:
    if failed:
        return "primary model stopped on a guard or error"
    if invalid:
        return "invalid tool arguments"
    if not calls and looks_like_tool_question(question):
        return "no tool call for a weather/air question"
    return None


def orchestrate(question: str, primary=PRIMARY, fallback=FALLBACK, quiet=False) -> tuple[AgentResult, str]:
    """Full agent run, with the orchestrator choosing the model. Returns (result, path) where path is e.g.
    'qwen3:8b' or 'qwen3:8b -> qwen3:30b-a3b (no tool call ...)'."""
    def log(line):
        if not quiet:
            print(f"  [orchestrator] {line}", file=sys.stderr)

    p_model, p_think = primary
    f_model, f_think = fallback
    if needs_date_reasoning(question):
        log(f"date reasoning needed, going straight to {f_model}")
        return ask(question, model=f_model, think=f_think, quiet=quiet), f"{f_model} (date reasoning)"
    log(f"trying {p_model}{' (think)' if p_think else ''}")
    r = ask(question, model=p_model, think=p_think, quiet=quiet)
    # Invalid arguments that survived the guard's retries end the run with
    # stop_reason "invalid_args", so they're covered by the "not r.ok" check.
    reason = _why_escalate(question, r.tool_calls, r.stop_reason == "invalid_args", not r.ok)
    if not reason:
        log(f"answered by {p_model}")
        return r, p_model
    log(f"escalating to {f_model}{' (think)' if f_think else ''}: {reason}")
    r2 = ask(question, model=f_model, think=f_think, quiet=quiet)
    return r2, f"{p_model} -> {f_model} ({reason})"


def orchestrate_first_turn(question: str, variant, primary=PRIMARY, fallback=FALLBACK):
    """Eval version: first-turn tool choice only, tools never executed.
    Returns (calls, how) like evals.tool_choice_eval.first_turn_calls; 'how' is
    prefixed with the path taken, e.g. 'escalated:native'."""
    from evals.tool_choice_eval import first_turn_calls  # evals may import agent, not the reverse at load time

    if needs_date_reasoning(question):
        orchestrate_first_turn.stats["fallback_direct"] += 1
        return first_turn_calls(variant, question, fallback[0], fallback[1])
    calls, how = first_turn_calls(variant, question, primary[0], primary[1])
    invalid = any(
        isinstance(a, str) or guards.validate_arguments(n, a, variant.tools)
        for n, a in calls
    ) if not variant.classify else False
    reason = _why_escalate(question, calls, invalid, how == "cut off")
    if not reason:
        orchestrate_first_turn.stats["primary"] += 1
        return calls, how
    orchestrate_first_turn.stats["escalated"] += 1
    calls, how = first_turn_calls(variant, question, fallback[0], fallback[1])
    return calls, how


orchestrate_first_turn.stats = {"primary": 0, "escalated": 0, "fallback_direct": 0}


def main():
    p = argparse.ArgumentParser(description="Weather agent with an orchestrator choosing the model.")
    p.add_argument("question", nargs="*")
    p.add_argument("--primary", default=PRIMARY[0])
    p.add_argument("--fallback", default=FALLBACK[0])
    p.add_argument("--fallback-think", action="store_true")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    q = " ".join(a.question) or "Is Friday a good day for a beach trip in Langkawi?"
    try:
        r, path = orchestrate(q, (a.primary, False), (a.fallback, a.fallback_think), quiet=a.quiet)
    except OllamaError as e:
        sys.exit(f"Ollama error: {e}")
    print(r.text)
    print(f"[path] {path}", file=sys.stderr)
    sys.exit(0 if r.ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
