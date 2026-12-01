"""
The agent loop for Qwen on local Ollama:
    request -> tool_calls -> validate + run -> role:"tool" messages -> repeat

Trace goes to stderr ([tool], [result], [error], [guard]); the answer to stdout.

    python -m agent.qwen_agent "Is the haze bad in KL today?"
    python -m agent.qwen_agent --model qwen3:30b-a3b --think "Weather in Tokyo now and this weekend?"
    python -m agent.qwen_agent --quiet "Can I jog in Shah Alam now?"
"""

import argparse
import datetime
import json
import sys
from dataclasses import dataclass, field

from agent import guards
from agent.ollama_client import DEFAULT_MODEL, NUM_CTX, NUM_PREDICT, OllamaError, chat
from tools.definitions import SYSTEM_PROMPT, TOOLS, run_tool

MAX_NUM_PREDICT = 6144  # one retry with this when a reply is cut off


@dataclass
class AgentResult:
    text: str
    ok: bool = True                   # False = stopped by a guard / error, not a real answer
    stop_reason: str = "answer"       # answer | length | context | repeat | invalid_args | max_turns | ollama
    tool_calls: list[dict] = field(default_factory=list)   # [{"id", "name", "arguments", "is_error"}]
    guard_events: list[str] = field(default_factory=list)


def date_context(today: datetime.date | None = None, label: str | None = None) -> str:
    """'Is Friday good...' depends on today's date. Small models get date
    arithmetic wrong (qwen3:8b called Wed-Fri 'this weekend'), so spell out
    how many days ahead each of the next 7 days is. `label` formats the number,
    e.g. "day_offset={n}" to name the tool parameter directly."""
    today = today or datetime.date.today()
    upcoming = ", ".join(
        f"{d:%A} {d:%Y-%m-%d} ("
        + (label.format(n=n) if label else f"in {n} day{'s' if n > 1 else ''}") + ")"
        for n in range(1, 8)
        for d in [today + datetime.timedelta(days=n)]
    )
    return f"Today is {today:%A}, {today:%Y-%m-%d}. Coming days: {upcoming}."


def system_prompt_with_date(base: str = SYSTEM_PROMPT) -> str:
    return f"{base} {date_context()}"


def ask(
    question: str,
    model: str = DEFAULT_MODEL,
    think: bool = False,
    quiet: bool = False,
    tools: list[dict] = TOOLS,
    system: str | None = None,
    tool_runner=run_tool,
    chat_fn=chat,
    max_turns: int = guards.MAX_TURNS,
) -> AgentResult:
    def log(line: str):
        if not quiet:
            print(f"  {line}", file=sys.stderr)

    result = AgentResult(text="")

    def guard(event: str):
        result.guard_events.append(event)
        log(f"[guard] {event}")

    def stop(reason: str, text: str) -> AgentResult:
        result.ok, result.stop_reason, result.text = False, reason, text
        return result

    messages = [
        {"role": "system", "content": system or system_prompt_with_date()},
        {"role": "user", "content": question},
    ]
    known = {t["function"]["name"] for t in tools}
    budget = guards.ContextBudget(NUM_CTX)
    repeats = guards.RepeatTracker()
    retries = guards.RetryTracker()
    ids = guards.CallIds()

    for _ in range(max_turns):
        # --- one model request, with the truncation guard -------------------
        num_predict = NUM_PREDICT
        while True:
            try:
                response = chat_fn(messages, tools, model=model, think=think, num_predict=num_predict)
            except OllamaError as e:
                return stop("ollama", f"[Ollama error: {e}]")
            if response.get("done_reason") != "length":
                break
            if num_predict >= MAX_NUM_PREDICT:
                guard(f"reply still cut off at num_predict={num_predict}")
                return stop("length", "[Stopped: the model's reply was cut off even with a larger "
                                      "output limit. Try a shorter question or think off.]")
            guard(f"reply cut off (done_reason=length), retrying with num_predict={MAX_NUM_PREDICT}")
            num_predict = MAX_NUM_PREDICT

        # --- context budget -------------------------------------------------
        status = budget.check(response)
        if status == "warn":
            guard(f"context at {budget.used}/{NUM_CTX} tokens (>{guards.CONTEXT_WARN:.0%})")
        elif status == "stop":
            guard(f"context at {budget.used}/{NUM_CTX} tokens (>{guards.CONTEXT_STOP:.0%}), stopping")
            return stop("context", "[Stopped: the conversation is about to overflow the model's context "
                                   "window, and Ollama would silently drop the oldest messages.]")

        msg = response.get("message", {})
        content = msg.get("content") or ""
        calls = [
            {"name": c["function"]["name"], "arguments": c["function"].get("arguments"), "ollama_id": c.get("id")}
            for c in msg.get("tool_calls") or []
        ]

        # --- text tool-call parser --------------------------------------------
        if not calls:
            recovered = guards.parse_text_tool_calls(content, known)
            if recovered:
                guard(f"recovered text tool call: {', '.join(c['name'] for c in recovered)}")
                calls = [dict(c, ollama_id=None) for c in recovered]
                content = ""

        if not calls:
            result.text = guards.strip_thinking(content)
            return result

        # Keep the tool calls in history (without thinking text, to save context).
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {**({"id": c["ollama_id"]} if c["ollama_id"] else {}),
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls
            ],
        })

        # --- run every call; results go back in the same order ----------------
        give_up = None
        for call in calls:
            call_id, name = ids.next(), call["name"]
            args = guards.normalise_arguments(call["arguments"])
            log(f"[tool] {call_id} {name}({json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else args})")

            error = args if isinstance(args, str) else guards.validate_arguments(name, args, tools)
            if error:
                if name not in known:
                    guard(f"unknown tool '{name}'")
                else:
                    guard(f"invalid arguments for {name}")
                if retries.fail(name):
                    give_up = give_up or stop(
                        "invalid_args",
                        f"[Stopped: the model sent invalid arguments to {name} "
                        f"{guards.MAX_ARG_RETRIES + 1} times. Last error: {error}]",
                    )
                content_out, is_error = error, True
            else:
                count = repeats.record(name, args)
                if repeats.exceeded(count):
                    guard(f"{name} called {count}x with the same arguments")
                    give_up = give_up or stop(
                        "repeat",
                        f"[Stopped: the model called {name} with the same arguments {count} times "
                        "without reaching an answer.]",
                    )
                    content_out, is_error = "ERROR: repeated identical call, not run.", True
                else:
                    content_out, is_error = tool_runner(name, args)

            short = content_out if len(content_out) <= 300 else content_out[:300] + "..."
            log(f"[{'error' if is_error else 'result'}] {call_id} {short}")
            result.tool_calls.append({"id": call_id, "name": name, "arguments": args, "is_error": is_error})
            messages.append({"role": "tool", "tool_name": name, "content": content_out})

        if give_up:
            return give_up

    guard(f"max turns ({max_turns}) reached")
    return stop("max_turns", "[Stopped: too many tool-call rounds.]")


def main():
    p = argparse.ArgumentParser(description="Weather / air-quality agent on local Qwen (Ollama).")
    p.add_argument("question", nargs="*")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--think", action="store_true", help="let Qwen think before answering (slower)")
    p.add_argument("--quiet", action="store_true", help="no trace on stderr")
    a = p.parse_args()
    q = " ".join(a.question) or "What's the weather like in Tokyo and in London right now?"
    r = ask(q, model=a.model, think=a.think, quiet=a.quiet)
    print(r.text)
    sys.exit(0 if r.ok else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
