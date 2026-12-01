"""
Tool-choice eval: does Qwen pick the right tool(s) for each question?

For each case we send ONE request and record which tools the model asks for on
its first turn. Tools are never executed, so this measures the *choice* only.
Qwen's answers vary between runs, so every case is repeated and we report a
PASS RATE per case; the score is the sum of pass rates (max = number of cases).

    python -m evals.tool_choice_eval                                # claude_baseline, qwen3:8b, think off, 3 repeats
    python -m evals.tool_choice_eval --variant claude_baseline vague --think off on
    python -m evals.tool_choice_eval --variant all --model qwen3:8b qwen3:30b-a3b --repeats 5
    python -m evals.tool_choice_eval --orchestrator                 # run the cases through agent/orchestrator.py

Results are also saved as JSON under evals/results/.
"""

import argparse
import datetime
import json
import pathlib
import sys
import time

from agent import guards
from agent.ollama_client import OllamaError, chat
from agent.qwen_agent import date_context
from evals.cases import ARG_CHECKS, CASES
from evals.variants import VARIANTS

RESULTS_DIR = pathlib.Path(__file__).parent / "results"


def first_turn_calls(variant, question, model, think):
    """One request. Returns (calls, how) where calls = [(name, args)] and how
    is 'native', 'text' (recovered by the guard parser), 'none' or 'cut off'."""
    system = variant.system + (" " + date_context(label=variant.date_label) if variant.with_date else "")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    r = chat(messages, variant.tools, model=model, think=think, num_predict=4096 if think else 2048)
    msg = r.get("message", {})
    calls = [(c["function"]["name"], guards.normalise_arguments(c["function"].get("arguments")))
             for c in msg.get("tool_calls") or []]
    if calls:
        return calls, "native"
    known = {t["function"]["name"] for t in variant.tools}
    recovered = guards.parse_text_tool_calls(msg.get("content", ""), known)
    if recovered:
        return [(c["name"], guards.normalise_arguments(c["arguments"])) for c in recovered], "text"
    return [], "cut off" if r.get("done_reason") == "length" else "none"


def names_of(variant, calls):
    if variant.classify:
        return variant.classify(calls)
    return frozenset(n for n, _ in calls)


def fmt_calls(calls):
    return ", ".join(f"{n}({json.dumps(a, ensure_ascii=False)})" for n, a in calls) or "(no tool)"


def fmt_want(acceptable):
    return " or ".join("+".join(sorted(a)) if a else "no tool" for a in acceptable)


def run_one(variant_name, model, think, repeats, verbose=True, orchestrator=False):
    variant = VARIANTS[variant_name]
    print(f"\n=== variant: {variant_name} | model: {'orchestrator' if orchestrator else model} | "
          f"think: {'on' if think else 'off'} | repeats: {repeats} ===", flush=True)
    rows, score, arg_problems, text_calls, invalid_args = [], 0.0, 0, 0, 0
    t0 = time.time()
    for question, acceptable in CASES:
        passes, details = 0, []
        for _ in range(repeats):
            if orchestrator:
                from agent.orchestrator import orchestrate_first_turn
                calls, how = orchestrate_first_turn(question, variant)
            else:
                calls, how = first_turn_calls(variant, question, model, think)
            ok = names_of(variant, calls) in acceptable
            passes += ok
            text_calls += how == "text"
            for n, a in calls:
                if isinstance(a, str) or (not variant.classify and guards.validate_arguments(n, a, variant.tools)):
                    invalid_args += 1
            problem = ARG_CHECKS[question](calls) if ok and question in ARG_CHECKS else None
            arg_problems += bool(problem)
            details.append({"ok": ok, "how": how, "calls": calls, "arg_problem": problem})
        rate = passes / repeats
        score += rate
        rows.append({"question": question, "pass_rate": rate, "runs": details})
        mark = "PASS" if rate == 1 else ("FAIL" if rate == 0 else "FLAKY")
        print(f"{mark:5} {passes}/{repeats}  {question}", flush=True)
        if verbose:
            for d in details:
                if not d["ok"] or d["arg_problem"]:
                    extra = f"  [args: {d['arg_problem']}]" if d["arg_problem"] else ""
                    print(f"            -> {fmt_calls(d['calls'])} ({d['how']}){extra}")
            if rate < 1:
                print(f"            expected: {fmt_want(acceptable)}")
    summary = {
        "variant": variant_name, "model": "orchestrator" if orchestrator else model, "think": think,
        "repeats": repeats, "score": round(score, 2), "cases": len(CASES),
        "flaky": [r["question"] for r in rows if 0 < r["pass_rate"] < 1],
        "failed": [r["question"] for r in rows if r["pass_rate"] == 0],
        "arg_problems": arg_problems, "text_tool_calls": text_calls, "invalid_args": invalid_args,
        "seconds": round(time.time() - t0),
    }
    if orchestrator:
        from agent.orchestrator import orchestrate_first_turn
        summary["orchestrator_stats"] = dict(orchestrate_first_turn.stats)
        print(f"--- orchestrator paths: {orchestrate_first_turn.stats}", flush=True)
        orchestrate_first_turn.stats.update(primary=0, escalated=0, fallback_direct=0)
    print(f"--- {variant_name}: {score:.2f}/{len(CASES)}  "
          f"(arg problems {arg_problems}, text calls {text_calls}, invalid args {invalid_args}, "
          f"{summary['seconds']}s) ---", flush=True)
    return summary, rows


def print_table(summaries):
    print(f"\n{'variant':18} {'model':15} {'think':5} {'score':>11}  {'args':>4}  flaky / failed cases")
    for s in summaries:
        flaky = "; ".join(q[:40] for q in s["flaky"]) or "-"
        failed = "; ".join(q[:40] for q in s["failed"]) or "-"
        print(f"{s['variant']:18} {s['model']:15} {'on' if s['think'] else 'off':5} "
              f"{s['score']:>5.2f}/{s['cases']:<5} {s['arg_problems']:>4}  "
              f"flaky: {flaky} | failed: {failed}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", nargs="+", default=["claude_baseline"],
                   help=f"one or more of {', '.join(VARIANTS)}, or 'all'")
    p.add_argument("--model", nargs="+", default=["qwen3:8b"])
    p.add_argument("--think", nargs="+", choices=["off", "on"], default=["off"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--orchestrator", action="store_true", help="send each case through agent/orchestrator.py")
    p.add_argument("--quiet", action="store_true", help="only per-case pass rates, no failing-call detail")
    a = p.parse_args()
    variants = list(VARIANTS) if a.variant == ["all"] else a.variant
    for v in variants:
        if v not in VARIANTS:
            p.error(f"unknown variant {v!r}; choose from {', '.join(VARIANTS)}")

    summaries, all_rows = [], []
    try:
        for model in (["orchestrator"] if a.orchestrator else a.model):
            for think in a.think:
                for v in variants:
                    s, rows = run_one(v, model, think == "on", a.repeats, not a.quiet, orchestrator=a.orchestrator)
                    summaries.append(s)
                    all_rows.append({**s, "cases_detail": rows})
    except OllamaError as e:
        sys.exit(f"Ollama error: {e}")
    print_table(summaries)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"eval_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(all_rows, indent=1, ensure_ascii=False, default=sorted), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
