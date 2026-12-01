"""
Every guard in agent/guards.py, triggered at least once by a forced bad input.
A scripted fake model replaces Ollama and tools never hit the network, so these
run offline in a second:

    python -m unittest discover tests -v
"""

import unittest

from agent import guards
from agent.qwen_agent import ask, date_context
from evals.variants import VARIANTS
from tools.definitions import TOOLS

TWO_TOOLS = VARIANTS["claude_baseline"].tools  # the original get_weather + get_forecast shape


def reply(content="", tool_calls=None, done_reason="stop", prompt_tokens=500, out_tokens=50):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in tool_calls]
    return {"message": msg, "done_reason": done_reason,
            "prompt_eval_count": prompt_tokens, "eval_count": out_tokens}


class FakeModel:
    """Returns scripted replies in order and records each request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, messages, tools, **kw):
        self.requests.append({"messages": [dict(m) for m in messages], **kw})
        return self.replies.pop(0)


def fake_tool(name, args):
    return f'{{"tool": "{name}", "ok": true}}', False


def run(fake, question="q"):
    return ask(question, quiet=True, chat_fn=fake, tool_runner=fake_tool, system="test")


class SchemaValidation(unittest.TestCase):
    def test_days_out_of_range(self):
        err = guards.validate_arguments("get_forecast", {"location": "Paris", "days": 30}, TWO_TOOLS)
        self.assertIn("days has invalid value 30", err)
        self.assertIn("from 1 to 14", err)

    def test_missing_required_and_extra_field_and_bad_enum(self):
        self.assertIn("days is required", guards.validate_arguments("get_forecast", {"location": "X"}, TWO_TOOLS))
        self.assertIn("city is not a parameter",
                      guards.validate_arguments("get_weather", {"location": "X", "city": "Y"}, TOOLS))
        self.assertIn("one of 'celsius', 'fahrenheit'",
                      guards.validate_arguments("get_weather", {"location": "X", "units": "kelvin"}, TOOLS))

    def test_active_tool_set(self):
        self.assertIn("day_offset has invalid value 30",
                      guards.validate_arguments("get_weather", {"location": "Paris", "day_offset": 30}, TOOLS))
        self.assertIsNone(guards.validate_arguments("get_weather", {"location": "Paris", "day_offset": 4, "days": 2}, TOOLS))

    def test_valid_call_passes(self):
        self.assertIsNone(guards.validate_arguments("get_forecast", {"location": "Ipoh", "days": 3}, TWO_TOOLS))

    def test_invalid_then_fixed(self):
        fake = FakeModel(
            reply(tool_calls=[("get_weather", {"location": "Paris", "day_offset": 30})]),
            reply(tool_calls=[("get_weather", {"location": "Paris", "day_offset": 14})]),
            reply("done"),
        )
        r = run(fake)
        self.assertTrue(r.ok)
        self.assertEqual([c["is_error"] for c in r.tool_calls], [True, False])
        tool_msg = fake.requests[1]["messages"][-1]
        self.assertEqual(tool_msg["role"], "tool")
        self.assertTrue(tool_msg["content"].startswith("ERROR: day_offset"))

    def test_gives_up_after_two_retries(self):
        bad = reply(tool_calls=[("get_weather", {"location": "Paris", "day_offset": 30})])
        fake = FakeModel(bad, reply(tool_calls=[("get_weather", {"location": "Paris", "day_offset": 31})]),
                         reply(tool_calls=[("get_weather", {"location": "Paris", "day_offset": 32})]))
        r = run(fake)
        self.assertEqual(r.stop_reason, "invalid_args")
        self.assertEqual(len(fake.requests), 3)  # 1 try + 2 retries

    def test_string_arguments_are_parsed(self):
        fake = FakeModel(reply(tool_calls=[("get_weather", '{"location": "Ipoh"}')]), reply("done"))
        r = run(fake)
        self.assertEqual(r.tool_calls[0]["arguments"], {"location": "Ipoh"})
        self.assertFalse(r.tool_calls[0]["is_error"])


class TextToolCallParser(unittest.TestCase):
    def test_tagged(self):
        calls = guards.parse_text_tool_calls(
            'Sure.<tool_call>{"name": "get_weather", "arguments": {"location": "Ipoh"}}</tool_call>',
            {"get_weather"})
        self.assertEqual(calls, [{"name": "get_weather", "arguments": {"location": "Ipoh"}}])

    def test_bare_json_and_ignores_unrelated_json(self):
        calls = guards.parse_text_tool_calls(
            'I will call {"name": "get_air_quality", "arguments": {"location": "KL"}} now. '
            'Example data: {"name": "Bob", "arguments": 1}',
            {"get_air_quality"})
        self.assertEqual([c["name"] for c in calls], ["get_air_quality"])

    def test_recovered_in_loop(self):
        fake = FakeModel(
            reply('<tool_call>{"name": "get_weather", "arguments": {"location": "Ipoh"}}</tool_call>'),
            reply("It is sunny."),
        )
        r = run(fake)
        self.assertTrue(any("recovered text tool call" in e for e in r.guard_events))
        self.assertEqual(r.text, "It is sunny.")
        self.assertEqual(fake.requests[1]["messages"][-2]["tool_calls"][0]["function"]["name"], "get_weather")


class UnknownTool(unittest.TestCase):
    def test_unknown_tool(self):
        fake = FakeModel(reply(tool_calls=[("get_tides", {"location": "Ipoh"})]), reply("sorry"))
        r = run(fake)
        self.assertTrue(r.tool_calls[0]["is_error"])
        self.assertIn("no tool named 'get_tides'. Available: get_weather",
                      fake.requests[1]["messages"][-1]["content"])


class Truncation(unittest.TestCase):
    def test_retry_with_bigger_limit(self):
        fake = FakeModel(reply("half an ans", done_reason="length"), reply("full answer"))
        r = run(fake)
        self.assertEqual(r.text, "full answer")
        self.assertGreater(fake.requests[1]["num_predict"], fake.requests[0]["num_predict"])

    def test_still_cut_off(self):
        fake = FakeModel(reply("half", done_reason="length"), reply("half", done_reason="length"))
        r = run(fake)
        self.assertEqual(r.stop_reason, "length")
        self.assertNotIn("half", r.text)  # never return a half answer


class ContextBudget(unittest.TestCase):
    def test_warn_then_stop(self):
        b = guards.ContextBudget(8192)
        self.assertEqual(b.check({"prompt_eval_count": 1000, "eval_count": 10}), "ok")
        self.assertEqual(b.check({"prompt_eval_count": 6700, "eval_count": 10}), "warn")
        self.assertEqual(b.check({"prompt_eval_count": 6800, "eval_count": 10}), "ok")  # warn once
        self.assertEqual(b.check({"prompt_eval_count": 7800, "eval_count": 10}), "stop")

    def test_stop_in_loop(self):
        r = run(FakeModel(reply("x", prompt_tokens=7900, out_tokens=100)))
        self.assertEqual(r.stop_reason, "context")


class RepeatedCalls(unittest.TestCase):
    def test_same_call_three_times(self):
        same = lambda: reply(tool_calls=[("get_weather", {"location": "Ipoh"})])
        fake = FakeModel(same(), same(), same())
        r = run(fake)
        self.assertEqual(r.stop_reason, "repeat")
        self.assertEqual([c["is_error"] for c in r.tool_calls], [False, False, True])


class MaxTurns(unittest.TestCase):
    def test_max_turns(self):
        fake = FakeModel(*[reply(tool_calls=[("get_weather", {"location": f"City{i}"})]) for i in range(10)])
        r = run(fake)
        self.assertEqual(r.stop_reason, "max_turns")
        self.assertEqual(len(r.tool_calls), 10)


class CallIdsAndOrder(unittest.TestCase):
    def test_ids_and_parallel_results_in_order(self):
        fake = FakeModel(
            reply(tool_calls=[("get_weather", {"location": "Rome"}), ("get_weather", {"location": "Madrid"})]),
            reply("both fine"),
        )
        r = run(fake)
        self.assertEqual([c["id"] for c in r.tool_calls], ["call_1", "call_2"])
        tool_msgs = [m for m in fake.requests[1]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertTrue(all(m["tool_name"] == "get_weather" for m in tool_msgs))


class Dates(unittest.TestCase):
    def test_date_context(self):
        import datetime
        text = date_context(datetime.date(2026, 12, 1))
        self.assertIn("Today is Tuesday, 2026-12-01", text)
        self.assertIn("Wednesday 2026-12-02 (in 1 day)", text)
        self.assertIn("Saturday 2026-12-05 (in 4 days)", text)


if __name__ == "__main__":
    unittest.main()
