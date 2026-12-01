# qwen-tools

Weather and air-quality tools run by **Qwen locally through Ollama**. The live tool
set is `get_weather(location, day_offset, days)` (now up to 14 days ahead) and
`get_air_quality(location, detail)`. The original two-tool split (`get_weather` for
today + `get_forecast` for later days) was merged after the eval showed it works better
for Qwen (see Results). There is no Claude or SDK dependency: the
agent uses the Python standard library plus `jsonschema`.

This repo was split off from the Claude-only `AI Tools` repo. The tool code is a
copy and the two repos now change independently (see "Drift" below).

## Setup

```powershell
# Ollama must be running (open the app, or `ollama serve`)
ollama pull qwen3:8b
ollama pull qwen3:30b-a3b          # only needed for the orchestrator (agent/orchestrator.py)

py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Use

```powershell
python -m tools.weather Tokyo                 # tools on their own, no model
python -m tools.air_quality Delhi

python -m agent.qwen_agent "Is the haze bad in KL today?"
python -m agent.qwen_agent --think --model qwen3:30b-a3b "Weather in Tokyo now and this weekend?"
python -m agent.qwen_agent --quiet "Can I jog in Shah Alam now?"   # no trace

python -m agent.orchestrator "Is Friday good for the beach in Langkawi?"  # 8b first, 30b if needed

python -m unittest discover tests -v          # guard tests, offline, < 1 s
python tests/mcp_smoke.py                     # MCP server end to end (needs network)
mcp dev mcp_server.py                         # MCP Inspector
```

The trace goes to stderr: `[tool]` is a call with our call ID, `[result]` / `[error]`
is what went back to the model, `[guard]` is a guard firing, and `[orchestrator]` is the
orchestrator choosing a model.

## Guard layer (agent/guards.py)

These rebuild in code what Claude's API guaranteed for free.

| Guard | Replaces (Claude) | Behaviour |
|---|---|---|
| Schema validation | `strict: true` | `jsonschema` check before running the tool. On failure, the model gets `ERROR: <field> <problem>. Expected: <hint>`. Up to 2 retries per tool, then stop |
| Argument normalising | (n/a) | Arguments sent as a JSON string are parsed into an object |
| Text tool-call parser | reliable `tool_use` blocks | `<tool_call>{...}</tool_call>` or bare `{"name", "arguments"}` in `content` is recovered as a call. Only real tool names count |
| Unknown tool | (rare) | `ERROR: no tool named X. Available: ...` |
| Truncation check | `stop_reason: max_tokens` | `done_reason == "length"`: retry once with `num_predict` 6144, then stop. Never returns half an answer |
| Context budget | context-length errors | Ollama **silently drops** old messages past `num_ctx`. `prompt_eval_count + eval_count`: warn at 80%, stop at 95% |
| Repeated-call cap | Claude rarely loops | Same tool + same arguments 3 times: stop with an explanation |
| Max turns | same | 10 rounds |
| Call IDs | `tool_use_id` | Our own `call_N` for tracing. Ollama matches results by order + `tool_name` |
| Date context | (Claude does date maths well) | The system prompt lists the next 7 days with "in N days", because qwen3:8b called Wed–Fri "this weekend" |

## Writing tool descriptions

Checklist kept from the Claude repo (annotated in `tools/definitions.py`):

| | | | |
|---|---|---|---|
| T1 clear verb_noun name | T5 limits & quirks | T9 optional + stated default | T13 readable output |
| T2 one-line summary | T6 describes the output | T10 output-size control | T14 units in field names |
| T3 when to call (triggers) | T7 param descriptions + example | T11 minimal `required` | T15 interpreted values |
| T4 when NOT to call | T8 enums for fixed choices | T12 no extra fields (validated by guards) | T16 actionable errors |

Qwen additions. Each is a hypothesis until the eval confirms it; see the results below.

| # | Rule | Example |
|---|---|---|
| Q1 | Lead with `USE FOR:` / `NOT FOR:`, triggers first | `"USE FOR: weather right now or later TODAY. NOT FOR: tomorrow+ (get_forecast)..."` |
| Q2 | One example call in the description | `"Example: 'Is it raining in Ipoh?' -> get_weather(location='Ipoh')"` |
| Q3 | Short: aim for under ~60 words | Small models give less weight to text late in a long description |
| Q4 | Fewer parameters; enums and defaults | Every free-text parameter is a chance for a bad call |
| Q5 | Show as few tools as you can | Accuracy drops as the tool count grows |
| Q6 | Name neighbouring tools explicitly | "use X instead", don't rely on inference |


When using QWEN consider this points
1. **Descriptions matter most when the model doesn't think.** With thinking off, vague
   descriptions cost 4 points (16 → 12). Thinking on recovers almost all of that, at ~3.5×
   the time.
2. **Give a small model the date.** That alone fixed the one baseline failure.
3. **Tool choice wasn't the hard part; arguments were.** Every variant reached 17/17 on
   choice, but most got `days` wrong for "this weekend" or "next Tuesday for 4 days".
4. **Removing a choice beat describing it better.** Merging the two weather tools into
   `get_weather(day_offset, days)` (start + length, the way people say dates) halved the
   date errors. No description, example, few-shot or prompt wording did as well.
5. **Some errors need a bigger model, not a better prompt.** "This weekend" on a Tuesday is
   `day_offset=5` for 8b every time, even when the prompt spells out `Saturday (day_offset=4)`.
   The orchestrator sends date-arithmetic questions to 30b.
6. **Rules Q1–Q6 as measured:** Q1/Q3/Q6 (USE FOR/NOT FOR, short, name neighbours) fixed
   the London case on their own; Q2 (example call) slightly hurt in the two-tool set;
   Q4/Q5 (fewer params/tools) gave the biggest gain, via the merge.
7. **Check each model build.** `qwen3:30b-a3b` ignores `think: false` and leaks its
   reasoning into the answer, so the client always runs it with thinking on.

