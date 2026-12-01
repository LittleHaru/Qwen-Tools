"""
One POST to Ollama's native /api/chat. Standard library only, no SDK.

    chat(messages, tools, model, think) -> the full response dict:
      {"message": {"role", "content", "thinking"?, "tool_calls"?},
       "done_reason": "stop" | "length" | ...,
       "prompt_eval_count": int, "eval_count": int, ...}
"""

import json
import os
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL

DEFAULT_MODEL = "qwen3:8b"
NUM_CTX = 8192          # context window we ask for; guards.ContextBudget watches it
NUM_PREDICT = 2048      # max output tokens per reply (thinking counts too)
TEMPERATURE = 0.2


# Model quirks. qwen3:30b-a3b (digest ad815644918f) ignores think=false: it
# writes its reasoning straight into `content` with no <think> tags, so the
# user would see it. With think=true the reasoning goes to `thinking` and the
# answer is clean - and it was faster (10s vs 19s), because the leaked
# reasoning was longer. Re-check when the digest changes (MODELS.md).
ALWAYS_THINK = {"qwen3:30b-a3b"}


class OllamaError(Exception):
    """Ollama itself failed (not running, model missing, bad request). The
    message says what the user should do about it."""


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str = DEFAULT_MODEL,
    think: bool = False,
    num_predict: int = NUM_PREDICT,
    timeout: float = 300,
) -> dict:
    if model in ALWAYS_THINK:
        think = True
        num_predict = max(num_predict, 4096)  # room for the thinking
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "options": {"temperature": TEMPERATURE, "num_ctx": NUM_CTX, "num_predict": num_predict},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except ValueError:
            pass
        if e.code == 404 or "not found" in detail.lower():
            raise OllamaError(f"Model '{model}' is not available: {detail}. Run: ollama pull {model}") from e
        raise OllamaError(f"Ollama returned HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise OllamaError(
            f"Cannot reach Ollama at {OLLAMA_URL} ({e.reason}). "
            "Start it (open the Ollama app or run 'ollama serve') and try again."
        ) from e
    except TimeoutError as e:
        raise OllamaError(f"Ollama did not answer within {timeout:.0f}s (model still loading?).") from e
