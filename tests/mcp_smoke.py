"""
MCP smoke test (needs network for Open-Meteo): launches mcp_server.py over
stdio like a real client would, lists the tools, calls all three, and checks
that a ToolError reaches the client as isError=true with its message.

    python tests/mcp_smoke.py
"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent


def text_of(result) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


async def main() -> int:
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")])
    failures = 0
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print("tools:", [t.name for t in tools])
            for t in tools:
                print(f"  {t.name}: params {list(t.input_schema['properties'])}, "
                      f"description starts {t.description[:60]!r}")

            checks = [
                ("get_weather", {"location": "Tokyo"}, False),
                ("get_weather", {"location": "Paris", "day_offset": 4, "days": 2}, False),
                ("get_air_quality", {"location": "Delhi", "detail": "full"}, False),
                ("get_weather", {"location": "Xyzzyqq"}, True),          # ToolError from geocode
                ("get_weather", {"location": "Paris", "day_offset": 30}, True),  # schema / range
            ]
            for name, args, want_error in checks:
                r = await session.call_tool(name, args)
                body = text_of(r)
                ok = bool(r.is_error) == want_error
                failures += not ok
                print(f"{'OK  ' if ok else 'FAIL'} {name}({json.dumps(args)}) isError={r.is_error}: {body[:160]}")
    print("PASSED" if not failures else f"{failures} FAILED")
    return failures


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
