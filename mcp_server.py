"""
The tools served over MCP (Model Context Protocol) as the 'weather' server.

Tool descriptions AND parameter descriptions are read from tools/definitions.py
(nothing retyped), so the agent and the MCP server can't drift apart. Promoting
a new description variant there updates both.

Run by an MCP client (configured in .mcp.json), not by hand. To poke at it:
    mcp dev mcp_server.py        (opens the MCP Inspector)
"""

import sys
from pathlib import Path
from typing import Annotated, Literal

# Allow 'python E:/.../mcp_server.py' from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402
from pydantic import Field  # noqa: E402

from tools import air_quality, common, weather  # noqa: E402
from tools.definitions import ACTIVE_PARAMS, DESCRIPTIONS  # noqa: E402

server = MCPServer("weather")

# Read-only, reaches an external service: hints a client can use for permissions/UX.
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)


def _desc(tool: str, param: str) -> str:
    return ACTIVE_PARAMS[tool][param]["description"]


@server.tool(name="get_weather", description=DESCRIPTIONS["get_weather"], annotations=READ_ONLY)
def get_weather(
    location: Annotated[str, Field(description=_desc("get_weather", "location"))],
    day_offset: Annotated[int, Field(description=_desc("get_weather", "day_offset"), ge=0, le=14)] = 0,
    days: Annotated[int, Field(description=_desc("get_weather", "days"), ge=1, le=14)] = 1,
    units: Annotated[
        Literal["celsius", "fahrenheit"], Field(description=_desc("get_weather", "units"))
    ] = "celsius",
) -> dict:
    try:
        return weather.get_weather_days(location, day_offset, days, units)
    except common.ToolError as e:
        # MCP's ToolError = "a failure you anticipated": its message reaches the
        # model (isError=true). Any OTHER exception is treated as a crash and the
        # model only sees a generic "Error executing tool" - so convert ours.
        raise ToolError(str(e)) from e


@server.tool(name="get_air_quality", description=DESCRIPTIONS["get_air_quality"], annotations=READ_ONLY)
def get_air_quality(
    location: Annotated[str, Field(description=_desc("get_air_quality", "location"))],
    detail: Annotated[
        Literal["summary", "full"], Field(description=_desc("get_air_quality", "detail"))
    ] = "summary",
) -> dict:
    try:
        return air_quality.get_air_quality(location, detail)
    except common.ToolError as e:
        raise ToolError(str(e)) from e


if __name__ == "__main__":
    server.run()  # stdio transport: the client launches this process and talks over stdin/stdout
