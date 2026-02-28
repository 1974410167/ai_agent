from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class McpStdioClient:
    """
    MCP stdio client powered by the official MCP Python SDK.
    """

    def __init__(self, command: list[str], cwd: str | None = None) -> None:
        if not command:
            raise ValueError("command must not be empty")
        self.command = command
        self.cwd = cwd
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def start(self) -> None:
        if self._session is not None:
            return

        server_params = StdioServerParameters(
            command=self.command[0],
            args=self.command[1:],
            cwd=self.cwd,
        )
        self._stack = AsyncExitStack()
        read_stream, write_stream = await self._stack.enter_async_context(stdio_client(server_params))
        self._session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
        await self._session.initialize()

    async def close(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._session = None

    async def list_tools(self) -> list[dict[str, Any]]:
        if self._session is None:
            raise RuntimeError("MCP client is not started")

        result = await self._session.list_tools()
        return [tool.model_dump() for tool in result.tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("MCP client is not started")

        result = await self._session.call_tool(
            name=name,
            arguments=arguments,
        )
        return result.model_dump()
