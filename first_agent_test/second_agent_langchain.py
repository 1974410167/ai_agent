import argparse
import asyncio
import os
import shlex
import sys
from typing import Any

from pydantic import BaseModel, Field, create_model
from langchain.agents import create_agent
from langchain_core.messages import BaseMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

# 允许脚本直接运行时，从 ai_agent 根目录导入 common 包。
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.mcp_stdio_client import McpStdioClient

AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户请求，并按需调用工具完成任务。

# 执行规则
- 工具列表由系统动态提供，请按工具描述正确传参。
- 遇到天气查询时调用 `get_weather`。
- 遇到两数相乘计算时调用 `multiply_numbers`，不要心算。
- 获取天气后，由你自行判断并推荐适合游玩的景点，直接给出简洁中文结论。
"""

# LangChain 版本说明：
# 1. 这里不手写状态图，而是使用 create_agent 这个高层封装。
# 2. 我们只需要提供：模型对象、工具列表、系统提示词。
# 3. “模型 -> 工具 -> 模型 -> 结束” 这条循环由 LangChain 内部自动编排。
# 4. 优点是代码更短、上手更快；代价是执行细节被框架封装，控制粒度比 LangGraph 更粗。


def build_chat_model(provider: str, model: str | None, api_key: str | None, base_url: str | None) -> ChatOpenAI:
    # 这里复用和 SwitchableLlmClient 相同的配置思路：
    # 根据 provider 解析出最终的 model / api_key / base_url。
    # 区别是：LangChain 需要的是 ChatOpenAI 这种“框架模型对象”，
    # 而不是我们自定义的 HTTP 客户端。
    provider = provider.strip().lower()
    if provider not in {"local", "zhipu"}:
        raise ValueError("provider must be 'local' or 'zhipu'")

    if provider == "local":
        final_base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("LOCAL_LLM_BASE_URL")
            or "http://127.0.0.1:18080/v1"
        )
        final_model = (
            model
            or os.environ.get("MODEL_ID")
            or os.environ.get("LOCAL_LLM_MODEL")
            or "qwen-local"
        )
        final_api_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("LOCAL_LLM_API_KEY")
            or "local-llm"
        )
    else:
        final_base_url = base_url or os.environ.get("ZHIPU_BASE_URL") or "https://open.bigmodel.cn/api/paas/v4"
        final_model = model or os.environ.get("ZHIPU_MODEL") or "glm-4-flash"
        final_api_key = api_key or os.environ.get("ZHIPU_API_KEY")
        if not final_api_key:
            raise ValueError("ZHIPU_API_KEY is required when provider='zhipu'")

    return ChatOpenAI(
        model=final_model,
        api_key=final_api_key,
        base_url=final_base_url,
        temperature=0,
        timeout=120,
        streaming=False,
    )


def map_json_schema_type(json_type: str) -> type:
    if json_type == "string":
        return str
    if json_type == "integer":
        return int
    if json_type == "number":
        return float
    if json_type == "boolean":
        return bool
    return str


def build_args_schema(tool_name: str, input_schema: dict[str, Any]) -> type[BaseModel]:
    # 把 MCP 的 JSON Schema 转成 Pydantic 参数模型。
    # LangChain 的 StructuredTool 需要 args_schema 来做参数校验和工具描述。
    properties = input_schema.get("properties", {}) or {}
    required = set(input_schema.get("required", []) or [])
    field_defs: dict[str, tuple[Any, Any]] = {}

    for field_name, field_meta in properties.items():
        json_type = str(field_meta.get("type", "string"))
        py_type = map_json_schema_type(json_type)
        description = str(field_meta.get("description", ""))
        if field_name in required:
            field_defs[field_name] = (py_type, Field(description=description))
        else:
            field_defs[field_name] = (py_type | None, Field(default=None, description=description))

    model_name = "".join(part.capitalize() for part in tool_name.split("_")) + "Args"
    return create_model(model_name, **field_defs)


def extract_mcp_text(result: dict[str, Any]) -> str:
    content = result.get("content", [])
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                texts.append(str(item.get("text", "")))
        if texts:
            return "\n".join(texts)
    return str(result)


def build_langchain_tools(mcp_tools: list[dict[str, Any]], mcp_client: McpStdioClient) -> list[StructuredTool]:
    # 这里把 MCP 动态发现到的工具，转换成 LangChain 的 StructuredTool。
    # 和 LangGraph 版本不同：
    # - LangGraph 里我们自己解析 tool_calls 并手动执行
    # - LangChain 里只要把工具注册进去，框架会自动帮我们接住工具调用
    tools: list[StructuredTool] = []

    for tool in mcp_tools:
        name = str(tool.get("name", "")).strip()
        if not name:
            continue
        description = str(tool.get("description", ""))
        input_schema = tool.get("inputSchema") or tool.get("input_schema") or {"type": "object", "properties": {}}
        args_schema = build_args_schema(name, input_schema)

        async def _tool_runner(__tool_name: str = name, **kwargs: Any) -> str:
            # 每个工具最终仍然走同一个 MCP client，只是包装成 LangChain 可调用的协程工具。
            result = await mcp_client.call_tool(__tool_name, kwargs)
            text = extract_mcp_text(result)
            if result.get("isError") or result.get("is_error"):
                return f"错误：{text}"
            return text

        tools.append(
            StructuredTool.from_function(
                coroutine=_tool_runner,
                name=name,
                description=description,
                args_schema=args_schema,
            )
        )

    return tools


def extract_final_answer(result: dict[str, Any]) -> str:
    messages = result.get("messages", [])
    if not isinstance(messages, list) or not messages:
        return str(result)

    last_message = messages[-1]
    if isinstance(last_message, BaseMessage):
        content = last_message.content
    elif isinstance(last_message, dict):
        content = last_message.get("content", "")
    else:
        content = str(last_message)

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


async def run_agent(
    provider: str,
    model: str | None,
    api_key: str | None,
    base_url: str | None,
    mcp_client: McpStdioClient,
    user_prompt: str,
    max_steps: int,
    debug: bool,
) -> None:
    # 第一步：仍然是动态加载 MCP 工具。这一点和 LangGraph 版本相同。
    mcp_tools = await mcp_client.list_tools()
    tool_names = [str(tool.get("name", "")) for tool in mcp_tools if tool.get("name")]
    print(f"已动态加载 MCP 工具: {', '.join(tool_names)}")

    # 第二步：构建 LangChain 需要的模型对象和工具对象。
    llm = build_chat_model(provider=provider, model=model, api_key=api_key, base_url=base_url)
    tools = build_langchain_tools(mcp_tools, mcp_client)

    # 第三步：创建高层 Agent。
    # 这里是 LangChain 和 LangGraph 最大的差别之一：
    # - LangGraph：你自己定义节点 llm_step / run_tools_step / route
    # - LangChain：你直接 create_agent，框架内部替你组织这套执行流
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=AGENT_SYSTEM_PROMPT,
        debug=debug,
        name="second_agent_langchain",
    )

    print(f"用户输入: {user_prompt}\n" + "=" * 40)
    # 第四步：直接调用 agent.ainvoke。
    # LangChain 内部会自动完成：
    # 1) 调模型
    # 2) 发现 tool_calls
    # 3) 执行工具
    # 4) 把工具结果回填给模型
    # 5) 直到得到最终答案
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": user_prompt}]},
        config={"recursion_limit": max_steps * 3 + 10},
    )
    if debug:
        print(f"LangChain 原始结果: {result}")
    final_answer = extract_final_answer(result)
    print(f"任务完成，最终答案: {final_answer}")


# 对比总结（步骤维度）：
# LangGraph：
# - 你手动定义状态
# - 你手动定义 llm 节点
# - 你手动定义 tool 节点
# - 你手动定义路由和结束条件
#
# LangChain：
# - 你提供模型
# - 你提供工具
# - 你调用 create_agent
# - 框架自动完成模型/工具循环


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run second agent with LangChain")
    parser.add_argument("--provider", choices=["local", "zhipu"], default=os.environ.get("LLM_PROVIDER", "local"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--user-prompt",
        default="你好，请帮我查询一下今天上海的天气，然后根据天气推荐一个合适的旅游景点。",
    )
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--mcp-server-command",
        default=None,
        help="Custom MCP server launch command, e.g. 'python local_tools_mcp_server.py'",
    )
    return parser.parse_args()


def build_mcp_command(raw_command: str | None) -> list[str]:
    if raw_command:
        return shlex.split(raw_command)
    return [sys.executable, os.path.join(CURRENT_DIR, "local_tools_mcp_server.py")]


async def main() -> None:
    args = parse_args()
    mcp_client = McpStdioClient(command=build_mcp_command(args.mcp_server_command), cwd=CURRENT_DIR)
    await mcp_client.start()
    try:
        await run_agent(
            provider=args.provider,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            mcp_client=mcp_client,
            user_prompt=args.user_prompt,
            max_steps=args.max_steps,
            debug=args.debug,
        )
    finally:
        await mcp_client.close()


if __name__ == "__main__":
    asyncio.run(main())
