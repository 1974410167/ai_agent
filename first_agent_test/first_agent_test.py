import argparse
import asyncio
import json
import os
import re
import shlex
import sys
from typing import Any, TypedDict
import httpx

from langgraph.graph import END, StateGraph

# 允许脚本直接运行时，从 ai_agent 根目录导入 common 包。
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.mcp_stdio_client import McpStdioClient
from common.switchable_llm_client import SwitchableLlmClient

AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户请求，并按需调用工具完成任务。

# 执行规则
- 工具列表由系统动态提供，请按工具描述正确传参。
- 优先使用工具获取外部事实，不要臆造。
- 最终回答必须覆盖用户请求中的所有要点，不要遗漏已经通过工具拿到的事实。
- 当信息足够时，直接给出简洁中文结论。
"""

TOOL_RESULT_SUMMARY_PROMPT = (
    "请基于以上工具结果继续回答，并完整覆盖用户请求中的所有要点。"
    "不要遗漏任何已经获取到的外部事实。"
)

# LangGraph 版本说明：
# 1. 这里采用“手写状态图”的方式实现 Agent。
# 2. 我们自己定义状态结构（AgentState）、节点（llm_step / run_tools_step）和路由规则。
# 3. 模型调用、工具调用、何时结束，全部由我们显式控制。
# 4. 优点是流程透明、可插入任意业务逻辑；代价是代码更多，需要自己维护状态流转。


class AgentState(TypedDict, total=False):
    messages: list[dict[str, Any]]
    llm: SwitchableLlmClient
    mcp_client: McpStdioClient
    openai_tools: list[dict[str, Any]]
    final_answer: str
    done: bool
    step: int
    max_steps: int
    debug_response: bool


def mcp_tools_to_openai_tools(mcp_tools: list[dict]) -> list[dict]:
    """把 MCP tools/list 的结果转换成 OpenAI tool schema。"""
    openai_tools = []
    for tool in mcp_tools:
        name = tool.get("name")
        if not name:
            continue
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description", ""),
                    "parameters": tool.get("inputSchema")
                    or tool.get("input_schema")
                    or {"type": "object", "properties": {}},
                },
            }
        )
    return openai_tools


def extract_mcp_text(result: dict) -> str:
    """从 MCP tools/call 结果中提取文本内容。"""
    content = result.get("content", [])
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                texts.append(str(item.get("text", "")))
        if texts:
            return "\n".join(texts)
    return json.dumps(result, ensure_ascii=False)


def clean_final_content(content: str) -> str:
    """清理模型偶发输出的伪工具标签噪声。"""
    cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.DOTALL)
    return cleaned.strip()


def format_messages_for_debug(messages: list[dict[str, Any]]) -> str:
    """
    把发给大模型的 messages 格式化成可读文本，便于观察每一轮上下文。
    """
    lines: list[str] = []
    for idx, message in enumerate(messages, start=1):
        role = str(message.get("role", "unknown"))
        content = message.get("content", "")
        tool_calls = message.get("tool_calls")
        tool_call_id = message.get("tool_call_id")
        name = message.get("name")

        lines.append(f"[{idx}] role={role}")
        if name:
            lines.append(f"    name={name}")
        if tool_call_id:
            lines.append(f"    tool_call_id={tool_call_id}")
        if content not in ("", None):
            lines.append(f"    content={content}")
        if tool_calls:
            lines.append(f"    tool_calls={json.dumps(tool_calls, ensure_ascii=False)}")
    return "\n".join(lines)


async def execute_tool_call_via_mcp(tool_call: dict, mcp_client: McpStdioClient) -> tuple[str, str, str]:
    """执行单个 tool_call，返回 (tool_call_id, tool_name, tool_result_text)。"""
    tool_call_id = tool_call.get("id", "")
    fn = tool_call.get("function", {}) or {}
    tool_name = fn.get("name", "")
    raw_args = fn.get("arguments", "{}")

    try:
        arguments = json.loads(raw_args) if raw_args else {}
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
    except Exception as e:
        return tool_call_id, tool_name or "unknown_tool", f"错误：工具参数解析失败 - {e}"

    try:
        result = await mcp_client.call_tool(tool_name, arguments)
    except Exception as e:
        return tool_call_id, tool_name or "unknown_tool", f"错误：MCP工具调用失败 - {e}"

    text = extract_mcp_text(result)
    if result.get("isError") or result.get("is_error"):
        return tool_call_id, tool_name, f"错误：{text}"
    return tool_call_id, tool_name, text


async def llm_step(state: AgentState) -> dict[str, Any]:
    # LangGraph 节点1：负责调用模型，让模型决定“继续回答”还是“发起 tool_calls”。
    # 这一层是最关键的观察点：我们会把“发给模型的 messages”和“模型原始响应”都打印出来。
    current_step = int(state.get("step", 0))
    max_steps = int(state.get("max_steps", 5))
    if current_step >= max_steps:
        return {"done": True, "final_answer": "达到最大循环次数，任务未完成。", "step": current_step}

    step = current_step + 1
    print(f"--- 循环 {step} ---\n")
    print("发给大模型的输入 messages:")
    print(format_messages_for_debug(state["messages"]))
    print("-" * 40)

    try:
        response = await state["llm"].create_chat_completion(
            messages=state["messages"],
            tools=state["openai_tools"],
            tool_choice="auto",
            stream=False,
        )
    except httpx.HTTPStatusError as e:
        detail = e.response.text
        return {
            "done": True,
            "final_answer": f"调用LLM API时发生HTTP错误: {e.response.status_code} - {detail}",
            "step": step,
        }
    except httpx.RequestError as e:
        return {"done": True, "final_answer": f"调用LLM API时发生网络错误: {e}", "step": step}
    except Exception as e:
        return {"done": True, "final_answer": f"调用LLM API时发生错误: {e}", "step": step}

    # 无论是否开启 debug_response，都打印原始模型响应，方便逐轮观察。
    print(f"模型原始响应: {json.dumps(response, ensure_ascii=False)}")

    choices = response.get("choices", [])
    if not choices:
        return {"done": True, "final_answer": f"错误：模型返回异常，缺少 choices。原始返回: {response}", "step": step}

    message = choices[0].get("message", {})
    content = message.get("content", "") or ""
    tool_calls = message.get("tool_calls") or []

    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        assistant_msg["tool_calls"] = tool_calls

    new_messages = list(state["messages"])
    new_messages.append(assistant_msg)

    if tool_calls:
        print("模型决定调用工具。")
        return {"messages": new_messages, "done": False, "step": step}

    final_answer = clean_final_content(content)
    if not final_answer:
        final_answer = "模型未返回可读文本。"
    return {
        "messages": new_messages,
        "done": True,
        "final_answer": final_answer,
        "step": step,
    }


async def run_tools_step(state: AgentState) -> dict[str, Any]:
    # LangGraph 节点2：只处理工具调用，把上一轮 assistant 给出的 tool_calls 逐个执行。
    # 这里会把工具执行结果写回 messages，供下一轮 llm_step 继续使用。
    messages = list(state["messages"])
    if not messages:
        return {}

    last_message = messages[-1]
    tool_calls = last_message.get("tool_calls") or []

    for tc in tool_calls:
        tool_call_id, tool_name, tool_result = await execute_tool_call_via_mcp(tc, state["mcp_client"])
        print(f"Tool Call (MCP): {tool_name} -> {tool_result}")
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": tool_result,
            }
        )

    # 在工具结果之后追加一个通用提醒，要求模型整合所有已拿到的事实，避免只回答其中一部分。
    messages.append({"role": "system", "content": TOOL_RESULT_SUMMARY_PROMPT})
    print("=" * 40)
    return {"messages": messages}


def route_after_llm(state: AgentState) -> str:
    # LangGraph 的显式路由：
    # - done=True 时结束
    # - 否则进入 run_tools 节点
    if state.get("done", False):
        return "end"
    return "run_tools"


def build_graph():
    # 这里是 LangGraph 和 LangChain 的一个核心区别：
    # LangGraph 需要我们手动把“节点”和“边”搭出来。
    # 你能直接看见：入口是谁、条件路由怎么走、工具节点之后回到哪里。
    builder = StateGraph(AgentState)
    builder.add_node("llm", llm_step)
    builder.add_node("run_tools", run_tools_step)
    builder.set_entry_point("llm")
    builder.add_conditional_edges(
        "llm",
        route_after_llm,
        {
            "run_tools": "run_tools",
            "end": END,
        },
    )
    builder.add_edge("run_tools", "llm")
    return builder.compile()


async def run_agent(
    llm: SwitchableLlmClient,
    mcp_client: McpStdioClient,
    user_prompt: str,
    max_steps: int = 5,
    debug_response: bool = False,
) -> None:
    # 启动后动态发现工具，不在代码内写死工具定义。
    # 这一步和 LangChain 版本相同：两者都先把 MCP 工具转成模型可理解的工具描述。
    mcp_tools = await mcp_client.list_tools()
    openai_tools = mcp_tools_to_openai_tools(mcp_tools)
    tool_names = [t.get("name", "") for t in mcp_tools]
    print(f"已动态加载 MCP 工具: {', '.join([n for n in tool_names if n])}")

    print(f"用户输入: {user_prompt}\n" + "=" * 40)

    # 构建并执行状态图。
    # LangGraph 用 ainvoke() 跑整张图，但图内部“走哪一步”仍由我们自己定义。
    graph = build_graph()
    final_state = await graph.ainvoke(
        {
            "messages": [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "llm": llm,
            "mcp_client": mcp_client,
            "openai_tools": openai_tools,
            "final_answer": "",
            "done": False,
            "step": 0,
            "max_steps": max_steps,
            "debug_response": debug_response,
        },
        config={"recursion_limit": max_steps * 3 + 10},
    )

    final_answer = str(final_state.get("final_answer", "")).strip()
    if not final_answer:
        final_answer = "达到最大循环次数，任务未完成。"
    print(f"任务完成，最终答案: {final_answer}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run first_agent_test with MCP dynamic tools + LangGraph")
    parser.add_argument("--provider", choices=["local", "zhipu"], default=os.environ.get("LLM_PROVIDER", "local"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--user-prompt",
        default="你好，请先获取我的家乡，查询今天家乡的天气，再给出一个适合今天的美食建议和旅游景点建议。",
    )
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--debug-response", action="store_true")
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

    llm = SwitchableLlmClient(
        provider=args.provider,
        model=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
    )
    await llm.start()

    mcp_command = build_mcp_command(args.mcp_server_command)
    mcp_client = McpStdioClient(command=mcp_command, cwd=CURRENT_DIR)
    await mcp_client.start()

    try:
        await run_agent(
            llm=llm,
            mcp_client=mcp_client,
            user_prompt=args.user_prompt,
            max_steps=args.max_steps,
            debug_response=args.debug_response,
        )
    finally:
        await mcp_client.close()
        await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
