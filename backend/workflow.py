"""LangGraph 工作流定义。

流程（4 个节点 + 条件路由，工具调用以图边循环而非函数内循环）：

    prepare_context ──► call_llm ──┬─(无 tool_calls)──► store_context ──► END
        (静态上下文)     (模型决策)  │
                                    └─(有 tool_calls)──► execute_tools
                                                            │
                                                            └──► 回 call_llm（携带 ToolMessage）

1. prepare_context：加载 System Prompt + MySQL 最近 20 轮历史，组装静态上下文。
2. call_llm：绑定工具集调用大模型，模型决定是否发起工具调用。
3. execute_tools：执行工具（RAG 检索 retrieve_memory / MCP 文件读取），结果以 ToolMessage 喂回。
4. 模型不再发起工具调用时，store_context 将本轮对话写入 MySQL 后结束。

框架约定（见「标准」文件）：
    LLM 调用统一走 langchain 标准 —— ChatOpenAI + bind_tools + model.invoke(messages)，
    禁止混用 openai SDK 的 client.chat.completions 等其它调用方式；
    工具直接以 @tool 对象绑定，不手工拼装 openai tools schema。
    状态中的 messages 一律使用 langchain 消息对象（BaseMessage）。

工具轮次由状态中的 tool_rounds 计数，达到 MAX_TOOL_ROUNDS 后不再绑定 tools，
强制模型直接作答，避免无限循环。
"""

import logging
import sys
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from backend.config import (
    API_KEY,
    BASE_URL,
    MCP_FILE_READER_ENABLED,
    MCP_FILE_READER_MODULE,
    MAX_TOOL_ROUNDS,
    MODEL_NAME,
    PERSONA_PROMPT,
    REQUEST_TIMEOUT,
)
from backend.database import fetch_history, store_conversation
from backend.rag.tools import retrieve_memory

logger = logging.getLogger(__name__)

# 每次组装上下文时取用的历史记录条数
HISTORY_LIMIT = 20

# LLM：模型在首次调用时才建立 OpenAI 客户端，模块加载不发起网络请求。
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=REQUEST_TIMEOUT,
)

# 绑定工具集 / 工具节点：由 build_workflow() 在异步启动阶段填充，
# 届时合并 retrieve_memory 与 MCP 文件读取工具；节点函数运行期复用这两个全局。
_llm_with_tools = None
_tool_node: ToolNode | None = None


async def _load_mcp_tools() -> list:
    """连接 MCP 文件服务器并返回全部工具。

    连接/启动失败时直接把异常抛出——按需求约定，MCP 不可用即启动报错，
    不做静默降级。工具获取完成后无需保留 client 对象：适配器约定
    “每次工具调用都会新建 stdio 会话”。
    """
    project_root = Path(__file__).resolve().parent.parent  # D:\Ai_chat
    client = MultiServerMCPClient(
        {
            "file-reader": {
                # server.py 内含相对导入，必须用模块方式启动（python -m …）；
                # 用 sys.executable 确保子进程与当前进程共用同一解释器；
                # cwd 指到项目根，保证 -m MCP.server 能被导入。
                "command": sys.executable,
                "args": ["-m", MCP_FILE_READER_MODULE],
                "cwd": str(project_root),
                "transport": "stdio",
                "env": {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
            }
        }
    )
    tools = await client.get_tools()
    logger.info("MCP 文件读取工具已加载：%s", [t.name for t in tools])
    return tools


class ChatState(TypedDict):
    """LangGraph 状态。"""

    user_message: str   # 用户本次输入
    ai_response: str    # AI 本次回复
    messages: list      # 完整消息列表（system + 历史 + 当前 user + 工具往返，均为 BaseMessage）
    tool_rounds: int    # 已执行的工具调用轮数（用于限制循环上限）


def prepare_context(state: ChatState) -> dict:
    """节点一：静态上下文组装。

    从数据库检索有效历史，组装完整消息列表（均为 langchain 消息对象）：
        [system] + [历史 user/assistant 交替正序] + [当前 user]
    同时初始化工具轮次计数器为 0。
    """
    messages: list = []

    # 人格提示词作为 System Prompt（非空时才注入）
    if PERSONA_PROMPT:
        messages.append(SystemMessage(content=PERSONA_PROMPT))

    # 历史对话（user/assistant 交替，正序），从裸字典转为 langchain 消息对象
    for item in fetch_history(HISTORY_LIMIT):
        content = item.get("content") or ""
        if item.get("role") == "assistant":
            messages.append(AIMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))

    # 当前用户输入单独放在末尾，不重复进入历史块
    messages.append(HumanMessage(content=state["user_message"]))

    return {"messages": messages, "tool_rounds": 0}


def call_llm(state: ChatState) -> dict:
    """节点二：模型决策（langchain 标准调用）。

    单次调用大模型（不在此处执行工具）：
      - tool_rounds 未达上限时用 llm_with_tools（已 bind_tools 检索工具），
        由模型自行判断是否检索长期记忆（非每次必调）；
      - 达到上限后改用未绑定的 llm，强制模型直接作答；
      - 模型返回 tool_calls 时，将带 tool_calls 的 AIMessage 写入状态，
        交给 execute_tools 节点执行（工具执行与模型决策分离为两个节点）；
      - 模型给出普通回复时取 content 字段结束本轮。
    """
    messages = list(state["messages"])  # 拷贝，避免污染工作流状态
    tool_rounds = state.get("tool_rounds", 0)

    model = _llm_with_tools if tool_rounds < MAX_TOOL_ROUNDS else llm
    response = model.invoke(messages)  # 标准调用入口（替代 client.chat.completions.create）

    if response.tool_calls and tool_rounds < MAX_TOOL_ROUNDS:
        # 预算内且模型发起工具调用：AIMessage 原样入状态，交由 execute_tools 执行
        messages.append(response)
        return {"messages": messages}

    # 普通回复：取 content 字段。
    # 兜底：已达预算上限仍返回 tool_calls 属模型异常，丢弃该调用、仅保留文本作答，
    # 不把悬空的 tool_calls 写回历史。
    if response.tool_calls:
        response = AIMessage(content=response.content or "")
    messages.append(response)
    return {"messages": messages, "ai_response": response.content or ""}


def route_after_llm(state: ChatState) -> str:
    """条件路由：根据模型是否发起工具调用决定走向。

    - 有 tool_calls 且未达轮次上限 → 进入 execute_tools 执行工具；
    - 其余情况（无 tool_calls，或已达上限）→ 结束。
    """
    if state.get("tool_rounds", 0) >= MAX_TOOL_ROUNDS:
        return "finish"
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "execute_tools"
    return "finish"


async def execute_tools(state: ChatState, config: RunnableConfig) -> dict:
    """
    param: state - 当前对话状态，包含 messages 列表和工具轮次计数
           config - LangGraph 运行时配置（含 runtime 对象）
    做什么的: 把带 tool_calls 的最后一条消息交给 ToolNode 统一执行
             （retrieve_memory 与 MCP 文件读取工具都已注册进 _tool_node，
              按工具名自动分发，无需手工 else），结果以 ToolMessage 追加
              到消息历史，同时增加工具轮次
    大致流程与解释:
        1. 拷贝消息列表（末位应是带 tool_calls 的 assistant 消息）
        2. ToolNode 读取末位消息的所有 tool_calls 并逐个执行
        3. 把返回的 ToolMessage 列表追加进消息历史
        4. 返回更新后的消息列表和加一后的 tool_rounds
    return: 字典，包含 "messages" 和 "tool_rounds" 两个键
    """
    # 复制状态中的消息列表，避免直接修改原状态
    messages = list(state["messages"])
    # ToolNode 会执行末位 AIMessage 的 tool_calls，并返回对应 ToolMessage 列表。
    # 必须把 LangGraph 传入的 config 原样透传：ToolNode 需要从 config 里取
    # runtime 对象（CONFIG_KEY_RUNTIME），那是 langgraph 在节点执行期注入的；
    # 只按名（tools）解析"配置键 N/A"报错的根因就是没带上这个 config。
    tool_output = await _tool_node.ainvoke({"messages": messages}, config)

    # 返回更新后的状态：原消息加上工具消息，tool_rounds 加 1
    return {
        "messages": messages + tool_output["messages"],
        "tool_rounds": state.get("tool_rounds", 0) + 1,
    }


def store_context(state: ChatState) -> dict:
    """节点四：存储上下文。

    将本轮对话（用户输入 + AI 回复）写入数据库，供后续请求组装历史。
    """
    store_conversation(state["user_message"], state["ai_response"])
    return {}


async def build_workflow():
    """组装并编译 LangGraph 工作流（需在异步启动阶段调用一次）。

    在此连接 MCP 文件服务器，把 retrieve_memory 与 MCP 工具合并成
    统一的绑定模型（_llm_with_tools）与工具节点（_tool_node），供各节点复用。
    按需求约定：MCP 连接失败会直接把异常抛出，令应用启动失败，不静默降级。
    """
    global _tool_node, _llm_with_tools

    tools = [retrieve_memory]
    if MCP_FILE_READER_ENABLED:
        tools += await _load_mcp_tools()  # 失败即抛出，启动报错
    else:
        logger.info("MCP 文件读取已关闭（MCP_FILE_READER_ENABLED=0），仅保留检索工具")

    _tool_node = ToolNode(tools)
    _llm_with_tools = llm.bind_tools(tools)

    graph = StateGraph(ChatState)

    graph.add_node("prepare_context", prepare_context)
    graph.add_node("call_llm", call_llm)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("store_context", store_context)

    graph.set_entry_point("prepare_context")
    graph.add_edge("prepare_context", "call_llm")
    graph.add_conditional_edges(
        "call_llm",
        route_after_llm,
        {"execute_tools": "execute_tools", "finish": "store_context"},
    )
    graph.add_edge("execute_tools", "call_llm")  # 携带 ToolMessage 回到模型决策
    graph.add_edge("store_context", END)

    return graph.compile()
