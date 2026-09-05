"""LangGraph 工作流：原生深度思考（reasoning_content）+ 工具多轮 + SSE 流式。

模型是原生思考型（deepseek-v4-flash）：一次生成先出推理（reasoning_content），
后出正文（content，最终答案）或工具调用（tool_calls，content 为空）。因此工作流
把「思考 + 作答」收敛在一条链上，不再有旧的伪思考二次调用（think 再单独 generate）：

    prepare_context ─► think_node ──┬─(有 tool_calls 且 tool_rounds<MAX)──► tools_node
       (装对话黑板)    (原生思考:推理→面板,        │                          │
                        工具调用→路由, content→答案)│                          │
                                                  └─(其余: content 即最终答案)──► store_context ─► END
                                                       (tools_node 结束后无条件回 think_node 继续；
                                                        到达 MAX 后 think 不带工具、强制出答案)

思考面板的推理与最终答案从同一次流式里分开取：reasoning_content → thinking 事件
（并记 trace），content → message 事件（并累积 ai_response）。工具轮的推理在
工具结果回喂后的下一次 think 里延续，仍先推理后作答 → 时间线自然呈现
「思考①→工具→思考②→答案」。

事件推送走 emitter（见 sse.py 说明）：FastAPI 端点把 per-request 的 asyncio.Queue
塞进 RunnableConfig.configurable["emit"]；节点 await emit(event, payload)。
没有 emitter（旧 /chat 的 ainvoke 路径）时退化为内部消费、不推送，行为与从前一致。

黑板 ChatState（本轮图内，结束即随 store_context 落库）：
    dialogue   跨轮对话正文：[persona] + 历史(user + 该轮工具结果 + 最终答案) + 当前 user，
               由 prepare_context 一次组装、本轮不再变；每轮 think 都基于它 + tool_ctx。
    tool_ctx   仅当轮工具往返：AIMessage(tool_calls…) + ToolMessage…（工具结果以对象形态
               喂回下一轮 think，模型可精确引用）。
    trace      有序过程记录 [{kind:reasoning|think_text|tool_call|tool_result, …}] → 入库
               process_trace，供前端刷新还原；assistant_message 仍只存最终答案。
               （think_text = 有工具的那轮模型先吐出的前置正文，非最终答案。）
    ai_response 最终答案文本；tool_rounds 工具轮次计数器；user_message 本轮用户输入。

「轮内思考回喂」：think 决定调用工具时，把该次推理放回其 AIMessage 的
reasoning_content（经 llm_patch 写回请求体），使工具结果后的下一次 think 能延续
同一条思考链；跨轮历史（dialogue）按约定不回带思考，只带干净对话。

框架约定（见「标准」文件）：
    LLM 调用统一走 langchain 标准（ChatOpenAI + bind_tools + astream/ainvoke）；
    工具直接以 @tool 对象绑定，不手工拼装 openai tools schema；
    状态中的消息一律使用 langchain 消息对象。
"""

import json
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
    MODEL_REASONING_EFFORT,
    MODEL_THINKING,
    PERSONA_PROMPT,
    REQUEST_TIMEOUT,
)
from backend.database import fetch_history_rows, store_conversation
from backend.llm_patch import apply_patches
from backend.rag.tools import retrieve_memory

logger = logging.getLogger(__name__)

# 让 langchain-openai 能读到/写回 DeepSeek 的 reasoning_content（进程内幂等）。
apply_patches()

# 每次组装上下文时取用的历史轮数（1 轮 = user + assistant 一条 DB 行）
HISTORY_LIMIT = 20

# 该回复轮工具结果的正文上限（供跨轮以文本回带；太长会显著占 token）
_HISTORY_TOOL_TEXT_CAP = 800

# LLM：模型在首次调用时才建立 OpenAI 客户端，模块加载不发起网络请求。
# 思考模式默认开启（deepseek-v4 不传参也返回 reasoning_content），故默认不传思考参数；
# 仅当显式关闭思考 / 调整思考强度时才按需注入（见 config 注释）。
_llm_extra: dict = {}
if MODEL_THINKING == "disabled":
    _llm_extra["extra_body"] = {"thinking": {"type": "disabled"}}
if MODEL_REASONING_EFFORT:
    _llm_extra["reasoning_effort"] = MODEL_REASONING_EFFORT
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=REQUEST_TIMEOUT,
    **_llm_extra,
)

# 绑定工具集 / 工具节点：由 build_workflow() 在异步启动阶段填充。
_llm_with_tools = None
_tool_node: ToolNode | None = None

# 追加到 persona SystemMessage 的输出约定（只在组本次调用局部消息时拼上，不写回黑板/入库）。
ANSWER_NOTE = (
    "\n\n【输出约定】先充分深度思考；需要补充信息时调用工具（长期记忆检索 / 文件读取）。"
    "最终 content 只输出以朝武芳乃口吻、面向用户的 Markdown 回答，紧扣用户最近的问题；"
    "如需引用检索或读取到的内容自然融入即可，但不要复述你的推理过程，也不要罗列工具名。"
)


def _noop(event: str, payload: dict) -> None:
    """无 emitter（旧 /chat 路径）时的占位，直接吞掉事件。"""


def _get_emitter(config: RunnableConfig | None):
    """从运行配置里取出端点注入的 emit 回调；缺省用 noop（不推送、不打断）。"""
    cfg = (config or {}).get("configurable") or {}
    return cfg.get("emit") or _noop


def _text_of(content) -> str:
    """抽取消息/块的文本：兼容纯 str 与 OpenAI content-block 列表形式。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _str(value) -> str:
    """统一把字段转字符串（additional_kwargs 里的值可能是 None/str 等）。"""
    return value if isinstance(value, str) else ("" if value is None else str(value))


def _with_answer_note(messages: list) -> list:
    """返回局部副本：把输出约定并入头部 persona SystemMessage（不污染黑板/入库）。

    OpenAI 兼容接口对「位于消息列表最前的 system」兼容性最好，故只并入 index 0。
    """
    note = ANSWER_NOTE
    if messages and isinstance(messages[0], SystemMessage):
        return [SystemMessage(content=messages[0].content + note)] + list(messages[1:])
    return [SystemMessage(content=note)] + list(messages)


# ── 黑板（ChatState）── ─────────────────────────────────────────────
class ChatState(TypedDict):
    """LangGraph 状态。

    dialogue/tool_ctx/trace 语义见模块 docstring。思考正文不进入 dialogue（避免
    一锅炖）；只有该轮工具往返进 tool_ctx；推理/工具的有序记录进 trace 待落库。
    """

    user_message: str      # 用户本次输入
    dialogue: list         # 跨轮对话正文：[persona]+历史+当前 user（prepare 一次组装）
    tool_ctx: list         # 仅当轮工具往返（BaseMessage），初值 []
    trace: list            # 有序过程记录（JSON 可序列化），最终入 process_trace
    ai_response: str       # 本轮最终答案（think 的最后一次调用 content）
    tool_rounds: int       # 已执行的工具调用轮数（限制循环上限）


def _history_tool_text(process_trace) -> str:
    """把一轮的 process_trace 里工具调用/结果抽成紧凑文本（跨轮回带用，不含思考）。"""
    if not process_trace:
        return ""
    lines = []
    for entry in process_trace:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        if kind == "tool_call":
            args = entry.get("arguments") or {}
            try:
                arg_text = json.dumps(args, ensure_ascii=False)
            except (TypeError, ValueError):
                arg_text = str(args)
            lines.append(f"[调用了工具「{entry.get('name', '')}」：{arg_text}]")
        elif kind == "tool_result":
            out = _str(entry.get("output"))
            if len(out) > _HISTORY_TOOL_TEXT_CAP:
                out = out[:_HISTORY_TOOL_TEXT_CAP] + "…（已截断）"
            lines.append(f"[工具「{entry.get('name', '')}」返回：{out}]")
    return "\n".join(lines)


def prepare_context(state: ChatState) -> dict:
    """节点一：组装对话黑板 dialogue（一次完成，本轮不再变）。

    - persona SystemMessage（非空才注入）；
    - 跨轮历史：每轮 = 用户 HumanMessage + assistant AIMessage（若该轮用过工具，
      在最终答案前并入工具结果的紧凑文本——注意不带思考/推理，见约定）；
    - 末尾追加当前用户输入。
    同时把 tool_ctx / trace 复位、tool_rounds 归零。
    """
    dialogue: list = []

    if PERSONA_PROMPT:
        dialogue.append(SystemMessage(content=PERSONA_PROMPT))

    for row in fetch_history_rows(HISTORY_LIMIT):
        user = (row.get("user_message") or "").strip()
        assistant = (row.get("assistant_message") or "").strip()
        if not user and not assistant:
            continue
        dialogue.append(HumanMessage(content=user))
        tool_text = _history_tool_text(row.get("process_trace"))
        content = (tool_text + "\n\n" if tool_text else "") + assistant
        dialogue.append(AIMessage(content=content))

    # 当前用户输入单独放在末尾（不重复进入历史块）
    dialogue.append(HumanMessage(content=state["user_message"]))

    return {
        "dialogue": dialogue,
        "tool_ctx": [],
        "trace": [],
        "ai_response": "",
        "tool_rounds": 0,
    }


async def think_node(state: ChatState, config: RunnableConfig) -> dict:
    """节点二：原生深度思考（也是本链路的作答节点）。

    模型先推理后输出：reasoning_content → thinking 事件（记入 trace），content →
    message 事件（累积 ai_response）。结束时：
      - 有 tool_calls 且在预算内 → 把带该次推理的 AIMessage 追加进 tool_ctx，路由工具；
      - 否则 content 即最终答案 → 记 ai_response，路由落库。
    无 emitter（旧 /chat）走一次性 ainvoke，事件与推理展示退化为空。
    """
    emit = _get_emitter(config)
    rounds = state.get("tool_rounds", 0)
    model = _llm_with_tools if rounds < MAX_TOOL_ROUNDS else llm
    model_messages = _with_answer_note(
        list(state.get("dialogue", [])) + list(state.get("tool_ctx", []))
    )

    if emit is _noop:
        # 非流式（/chat 兼容）：一次取回完整结果
        resp = await model.ainvoke(model_messages)
        reasoning = _str((resp.additional_kwargs or {}).get("reasoning_content"))
        content = _text_of(resp.content)
        calls = resp.tool_calls or []
    else:
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        acc = None
        async for chunk in model.astream(model_messages):
            rc = _str((chunk.additional_kwargs or {}).get("reasoning_content"))
            if rc:
                reasoning_parts.append(rc)
                await emit("thinking", {"text": rc})
            text = _text_of(chunk.content)
            if text:
                content_parts.append(text)
                await emit("message", {"text": text})
            acc = chunk if acc is None else acc + chunk
        calls = (acc.tool_calls or []) if rounds < MAX_TOOL_ROUNDS else []
        reasoning = "".join(reasoning_parts)
        content = "".join(content_parts)

    # 更新黑板：trace 记录本次推理（有工具时连前置正文一并记）；工具/答案二选一
    trace = list(state.get("trace", []))
    updates: dict = {"trace": trace}
    if reasoning:
        trace.append({"kind": "reasoning", "text": reasoning})

    if calls:
        # 有 tool_calls 的轮里，模型可能先吐一句面向用户的正文（如“我先查一下…”），
        # 它不是最终答案：不入 ai_response，只记 trace(think_text) 供刷新还原；同时
        # 原样作为 assistant 正文喂回下一轮，与 DeepSeek 规范
        # “assistant = content + reasoning_content + tool_calls”逐字对齐。
        if content:
            trace.append({"kind": "think_text", "text": content})
        kwargs = {"reasoning_content": reasoning} if reasoning else {}
        new_tool_ctx = list(state.get("tool_ctx", [])) + [
            AIMessage(content=content, tool_calls=calls, additional_kwargs=kwargs)
        ]
        updates["tool_ctx"] = new_tool_ctx
        return updates

    updates["ai_response"] = content or ""
    return updates


async def tools_node(state: ChatState, config: RunnableConfig) -> dict:
    """节点三：执行 tool_ctx 末位 AIMessage 的 tool_calls，结果以 ToolMessage 回喂。

    执行前逐条推 tool_call / 记 trace；执行后逐条推 tool_result / 记 trace。
    必须把 LangGraph 注入的 config 原样透传给 _tool_node.ainvoke——ToolNode 需要从
    config 取 runtime 对象（CONFIG_KEY_RUNTIME），否则 MCP 工具报"配置键 N/A"。
    """
    emit = _get_emitter(config)
    dialogue = list(state.get("dialogue", []))
    tool_ctx = list(state.get("tool_ctx", []))
    msgs = dialogue + tool_ctx
    last = msgs[-1]
    calls = list(getattr(last, "tool_calls", None) or [])
    trace = list(state.get("trace", []))

    for c in calls:
        entry = {
            "kind": "tool_call",
            "name": c.get("name", ""),
            "arguments": c.get("args", {}),
        }
        trace.append(entry)
        if emit is not _noop:
            await emit("tool_call", {"name": entry["name"], "arguments": entry["arguments"]})

    # ToolNode 会执行末位 AIMessage 的 tool_calls，返回对应 ToolMessage 列表。
    tool_output = await _tool_node.ainvoke({"messages": msgs}, config)
    out_msgs = list(tool_output["messages"])

    if calls:
        id2name = {c.get("id"): c.get("name", "") for c in calls}
        for m in out_msgs:
            name = getattr(m, "name", None) or id2name.get(
                getattr(m, "tool_call_id", None), ""
            )
            output = _text_of(m.content)
            trace.append({"kind": "tool_result", "name": name, "output": output})
            if emit is not _noop:
                await emit("tool_result", {"name": name, "output": output})

    return {
        "tool_ctx": tool_ctx + out_msgs,
        "trace": trace,
        "tool_rounds": state.get("tool_rounds", 0) + 1,
    }


def route_after_think(state: ChatState) -> str:
    """think_node 后的条件路由：有 tool_calls 且在预算内走工具，否则去落库（本轮结束）。"""
    tool_ctx = state.get("tool_ctx") or []
    if (
        state.get("tool_rounds", 0) < MAX_TOOL_ROUNDS
        and tool_ctx
        and getattr(tool_ctx[-1], "tool_calls", None)
    ):
        return "tools"
    return "store"


def store_context(state: ChatState) -> dict:
    """节点四：本轮（用户输入 + 最终答案 + 过程记录 trace）一次写入数据库。

    assistant_message 只存最终答案；思考与工具有序记录存 process_trace（JSON），
    供刷新还原与跨轮工具结果回带。老代码 fetch_history（拍平 user/assistant）不再被
    本工作流使用——跨轮上下文由 prepare_context 走 fetch_history_rows 重建。
    """
    store_conversation(
        state["user_message"],
        state.get("ai_response", ""),
        process_trace=state.get("trace") or None,
    )
    return {}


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


async def build_workflow():
    """组装并编译 LangGraph 工作流（需在异步启动阶段调用一次）。

    在此连接 MCP 文件服务器，把 retrieve_memory 与 MCP 工具合并成统一的绑定模型
    （_llm_with_tools）与工具节点（_tool_node），供各节点复用。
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
    graph.add_node("think_node", think_node)
    graph.add_node("tools_node", tools_node)
    graph.add_node("store_context", store_context)

    graph.set_entry_point("prepare_context")
    graph.add_edge("prepare_context", "think_node")
    graph.add_conditional_edges(
        "think_node",
        route_after_think,
        {"tools": "tools_node", "store": "store_context"},
    )
    graph.add_edge("tools_node", "think_node")  # 工具结果回喂后继续原生思考（到 MAX 自动作答）
    graph.add_edge("store_context", END)

    return graph.compile()
