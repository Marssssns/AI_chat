"""执行层：判断说“有事”，这里真的去办。

和主图的关系：
  - 工具实例**复用**主图那一批（同一个 MCP 会话、同一个 StructuredTool 对象），
    但**另编译一张图**——独立 state、不读历史、不落 conversation_history。
  - 少几样工具：`delete_file`（内部 interrupt()，无人值守时没人点确认）、
    `task`（它的 `_TASK_LOCK` 是 workflow.py:1702 的模块级全局锁，心跳拿住会卡住
    主人的正常对话）；开了 TOOL_APPROVAL_ENABLED 时，`write_file` / `edit_file`
    也一并排除（同样没人点确认，且这张图没有 checkpointer）。
  - 多一样工具：`heartbeat_notify`，只入队不发送。
"""

import asyncio
import json
import logging
from datetime import datetime
from typing import TypedDict

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from backend.config import TOOL_APPROVAL_ENABLED
from backend.heartbeat import config as hb_config
from backend.heartbeat import store
from backend.llm_gate import llm_slot

logger = logging.getLogger(__name__)


def _brief(value, limit: int) -> str:
    """压成一行并截断。日志是给人扫的，不是存档——整篇文件正文不能往里塞。"""
    flat = " ".join(str(value).split())
    if len(flat) <= limit:
        return flat
    return flat[:limit] + f"…(共 {len(flat)} 字)"

# 不进心跳执行层的工具：理由见模块 docstring
# viking_write 也在里面：它每次写入要重算三张卡、花十几秒，而心跳一轮本身有
# 总超时；更要紧的是没人值守，写坏了没人当场看见。
EXCLUDED_TOOLS = {"delete_file", "task", "viking_write"}
# 开了写工具人工确认（TOOL_APPROVAL_ENABLED=1）时，两个写文件工具也不能进心跳：
# 心跳是无人值守的一轮，没有人能点「同意」，而 interrupt() 在这张没挂 checkpointer 的
# 图上会直接报错——不排除的话，执行层一调写工具就整轮炸掉。
if TOOL_APPROVAL_ENABLED:
    EXCLUDED_TOOLS |= {"write_file", "edit_file"}

EXEC_SYSTEM = """你是芳乃的后台执行进程。现在没有人在看着屏幕，你在替主人处理一件他已经授权你自动处理的事。

【现在时间】{now}（星期{weekday}）

【本次任务】
{intent}

规则：
1. 只做与任务直接相关的事。不要顺手扩大范围，不要开始做别的事。
2. 这个任务描述通常已经够用了，**不要为了搞清背景先去调研**。特别是
   retrieve_memory / search_documents ——它们经常返回完全不相干的内容，会把判断带偏；
   要查什么就直接用对应工具看。**工具调用别超过 3 轮**，
   三轮回不来结论就直接按当下知道的信息处理。
3. 这条流水线九成的任务就是「提醒主人某件事到期了」。这种任务**第一动作就是
   heartbeat_notify**，不需要先调研再决定——你手里已经有任务原文和时间了。
4. heartbeat_notify 是**入队**，不是立刻发送。
   所以那里写清楚“要传达什么事实”，具体的措辞之后会由你自己用主人熟悉的语气重新组织。
5. 如果查下来发现这件事不值得打扰主人（已经做完了、或者判断有误），
   直接说明原因然后结束，不要调 heartbeat_notify。
6. 写文件只能写进工具允许的那个输出目录（工具会告诉你路径）：新建用 write_file，
   改已有文件用 edit_file，一次最多写两个。
   绝不尝试删除任何东西。
7. 最后用一小段话总结你做了什么，这段会进运行记录，不会发给主人。"""


def make_notify_tool(run_id: int | None):
    """造一个只给本次心跳用的 notify 工具。"""

    @tool
    def heartbeat_notify(intent: str) -> str:
        """把一件“想告诉主人”的事排进发送队列，由后台择机用你的人格口吻发到 QQ。

        intent 写要传达的**事实**，不是写死的台词。真正说出口的那句话会由你在投递时
        重新生成，所以这里用第一人称描述意图就够了，例如：
        “提醒他提醒文件里那条季度报告今天 18:00 截止”。

        返回“已排队”表示成功。
        """
        text = (intent or "").strip()
        if not text:
            return "空意图，未排队。"
        try:
            out_id = store.create_outbox(
                text, run_id=run_id, session_id=hb_config.HEARTBEAT_WECHAT_SESSION_ID
            )
        except Exception as exc:
            logger.exception("[heartbeat] 入队失败")
            return f"入队失败：{exc}"
        logger.info("[heartbeat] 已入队 outbox id=%s intent=%.60s", out_id, text)
        return f"已排队（outbox id={out_id}），主人稍后会收到。"

    return heartbeat_notify


class ExecState(TypedDict):
    messages: list
    rounds: int


def _build_graph(tools: list, model, system_prompt: str):
    """编译一次性的执行图。没有 checkpointer——它不需要中断，也没有人恢复它。"""
    tool_node = ToolNode(tools)
    llm_tools = model.bind_tools(tools)

    async def think(state: ExecState) -> dict:
        messages = [SystemMessage(content=system_prompt)] + list(state["messages"])
        round_no = int(state.get("rounds") or 0) + 1
        logger.info("[exec] ── 第 %d/%d 轮思考 ──", round_no, hb_config.HEARTBEAT_EXEC_MAX_ROUNDS)
        # 心跳是无人值守的后台活，优先级低于主人的对话，但同样共用一份并发额度——
        # 不纳入闸就等于留了个后门：主人在聊天时心跳照发，一起把 RPM 顶爆。
        async with llm_slot("heartbeat"):
            resp = await llm_tools.ainvoke(messages)

        content = getattr(resp, "content", "") or ""
        if isinstance(content, list):
            content = json.dumps(content, ensure_ascii=False)
        content = str(content).strip()
        if content:
            logger.info("[exec] 模型说：%s", _brief(content, 400))

        extra = getattr(resp, "additional_kwargs", None) or {}
        if isinstance(extra, dict):
            reasoning = extra.get("reasoning_content")
            if reasoning:
                logger.info("[exec] 思考过程：%s", _brief(reasoning, 800))

        calls = getattr(resp, "tool_calls", None) or []
        for call in calls:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "?")
            args = call.get("args") if isinstance(call, dict) else getattr(call, "args", {})
            try:
                arg_text = json.dumps(args, ensure_ascii=False)
            except Exception:
                arg_text = str(args)
            logger.info("[exec] → 调用 %s(%s)", name, _brief(arg_text, 300))
        if not calls:
            logger.info("[exec] 没有工具调用，这一轮就是终稿")

        return {
            "messages": list(state["messages"]) + [resp],
            "rounds": round_no,
        }

    async def act(state: ExecState) -> dict:
        out = await tool_node.ainvoke({"messages": state["messages"]})
        returned = list(out.get("messages") or [])
        for msg in returned:
            logger.info(
                "[exec] ← %s 返回：%s",
                getattr(msg, "name", "工具"),
                _brief(getattr(msg, "content", ""), 300),
            )
        return {"messages": list(state["messages"]) + returned}

    def route(state: ExecState) -> str:
        last = state["messages"][-1] if state["messages"] else None
        has_calls = bool(getattr(last, "tool_calls", None))
        if has_calls and int(state.get("rounds") or 0) < hb_config.HEARTBEAT_EXEC_MAX_ROUNDS:
            return "tools"
        return "end"

    graph = StateGraph(ExecState)
    graph.add_node("think", think)
    graph.add_node("tools", act)
    graph.set_entry_point("think")
    graph.add_conditional_edges("think", route, {"tools": "tools", "end": END})
    graph.add_edge("tools", "think")
    return graph.compile()


def _resolve_tools(run_id: int | None) -> list:
    # 延迟导入：workflow 会拉起 MCP/Chroma 一大票东西，放在模块顶部会让
    # `from backend.heartbeat import tasks` 这种轻量用法也被迫背着它。
    from backend.workflow import get_bound_tools

    all_bound = get_bound_tools()
    if not all_bound:
        # 空表意味着 build_workflow 还没跑完。这时候只剩 heartbeat_notify 可用，
        # 模型会空转烧 token 然后什么也没干——不如当场炸，让 scheduler 记一条失败。
        raise RuntimeError("[heartbeat] 主图工具表尚未绑定（build_workflow 未执行），执行层无法工作")

    bound = [t for t in all_bound if t.name not in EXCLUDED_TOOLS]
    bound.append(make_notify_tool(run_id))
    names = [t.name for t in bound]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        # ToolNode 按名索引，重名会静默顶掉——必须当场炸，不能带着隐患跑
        raise RuntimeError(f"[heartbeat] 执行层工具名重复：{dup}")
    return bound


async def run(intent: str, run_id: int | None = None) -> tuple[str, list[int]]:
    """执行一件判定出来的事。返回 (过程摘要, 本轮新入队的 outbox id 列表)。"""
    from langchain_openai import ChatOpenAI

    from backend.config import API_KEY, BASE_URL, MODEL_NAME

    before_max = await _max_outbox_id()

    tools = _resolve_tools(run_id)

    # 执行层用远端主模型，不用本地小模型：多轮 tool calling 小模型会掉工具、写错参数、原地循环。
    model = ChatOpenAI(
        model=MODEL_NAME,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0.2,
        timeout=hb_config.HEARTBEAT_EXEC_TIMEOUT_SEC,
        max_retries=1,
    )

    now = datetime.now()
    graph = _build_graph(
        tools,
        model,
        EXEC_SYSTEM.format(
            now=now.strftime("%Y-%m-%d %H:%M"),
            weekday="一二三四五六日"[now.weekday()],
            intent=intent,
        ),
    )
    state = {"messages": [], "rounds": 0}

    logger.info("[exec] 开始处理：%s", _brief(intent, 300))
    logger.info("[exec] 可用工具（%d）：%s", len(tools), ", ".join(t.name for t in tools))

    result = await graph.ainvoke(
        state, config={"recursion_limit": hb_config.HEARTBEAT_EXEC_MAX_ROUNDS * 2 + 2}
    )

    # 摘要取最后一条 AI 消息的正文（工具往返之后的那句总结）
    summary = ""
    for msg in reversed(result.get("messages") or []):
        if getattr(msg, "type", "") == "ai" and not getattr(msg, "tool_calls", None):
            content = msg.content
            summary = content if isinstance(content, str) else str(content)
            break

    after_ids = await _new_outbox_ids(before_max)
    new_ids = sorted(after_ids)
    logger.info(
        "[heartbeat] 执行完成 rounds=%s 新入队=%d %s",
        result.get("rounds"),
        len(new_ids),
        new_ids,
    )
    if summary.strip():
        logger.info("[exec] 收尾摘要：%s", _brief(summary, 500))
    else:
        logger.warning("[exec] 模型没有给出收尾摘要（最后一轮没有不带 tool_calls 的正文）")
    return summary.strip(), new_ids


async def _max_outbox_id() -> int:
    """本轮开始前 outbox 的最大 id。之后 id 比它大的就是这一轮新入队的。"""

    def _query() -> int:
        from backend.database import SessionLocal
        from backend.heartbeat.schema import HeartbeatOutbox

        s = SessionLocal()
        try:
            return int(s.query(HeartbeatOutbox.id).order_by(HeartbeatOutbox.id.desc()).limit(1).scalar() or 0)
        finally:
            s.close()

    try:
        return await asyncio.to_thread(_query)
    except Exception:
        logger.exception("[heartbeat] 读取 outbox 最大 id 失败")
        return 0


async def _new_outbox_ids(after_id: int) -> set[int]:
    """id > after_id 的行。用「起点快照 + 查新行」而不是全表差集，表长了也不会变慢。"""

    def _query() -> set[int]:
        from backend.database import SessionLocal
        from backend.heartbeat.schema import HeartbeatOutbox

        s = SessionLocal()
        try:
            rows = s.query(HeartbeatOutbox.id).filter(HeartbeatOutbox.id > after_id).all()
            return {row[0] for row in rows}
        finally:
            s.close()

    try:
        return await asyncio.to_thread(_query)
    except Exception:
        logger.exception("[heartbeat] 读取新入队 id 失败")
        return set()
