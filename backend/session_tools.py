"""跨会话回忆工具：让芳乃想起「别的会话里聊过什么」。

**为什么需要**：QQ 和网页各开一条会话（不共用是有意的——共用就没法按渠道分出不同的
提示词与输出格式）。代价是「你上次在网页上跟我说的那件事」在 QQ 这条会话里天然不可见。
这三个工具把「别的会话」变成模型能主动去查的地方，而不是把两个渠道硬塞进同一条会话。

**网页端还会被动拿到别处的内容**：prepare_context 把本会话在表 session_subscription 里
**订阅**的那些来源会话（前端会话行上的「⇄ 通道」按钮勾选）的轮次按时间混排进本会话的时间线、
摘要并进头部那条 system，带 [会话名] 标记（见 workflow._merge_rows / _merge_note）。
所以「别的会话」对网页端有两条路：被动混排（只管勾选的那几条）和这里的主动查
（任意会话、任意轮数、能看已压缩的原文）。**反过来不看**——单向，来源会话不会被动拿到
本会话的内容。

**数据源全部现成，不新增任何 SQL**：
  - list_conversations → database.list_sessions()：会话列表（改名后的标题 + 轮数 + 活跃时间）
  - recall_recent      → database.fetch_history_rows(limit=rounds)：原文，含已压缩轮次
  - recall_gist        → database.fetch_context_rows()：早期摘要 + 最近未压缩轮次
    后者与上下文压缩用的是**同一套数据**——不是另建一份「大致记忆」，那会变成第三份会
    漂移的记忆副本。

**只给父 agent 绑**（见 workflow.build_workflow 里 sub_tools 的派生）：子 agent 的产出
有 1500 字上限，吞下 20 轮原文只会把它的预算撑爆——回忆是父 agent 的活。

**体量不设闸**：按用户明确要求不控（他担心的是上下文导致输出格式漂移，不是长度）。
但每个工具的返回末尾都会报出本次回忆的字数，让模型自己看得见代价。
"""

from langchain_core.tools import tool

from backend.database import fetch_context_rows, fetch_history_rows, list_sessions

# 摘要正文开头的审计标记。与 workflow._COMPRESSED_PREFIX 是同一个约定——那边写、这边读。
# 这里只能再写一份常量而不是 import：本模块被 workflow 导入，反过来 import workflow 会成环。
# 改一处必须两处一起改（同样的处理见 agent_identity.SUB_SESSION_SEP）。
_COMPRESSED_PREFIX = "[COMPRESSED_HISTORY]"

_RECALL_DEFAULT_ROUNDS = 20
_RECALL_MAX_ROUNDS = 50
# 解析不出会话时，候选清单最多列这么多条——列全了反而把上下文撑起来，而模型只需要
# 认出自己记错的那个名字。
_CANDIDATE_LIMIT = 20


def _fmt_time(value) -> str:
    """把 updated_at 渲染成可读时间。

    list_sessions 的 updated_at 来自 `func.max(created_at)`——聚合函数会丢掉列的类型信息，
    SQLAlchemy 因此返回的是 ISO 字符串（2026-10-08T18:21:55）而不是 datetime。两条路都要认，
    否则要么 crash 要么把带 T 的原始串甩给模型。
    """
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d %H:%M")
    text = str(value or "")
    return text.replace("T", " ")[:16] if text else ""


def _resolve_session(ref: str) -> tuple[str | None, str]:
    """把会话名解析成会话 id。

    return: (session_id, 错误说明)。成功时错误说明为空串，失败时 session_id 为 None
            且错误说明里带候选清单——让模型自己改口径重试，好过我们猜错一个会话
            然后把不相干的历史灌进上下文。

    匹配顺序（从严到宽）：标题精确 → 会话 id → 标题子串。子串命中多个时**不猜**。
    """
    ref = (ref or "").strip()
    if not ref:
        return None, "没有给会话名。先用 list_conversations 看有哪些会话。"

    sessions = list_sessions()
    if not sessions:
        return None, "现在一条会话都还没有。"

    for s in sessions:
        if (s.get("title") or "").strip() == ref:
            return s["session_id"], ""
    for s in sessions:
        if s.get("session_id") == ref:
            return s["session_id"], ""

    hits = [s for s in sessions if ref in (s.get("title") or "")]
    if len(hits) == 1:
        return hits[0]["session_id"], ""

    reason = "「%s」匹配到多个会话，说准确一点" % ref if hits else "没找到叫「%s」的会话" % ref
    lines = [
        "- %s（%d 轮）" % (s.get("title") or "（未命名）", s.get("turn_count") or 0)
        for s in sessions[:_CANDIDATE_LIMIT]
    ]
    return None, "%s。现有会话：\n%s" % (reason, "\n".join(lines))


def _format_turn(index: int, row: dict) -> str:
    """把一行历史渲染成一轮的文本块（只取正文，不带过程记录）。"""
    user = (row.get("user_message") or "").strip()
    assistant = (row.get("assistant_message") or "").strip()
    block = ["【第 %d 轮】" % index]
    if user:
        block.append("用户：%s" % user)
    if assistant:
        block.append("芳乃：%s" % assistant)
    return "\n".join(block)


def _with_footer(body: str, note: str) -> str:
    """在返回正文末尾标出本次回忆的体量——不截断，但让模型看得见代价。"""
    return "%s\n\n（%s；本次回忆共 %d 字）" % (body, note, len(body))


@tool
def list_conversations() -> str:
    """
    做什么的: 列出所有会话的名字与规模。要回顾「别的会话」之前先用它——不然你连有哪些
              会话可查、它叫什么名字都不知道。
    大致流程与解释:
        1. 从 conversation_history 按 session_id 聚合出每个会话（子 agent 的子会话和
           摘要行都不在其中，它们不是一个独立的对话）
        2. 标题取用户改过的名；没改过则取首轮提问的截断
    注意: 只给名字和规模，**不给任何对话内容**——要内容再用 recall_recent / recall_gist。
    return: 一行一个会话「名字（N 轮，最后活跃 时间）」；没有会话时明说没有
    """
    sessions = list_sessions()
    if not sessions:
        return "现在还没有任何会话。"

    lines = [
        "- %s（%d 轮，最后活跃 %s）"
        % (s.get("title") or "（未命名）", s.get("turn_count") or 0, _fmt_time(s.get("updated_at")))
        for s in sessions
    ]
    return "现有会话（共 %d 个）：\n%s" % (len(sessions), "\n".join(lines))


@tool
def recall_recent(session: str, rounds: int = _RECALL_DEFAULT_ROUNDS) -> str:
    """
    param: session - 会话的名字（先用 list_conversations 看有哪些名字）
           rounds - 回顾最近多少轮，一问一答算一轮。默认 20，上限 50
    做什么的: 读某个会话最近若干轮的**原文**。要回顾「近期具体说了什么」用这个。
    大致流程与解释:
        1. 先把 session 解析成会话 id（精确名字 → 会话 id → 名字子串；命中多个则不算，
           把候选清单交回去让你改口径重试）
        2. 取该会话最近 rounds 轮，按时间正序排好
        3. 渲染成「第 N 轮 / 用户：… / 芳乃：…」的文本
    注意: 含**已压缩轮次**的原文（压缩对用户不可见，不该在回忆时缺一块）。
          只要「大概聊过哪些事」的话用 recall_gist 更省，别一上来就拉 20 轮原文。
    return: 逐轮的对话原文；解析不出会话时返回候选清单
    """
    try:
        rounds = int(rounds)
    except (TypeError, ValueError):
        rounds = _RECALL_DEFAULT_ROUNDS
    rounds = max(1, min(rounds, _RECALL_MAX_ROUNDS))

    sid, err = _resolve_session(session)
    if sid is None:
        return err

    rows = fetch_history_rows(limit=rounds, session_id=sid)
    if not rows:
        return "会话「%s」里没有可回顾的对话。" % session

    body = "\n\n".join(_format_turn(i, row) for i, row in enumerate(rows, 1))
    return _with_footer(body, "会话「%s」最近 %d 轮原文" % (session, len(rows)))


@tool
def recall_gist(session: str) -> str:
    """
    param: session - 会话的名字（先用 list_conversations 看有哪些名字）
    做什么的: 读某个会话的**压缩记忆**——早期对话的摘要 + 最近尚未压缩的轮次。
              要知道「那个会话大概聊过哪些事」时用这个，它比 recall_recent 省得多。
    大致流程与解释:
        1. 先把 session 解析成会话 id（规则同 recall_recent）
        2. 取该会话参与上下文组装的全部行：一条压缩摘要（若有）在前，其余按时间正序
        3. 摘要单独成块，其余按轮渲染
    注意: 摘要是对早期对话的**归纳**，不是用户的原话——引用时要当心措辞，别当成原话转述。
          细节对不上或摘要里没提到的事，再用 recall_recent 拉原文核实。
    return: 摘要块 + 未压缩轮次的原文；解析不出会话时返回候选清单
    """
    sid, err = _resolve_session(session)
    if sid is None:
        return err

    rows = fetch_context_rows(sid)
    if not rows:
        return "会话「%s」里没有可回顾的记忆。" % session

    parts = []
    turns = []
    for row in rows:
        if row.get("is_summary"):
            summary = (row.get("assistant_message") or "").strip()
            if summary.startswith(_COMPRESSED_PREFIX):
                summary = summary[len(_COMPRESSED_PREFIX):].strip()
            if summary:
                parts.append("【早期对话的压缩摘要】\n%s" % summary)
            continue
        turns.append(row)

    parts.extend(_format_turn(i, row) for i, row in enumerate(turns, 1))
    if not parts:
        return "会话「%s」里没有可回顾的记忆。" % session

    body = "\n\n".join(parts)
    return _with_footer(body, "会话「%s」的压缩记忆 + 最近 %d 轮" % (session, len(turns)))
