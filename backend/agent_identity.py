"""判断当前这次工具调用「是谁在跑」——父 agent 还是子 agent，以及建立在此之上的读取闸门。

只服务一件事：读全文工具（read_file_full / fetch_rendered_full）的上下文闸门。
父 agent 读超大文件会把它自己的上下文顶爆，改派子 agent 才是正解；而子 agent 拿不到
全文就等于这趟委派白费（子图里没有 task，它没法再往下派），所以子 agent 必须放行。

判据不是新造的 id，而是复用现成约定：**子会话 id = 「父 id#tool_call_id」**。
  - 生成处：workflow._sub_session_id（task 工具里算出来的）
  - 落库侧：database.py 也是靠同一条件认子会话
两者与本模块必须保持一致，改动时一起改。

单独放一个模块（而不是塞进 workflow）是因为 file_tools / web_tools 都要用，
而那两个模块被 workflow 导入——放 workflow 里会形成循环依赖。
"""

from __future__ import annotations

# 与 workflow._sub_session_id / database 侧同一约定。改这里要三处一起改。
SUB_SESSION_SEP = "#"


def caller_thread_id(runtime) -> str | None:
    """从 LangGraph 注入的 ToolRuntime 里取调用者会话 id；取不到返回 None。

    runtime 由 LangGraph 按形参注解自动注入（工具签名里写 `runtime: ToolRuntime` 即可，
    模型看不见这个参数）。取不到只有两种情况：工具没声明该形参，或调用发生在图之外
    （单测、脚本直调）。
    """
    if runtime is None:
        return None
    conf = getattr(runtime, "config", None) or {}
    if not isinstance(conf, dict):
        return None
    configurable = conf.get("configurable") or {}
    if not isinstance(configurable, dict):
        return None
    thread_id = configurable.get("thread_id")
    return thread_id if isinstance(thread_id, str) and thread_id else None


def is_sub_session(thread_id: str | None) -> bool:
    """子会话 id 里带分隔符。认不出身份（None）按**父 agent**处理。"""
    return bool(thread_id) and SUB_SESSION_SEP in thread_id


def is_sub_agent(runtime) -> bool:
    """便利函数：认不出身份时返回 False，即当作父 agent。

    刻意的保守方向：拿不准就别把超大内容放进主上下文。代价最多是子 agent 被误挡一次
    （它重调一次即可），而反过来放行的代价是整轮对话被一份巨无霸顶爆。
    """
    return is_sub_session(caller_thread_id(runtime))


def large_read_gate(
    runtime,
    *,
    size: int,
    limit: int,
    target: str,
    unit: str,
    narrowed: bool = False,
    confirmed: bool = False,
) -> str | None:
    """父 agent 读超大内容时的劝退警告；该放行则返回 None。

    read_file_full / fetch_rendered_full 共用这一份判定与文案——两个工具的限制语义完全
    相同，文案分散写两处必然漂移（一处说「请委派」另一处忘了改）。

    param: size      - 本次读到的实际长度
           limit     - 阈值（<=0 表示这道闸关闭）
           target    - 给模型看的目标（文件路径 / URL），让警告可执行
           unit      - size/limit 的单位说法，如 "字"
           narrowed  - 是否走了窄读（page_range / sheet_name）。窄读天然是切片，放行
           confirmed - 模型是否显式传了 confirm_large（已吃过一次警告后仍坚持）
    return: 警告文本（含两条出路）；None = 放行，调用方照常返回正文
    """
    if limit <= 0:                      # 闸门关闭（退回旧行为）
        return None
    if is_sub_agent(runtime):           # 子 agent 就是来吃大内容的，永远放行
        return None
    if narrowed or confirmed:           # 两条豁免都是真的，不是写在提示词里的摆设
        return None
    if size <= limit:
        return None

    return (
        f"⚠️ 原文内容过多，本次未返回正文。\n\n"
        f"- 目标：{target}\n"
        f"- 共 {size} {unit}，超过父 agent 单次读取上限 {limit} {unit}。\n\n"
        f"你有两条路：\n"
        f"1（首选）用 task 工具派一个子 agent 去读它——把你的问题写清楚，让它只把结论带回来。\n"
        f"   这正是这道限制的本意：大内容留在子 agent 的上下文里，不进你的。\n"
        f"2 只有当你确实需要**逐字全文**（要引用具体数值 / 编码 / 格式）时，才传 "
        f"confirm_large=true 重新调用本工具——会多花一轮，但会放行。\n"
        f"   PDF / Excel 也可以改用 page_range / sheet_name 分批窄读。\n\n"
        f"原地原样重复调用不会有任何变化，别重试。"
    )
