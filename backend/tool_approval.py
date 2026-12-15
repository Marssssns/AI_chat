"""写类工具的人工确认包装（对应 config.TOOL_APPROVAL_ENABLED，默认关）。

为什么是「包装一层」而不是改工具本身：
    interrupt() 必须发生在工具内部、并且处在 LangGraph 的运行时上下文里；而「哪些工具算
    需要拦」是**装配期**的决定。放在 build_workflow 组装工具表的那一刻最省事：开关关着时
    这些工具还是原来那个对象，这条确认路径连一行代码都不经过。

确认必须落在任何副作用之前：
    用户答复后 LangGraph 会把整轮工具**从头重跑一遍**，interrupt() 之前的代码会再执行
    一次。所以包装层里只做「取参数、拼预览、interrupt()」这三件事，真正的写盘 /
    写库逻辑仍在原工具的 coroutine 里，且只会在 approved 之后才被调用。

不包 delete_file：
    它自己的 interrupt() 里带着更具体的信息（删除理由 + 文件路径），前端那张卡也按这个
    形状渲染；再包一层只会把 payload 套成双层。另外三个写工具（新建文件 / 编辑文件 /
    写资料库）没有这种自带确认，才需要包。
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from langgraph.types import interrupt

from backend.config import TOOL_APPROVAL_ENABLED

# 受确认保护的写类工具 → 中文动作名。label 直接进前端确认卡的标题
# （「⚠ 想<label>，需要你确认」），名称必须和真实工具名一字不差。
APPROVAL_TOOL_LABELS = {
    "write_file": "新建一个文件",
    "viking_write": "写入资料库",
    "edit_file": "修改一个文件",
}

# 每个工具「改的是哪个东西」取哪个参数：文件 / 资料库 / 片段编辑的参数名不同，
# 前端要靠它显示目标路径 / URI，否则用户只能看正文预览、不知道改到哪。
_TARGET_KEYS = {
    "write_file": "file_path",
    "viking_write": "uri",
    "edit_file": "path",
}


def _preview_body(content: Any, limit: int = 160) -> str:
    """把正文参数压成一行预览。

    正文动辄上千字，原样发给前端只会把确认卡撑成一整面墙；压成一行再截断，
    用户扫一眼就知道大概要写什么。空白全部折成单空格——Markdown 里的换行
    在预览里没有意义，反而会把一行切成十几行。
    """
    if not isinstance(content, str):
        return ""
    flat = " ".join(content.split())
    if len(flat) <= limit:
        return flat
    return flat[:limit] + f"…（共 {len(flat)} 字）"


def _preview_edits(edits: Any, limit: int = 160) -> str:
    """把 edit_file 的 edits 数组压成一行：几处、每处把什么换成什么。

    每处的 oldText / newText 各只留开头 40 字——确认卡要的是「改哪儿、大改还是小改」，
    不是完整 diff；用户真要看全文可以点取消后用网页端查看文件。

    param: edits —— 模型传的编辑数组（每项 {oldText, newText}）
    return: 形如「3 处：「旧内容」→「新内容」；…」的一行摘要；空数组返回 ""
    """
    if not isinstance(edits, list) or not edits:
        return ""

    parts = []
    for edit in edits:
        if not isinstance(edit, dict):
            continue
        old = " ".join(str(edit.get("oldText") or "").split())
        new = " ".join(str(edit.get("newText") or "").split())
        if new == "":
            parts.append(f"「{old[:40]}」→ 删除")
        else:
            parts.append(f"「{old[:40]}」→「{new[:40]}」")

    if not parts:
        return ""
    summary = f"{len(parts)} 处：" + "；".join(parts)
    if len(summary) <= limit:
        return summary
    return summary[:limit] + f"…（共 {len(parts)} 处）"


def with_approval(base_tool) -> StructuredTool:
    """把一个写类工具包成「先确认、后执行」的版本。

    名字 / 描述 / 参数表原样沿用，所以模型看到的仍是原来那个工具——它不会因为开关打开
    就多出一个「是否需要确认」的参数，也不会看到两套工具。包装只发生在装配期，
    由调用方（workflow.build_workflow）决定包不包。

    param: base_tool —— 模块里那个原始 StructuredTool（必须是 async 的，本函数会断言）
    return: 新的 StructuredTool；除 coroutine 外一切照抄原工具
    """
    if base_tool.coroutine is None:
        # 三个写工具都是 async def，同步工具包进来会绕过事件循环、也不该走 interrupt。
        raise TypeError(f"{base_tool.name} 不是异步工具，不能包人工确认")

    name = base_tool.name
    label = APPROVAL_TOOL_LABELS[name]
    target_key = _TARGET_KEYS[name]
    original = base_tool.coroutine

    async def guarded(**kwargs) -> str:
        # 中断点。payload 是前端的输入：tool 决定卡片的标题与字段布局，
        # target 是目标路径 / URI，preview 是正文摘要，query 保留一句人话说明
        # （老前端的「理由」栏会读它，保持兼容）。
        target_value = kwargs.get(target_key) or ""
        if name == "edit_file":
            # edit_file 没有 content，要改的内容在 edits 数组里，压成「几处、换成什么」
            preview = _preview_edits(kwargs.get("edits"))
        else:
            preview = _preview_body(kwargs.get("content"))
        decision = interrupt(
            {
                "tool": name,
                "label": label,
                "target": str(target_value),
                "preview": preview,
                "query": f"要{label}：{target_value or '（未提供目标）'}",
            }
        )

        # 用户拒绝：把理由原样转给模型，并明确要求它别再试一次——重试只会把同一张卡
        # 再弹一遍，用户还得再点一次「不同意」。
        if not (isinstance(decision, dict) and decision.get("approved")):
            reason = (decision or {}).get("reason") if isinstance(decision, dict) else None
            reason = reason or "未填写"
            return (
                f"用户拒绝执行 {name}。原因：{reason}。"
                "不要再尝试同样的调用，请向用户说明并征求他下一步怎么做。"
            )

        # 同意之后才进入原工具。这里拿到的 kwargs 就是模型原始参数，原工具的沙箱校验、
        # 上限检查、写盘逻辑全部照常生效——包装层不替它做任何校验。
        return await original(**kwargs)

    return StructuredTool.from_function(
        coroutine=guarded,
        name=name,
        description=base_tool.description,
        args_schema=base_tool.args_schema,
    )


def maybe_wrap(base_tool) -> Any:
    """装配期用的一步式入口：开关打开且这个工具在名单里才包，否则原样返回。

    单独抽出来是为了让 build_workflow 里每一行都只写一次工具名，
    而不是在每个工具旁边各写一遍 `if TOOL_APPROVAL_ENABLED`。
    """
    if not TOOL_APPROVAL_ENABLED or base_tool.name not in APPROVAL_TOOL_LABELS:
        return base_tool
    return with_approval(base_tool)
