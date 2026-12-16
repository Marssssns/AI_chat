"""文件读取工具：预览探针 + 全文直注（两者都不入库）；以及新建文件工具 write_file、
文件内部编辑工具 edit_file、删除工具 delete_file。

删文件是**唯一带人工确认**的工具，且这个确认在工具内部完成（不走 MCP）：

    delete_file(@tool)        先 interrupt() 挂起本轮、把删除请求推给前端，用户点同意后
                              才走 bash rm 删除（bash 只认 Git 那个，别让 PATH 决定——见 _find_bash），不同意则原样带回拒绝理由。
                              之所以不放在 MCP 子进程里：interrupt() 需要图的运行时上下文，
                              子进程拿不到；而且 MCP 工具会被 get_tools() 自动返回、同时进
                              ToolNode，反而要额外写一套「摘出来」的逻辑才不被绕过审批。
                              调用记录与用户的答复随返回值进 trace，由既有链路落库，本文件
                              不需要任何专门的入表代码（与 read_file / write_file 一致）。

给模型的读文件工具是**两步式**的，且都**不写任何存储**（不写 chroma、不写 file_index）：

    read_file_preview(@tool)  调 MCP 子进程解码本地文件，只返回前 READ_FILE_PREVIEW_CHARS
                              字 + 截断标记——廉价探针，模型据此判断该文件是否相关。
    read_file_full(@tool)     同一个解码取完整正文，ToolMessage 原样全文喂回模型
                              （整段注入上下文）。上限由 READ_FILE_FULL_MAX_CHARS 兜底
                              （0 = 不限）。

解码统一走 _read_via_mcp：即 MCP 子进程的 read_file（主进程不 import 文件解析库），
由 workflow.build_workflow 经 set_mcp_read_file_tool 注入；该原始工具不绑定给模型。

写文件同理，走另一个 MCP 子进程（markdown-writer，Go）：

    write_file(@tool)         **只用于新建文件**：目标已存在就拒绝，并提示改用 edit_file。
                              路径解析、绝对路径与后缀白名单都在主进程校验（见
                              _resolve_write_target）——markdown-writer 自身没有任何沙箱，
                              路径校验只有一句「不含 ..」，绝对路径原样接受、后缀不校验，
                              所以限制目录范围这件事只能由这里做。真正落盘走 _write_via_mcp：
                              即 MCP 子进程的 write（临时文件 + rename 的原子写入），由
                              workflow.build_workflow 经 set_mcp_write_file_tool 注入；
                              该原始工具不绑定给模型，且它连同 verify/json_* 一起被丢弃。
    模型侧的写工具是这两个：write_file（只新建）、edit_file（改已有文件）。

另一个**文件内部编辑**工具，走官方 filesystem MCP 服务器（Node，不是 markdown-writer）：

    edit_file(@tool)          按原文片段改文件：oldText 是锚点，newText 是替换后的内容。
                              新内容多几行 = 插入，newText 为空 = 删除；一次可多处编辑，
                              全有匹配才落盘。沙箱仍是同一套（_resolve_write_target），
                              真正落盘走 _edit_file_impl → 注入的原始 MCP edit_file。
                              之所以单开一个服务器：markdown-writer 只有整篇覆盖，
                              官方这个服务器的 edit_file 才会做「按片段定位 + diff 预览」。

以下旧 RAG 链路的代码完整保留、当前**不绑定给模型**（需要时可加回 tools 列表回切）：

    read_file(@tool)            返回全文，由 workflow.tools_node 截断成 500 字摘要喂给
                                模型，全文写入 trace/SSE（前端卡片展示、DB 审计）。
    search_file_content(@tool)  对「曾读取过的文件」做语义片段检索
                                （source_type="tool_result"，与用户记忆隔离）。
    index_file_content()        全文语义分块 → Chroma 入库 → 记 file_index。
                                幂等 by 文件指纹 file_uid=sha256(path:size:mtime)：
                                指纹未变仅刷 last_read_at；变了先按 file_path 清旧块再重索引。
                                （tools_node 经 asyncio.to_thread 调，阻塞的嵌入不卡事件循环）

框架约定（同 retrieve_memory）：工具以 @tool 对象交给 bind_tools；检索在
backend.rag.chroma_store 内做 where 元数据过滤隔离。
"""

import asyncio
import hashlib
import logging
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.tools import StructuredTool, tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import interrupt

from backend.agent_identity import large_read_gate
from backend.config import (
    READ_FILE_FULL_MAX_CHARS,
    READ_FILE_PARENT_MAX_CHARS,
    READ_FILE_PREVIEW_CHARS,
    WRITE_ALLOWED_SUFFIX_SET,
    WRITE_MAX_CHARS,
    WRITE_OUTPUT_DIR,
)
from backend.database import get_file_index_by_path, upsert_file_index
from backend.rag.chroma_store import SOURCE_TYPE_TOOL_RESULT, get_chroma_store
from backend.rag.chunker import get_chunker

logger = logging.getLogger(__name__)

# 面向模型的写文件工具名。workflow 记 trace / 过滤 file_refs 都要按它判断，
# 三处必须一致，故在此导出为常量（而不是各写各的字面量）。
WRITE_FILE_TOOL_NAME = "write_file"
# 删文件工具名。与上面同理：workflow 组装子 agent 的工具表时要按它排除——本工具内部
# 用 interrupt() 挂起等人工审批，而审批只作用于父会话的 thread，子 agent 拿不到答复。
DELETE_FILE_TOOL_NAME = "delete_file"
# 文件内部编辑工具名。workflow 记 trace 时要按它截断 oldText/newText，组装子 agent 的
# 工具表时也要按它排除（开了人工确认后它同样不能出现在无 checkpointer 的子图里）。
EDIT_FILE_TOOL_NAME = "edit_file"

# 主进程 read_file 解码用的「隐藏」原始 MCP read_file 工具。
# 由 workflow.build_workflow 在异步启动阶段经 set_mcp_read_file_tool 注入；
# 该工具不会被绑定给模型（避免同名冲突），仅作为解码器。
_mcp_read_tool = None

# 主进程 write_file 落盘用的「隐藏」原始 MCP write 工具。由 workflow.build_workflow
# 经 set_mcp_write_file_tool 注入；同样不绑定给模型——模型只见沙箱化后的 write_file。
_mcp_write_tool = None

# 主进程 edit_file 落盘用的「隐藏」原始 MCP edit_file 工具（官方 filesystem server）。
# 由 workflow.build_workflow 经 set_mcp_edit_file_tool 注入；模型只见做过沙箱校验的版本。
_mcp_edit_tool = None


def set_mcp_read_file_tool(raw_tool) -> None:
    """注入原始 MCP read_file 适配器工具（解码走子进程，主进程不 import 文件解析库）。"""
    global _mcp_read_tool
    _mcp_read_tool = raw_tool


async def _read_via_mcp(
    file_path: str,
    sheet_name: Optional[str] = None,
    page_range: Optional[str] = None,
) -> str:
    """调用注入的原始 MCP read_file 解码文件，返回纯文本或与 MCP 一致的错误串。

    所有读文件工具（read_file_preview / read_file_full / 旧 read_file）共用此处：
    MCP 未注入（未启用）与异常都转成错误串返回，不抛给上层、不中断对话轮。
    """
    if _mcp_read_tool is None:
        return "Error: 文件读取工具未初始化（MCP 未启用）"
    try:
        args: dict = {"file_path": file_path}
        if sheet_name:
            args["sheet_name"] = sheet_name
        if page_range:
            args["page_range"] = page_range
        content = await _mcp_read_tool.ainvoke(args)
        return _block_text(content)
    except Exception as exc:
        return f"Error: {exc}"


def _block_text(content) -> str:
    """把 ainvoke 返回的 content（str 或 content-block 列表）抽取成纯文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_block_text(b) for b in content)
    if isinstance(content, dict):
        t = content.get("text")
        return t if isinstance(t, str) else ("" if t is None else str(t))
    t = getattr(content, "text", None)
    return t if isinstance(t, str) else ("" if t is None else str(t))


def _is_error_output(text: str) -> bool:
    """是否为 MCP 服务器返回的错误串（非真实读取内容）。前缀与 MCP/server.py 一致。"""
    return text.startswith(
        (
            "File not found:",
            "Unsupported file format:",
            "File reading error:",
            "File info error:",
            "Error:",
        )
    )


def is_file_read_error(text: str) -> bool:
    """公开封装 _is_error_output：供 workflow.tools_node 判断是否跳过索引/截断。"""
    return _is_error_output(text)


def set_mcp_write_file_tool(raw_tool) -> None:
    """注入原始 MCP write 适配器工具（真正落盘在子进程里做，主进程不碰文件系统）。"""
    global _mcp_write_tool
    _mcp_write_tool = raw_tool


def set_mcp_edit_file_tool(raw_tool) -> None:
    """注入原始 MCP edit_file 适配器工具（官方 filesystem server）。

    与 write 同一个套路：这个原始工具**不绑定给模型**，只作内部执行器；模型看到的是
    下面做了沙箱校验、并可能被人工确认包一层的那份。
    """
    global _mcp_edit_tool
    _mcp_edit_tool = raw_tool


async def _write_via_mcp(abs_path: str, content: str) -> str:
    """调用注入的原始 MCP write 落盘，返回成功串或 "Error: " 开头的错误串。

    与 _read_via_mcp 同约定：未注入与任何异常都转成错误串返回，不抛给上层、不中断对话轮。
    原始 MCP write 的参数名是 path（见 Go internal/tools/write.go 的 WriteArgs），
    与模型侧的 file_path 不同，这里做一次翻译。
    写工具那个 client 设了 handle_tool_errors=False，所以 Go 侧的 isError 会抛异常
    落到下面 except——不必去嗅探它的成功文案（"Successfully wrote…"），避免和 Go 耦合。
    """
    if _mcp_write_tool is None:
        return "Error: 文件写入工具未初始化（MCP 未启用）"
    try:
        out = await _mcp_write_tool.ainvoke({"path": abs_path, "content": content})
    except Exception as exc:
        return f"Error: 写入失败：{exc}"
    return _block_text(out).strip()


def _write_output_dir() -> Path:
    """写入根目录的绝对路径（已 realpath）。不存在则创建。"""
    d = Path(WRITE_OUTPUT_DIR).expanduser()
    if not d.is_absolute():
        # 相对路径按项目根解析，与 config 里其它「项目内相对路径」的约定一致
        d = Path(__file__).resolve().parent.parent.parent / d
    d = Path(os.path.realpath(d))
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_output_dir() -> Path:
    """公开的写入门控根目录（已 realpath、已确保存在）。

    只给 workflow 用：启动 filesystem MCP 之前必须把允许目录准备好，否则服务器会因为
    目录不存在直接退出，edit_file 永远装不上。真正写盘仍然只走下面那套沙箱。
    """
    return _write_output_dir()


def _resolve_write_target(file_path: str):
    """把模型给的 file_path 解析成「写入根目录内」的绝对路径；不合法时返回错误串。

    三条检查，全部在 realpath **之后**判定——目录内指向外面的符号链接/junction 会先被
    解析掉，随后因落在根目录之外被拦下：

      1. 必须落在 _write_output_dir() 内（is_relative_to 在 Windows 上大小写不敏感，且是
         逐段比较，不会把 outputevil/ 误判成 output/ 的子目录）
      2. 必须带文件名，且后缀在 WRITE_ALLOWED_SUFFIX_SET 白名单内
      3. 不得含 ".."，与 Go 侧 pathutil.Resolve 的 strings.Contains 校验保持一致，
         否则会被子进程拒绝、模型只看到一句英文错误

    约定：相对路径按输出目录解析（主用法）；绝对路径也接受，但必须已经在该目录内
    ——模型可能从上一轮的工具结果里回抄了一个绝对地址，为此硬失败会白烧一轮工具调用。

    return: Path（校验通过的绝对路径）或 str（"Error: " 开头的错误串）
    """
    raw = str(file_path or "").strip()
    if not raw:
        return "Error: 未提供 file_path，请给出文件名（如 周计划.md）"
    if ".." in raw:
        return f"Error: file_path 不能包含 ..（拒绝：{raw}）"

    base = _write_output_dir()
    p = Path(raw)
    try:
        target = Path(os.path.realpath(p if p.is_absolute() else base / raw))
    except (OSError, ValueError) as exc:      # 非法字符 / NUL / 路径过长
        return f"Error: file_path 非法：{raw}（{exc}）"

    # UNC、\\?\ 扩展路径、其它盘符在这里都会落在 base 之外 → 一并拒绝
    if target == base or not target.is_relative_to(base):
        return f"Error: 只允许写入 {base} 目录内（拒绝：{raw}）"
    if target.suffix.lower() not in WRITE_ALLOWED_SUFFIX_SET:
        allowed = "/".join(sorted(WRITE_ALLOWED_SUFFIX_SET))
        return f"Error: 只允许写入 {allowed} 类型的文件（拒绝：{raw}）"
    return target


@tool
async def write_file(file_path: str, content: str) -> str:
    """
    param: file_path - 要新建的文件名或相对子路径（如 "周计划.md"、"plans/周计划.md"）
           content - 要写入的完整正文（Markdown / 纯文本）
    做什么的: **只用于新建文件**：把一段正文保存成本地新文件（计划、笔记、整理结果）。
              目标文件已存在时直接拒绝——修改已有文件请用 edit_file（按原文片段改），
              整篇重写也走 edit_file（oldText 给整篇原文，newText 给新正文）。
              只能写入专用输出目录，写到别处会被拒绝。
    大致流程与解释:
        1. 把 file_path 解析到输出目录内并做沙箱校验（越界 / 含 .. / 后缀不在白名单一律拒绝）
        2. 文件已存在则拒绝，不落盘
        3. 调注入的原始 MCP write 落盘（子进程原子写入：临时文件 + rename）
    注意: 只在用户明确要求「保存 / 导出 / 写成文件 / 整理成一份」时调用，
          不要为了给自己留记录而擅自写文件；file_path 给文件名即可，不必传绝对路径。
          禁止擅自修改 skill.md：它是系统提示词的一部分，由用户自己维护，每次改动都会
          让整轮提示词失效。除非用户在本轮明确要求改它，否则一律不许写入 / 覆盖 skill.md，
          也不要「顺手」更新它——哪怕你发现它过时、有错、漏了条目，也要先口头告诉用户，
          由他决定改不改、怎么改。
    return: 写入成功提示（文件名 + 字节数）或错误提示
    """
    target = _resolve_write_target(file_path)
    if isinstance(target, str):          # 沙箱拒绝：已经是 "Error: " 开头的错误串
        return target

    if target.exists():
        return (
            f"Error: 文件已存在：{target.name}。write_file 只用于新建文件；"
            "修改已有文件请用 edit_file（oldText 锚定原文片段、newText 是替换后的内容，"
            "整篇重写就让 oldText 覆盖整篇原文）"
        )

    body = content if isinstance(content, str) else str(content or "")
    if not body.strip():
        return "Error: content 为空，没有可写入的内容"
    if WRITE_MAX_CHARS > 0 and len(body) > WRITE_MAX_CHARS:
        # 只拒绝、不截断：截断会静默写出一份残缺文件，比报错更糟
        return (
            f"Error: 单次写入上限 {WRITE_MAX_CHARS} 字，本次 {len(body)} 字；"
            "请分多次、每次写一部分"
        )

    text = await _write_via_mcp(str(target), body)
    if text.startswith("Error:"):
        return text
    return f"已写入 {target.name}（{len(body.encode('utf-8'))} 字节）→ {target}"


async def _edit_file_impl(path: str, edits: list, dryRun: bool = False) -> str:
    """edit_file 的实现：先过写入门控，再把绝对路径交给注入的原始 MCP 工具。

    param: path —— 模型给的文件名或相对子路径；相对输出目录解析，绝对路径必须已在目录内
           edits —— 编辑数组，每项 {oldText, newText}；oldText 是文件里的原文片段
           dryRun —— 只回 diff、不落盘
    return: MCP 服务器返回的 diff / 成功提示，或 "Error: " 开头的错误串

    沙箱与 write_file 完全同一套（见 _resolve_write_target）：目录外、
    含 ..、后缀不在白名单，都在这层就被拦下，子进程根本收不到调用。
    """
    if _mcp_edit_tool is None:
        return "Error: 文件编辑工具未初始化（MCP 未启用）"

    target = _resolve_write_target(path)
    if isinstance(target, str):          # 沙箱拒绝：已经是 "Error: " 开头的错误串
        return target

    if not isinstance(edits, list) or not edits:
        return "Error: edits 为空，没有可编辑的内容"

    try:
        # 参数名照原始 MCP 工具：path / edits / dryRun。翻译只发生在路径这一步——
        # 模型传的可能是相对文件名，官方服务器按进程 cwd 解析会把目录判成越界。
        content = await _mcp_edit_tool.ainvoke(
            {"path": str(target), "edits": edits, "dryRun": bool(dryRun)}
        )
        return _block_text(content)
    except Exception as exc:
        # 与 _write_via_mcp 同约定：异常收敛成错误串回给模型，不中断这一轮对话
        return f"Error: 编辑失败：{exc}"


_EDIT_FILE_DESCRIPTION_SUFFIX = """

【用法补充（必读）】
- path：文件名或相对子路径，相对写入目录解析；绝对路径必须已经在该目录内。
- edits：数组，每项 {"oldText": 原文片段, "newText": 替换后的内容}。
  - 替换：oldText 填要被换掉的那段，newText 填换上去的内容。
  - 插入：oldText 填相邻的一行作锚点，newText = 那一行 + 换行 + 新增内容（锚点行要原样保留）。
  - 删除：newText 填空字符串。
  - 一次可以传多条；**只要有一条 oldText 匹配不上，整批都不会落盘**。
- oldText 必须在文件里唯一。片段太短（例如只写「- 今天」）可能命中多处、改错地方；
  先 read_file_full 读回原文，再复制一段足够长的原文当锚点。
- 改之前先 dryRun=true 看 diff，确认位置对了再 dryRun=false 落盘。
- 只支持 UTF-8 文本。非 UTF-8 文件（例如 GBK 记事本）不要直接用 edit_file，
  先跟用户确认怎么处理（另存为 UTF-8，或确认后删掉重建成新的）。
- 禁止擅自修改 skill.md：它是系统提示词的一部分，除非用户本轮明确要求，否则不许动。
"""


def build_edit_file_tool(raw_tool) -> StructuredTool:
    """用原始 MCP edit_file 的参数表，造出模型侧那个做过沙箱校验的 edit_file。

    参数名与描述沿用官方工具（path / edits / dryRun），只在末尾补一段中文用法；
    不另造 schema，免得模型看到两套字段名。原始工具本身不绑定给模型。
    """
    return StructuredTool.from_function(
        coroutine=_edit_file_impl,
        name=EDIT_FILE_TOOL_NAME,
        description=(raw_tool.description or "") + _EDIT_FILE_DESCRIPTION_SUFFIX,
        args_schema=raw_tool.args_schema,
    )


def _find_bash() -> Optional[str]:
    """找一个**真** bash 的绝对路径，找不到返回 None。

    Windows 自带的 %SystemRoot%\\System32\\bash.exe 是 WSL 转发器、**不是 bash**：机器上没装
    WSL 发行版时它只会打印 `execvpe(/bin/bash) failed: No such file or directory`，一件事都
    不做（2026-10-01 实测）。而 shutil.which("bash") 在 Windows 上恰好会优先撞上它——只认
    路径判断，凡落在 System32 下的 bash.exe 一律不要。
    """
    if os.name != "nt":
        return shutil.which("bash")

    # 1) 最靠谱：由 git.exe 反推它自带的 bash（安装位置随意，D:\Git 这种也认）
    git = shutil.which("git")
    if git:
        root = Path(git).resolve().parent.parent
        for rel in ("bin/bash.exe", "usr/bin/bash.exe"):
            if (root / rel).is_file():
                return str(root / rel)

    # 2) PATH 上的 bash，排除 WSL 转发器
    wsl_stub = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "bash.exe"
    found = shutil.which("bash")
    if found:
        try:
            if Path(found).resolve() != wsl_stub.resolve():
                return found
        except OSError:
            pass

    # 3) 常见安装位置兜底
    for root in (Path(r"C:\Program Files\Git"), Path(r"C:\Program Files (x86)\Git")):
        if (root / "bin/bash.exe").is_file():
            return str(root / "bin/bash.exe")
    return None


_BASH = _find_bash()


@tool
async def delete_file(reason: str, file_path: str) -> str:
    """
    param: reason - 为什么要删除这个文件（会展示给用户，供其判断是否同意）
           file_path - 要删除的文件的绝对路径
    做什么的: 删除本地的一个文件。不可撤销，所以**必须**先由用户逐次人工确认才会真正执行。
    大致流程与解释:
        1. 在本工具内部中断本轮（LangGraph interrupt），把删除请求推给前端，
           等用户在界面上点「同意」或「不同意（可填理由）」
        2. 同意 → 删除（有 Git Bash 就走它的 rm，没有就用标准库删）；不同意 → 原样带回拒绝
           理由，文件不动
    注意: 一次只删一个文件；调用本工具时**不要和别的工具放在同一轮**（同一轮的工具
          会在用户答复后重新执行一遍）；被用户拒绝后不要重试，把拒绝理由转述给用户即可。
    return: 删除结果，或用户拒绝的说明
    """
    # 中断点。这里的代码在用户答复后**会从头重跑一遍**（LangGraph 的节点/工具级重放），
    # 所以 interrupt() 之前不能有任何副作用——重复删除、重复落库都是这么来的。
    decision = interrupt({"query": reason, "file_path": file_path})

    if not (isinstance(decision, dict) and decision.get("approved")):
        user_reason = (decision or {}).get("reason") or "未填写"
        return (
            f"用户拒绝删除 {file_path}。原因：{user_reason}。"
            "不要再尝试删除该文件，请向用户说明并改用其他方案。"
        )

    target = Path(file_path).expanduser().resolve()
    if not target.exists():
        return f"文件不存在：{target}"
    if target.is_dir():
        # 只删单个文件、绝不 rm -rf：目录误删不可逆，这一条不做成选项
        return f"拒绝：{target} 是目录，本工具只删单个文件"

    # 路径走 argv 位置参数（$1）而不是拼进命令串，文件名里的引号 / 分号无法影响命令；
    # `--` 防止文件名以 - 开头时被 rm 当成选项解析。
    #
    # 这里用 to_thread + subprocess.run，**不能**用 asyncio.create_subprocess_exec：
    # Windows 上 uvicorn 一见到 --reload（或 --workers>1）就会把事件循环换成
    # SelectorEventLoop（见 uvicorn/loops/asyncio.py 的 asyncio_loop_factory），而它在
    # Windows 上不支持子进程，会直接抛 NotImplementedError。to_thread 走线程池，
    # 与事件循环类型无关，两种 loop 下都能用（index_file_content 也是这么调阻塞逻辑的）。
    if _BASH:
        proc = await asyncio.to_thread(
            subprocess.run,
            [_BASH, "-c", 'rm -- "$1"', "bash", str(target)],
            capture_output=True,
        )
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", "replace").strip() or "rm 返回非零"
            return f"删除失败：{detail}（{target} 仍在，没有被删掉）"
        return f"已删除 {target}（用户已同意，rm）"

    # 没装 Git、找不到真 bash → 用标准库删。别回落到 PATH 里的 bash：
    # Windows 上那个多半是 WSL 转发器，看着"能跑"其实什么都不做。
    target.unlink()
    return f"已删除 {target}（用户已同意，unlink）"


def _canonical_path(file_path: str) -> str:
    """规范化文件路径（展开 ~、解析相对路径为绝对路径），供索引/file_index 唯一键。"""
    return str(Path(file_path).expanduser().resolve())


def _file_fingerprint(canonical: str):
    """stat 主进程侧文件，返回 (file_size, file_mtime, file_uid)；文件不可读返回 (None,)*3。"""
    try:
        st = Path(canonical).stat()
        uid = hashlib.sha256(f"{canonical}:{st.st_size}:{st.st_mtime}".encode("utf-8")).hexdigest()
        return st.st_size, st.st_mtime, uid
    except OSError:
        return None, None, None


def index_file_content(file_path: str, full_text: str) -> dict:
    """全文语义分块 → 打 source_type='tool_result' 元数据 → Chroma 入库 → 记 file_index。

    同步阻塞（分块 + 嵌入 CPU 密集），由调用方经 asyncio.to_thread 执行。
    幂等 by 文件指纹：指纹未变仅刷新 last_read_at；变了/新文件则先按 file_path
    清旧块再重索引。任何异常都吞掉并记日志——索引失败不得影响对话轮。

    return: {"file_path", "indexed": bool, "chunk_count": int}
    """
    canonical = _canonical_path(file_path)
    size, mtime, uid = _file_fingerprint(canonical)
    if uid is None:
        # 文件已被删/不可读：仍可把已读到的正文返回，但不建索引
        return {"file_path": canonical, "indexed": False, "chunk_count": 0}

    existing = get_file_index_by_path(canonical)
    if existing is not None and existing.file_uid == uid:
        # 指纹未变 → 内容未变，只刷新 last_read_at，不重复向量化
        upsert_file_index(
            canonical, existing.file_name, existing.file_size,
            existing.file_mtime, uid, existing.chunk_count, existing.chroma_ids or [],
        )
        return {"file_path": canonical, "indexed": False, "chunk_count": existing.chunk_count}

    # 指纹变化或新文件：先清旧块（若有），再分块入库
    store = get_chroma_store()
    if existing is not None:
        store.delete_by_where({"file_path": canonical})

    file_name = Path(canonical).name
    docs = get_chunker().chunk_documents(full_text, source=file_name, topic="文件内容")
    for d in docs:
        d.metadata.update(
            source_type=SOURCE_TYPE_TOOL_RESULT,
            file_path=canonical,
            file_name=file_name,
            file_size=size,
            file_mtime=mtime,
        )
    chroma_ids = store.add_documents(docs)

    upsert_file_index(
        canonical, file_name, size, mtime, uid,
        len(docs), chroma_ids,
    )
    return {"file_path": canonical, "indexed": True, "chunk_count": len(docs)}


async def handle_read_file_result(file_path: str, full_text: str) -> dict:
    """tools_node 专用编排：算出给模型的 digest，并把全文异步索引。

    digest = 全文前 READ_FILE_PREVIEW_CHARS 字 + 截断标记（全文短则原文返回）；
    索引经 asyncio.to_thread 跑，失败仅记日志、不影响本轮的 digest/展示。

    return: {"digest", "full_text", "file_path", "indexed", "chunk_count"}
    """
    preview = full_text[:READ_FILE_PREVIEW_CHARS]
    if len(full_text) <= READ_FILE_PREVIEW_CHARS:
        digest = full_text
    else:
        digest = (
            preview
            + "\n\n……（内容过长，共 "
            + str(len(full_text))
            + " 字；需要文中细节可用 search_file_content 检索具体片段）"
        )
    result: dict = {
        "digest": digest,
        "full_text": full_text,
        "file_path": None,
        "indexed": False,
        "chunk_count": 0,
    }
    if not file_path or not full_text:
        return result
    try:
        idx = await asyncio.to_thread(index_file_content, file_path, full_text)
        result.update(idx or {})
    except Exception:
        logger.exception("文件内容索引失败 file_path=%s", file_path)
    return result


@tool
async def read_file_preview(
    file_path: str,
    sheet_name: Optional[str] = None,
    page_range: Optional[str] = None,
) -> str:
    """
    param: file_path - 要读取的本地文件的路径字符串
           sheet_name - 可选，Excel 工作表名称
           page_range - 可选，PDF 页码范围（如 "1-3"）
    做什么的: 读取本地 Excel/PDF/PPT/Word/文本类（.md/.markdown/.txt/.log/.csv/.json/.yaml/.yml）
              文件的「开头预览」（前若干字 + 截断标记），
              用来快速判断这份文件是否与用户的问题相关、值不值得读全文。不写入任何存储。
    大致流程与解释:
        1. 调用注入的原始 MCP read_file 工具解码取全文（子进程解码，主进程不引入解析库）
        2. 只返回开头一段作为预览；确认相关后由你再调用 read_file_full 取完整正文
    return: 文件正文开头预览（超长则带截断标记）或错误提示
    """
    content = await _read_via_mcp(file_path, sheet_name, page_range)
    if is_file_read_error(content):
        return content
    if len(content) <= READ_FILE_PREVIEW_CHARS:
        return content
    return (
        content[:READ_FILE_PREVIEW_CHARS]
        + "\n\n……（预览仅前 "
        + str(READ_FILE_PREVIEW_CHARS)
        + " 字，全文共 "
        + str(len(content))
        + " 字；若确认需要正文，请调用 read_file_full 读取完整内容）"
    )


@tool
async def read_file_full(
    file_path: str,
    sheet_name: Optional[str] = None,
    page_range: Optional[str] = None,
    confirm_large: bool = False,
    runtime: ToolRuntime = None,
) -> str:
    """
    param: file_path - 要读取的本地文件的路径字符串
           sheet_name - 可选，Excel 工作表名称
           page_range - 可选，PDF 页码范围（如 "1-3"；读大部头 PDF 用它缩小范围）
           confirm_large - 可选，默认 false。只有在你确实需要「逐字全文」（要引用具体
                          数值 / 编码 / 格式）时才传 true——见下面「注意」第 2 条
    做什么的: 读取本地 Excel/PDF/PPT/Word/文本类（.md/.markdown/.txt/.log/.csv/.json/.yaml/.yml）
              文件的「完整正文」，内容会整段进入上下文，
              你可以直接引用文件里任意位置的细节，无需再做检索。不写入任何存储。
    大致流程与解释:
        1. 调用注入的原始 MCP read_file 工具解码取全文（子进程解码，主进程不引入解析库）
        2. 超长时先过父 agent 闸门（见下），再按 READ_FILE_FULL_MAX_CHARS 兜底截断
    注意: 1. 正文会显著占用上下文——先用 read_file_preview 看预览确认相关再调用本工具；
             文件很大时可传 page_range / sheet_name 只取需要的部分。
          2. **正文超过上限时本工具不会返回内容，只回一行警告**——这是刻意的：大内容
             应该派子 agent 去读、只把结论带回来。要走这条路用 task 工具；
             确实需要逐字全文时，才传 confirm_large=true 重调一次。
    return: 文件完整正文（可能因上限截断）、劝退警告或错误提示
    """
    content = await _read_via_mcp(file_path, sheet_name, page_range)
    if is_file_read_error(content):
        return content

    # 父 agent 闸门（必须在截断之前判）：超大内容整份不给，改派子 agent 去读。
    # 子 agent 不受此限——子图里没有 task，它没法再往下派，挡它等于这趟委派白费。
    # 窄读（传了 sheet_name / page_range）天然是切片，直接放行。
    gate = large_read_gate(
        runtime,
        size=len(content),
        limit=READ_FILE_PARENT_MAX_CHARS,
        target=file_path,
        unit="字",
        narrowed=bool(sheet_name or page_range),
        confirmed=confirm_large,
    )
    if gate is not None:
        return gate

    if READ_FILE_FULL_MAX_CHARS > 0 and len(content) > READ_FILE_FULL_MAX_CHARS:
        return (
            content[:READ_FILE_FULL_MAX_CHARS]
            + "\n\n……（正文过长，已按上限截断到 "
            + str(READ_FILE_FULL_MAX_CHARS)
            + " 字，全文共 "
            + str(len(content))
            + " 字；剩余部分可传 page_range / sheet_name 分批读取）"
        )
    return content


# list_files 报告里最多列出多少条。名录本身可能极长（一个目录几万个文件），无上限地吐给
# 模型恰好违背这个工具存在的意义——它的全部价值就是「一次拿全，而且便宜」。超出只报总数，
# 要取全可分目录、或传 suffix 收窄。设得远高于日常目录规模，正常用不会碰到。
LIST_FILES_SHOW_MAX = 1000


def _format_size(num_bytes: int) -> str:
    """把一个字节数变成给人看的大小。只用于报告，不参与任何判断。"""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / 1024 / 1024:.1f} MB"


def _parse_suffixes(suffix) -> Optional[set[str]]:
    """把模型给的后缀串解析成「小写、带点」的集合；返回 None 表示不限（列出全部）。

    容忍三种写法：带点的 ".md"、不带的 "md"、以及逗号分隔的 ".md,.txt"。
    写 "*" / "all" / 空串 一律当作「不限」——比当成「一个都不匹配」友好得多，
    后者会得到一份空清单，看起来像目录里没文件。
    """
    if suffix is None:
        return None
    if isinstance(suffix, (list, tuple, set)):
        parts = [str(s) for s in suffix]
    else:
        parts = str(suffix).split(",")

    out: set[str] = set()
    for part in parts:
        token = part.strip().lower()
        if not token:
            continue
        if token in {"*", ".*", "all", "全部", "所有"}:
            return None
        out.add(token if token.startswith(".") else "." + token)
    return out or None


@tool
async def list_files(
    dir_path: str,
    suffix: Optional[str] = None,
    recursive: bool = False,
) -> str:
    """
    param: dir_path - 目录的**绝对路径**（如 C:\\Users\\me\\Desktop\\output）
           suffix - 可选，只看这些后缀，多个用逗号分隔（如 ".md,.txt"）；不给 = 列出全部。
                    不区分大小写，带不带点都行（"md" 与 ".md" 等价）
           recursive - 可选，默认 false（只看这一层）；true 则连子目录一起
    做什么的: 列出目录里符合后缀的文件名，并给出**总数**。想知道「这个目录里到底有些什么
              文件」时用这个——比挨个 get_file_info 快得多，也不必像 search_documents 那样
              先猜关键字、再靠内容反推。
    大致流程与解释:
        1. 校验 dir_path 是绝对路径（各工具对相对路径的基准不一致，故一律要求给全）
        2. 按 recursive 取这一层 / 递归取文件，用后缀过滤——**只 stat，不读正文**，所以很快
        3. 按文件名排序后汇报：总数 + 每项的名字、大小、修改时间
    注意: 只给名字和大小，**不含任何正文**——要看内容再另行调用 read_file_preview。
          文件极多时只列前若干条，总数照常报。
    return: 文件清单（总数 + 每项名字/大小/修改时间），或 "Error: " 开头的错误说明
    """
    raw = str(dir_path or "").strip()
    if not raw:
        return "Error: 未提供 dir_path，请给出目录的绝对路径（如 C:\\Users\\me\\Desktop\\output）"

    base = Path(raw).expanduser()
    if not base.is_absolute():
        return (
            f"Error: dir_path 必须是绝对路径（收到：{raw}）。"
            "相对路径在不同工具里的解析基准不一致，故一律要求给全路径。"
        )
    if not base.exists():
        return f"Error: 目录不存在：{base}"
    if not base.is_dir():
        return f"Error: 不是目录：{base}"

    wanted = _parse_suffixes(suffix)

    try:
        walker = base.rglob("*") if recursive else base.iterdir()
        files: list[Path] = []
        for entry in walker:
            try:
                if not entry.is_file():
                    continue
            except OSError:          # 断链 / 权限问题：跳过这一个，不拖垮整份清单
                continue
            if wanted is not None and entry.suffix.lower() not in wanted:
                continue
            files.append(entry)
    except OSError as exc:
        return f"Error: 读取目录失败：{base}（{exc}）"

    files.sort(key=lambda f: str(f.name).lower())

    label = "全部文件" if wanted is None else "/".join(sorted(wanted))
    scope = "递归子目录" if recursive else "仅这一层"
    head = f"📁 {base}\n🔎 后缀：{label}（{scope}）\n🧮 共 {len(files)} 个文件\n"
    if not files:
        return head + "\n（没有符合条件的文件。确认后缀有没有写错，或改用 recursive=true。）"

    lines: list[str] = []
    for i, path in enumerate(files[:LIST_FILES_SHOW_MAX], 1):
        try:
            stat = path.stat()
            size = _format_size(stat.st_size)
            mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
        except OSError:
            size, mtime = "?", "?"
        name = str(path.relative_to(base)) if recursive else path.name
        lines.append(f"{i}. {name}  （{size}，{mtime}）")

    body = head + "\n" + "\n".join(lines)
    if len(files) > len(lines):
        body += f"\n……另有 {len(files) - len(lines)} 个未列出（本报告只列前 {LIST_FILES_SHOW_MAX} 个）。"
    return body


# 旧 RAG 版读文件工具：代码完整保留，当前**不绑定给模型**（见 workflow.build_workflow 注释）。
# 行为：返回全文，由 workflow.tools_node 截断成 500 字摘要喂模型 + 全文入 trace + 异步向量化入库。
@tool
async def read_file(
    file_path: str,
    sheet_name: Optional[str] = None,
    page_range: Optional[str] = None,
) -> str:
    """
    param: file_path - 要读取的本地文件的路径字符串
           sheet_name - 可选，Excel 工作表名称
           page_range - 可选，PDF 页码范围（如 "1-3"）
    做什么的: 读取本地 Excel/PDF/PPT/Word/文本类文件并返回其文本内容（完整正文由工作流
              截断为开头预览喂回；需要文中细节时用 search_file_content 检索片段）
    大致流程与解释:
        1. 调用注入的原始 MCP read_file 工具（子进程解码，主进程不引入解析库）
        2. 捕获异常并返回与 MCP 一致的错误串，不中断对话
    return: 文件文本（工作流随后按需截断）或错误提示
    """
    return await _read_via_mcp(file_path, sheet_name, page_range)


@tool
def search_file_content(
    query: str,
    file_path: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """
    param: query - 要检索的关键词 / 主题
           file_path - 可选，限定在某文件内检索（用户给的路径）
           top_k - 返回条数，默认 5
    做什么的: 对「曾读取过的文件」分块做语义检索（source_type=tool_result），
              返回命中的片段与相关度，供回答引用文件细节
    大致流程与解释:
        1. where 限定 tool_result；若给 file_path 再叠加规范化路径过滤
        2. store.search 语义检索 → 逐条输出 文件/片段号/相关度/正文
    return: 命中片段文本（每条换行分隔）；无命中返回中文提示
    """
    try:
        # Chroma 1.x 的 where 顶层只允许「单字段」或「单一逻辑算符」：
        # 同时限定类别 + 文件路径须用 $and 显式组合（顶层多键会报校验错误）。
        canonical = _canonical_path(file_path) if file_path else None
        if canonical:
            where: dict = {
                "$and": [
                    {"source_type": SOURCE_TYPE_TOOL_RESULT},
                    {"file_path": canonical},
                ]
            }
        else:
            where = {"source_type": SOURCE_TYPE_TOOL_RESULT}
        k = max(1, min(int(top_k), 20))
        blocks = get_chroma_store().search(query, k=k, where=where)
    except Exception as exc:
        logger.error("检索文件内容失败: %s", exc, exc_info=True)
        return "文件内容检索暂不可用，这次先不检索了。"
    if not blocks:
        return "没有读到过相关文件内容。" if not file_path else "该文件中没有检索到相关内容。"

    lines = []
    for b in blocks:
        ident = b.get("file_name") or b.get("file_path") or "未知文件"
        lines.append(
            f"【文件：{ident}】【片段 #{b.get('chunk_index')}】"
            f"（相关度 {b.get('similarity', 0.0):.2f}）\n{b.get('page_content')}"
        )
    return "\n\n".join(lines)
