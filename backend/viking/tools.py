"""给模型用的两个只读工具：翻目录、看正文。

自动注入的卡片只有一两百字，模型经常需要看全文，或者顺着目录再翻一层。
这两个工具就干这件事——**只读**，不写、不删、不需要确认框，可以常绑在图上。

路径一律用相对 URI（相对 VIKING_DOCS_DIR），跟卡片里存的 uri 完全一致，
模型从卡片上抄下来就能直接用，不用自己拼绝对路径。
"""

import logging
from pathlib import Path

from langchain_core.tools import tool

from backend.config import VIKING_DOCS_DIR

logger = logging.getLogger(__name__)

# 文档根目录。卡片里的 uri 就是相对它的路径。
DOCS_ROOT = Path(VIKING_DOCS_DIR).resolve()

# 单次读取上限。一份文档最大的也就三万多字节，但万一模型指到别处，
# 这里兜一道，别把几十兆的东西塞进上下文。
MAX_READ_CHARS = 60000


def _resolve(uri: str) -> Path:
    """把相对 URI 解析成绝对路径，并挡住越界。

    param: uri - 相对 VIKING_DOCS_DIR 的路径，允许空串表示根目录
    做什么的: 拼出绝对路径，校验它确实落在 DOCS_ROOT 里
    大致流程与解释:
        1. 反斜杠统一成正斜杠：模型有时会照着 Windows 习惯写 `03-经验方法\\xx.md`
        2. resolve() 之后再比前缀，`..` 和符号链接都能被这一步识破
        3. 越界直接抛 ValueError，让工具层捕获后返回一句人话，
           而不是把异常原样丢给模型
    return: 绝对路径
    """
    clean = (uri or "").strip().replace("\\", "/").strip("/")
    target = (DOCS_ROOT / clean).resolve() if clean else DOCS_ROOT
    if target != DOCS_ROOT and DOCS_ROOT not in target.parents:
        raise ValueError(f"路径越界：{uri}")
    return target


@tool
def viking_ls(uri: str = "") -> str:
    """列出一个目录里有什么（只读）。

    uri 是相对资料根目录的路径，留空表示根目录。
    返回：子目录（以 / 结尾）和文件名，外加每份文件的字数。
    想知道某份资料讲了什么，先 ls 找到它，再用 viking_read 看正文。

    param: uri - 相对路径，空串表示根目录
    """
    try:
        target = _resolve(uri)
    except ValueError as error:
        return str(error)
    if not target.exists():
        return f"没有这个位置：{uri or '(根目录)'}"
    if target.is_file():
        return f"{uri} 是一份文件，不是目录。用 viking_read 看它的内容。"
    try:
        entries = sorted(
            target.iterdir(),
            key=lambda item: (item.is_file(), item.name),
        )
    except OSError as error:
        return f"读不了这个目录：{error}"
    if not entries:
        return f"{uri or '(根目录)'} 是空的。"
    lines: list[str] = []
    for entry in entries:
        if entry.is_dir():
            lines.append(f"{entry.name}/")
        else:
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            lines.append(f"{entry.name}  ({size} 字节)")
    return "\n".join(lines)


@tool
def viking_read(uri: str) -> str:
    """读一份资料的正文（只读）。

    uri 用 viking_ls 里看到的相对路径，或者卡片上给的路径。
    返回：文件正文（超过 6 万字只给开头一段，末尾会注明截断）。

    param: uri - 相对路径，例如 `03-经验方法/经验册/第 10 条 · 「不维护」的真相（2026-10-12）.md`
    """
    try:
        target = _resolve(uri)
    except ValueError as error:
        return str(error)
    if not target.exists():
        return f"没有这份文件：{uri}"
    if target.is_dir():
        return f"{uri} 是个目录。用 viking_ls 看它里面有什么。"
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        return f"读不了这份文件：{error}"
    if len(text) > MAX_READ_CHARS:
        return text[:MAX_READ_CHARS] + f"\n\n……（后面还有 {len(text) - MAX_READ_CHARS} 字，已截断）"
    return text


VIKING_TOOLS = [viking_ls, viking_read]
