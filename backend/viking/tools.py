"""给模型用的五个工具：翻目录、看正文、搜、找字、写入。

自动注入的卡片只有一两百字，模型经常需要看全文、顺着目录再翻一层，或者反查
「哪份文件里提过这个词」。前四个工具就是干这些的。

`viking_write` 不一样：它会真的改动资料库，所以单独导出、单独绑定——只给主对话，
不给子 agent，也不给心跳（那两边无人值守，写坏了没人当场看见）。

路径一律用相对 URI（相对 VIKING_DOCS_DIR），跟卡片里存的 uri 完全一致，
模型从卡片上抄下来就能直接用，不用自己拼绝对路径。
"""

import fnmatch
import logging
import re
from pathlib import Path

from langchain_core.tools import tool

from backend.config import VIKING_DOCS_DIR
from backend.viking.summarize import ABSTRACT_NAME, OVERVIEW_NAME, SKIP_NAMES
from backend.viking.update import write_document

logger = logging.getLogger(__name__)

# 文档根目录。卡片里的 uri 就是相对它的路径。
DOCS_ROOT = Path(VIKING_DOCS_DIR).resolve()

# 单次读取上限。一份文档最大的也就三万多字节，但万一模型指到别处，
# 这里兜一道，别把几十兆的东西塞进上下文。
MAX_READ_CHARS = 60000

# 搜索默认返回几条、最多几条。默认值跟自动检索保持一致（三张卡），
# 因为模型自己搜的时候通常是在找「刚才那张卡说的是哪份文件」。
MAX_SEARCH_HITS = 10

# grep 一次最多报几行。多了一样会淹上下文，而且再多也看不完。
MAX_GREP_HITS = 20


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


def _uri_of(path: Path) -> str:
    """反过来，把绝对路径写回成对模型友好的相对 URI。

    param: path - 绝对路径
    做什么的: 算相对 DOCS_ROOT 的 posix 形式
    大致流程与解释:
        rglob 扫出来的是绝对路径，直接报给模型既长又泄漏本机目录结构；
        卡片里存的是相对路径，工具输出也必须相对，两边才能对上
    return: 相对路径字符串
    """
    return path.relative_to(DOCS_ROOT).as_posix()


def _dir_hint(directory: Path) -> str:
    """取一个子目录的一句话短卡，用来在 ls 里提示「这个目录大概是讲什么的」。

    param: directory - 子目录
    做什么的: 读它自己的 .abstract.md，压成一行
    大致流程与解释:
        1. 目录卡是建库时生成的，正常情况下都在；缺了就返回空串，不报错
        2. 只取第一行：短卡本来就是一句话，长卡才会分段
        3. 截到 40 字：ls 的输出要能一眼扫完，提示太长反而挡住文件名
    return: 一行提示，没有卡片时是空串
    """
    abstract = directory / ABSTRACT_NAME
    try:
        text = abstract.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        return line if len(line) <= 40 else line[:40] + "…"
    return ""


@tool
def viking_ls(uri: str = "", pattern: str = "") -> str:
    """列出一个目录里有什么（只读）。

    uri 是相对资料根目录的路径，留空表示根目录。
    pattern 可选：只列文件名匹配这个通配符的条目，例如 `*微信*` 或 `*.md`。
    返回：子目录（以 / 结尾，后面跟一句它讲什么的提示）和文件名，外加每份文件的字节数。
    想知道某份资料讲了什么，先 ls 找到它，再用 viking_read 看正文。

    param: uri - 相对路径，空串表示根目录
           pattern - 文件名通配符，空串表示全列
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

    keyword = (pattern or "").strip().lower()
    entries = [
        entry
        for entry in entries
        if entry.name not in SKIP_NAMES
        and (not keyword or fnmatch.fnmatch(entry.name.lower(), keyword))
    ]
    if not entries:
        where = uri or "(根目录)"
        if keyword:
            return f"{where} 里没有名字匹配 {pattern} 的东西。"
        return f"{where} 是空的。"
    lines: list[str] = []
    for entry in entries:
        if entry.is_dir():
            hint = _dir_hint(entry)
            lines.append(f"{entry.name}/" + (f"  — {hint}" if hint else ""))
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
    传目录路径时返回那个目录的长卡（整层讲了什么、该从哪份文件看起）。
    返回：正文（超过 6 万字只给开头一段，末尾会注明截断）。

    param: uri - 相对路径，例如 `03-经验方法/经验册/第 10 条 · 「不维护」的真相（2026-10-12）.md`
    """
    try:
        target = _resolve(uri)
    except ValueError as error:
        return str(error)
    if not target.exists():
        return f"没有这份文件：{uri}"
    if target.is_dir():
        return _read_dir_card(target, uri)
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        return f"读不了这份文件：{error}"
    if len(text) > MAX_READ_CHARS:
        return text[:MAX_READ_CHARS] + f"\n\n……（后面还有 {len(text) - MAX_READ_CHARS} 字，已截断）"
    return text


def _read_dir_card(directory: Path, uri: str) -> str:
    """把一个目录读成它的长卡。

    param: directory - 目录
           uri - 模型传进来的原始路径，用于报错时原样回显
    做什么的: 优先给长卡（导览），没有长卡就退到短卡，都没有再让它去 ls
    大致流程与解释:
        模型问「这个目录里有什么值得看」，要的是导览而不是文件名清单；
        长卡正是为此写的。短卡只有一句话，聊胜于无。
     return: 给人看的一段文字
    """
    for name, label in ((OVERVIEW_NAME, "目录导览"), (ABSTRACT_NAME, "目录短卡")):
        card = directory / name
        try:
            text = card.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if text:
            return f"【{label}】\n{text}"
    return f"{uri} 是个目录，还没有目录卡。用 viking_ls 看它里面有什么。"


@tool
def viking_search(query: str, uri: str = "", limit: int = 5) -> str:
    """在资料库里按意思搜（只读）。

    关键词搜不到、或者你不确定该翻哪个目录时用它。返回最相关的几条卡片摘要，
    每条带路径；要看全文再用 viking_read 打开那条路径。

    param: query - 想找什么，用一句人话描述，比如「不维护的项目怎么收尾」
           uri - 只在这个目录（或这份文件）里找，留空表示整个资料库
           limit - 返回几条，默认 5，最多 10
    """
    text = (query or "").strip()
    if not text:
        return "要搜什么？给个关键词或一句话。"
    try:
        scope = _resolve(uri)
    except ValueError as error:
        return str(error)
    if not scope.exists():
        return f"没有这个位置：{uri}"

    count = max(1, min(int(limit or 5), MAX_SEARCH_HITS))
    scope_uri = "" if scope == DOCS_ROOT else _uri_of(scope)

    from backend.viking.retrieve import search as viking_search_index

    try:
        hits = viking_search_index(text, top_k=count, scope=scope_uri)
    except Exception as error:
        logger.exception("资料库搜索失败：%s", text)
        return f"搜索出错了：{error}"
    if not hits:
        where = f"「{uri}」里" if scope_uri else "资料库里"
        return f"{where}没找到跟「{text}」相关的内容。换个说法，或者用 viking_ls 翻目录。"

    blocks: list[str] = []
    for index, hit in enumerate(hits, start=1):
        kind = hit.get("kind", "file")
        mark = "（目录）" if kind.startswith("dir_") else ""
        body = (hit.get("text") or "").strip()
        blocks.append(f"{index}. {hit.get('uri','')}{mark}\n{body}")
    header = f"在{f'「{uri}」' if scope_uri else '资料库'}里找到 {len(hits)} 条："
    return header + "\n\n" + "\n\n".join(blocks)


@tool
def viking_grep(pattern: str, uri: str = "", limit: int = 10) -> str:
    """按字面文字在资料库里找（只读）。

    viking_search 是按意思找，找不到确切原文；要确认「哪份文件里写过这个词」用它。
    pattern 是正则，写普通词就行（`微信` 直接匹配）；写错了会当成普通文字处理。

    param: pattern - 要找的文字或正则
           uri - 只在某个目录里找，留空表示整个资料库
           limit - 最多报几行，默认 10，最多 20
    """
    text = (pattern or "").strip()
    if not text:
        return "要找什么？给个词。"
    try:
        scope = _resolve(uri)
    except ValueError as error:
        return str(error)
    if not scope.exists():
        return f"没有这个位置：{uri}"
    try:
        regex = re.compile(text)
    except re.error:
        regex = re.compile(re.escape(text))

    count = max(1, min(int(limit or 10), MAX_GREP_HITS))
    files = [scope] if scope.is_file() else sorted(scope.rglob("*.md"))
    found: list[str] = []
    matched_files = 0
    for path in files:
        if path.name in SKIP_NAMES:
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        hit_here = False
        for number, line in enumerate(lines, start=1):
            if not regex.search(line):
                continue
            hit_here = True
            trimmed = line.strip()
            if len(trimmed) > 200:
                trimmed = trimmed[:200] + "…"
            found.append(f"{_uri_of(path)}:{number}: {trimmed}")
            if len(found) >= count:
                break
        if hit_here:
            matched_files += 1
        if len(found) >= count:
            break

    if not found:
        where = f"「{uri}」里" if uri else "资料库里"
        return f"{where}没有一处写到「{text}」。"
    header = f"找到 {len(found)} 处，分布在 {matched_files} 份文件里："
    tail = "\n（还有更多，只列了前面这些）" if len(found) >= count else ""
    return header + "\n" + "\n".join(found) + tail


@tool
async def viking_write(uri: str, content: str, mode: str = "replace") -> str:
    """把一份内容写进资料库，写完立刻能搜到（会改动资料库）。

    uri 是相对资料库根的路径，必须以 .md 结尾；文件不存在会新建，父目录会自动建好。
    mode 为 replace 时整篇覆盖，为 append 时追加到末尾。
    只能写资料库的副本（viking_data/docs），桌面上的原始文件夹不会被改动。

    param: uri - 相对路径，例如 `03-经验方法/经验册/第 21 条 · 新想法.md`
           content - 正文
           mode - replace 整篇覆盖 / append 追加到末尾
    """
    try:
        result = await write_document(uri, content, mode)
    except ValueError as error:
        return str(error)
    except Exception as error:
        logger.exception("写入资料库失败：%s", uri)
        return f"写入失败：{error}"

    lines = [
        f"已写入 {result['uri']}（{result['chars']} 字，"
        f"刷新了 {result['cards']} 张卡片，用时 {result['seconds']} 秒）"
    ]
    for failure in result["failures"]:
        lines.append(f"不过：{failure}")
    return "\n".join(lines)


# 四个只读工具，可以常绑在图上，子 agent 和心跳也能用。
VIKING_TOOLS = [viking_ls, viking_read, viking_search, viking_grep]

# 写入工具单独导出：它会改动资料库，只在主对话里绑。
VIKING_WRITE_TOOL = viking_write
