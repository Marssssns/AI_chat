"""给副本里的每份文件、每个目录生成检索卡。

卡片是给 AI 看的，不是给人看的：它只看到这张卡，凭卡决定要不要打开原文件。
所以卡里必须留具体名词（项目名、工具名、日期、数字），写成「一些方法」「相关问题」
这种泛词，检索时命中不了，等于没写。

三种卡：
    文件卡      100-200 字，一份文件一张
    目录短卡    30-60 字，一句话，给「要不要进这个目录」用
    目录长卡    详细导览，给「这个目录里到底有什么」用

目录卡落成 sidecar 文件（.abstract.md / .overview.md）放在目录里，同时也进向量库。
这样人翻目录时能直接看到，AI 检索时也能命中。
"""

import asyncio
import json
import logging
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from backend.config import (
    API_KEY,
    BASE_URL,
    MODEL_NAME,
    REQUEST_TIMEOUT,
    VIKING_DOCS_DIR,
    VIKING_SUMMARY_CONCURRENCY,
    VIKING_SUMMARY_MODEL,
    VIKING_SUMMARY_THINKING,
)
from backend.llm_gate import llm_slot

logger = logging.getLogger(__name__)

DOCS_ROOT = Path(VIKING_DOCS_DIR)

# 这些是上一次生成的卡片，不能当成「待总结的文件」
ABSTRACT_NAME = ".abstract.md"
OVERVIEW_NAME = ".overview.md"
SKIP_NAMES = frozenset({ABSTRACT_NAME, OVERVIEW_NAME})

# 单份文件送进模型的上限。拆完之后最大的一份约 31KB（一万字），这里留一倍余量，
# 免得哪天多出一份长文件把一次调用顶到上下文上限。
MAX_INPUT_CHARS = 20000


FILE_SYSTEM = """你在给一个私人资料库写检索卡片。读者是另一个 AI，它看不到原文件，只看到你写的这张卡，凭卡决定要不要打开原文。

卡片要让它判断两件事：这份文件跟眼前的问题有没有关系；打开它大概能看到什么。

三条硬要求：
1. 写具体的东西。原文里的项目名、工具名、人名、日期、数字、专有说法，能留就留。写成「一些方法」「相关问题」这种泛词，读者就没法判断相关性，等于白写。
2. 100 到 200 字。短了信息不够，长了读者读不完。
3. 只写正文。不要用「本文」「这份文件」开头，不要 Markdown 标题、列表符号、加粗。

文件本身如果只有标题没有正文，就写「空文件，无正文」。"""


DIR_ABSTRACT_SYSTEM = """你在给一个目录写一句话索引。读者是另一个 AI，它要靠这句话判断「要不要进这个目录翻一翻」。

30 到 60 字，一句话，说清这个目录装的是什么、什么情况下该来。
不要用「这个目录」开头，不要 Markdown，不要换行。"""


DIR_OVERVIEW_SYSTEM = """你在给一个目录写详细导览。读者是另一个 AI，它想快速知道这个目录里都有些什么、该怎么找。

按五段写，每段一个小标题：
1. 这个目录是什么——一两句话说明它管什么、谁在什么时候建的
2. 里面装了什么——按主题归组，说清各组大概有多少份、都讲什么
3. 怎么找东西——给出「想找 X 就看 Y」的几条具体路径，路径要用真实文件名
4. 关键内容——挑出最重要的几份，各说一句它讲什么
5. 注意事项——有没有过期内容、空文件、相互矛盾的记录

要具体：文件名、日期、项目名照抄，不要泛化。不要编造原文里没有的东西。"""


def build_llm():
    """建一个只用来写卡的模型客户端。

    param: 无
    做什么的: 按 VIKING_SUMMARY_MODEL / VIKING_SUMMARY_THINKING 配置建 ChatOpenAI
    大致流程与解释:
        1. 模型名留空就沿用主模型 MODEL_NAME——写卡不需要推理，用便宜的那个就行
        2. 默认显式关思考：四百多次调用，每次都先想一遍会白烧一倍 token，
           还会让单次调用从两秒变成十几秒
    return: ChatOpenAI 实例
    """
    extra: dict = {}
    if VIKING_SUMMARY_THINKING == "disabled":
        extra["extra_body"] = {"thinking": {"type": "disabled"}}
    return ChatOpenAI(
        model=VIKING_SUMMARY_MODEL or MODEL_NAME,
        api_key=API_KEY,
        base_url=BASE_URL,
        timeout=REQUEST_TIMEOUT,
        **extra,
    )


def uri_of(path: Path) -> str:
    """把磁盘路径转成资料库里的 URI。

    param: path - 副本内的文件或目录路径
    做什么的: 取相对副本根的路径，分隔符统一成 /，这样卡片里写出来的
              路径和 Windows 无关，换机器也对得上
    return: 形如 `03-经验方法/经验册/第 10 条 ....md` 的字符串
    """
    return path.relative_to(DOCS_ROOT).as_posix()


def iter_files() -> list[Path]:
    """列出所有需要写卡的文件。

    param: 无
    做什么的: 递归取 .md，排除上次生成的 sidecar
    大致流程与解释:
        1. 排序是为了让日志顺序稳定，出问题时好对照
        2. sidecar 本身是卡，不该再被总结一遍
    return: Path 列表
    """
    return [item for item in sorted(DOCS_ROOT.rglob("*.md")) if item.name not in SKIP_NAMES]


def iter_dirs() -> list[Path]:
    """列出所有需要写卡的目录。

    param: 无
    做什么的: 递归取所有目录，跳过副本根自己
    大致流程与解释:
        1. 副本根不写卡：它是「整个资料库」，由检索层直接面对，不需要一层包装
        2. 子目录先于父目录处理没有意义，父目录的卡只看子项的卡，不看子目录的卡
    return: Path 列表
    """
    return [item for item in sorted(DOCS_ROOT.rglob("*")) if item.is_dir()]


async def _ask(llm, system: str, user: str) -> str:
    """问一次模型，拿回正文。

    param: llm - 模型客户端
           system - 系统提示词
           user - 用户消息
    做什么的: 调一次 ainvoke，把 AIMessage.content 收成字符串
    大致流程与解释:
        1. content 可能是字符串，也可能是分段列表（多模态返回），两种都收
        2. 只去掉首尾空白，不动中间——换行在长卡里是有意义的
    return: 模型输出的文本
    """
    # viking 的卡片生成本身是并发的（VIKING_SUMMARY_CONCURRENCY），不套闸的话它一个人
    # 就能把额度吃光——批量建库时主对话会一直排到它后面。
    async with llm_slot("viking"):
        response = await llm.ainvoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
    content = response.content
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content).strip()


async def summarize_file(path: Path, llm) -> dict | None:
    """给一份文件写卡。

    param: path - 文件路径
           llm - 模型客户端
    做什么的: 读全文 → 送模型 → 返回 {uri, title, summary}
    大致流程与解释:
        1. 超过 MAX_INPUT_CHARS 的截断，并告诉模型「后面还有」，
           免得它以为文件就这么点内容
        2. 读不到（编码坏了、文件被删）返回 None，让调用方跳过
    return: 卡片字典；失败返回 None
    """
    try:
        body = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        logger.exception("读不到：%s", path)
        return None
    truncated = False
    if len(body) > MAX_INPUT_CHARS:
        body = body[:MAX_INPUT_CHARS]
        truncated = True
    user = f"文件：{path.stem}\n路径：{uri_of(path)}\n\n---\n{body}\n---"
    if truncated:
        user += "\n（原文更长，这里只给了前半部分）"
    try:
        summary = await _ask(llm, FILE_SYSTEM, user)
    except Exception:
        logger.exception("写卡失败：%s", uri_of(path))
        return None
    return {
        "uri": uri_of(path),
        "title": path.stem,
        "kind": "file",
        "summary": summary,
    }


async def summarize_files(llm, concurrency: int | None = None) -> list[dict]:
    """给所有文件写卡，并发跑。

    param: llm - 模型客户端
           concurrency - 并发数，默认取 VIKING_SUMMARY_CONCURRENCY
    做什么的: 逐份写卡，失败的不进结果，每 20 份报一次进度
    大致流程与解释:
        1. 用 Semaphore 卡并发：一次开四百个请求会被服务端限流，
           也会把本地连接池打满
        2. gather 带 return_exceptions，单份炸掉不影响整轮
    return: 卡片字典列表
    """
    limit = concurrency or VIKING_SUMMARY_CONCURRENCY
    semaphore = asyncio.Semaphore(limit)
    paths = iter_files()
    total = len(paths)
    counter = {"done": 0}

    async def worker(path: Path) -> dict | None:
        async with semaphore:
            card = await summarize_file(path, llm)
            counter["done"] += 1
            if counter["done"] % 20 == 0 or counter["done"] == total:
                logger.info("文件卡 %d/%d", counter["done"], total)
            return card

    raw = await asyncio.gather(*(worker(path) for path in paths))
    return [card for card in raw if card is not None]


async def summarize_dir(directory: Path, llm) -> tuple[dict, dict] | None:
    """给一个目录写短卡和长卡。

    param: directory - 目录路径
           llm - 模型客户端
    做什么的: 收集该目录直接子项的清单与摘要，生成一句话索引和详细导览
    大致流程与解释:
        1. 输入是「直接子项」：子文件给名字 + 首行摘要，子目录给名字 + 它自己的
           短卡。不往下递归——父目录不该重复讲孙子目录的内容
        2. 短卡和长卡各调一次，长卡需要更完整的输入（带各文件的开头几行）
        3. 目录空了就跳过
    return: (短卡字典, 长卡字典)；目录空时返回 None
    """
    children = sorted(directory.iterdir())
    files = [item for item in children if item.is_file() and item.name not in SKIP_NAMES]
    subdirs = [item for item in children if item.is_dir()]
    if not files and not subdirs:
        return None

    lines: list[str] = []
    for item in subdirs:
        abstract = item / ABSTRACT_NAME
        hint = ""
        if abstract.exists():
            hint = abstract.read_text(encoding="utf-8").strip()
        lines.append(f"[子目录] {item.name}" + (f"：{hint}" if hint else ""))
    for item in files:
        try:
            head = item.read_text(encoding="utf-8", errors="replace")[:400]
        except OSError:
            head = ""
        lines.append(f"[文件] {item.name}\n{head}")

    inventory = "\n\n".join(lines)
    if len(inventory) > MAX_INPUT_CHARS:
        inventory = inventory[:MAX_INPUT_CHARS] + "\n（后面还有更多子项，这里截断了）"

    base = f"目录：{uri_of(directory)}\n子项数：{len(files)} 个文件、{len(subdirs)} 个子目录\n\n---\n{inventory}\n---"
    try:
        abstract = await _ask(llm, DIR_ABSTRACT_SYSTEM, base)
        overview = await _ask(llm, DIR_OVERVIEW_SYSTEM, base)
    except Exception:
        logger.exception("目录卡失败：%s", uri_of(directory))
        return None

    (directory / ABSTRACT_NAME).write_text(abstract + "\n", encoding="utf-8")
    (directory / OVERVIEW_NAME).write_text(overview + "\n", encoding="utf-8")
    return (
        {
            "uri": uri_of(directory),
            "title": directory.name,
            "kind": "dir_abstract",
            "summary": abstract,
        },
        {
            "uri": uri_of(directory),
            "title": directory.name,
            "kind": "dir_overview",
            "summary": overview,
        },
    )


async def summarize_dirs(llm, concurrency: int | None = None) -> list[dict]:
    """给所有目录写卡。

    param: llm - 模型客户端
           concurrency - 并发数
    做什么的: 逐目录生成短卡与长卡，两者都进返回列表
    大致流程与解释:
        1. 子目录先写：父目录的输入要读子目录的 .abstract.md，顺序反了会读到旧的
        2. 按路径深度排序实现「先子后父」，不用建图
    return: 卡片字典列表（短卡与长卡混在一起，靠 uri 与正文长度区分）
    """
    limit = concurrency or VIKING_SUMMARY_CONCURRENCY
    semaphore = asyncio.Semaphore(limit)
    dirs = sorted(iter_dirs(), key=lambda item: len(item.parts), reverse=True)
    total = len(dirs)
    counter = {"done": 0}
    results: list[dict] = []

    async def worker(directory: Path) -> None:
        async with semaphore:
            pair = await summarize_dir(directory, llm)
            counter["done"] += 1
            if pair is not None:
                results.extend(pair)
            if counter["done"] % 5 == 0 or counter["done"] == total:
                logger.info("目录卡 %d/%d", counter["done"], total)

    await asyncio.gather(*(worker(directory) for directory in dirs))
    return results


def main() -> None:
    """命令行入口：先写文件卡，再写目录卡，最后落盘。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    llm = build_llm()
    cards_path = DOCS_ROOT.parent / "cards.jsonl"

    async def run() -> None:
        file_cards = await summarize_files(llm)
        logger.info("文件卡完成：%d 张", len(file_cards))
        dir_cards = await summarize_dirs(llm)
        logger.info("目录卡完成：%d 张", len(dir_cards))

        # 卡片落成中间产物，交给 store 入库。用 JSONL 而不是直接入库，是因为
        # 写卡要四百多次调用、入错库要重跑；先落盘，入库出错可以只重跑 store。
        with cards_path.open("w", encoding="utf-8") as handle:
            for card in file_cards + dir_cards:
                handle.write(json.dumps(card, ensure_ascii=False) + "\n")
        logger.info("卡片已写入 %s（%d 张）", cards_path, len(file_cards) + len(dir_cards))

    asyncio.run(run())


if __name__ == "__main__":
    main()
