"""把一份文件写进资料库，并当场刷新它自己与上层目录的卡片。

前面几个模块干的是「一次性建库」：summarize 把整个副本读一遍写卡，store 把卡片
全量灌进向量库。那套流程有个前提——库是离线建的，建完就不再变。

会话里用 viking_write 改库打破了这个前提，所以另外需要一条增量路径：只重算
动过的那一份文件、它所在的目录、以及再往上一层，其余一张卡都不碰。

为什么只往上刷两层：目录卡的作用是「让人判断要不要进这个目录翻」，两层已经
把它放进两三个有意义的上级分组里了。再往上，目录卡讲的是大结构，一份普通
文件改几个字不影响那个判断，而每多一层多两次模型调用。
"""

import logging
import os
import tempfile
import time
from pathlib import Path
from typing import NoReturn

from backend.config import WRITE_MAX_CHARS
from backend.viking import retrieve, store
from backend.viking.summarize import (
    DOCS_ROOT as SUMMARIZE_DOCS_ROOT,
    SKIP_NAMES,
    build_llm,
    summarize_dir,
    summarize_file,
    uri_of,
)

logger = logging.getLogger(__name__)

# 文档根目录。卡片里的 uri 就是相对它的路径。
DOCS_ROOT = Path(SUMMARIZE_DOCS_ROOT).resolve()

# 写完往上刷新几层目录卡（不含文件自己那张）。见模块开头。
DIR_LEVELS = 2

# 允许的写入方式。replace 整篇覆盖，append 只在末尾追加。
_MODES = frozenset({"replace", "append"})


def _resolve_target(uri: str) -> Path:
    """把模型给的 URI 变成一个可以写的绝对路径。

    param: uri - 相对资料库根目录的路径
    做什么的: 校验路径合法，不合法就抛 ValueError（消息直接给模型看）
    大致流程与解释:
        1. 反斜杠统一成正斜杠：模型照着 Windows 习惯写路径很常见
        2. resolve() 之后比前缀，`..` 和符号链接都在这一步被识破
        3. 只收 .md：建卡时只扫 *.md，写一份 .txt 进去会得到一个存在
           但永远搜不到的文件，那比直接报错更糟
        4. 拒写两个自动生成的摘要文件：它们每次重算都会被覆盖，
           让模型往里写东西等于让它白写
    return: 绝对路径
    """
    clean = (uri or "").strip().replace("\\", "/").strip("/")
    if not clean:
        _fail("要写哪个文件？给一个相对路径，例如 `03-经验方法/新记录.md`")
    target = (DOCS_ROOT / clean).resolve()
    if target == DOCS_ROOT or DOCS_ROOT not in target.parents:
        _fail(f"路径越界：{uri}")
    if target.suffix.lower() != ".md":
        _fail(
            f"只能写 .md：{uri}。资料库只给 markdown 建卡，"
            "写别的后缀会得到一个存在但永远搜不到的文件。"
        )
    if target.name in SKIP_NAMES:
        _fail(
            f"{target.name} 是自动生成的目录摘要，每次刷新都会被覆盖。"
            "要改目录内容，直接改里面的文件。"
        )
    if target.exists() and target.is_dir():
        _fail(f"{uri} 是个目录，不是文件。要往目录里放东西，写具体文件名。")
    return target


def _fail(message: str) -> NoReturn:
    """把校验失败包成一个异常，让调用方统一按「用户可见错误」处理。

    param: message - 给模型看的一句话
    做什么的: 抛 ValueError
    return: 不返回
    """
    raise ValueError(message)


def _merge_body(target: Path, content, mode: str) -> str:
    """算出这次到底要往盘上写什么。

    param: target - 目标文件路径
           content - 模型给的正文
           mode - replace 或 append
    做什么的: 校验正文，append 时拼上原文
    大致流程与解释:
        1. 上限只管「本次传入的量」，与 append_file 同口径——不是追加后的总长
        2. 超限只拒绝、不截断：截断会静默写出半份文件，比报错更糟
        3. 追加时原文末尾没有换行就补一个，免得新内容粘在上一行尾巴上
           （append_file 也是这么做的，两处行为保持一致）
    return: 要落盘的完整正文
    """
    if mode not in _MODES:
        _fail(f"mode 只能是 replace 或 append，收到的是 {mode!r}")
    body = content if isinstance(content, str) else str(content or "")
    if not body.strip():
        _fail("正文是空的，没什么可写的")
    if WRITE_MAX_CHARS > 0 and len(body) > WRITE_MAX_CHARS:
        _fail(
            f"单次写入上限 {WRITE_MAX_CHARS} 字，本次 {len(body)} 字；"
            "请分几次写，或者先精简一遍"
        )
    if mode == "replace":
        return body
    if not target.exists():
        return body
    try:
        existing = target.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        _fail(f"读不回原文件，已放弃追加（{error}）")
    separator = "\n" if existing and not existing.endswith("\n") else ""
    return existing + separator + body


def _atomic_write(target: Path, body: str) -> None:
    """先写临时文件再原子替换。

    param: target - 目标文件
           body - 完整正文
    做什么的: 落盘，写一半出错不会留下半份文件
    大致流程与解释:
        1. 临时文件放在同一个目录里：跨盘改名不是原子的，同目录才行
        2. 用 .tmp 后缀：建卡只扫 *.md，临时文件永远不会被当成资料
        3. 失败时把临时文件删掉，别在资料库里留垃圾
    return: 无
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".tmp",
        prefix=".viking-",
        dir=str(target.parent),
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(body)
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


async def _refresh_cards(target: Path) -> tuple[list[dict], list[str]]:
    """重算这份文件和它上面几层目录的卡。

    param: target - 刚落盘的文件
    做什么的: 调模型写卡，返回（新卡片列表, 失败说明列表）
    大致流程与解释:
        1. 先写文件自己那张卡。上层目录卡不依赖它（目录卡读的是文件开头几行），
           所以它失败了也不影响后面
        2. 目录必须从深往浅算：父目录的输入要读子目录的 .abstract.md，
           顺序反了父目录读到的是上一版
        3. 根目录不写卡：它是「整个资料库」，由检索层直接面对
        4. 卡没写出来要如实记下来。文件已经落盘了，这时候报「完全成功」是骗人
    return: (卡片列表, 失败说明列表)
    """
    llm = build_llm()
    cards: list[dict] = []
    failures: list[str] = []

    card = await summarize_file(target, llm)
    if card is None:
        failures.append("文件卡没写出来（模型调用失败），这份文件暂时搜不到")
    else:
        cards.append(card)

    directories: list[Path] = []
    current = target.parent
    for _ in range(DIR_LEVELS):
        if current == DOCS_ROOT:
            break
        directories.append(current)
        current = current.parent

    for directory in directories:
        pair = await summarize_dir(directory, llm)
        if pair is None:
            failures.append(f"目录卡没写出来：{uri_of(directory)}")
        else:
            cards.extend(pair)
    return cards, failures


async def write_document(uri: str, content: str, mode: str = "replace") -> dict:
    """写一份文件到资料库，并把相关卡片刷新掉。

    param: uri - 相对资料库根的路径，必须以 .md 结尾
           content - 正文
           mode - replace 整篇覆盖 / append 只在末尾追加
    做什么的: 落盘 → 重算卡片 → 覆盖写向量库 → 同步清单 → 作废检索缓存
    大致流程与解释:
        1. 校验都在前面做完，出错抛 ValueError，磁盘一个字节都不动
        2. 先落盘再写卡：写卡要读盘上的内容
        3. 卡片写进向量库用覆盖而不是新增，同一份文件永远占同一个位置
        4. 清单（cards.jsonl）也要同步：只写向量库的话，某天跑一次全量重建，
           这次改动就凭空消失了
        5. 最后作废 BM25 缓存。那张缓存默认不过期，不作废的话新内容要等
           重启才搜得到
    return: {"uri","chars","cards","failures","seconds"}
    """
    started = time.monotonic()
    target = _resolve_target(uri)
    body = _merge_body(target, content, mode)
    _atomic_write(target, body)
    logger.info("已写入 %s（%d 字，%s）", uri_of(target), len(body), mode)

    cards, failures = await _refresh_cards(target)
    if cards:
        store.upsert_cards(cards)
        store.upsert_manifest(cards)
        retrieve.invalidate_corpus()

    return {
        "uri": uri_of(target),
        "chars": len(body),
        "cards": len(cards),
        "failures": failures,
        "seconds": round(time.monotonic() - started, 1),
    }
