"""评测：backend/viking 这套「摘要卡 + 混合检索 + 重排」的资料库检索。

它和 backend/rag 那几组的口径差别在检索单位：
    rag 组    一个问题取回 8 个「块」，块是正文切片
    viking 组 一个问题取回 3 张「卡」，卡是整份文件的摘要，正文另存一份

卡片只有两三百字，光看卡答不了细节问题——所以这里按它的设计意图走：
卡片负责指路，取回卡片之后再把对应文件的正文一并交给模型。
retrieved_contexts 每条 = 「【卡片】…【正文】…」，一条对应一份文件。

沿用母本的三件套（同一份题库、同一段中性系统提示词、同一个测试通道），
保证和 basic / dense / hybrid 三组能直接比。
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import langchain_openai
from langchain_core.messages import HumanMessage, SystemMessage

# 按前缀取客户端类，避免手打类名出错
ChatCls = next(
    v
    for k, v in vars(langchain_openai).items()
    if k.startswith("Chat") and k not in ("ChatModel", "ChatResult")
)

from backend.config import VIKING_TOP_K
from backend.workflow import _strip_leaked_sections, _text_of

from eval.ragas_basic_rag import (
    NEUTRAL_ANSWER_NOTE,
    NEUTRAL_SYSTEM_HEADER,
    build_human_message,
    make_llm,
)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

EVAL_BASE_URL = os.getenv("EVAL_BASE_URL", "https://api2.ssll.asia/v1")
EVAL_MODEL = os.getenv("EVAL_MODEL", "deepseek-v4.1-flash")

_RETRY_BASE_SEC = 3.0
_RETRY_MAX_SEC = 30.0

# 正文单份最多取这么多字。viking 那边的 viking_read 工具上限是 6 万字，
# 但这里一次要放 3 份进去，全按 6 万算会把提示词撑到 18 万字；
# 实测这批文件平均 1.6KB，1 万字足够覆盖，超出说明命中了异常大的文件。
MAX_BODY_CHARS = 10000


def build_system() -> str:
    """中性系统提示词（与另外几组逐字一致）。

    return: str
    """
    return NEUTRAL_SYSTEM_HEADER + NEUTRAL_ANSWER_NOTE


def read_body(uri: str) -> str:
    """按卡片上的 uri 取正文。

    param: uri - 相对 viking_data/docs 的路径
    做什么的: 直接读磁盘，和 viking_read 工具读的是同一份文件
    return: 正文；读不到返回空串
    """
    from backend.viking.tools import _resolve

    try:
        target = _resolve(uri)
    except ValueError:
        return ""
    if not target.is_file():
        return ""
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(text) > MAX_BODY_CHARS:
        text = text[:MAX_BODY_CHARS] + "……（已截断）"
    return text


def retrieve_viking(question: str, top_k: int) -> list[dict]:
    """检索并组装成母本认的 block 结构。

    param: question - 问题
    param: top_k - 取回几张卡
    做什么的: search 拿卡 → 按 uri 读正文 → 拼成 page_content
    return: list[dict]，每项含 page_content / file_name / similarity / rerank
    """
    from backend.viking.retrieve import search

    hits = search(question, top_k=top_k)
    blocks: list[dict] = []
    for hit in hits:
        body = read_body(hit["uri"])
        page_content = f"【卡片】\n{hit['text']}\n【正文】\n{body}"
        blocks.append(
            {
                "page_content": page_content,
                "file_name": hit["uri"],
                "similarity": hit.get("rerank"),
                "rerank": hit.get("rerank"),
                "card_chars": len(hit["text"]),
                "body_chars": len(body),
            }
        )
    return blocks


async def _ainvoke_with_retry(llm, messages: list, tag: str):
    """调模型，失败就指数退避重试。

    param: llm - 客户端
    param: messages - 消息
    param: tag - 日志标识
    return: AIMessage
    """
    attempt = 0
    while True:
        try:
            return await llm.ainvoke(messages)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            attempt += 1
            backoff = min(_RETRY_BASE_SEC * (2 ** (attempt - 1)), _RETRY_MAX_SEC)
            jitter = backoff * 0.2 * (random.random() * 2 - 1)
            wait_sec = max(0.5, backoff + jitter)
            print(
                f"[重试] {tag} 第 {attempt} 次失败：{type(exc).__name__}: {str(exc)[:160]}"
                f"　{wait_sec:.1f}s 后重发",
                file=sys.stderr,
                flush=True,
            )
            await asyncio.sleep(wait_sec)


async def run_one(item: dict, system: str, llm, top_k: int) -> dict:
    """跑一题：检索 → 拼提示词 → 生成答案。

    param: item - 题库一条
    param: llm - 客户端；None 表示只看召回、不生成
    return: dict
    """
    started = time.time()
    blocks = retrieve_viking(item["question"], top_k)
    human = build_human_message(item["question"], blocks)
    tag = f"{item.get('id') or '?'} {item['question'][:20]}"
    if llm is None:
        answer = ""
    else:
        resp = await _ainvoke_with_retry(
            llm, [SystemMessage(content=system), HumanMessage(content=human)], tag
        )
        answer = _strip_leaked_sections(_text_of(resp.content)).strip()
    return {
        "id": item.get("id"),
        "user_input": item["question"],
        "retrieved_contexts": [b["page_content"] for b in blocks],
        "response": answer,
        "reference": item.get("ground_truth", ""),
        "retrieved_files": [b["file_name"] for b in blocks],
        "retrieved_chunks": [
            {
                "file_name": b["file_name"],
                "similarity": b["similarity"],
                "card_chars": b["card_chars"],
                "body_chars": b["body_chars"],
            }
            for b in blocks
        ],
        "expected_files": item.get("expected_files") or [],
        "top_k": top_k,
        "retriever": "viking",
        "elapsed_sec": round(time.time() - started, 1),
    }


def load_questions(path: Path) -> list[dict]:
    """读题库。

    param: path - JSONL
    return: list[dict]
    """
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def main() -> None:
    parser = argparse.ArgumentParser(description="评测：viking 摘要卡 + 混合检索 + 重排")
    parser.add_argument("--questions", default=str(_REPO / "eval" / "ragas_questions.jsonl"))
    parser.add_argument(
        "--out",
        default=str(_REPO / "eval" / "ragas_results" / "viking_cards_body.jsonl"),
    )
    parser.add_argument("--top-k", type=int, default=VIKING_TOP_K)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题；0 = 全部")
    parser.add_argument("--model", default=EVAL_MODEL)
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="只跑检索、不调模型，用来看召回情况",
    )
    args = parser.parse_args()

    out_path = Path(args.out).expanduser().resolve()
    items = load_questions(Path(args.questions).expanduser().resolve())
    if args.limit > 0:
        items = items[: args.limit]

    system = build_system()
    llm = None if args.no_llm else make_llm(args.model)

    print(f"题目：{len(items)} 题　top_k={args.top_k}")
    print(f"模型：{args.model}　通道：{EVAL_BASE_URL}")
    print(f"输出：{out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as progress_file:
        for i, item in enumerate(items, 1):
            print(f"\n[{i}/{len(items)}] {item['question'][:40]}……", flush=True)
            rec = await run_one(item, system, llm, args.top_k)
            progress_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            progress_file.flush()
            os.fsync(progress_file.fileno())
            print(
                f"  取回 {len(rec['retrieved_files'])} 份，答案 {len(rec['response'])} 字"
                f"，{rec['elapsed_sec']}s",
                flush=True,
            )
            for f in rec["retrieved_files"]:
                print(f"    · {f}", flush=True)

    readable = out_path.with_name(out_path.stem + "_readable.md")
    records = [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with readable.open("w", encoding="utf-8") as f:
        f.write(f"# viking 摘要卡 + 混合检索 + 重排 · {datetime.now():%Y-%m-%d %H:%M}\n\n")
        f.write(f"- 题目：{len(records)} 题　top_k={args.top_k}　模型：`{args.model}`\n\n")
        for i, rec in enumerate(records, 1):
            f.write(f"## {i}. {rec.get('id') or ''} {rec['user_input']}\n\n")
            f.write("### context\n\n")
            if not rec["retrieved_files"]:
                f.write("（检索没有返回任何卡片）\n\n")
            for ch in rec["retrieved_chunks"]:
                f.write(
                    f"- `{ch['file_name']}` rerank={ch['similarity']}"
                    f" 卡片{ch['card_chars']}字/正文{ch['body_chars']}字\n"
                )
            f.write("\n### answer\n\n")
            f.write(f"{rec['response'] or '（空）'}\n\n")
            f.write(f"> expected={rec['expected_files']}\n\n")

    print(f"\n完成：{len(records)} 题")
    print(f"输出：{out_path}")
    print(f"人读报告：{readable}")


if __name__ == "__main__":
    asyncio.run(main())
