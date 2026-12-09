"""评测：viking 在「允许模型自己调工具」时的表现。

和 rag_viking.py 的区别只有一处——**正文不再一次性塞给模型**：
    之前的做法  一次检索 → 3 张卡 → 直接按 uri 读出 3 份正文 → 全塞进提示词
    这里的做法  一次检索 → 3 张卡 → 只给卡片 → 模型觉得不够就自己调 viking_read

后者才是线上真实形态（backend/viking/tools.py 的 viking_read / viking_ls 已经
挂在主流程上），前者只是纯检索的静态快照。

工具轮数上限直接读 backend.config.MAX_TOOL_ROUNDS，和线上同一条线，不另外定阈值。

retrieved_contexts 记录的是**模型实际看到的东西**：开局的 3 张卡 + 它自己调工具
读回来的正文（按 uri 去重）。RAGAS 拿这份做分母才对得上「模型到底看了多少」。
"""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import langchain_openai
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

ChatCls = next(
    v
    for k, v in vars(langchain_openai).items()
    if k.startswith("Chat") and k not in ("ChatModel", "ChatResult")
)

from backend.config import MAX_TOOL_ROUNDS, VIKING_TOP_K
from backend.workflow import _strip_leaked_sections, _text_of

from eval.ragas_basic_rag import (
    NEUTRAL_ANSWER_NOTE,
    NEUTRAL_SYSTEM_HEADER,
    make_llm,
)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

EVAL_BASE_URL = os.getenv("EVAL_BASE_URL", "https://api2.ssll.asia/v1")
EVAL_MODEL = os.getenv("EVAL_MODEL", "deepseek-v4.1-flash")


def build_system() -> str:
    """中性系统提示词。

    故意和另外几组逐字一致——工具是通过 bind_tools 交到模型手上的，不需要在
    system 里额外教它「你能用工具」，否则又变成一组和别人不一样的变量。
    """
    return NEUTRAL_SYSTEM_HEADER + NEUTRAL_ANSWER_NOTE


def retrieve_cards(question: str, top_k: int) -> list[dict]:
    """只检索卡片，不读正文。

    param: question - 问题
    param: top_k - 取回几张卡
    return: list[dict]，每项含 uri / title / kind / text / rerank
    """
    from backend.viking.retrieve import search

    return search(question, top_k=top_k)


def build_card_message(question: str, cards: list[dict]) -> str:
    """把卡片和问题拼成提示词。

    param: question - 问题
    param: cards - retrieve_cards 的返回值
    return: str
    """
    if not cards:
        head = "【检索到的资料】\n本次没有检索到与问题相关的文件卡片。"
    else:
        lines = [
            "【检索到的资料】",
            "下面是从资料库里检索到的**摘要卡**，按相关度从高到低排列。",
            "卡片只是索引，正文没给你。需要看正文就用 viking_read 按 uri 读；"
            "想先看看某个目录下还有什么，用 viking_ls。",
        ]
        for i, card in enumerate(cards, 1):
            meta = f"文件：{card['uri']}｜类型：{card.get('kind')}｜相关度 {card.get('rerank')}"
            lines.append(f"\n[卡片 {i}] {meta}")
            lines.append(f"<card>\n{card['text']}\n</card>")
        head = "\n".join(lines)
    return f"{head}\n\n【用户问题】\n{question}"


async def run_one(item: dict, system: str, llm_with_tools, llm_plain, top_k: int) -> dict:
    """跑一题：检索 → 给卡片 → 模型可调工具 → 出答案。

    param: item - 题库一条
    param: llm_with_tools - 绑了 viking_read / viking_ls 的客户端
    param: llm_plain - 没绑工具的客户端，工具轮数用尽后收答案用
    return: dict
    """
    from backend.viking.tools import VIKING_TOOLS

    started = time.time()
    cards = retrieve_cards(item["question"], top_k)
    human = build_card_message(item["question"], cards)

    # 两份被模型看到的东西：卡片 + 它自己读回来的正文
    seen: dict[str, str] = {}
    for card in cards:
        seen[f"card:{card['uri']}"] = card["text"]

    messages = [
        SystemMessage(content=system),
        HumanMessage(content=human),
    ]
    rounds = 0
    tool_log: list[dict] = []
    answer = ""

    while True:
        # 轮数用尽就换没绑工具的客户端，逼它直接答
        model = llm_with_tools if rounds < MAX_TOOL_ROUNDS else llm_plain
        resp = await _ainvoke_with_retry(model, messages, f"{item.get('id')} r{rounds}")
        calls = getattr(resp, "tool_calls", None) or []
        content = _text_of(resp.content).strip()

        if not calls:
            answer = _strip_leaked_sections(content).strip()
            break

        messages.append(resp)
        for call in calls:
            name = call.get("name")
            args = call.get("args") or {}
            tool = next((t for t in VIKING_TOOLS if t.name == name), None)
            if tool is None:
                result = f"Error: 没有名为 {name} 的工具"
            else:
                try:
                    result = tool.invoke(args)
                except Exception as exc:  # 工具自己的错原样回给模型，别吞
                    result = f"Error: {type(exc).__name__}: {exc}"
            messages.append(
                ToolMessage(content=str(result), tool_call_id=call.get("id") or name)
            )
            tool_log.append({"name": name, "args": args, "chars": len(str(result))})
            if name == "viking_read":
                uri = str(args.get("uri") or "")
                if uri:
                    seen[f"body:{uri}"] = str(result)

        rounds += 1
        if rounds >= MAX_TOOL_ROUNDS + 1:  # 兜底，理论上上面的 break 会先生效
            answer = _strip_leaked_sections(content).strip()
            break

    return {
        "id": item.get("id"),
        "user_input": item["question"],
        "retrieved_contexts": list(seen.values()),
        "response": answer,
        "reference": item.get("ground_truth", ""),
        "retrieved_files": [c["uri"] for c in cards],
        "read_files": [k[5:] for k in seen if k.startswith("body:")],
        "retrieved_chunks": [
            {
                "file_name": c["uri"],
                "similarity": c.get("rerank"),
                "card_chars": len(c["text"]),
            }
            for c in cards
        ],
        "tool_rounds": rounds,
        "tool_calls": tool_log,
        "expected_files": item.get("expected_files") or [],
        "top_k": top_k,
        "retriever": "viking-tools",
        "elapsed_sec": round(time.time() - started, 1),
    }


async def _ainvoke_with_retry(model, messages: list, tag: str):
    """调模型，失败就指数退避重试。

    param: model - 客户端
    param: messages - 消息列表
    param: tag - 日志用的标记
    return: 原始响应对象
    """
    import random

    base, cap = 3.0, 30.0
    for attempt in range(1, 9):
        try:
            return await model.ainvoke(messages)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if attempt == 8:
                raise
            wait = min(cap, base * (2 ** (attempt - 1))) * (0.8 + 0.4 * random.random())
            print(f"    {tag} 第 {attempt} 次失败：{type(exc).__name__}，{wait:.0f}s 后重试", flush=True)
            await asyncio.sleep(wait)


def load_questions(path: Path) -> list[dict]:
    """读题库。"""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def main() -> None:
    parser = argparse.ArgumentParser(description="评测：viking 允许模型调工具的形态")
    parser.add_argument("--questions", default=str(_REPO / "eval" / "ragas_questions.jsonl"))
    parser.add_argument(
        "--out",
        default=str(_REPO / "eval" / "ragas_results" / "viking_tools.jsonl"),
    )
    parser.add_argument("--top-k", type=int, default=VIKING_TOP_K)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题；0 = 全部")
    parser.add_argument("--model", default=EVAL_MODEL)
    args = parser.parse_args()

    out_path = Path(args.out).expanduser().resolve()
    items = load_questions(Path(args.questions).expanduser().resolve())
    if args.limit > 0:
        items = items[: args.limit]

    from backend.viking.tools import VIKING_TOOLS

    system = build_system()
    base_llm = make_llm(args.model)
    llm_with_tools = base_llm.bind_tools(VIKING_TOOLS)
    llm_plain = base_llm

    print(f"题目：{len(items)} 题　top_k={args.top_k}　工具轮数上限={MAX_TOOL_ROUNDS}")
    print(f"模型：{args.model}　通道：{EVAL_BASE_URL}")
    print(f"输出：{out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as progress_file:
        for i, item in enumerate(items, 1):
            print(f"\n[{i}/{len(items)}] {item['question'][:40]}……", flush=True)
            rec = await run_one(item, system, llm_with_tools, llm_plain, args.top_k)
            progress_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            progress_file.flush()
            os.fsync(progress_file.fileno())
            print(
                f"  卡片 {len(rec['retrieved_files'])} 张，自己读了 {len(rec['read_files'])} 份"
                f"，工具 {rec['tool_rounds']} 轮，答案 {len(rec['response'])} 字"
                f"，{rec['elapsed_sec']}s",
                flush=True,
            )
            for c in rec["tool_calls"]:
                print(f"    · {c['name']} {json.dumps(c['args'], ensure_ascii=False)[:70]}", flush=True)

    print(f"\n完成：{len(items)} 题")
    print(f"输出：{out_path}")


if __name__ == "__main__":
    asyncio.run(main())
