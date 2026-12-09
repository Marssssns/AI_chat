# -*- coding: utf-8 -*-
"""评测集出处核对：逐条读 tasks.jsonl，把每个 source 的 file+line 打开，
确认 must_contain 真的出现在那一行。

题写错了，后面全白跑——所以这一步在跑 agent 之前先做，不通过就不许往下走。

另外把语料复制一份到 corpus/，跑评测时 WRITE_OUTPUT_DIR 指向副本，
防止 agent 往真实的计划文件里写东西。

用法:
    python prepare.py           只核对，不复制
    python prepare.py --copy    核对通过后复制语料到 corpus/
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from config import CORPUS_DIR, OUTPUT_DIR, TASKS_PATH


def load_tasks() -> list[dict]:
    tasks = []
    with TASKS_PATH.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                tasks.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"tasks.jsonl 第 {lineno} 行不是合法 JSON：{exc}")
    return tasks


def read_line(path: Path, lineno: int) -> str | None:
    """取文件的第 lineno 行（1 起）。越界返回 None。"""
    try:
        with path.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                if i == lineno:
                    return line.rstrip("\n")
    except OSError as exc:
        print(f"  ! 读不到文件 {path.name}：{exc}")
        return None
    return None


def check_sources(tasks: list[dict]) -> int:
    """返回问题条数。0 表示全过。"""
    problems = 0
    for task in tasks:
        tid = task.get("id", "?")
        for src in task.get("sources") or []:
            name = src["file"]
            lineno = src["line"]
            needle = src["must_contain"]

            path = OUTPUT_DIR / name
            if not path.is_file():
                print(f"  ✗ {tid}  文件不存在：{name}")
                problems += 1
                continue

            line = read_line(path, lineno)
            if line is None:
                print(f"  ✗ {tid}  {name}:{lineno} 行不存在（文件共 "
                      f"{sum(1 for _ in path.open(encoding='utf-8'))} 行）")
                problems += 1
                continue

            if needle not in line:
                print(f"  ✗ {tid}  {name}:{lineno} 不含「{needle}」")
                print(f"      实际这一行是：{line}")
                problems += 1

    return problems


def report(tasks: list[dict], problems: int) -> None:
    layers: dict[str, int] = {}
    for t in tasks:
        layers[t["layer"]] = layers.get(t["layer"], 0) + 1

    print()
    print("=" * 58)
    print(f"题数        {len(tasks)}")
    print(f"分层        " + "  ".join(f"{k}:{v}" for k, v in sorted(layers.items())))
    print(f"出处问题    {problems}")
    unanswerable = sum(1 for t in tasks if not t.get("answerable", True))
    print(f"不可答题    {unanswerable}（D 层专治编造）")
    with_src = sum(1 for t in tasks if t.get("sources"))
    print(f"带出处题    {with_src} / {len(tasks)}")
    print("=" * 58)


def copy_corpus() -> None:
    """把语料整份复制到 corpus/，含 .bak（它们是 C 层题的对象）。"""
    if CORPUS_DIR.exists():
        shutil.rmtree(CORPUS_DIR)
    CORPUS_DIR.mkdir(parents=True)
    copied = 0
    for src in OUTPUT_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, CORPUS_DIR / src.name)
            copied += 1
    print(f"已复制 {copied} 个文件到 {CORPUS_DIR}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true", help="核对通过后复制语料到 corpus/")
    args = ap.parse_args()

    tasks = load_tasks()
    print(f"读入 {len(tasks)} 道题，开始核对出处……")
    problems = check_sources(tasks)
    report(tasks, problems)

    if problems:
        print("出处有问题，先修题再往下走。")
        return 1

    if args.copy:
        copy_corpus()
    return 0


if __name__ == "__main__":
    sys.exit(main())
