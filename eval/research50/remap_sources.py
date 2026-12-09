# -*- coding: utf-8 -*-
"""把 tasks.jsonl 里 sources 的出处，从「桌面原文件名」重映射到 vdocs 里的实际路径。

为什么要重映射：
    生产 agent 读的不是桌面 output 目录，是 viking 索引（viking_data/docs）。
    vdocs 是它的副本，但做了两件事：① 按 00-索引/skill.md 的分区重新落了目录；
    ② 超过 4096B、且有 2 个以上 h1/h2 的文件被拆成了「索引 + 节文件」。
    于是同一个事实在新库里换了文件、换了行号。

这个脚本只做一件事：拿 must_contain 原文去 vdocs 里全文搜，找到它实际落在哪个
文件、第几行，写回 sources。搜不到就大声报出来，并且不猜。

用法：
    python eval/research50/remap_sources.py            # 预演，只打印
    python eval/research50/remap_sources.py --write    # 真写回 tasks.jsonl
"""

from __future__ import annotations

import json
import pathlib
import sys

from config import EVAL_ROOT, TASKS_PATH, VDOCS_DIR


def load_texts(root: pathlib.Path) -> dict[str, str]:
    """把 vdocs 里所有 md 读进内存，键是相对 vdocs 的 posix 路径。"""
    return {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8", errors="replace")
        for p in root.rglob("*.md")
    }


def all_lines(body: str, must: str) -> list[int]:
    """返回 must 在正文里每一次出现的行号（1 起）。"""
    out, start = [], 0
    while True:
        idx = body.find(must, start)
        if idx < 0:
            return out
        out.append(body[:idx].count("\n") + 1)
        start = idx + 1


def is_sidecar(uri: str) -> bool:
    """`.abstract.md` / `.overview.md` 是 summarize_dirs 给目录生成的二手摘要。

    事实在摘要里出现，不代表原文在那儿——评测要的是「引到原文」，
    所以这两个排到最后，只有在原文里实在找不到时才退回去用它们。
    """
    return pathlib.Path(uri).name in (".abstract.md", ".overview.md")


def locate(texts: dict[str, str], must: str, orig_file: str, orig_line: int) -> tuple[str, int] | None:
    """找到 must_contain 在新库里的位置，返回 (相对路径, 行号)。

    挑法按优先级走：
    1. 文件名和原出处 stem 相同的那个文件——说明这个文件没被拆分，行号多半还是原号。
       同一个文件里若出现多次，取离原行号最近的那次（短词像「断」「没结账」会命中多处，
       取第一次会指到引言里的同形词）。
    2. 原文件被拆了：它的节文件挂在「父目录名 == 原 stem」的目录下，在这些节文件里找。
    3. 只剩目录摘要（.abstract/.overview）命中：退回去用它。
    4. 都不沾边：按相对路径字典序取第一个，让调用方打印出来人工看一眼。
    """
    stem = pathlib.Path(orig_file).stem

    buckets: dict[str, list[tuple[str, int]]] = {
        "same_stem": [], "in_dir": [], "sidecar": [], "others": [],
    }
    for uri, body in texts.items():
        lines = all_lines(body, must)
        if not lines:
            continue
        parent = uri.split("/")[-2] if "/" in uri else ""
        path_stem = pathlib.Path(uri).stem
        for line in lines:
            hit = (uri, line)
            if is_sidecar(uri):
                buckets["sidecar"].append(hit)
            elif path_stem == stem:
                buckets["same_stem"].append(hit)
            elif parent == stem:
                buckets["in_dir"].append(hit)
            else:
                buckets["others"].append(hit)

    for name in ("same_stem", "in_dir"):
        if buckets[name]:
            # 离原行号最近的那次；距离一样时取靠前的
            return min(buckets[name], key=lambda h: (abs(h[1] - orig_line), h[1]))
    if buckets["sidecar"]:
        return min(buckets["sidecar"], key=lambda h: (abs(h[1] - orig_line), h[1]))
    return sorted(buckets["others"])[0] if buckets["others"] else None


def main() -> int:
    write = "--write" in sys.argv
    if not VDOCS_DIR.is_dir():
        print(f"vdocs 不存在：{VDOCS_DIR}，先跑 build_index.py")
        return 1

    texts = load_texts(VDOCS_DIR)
    rows = [json.loads(line) for line in TASKS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    changed = 0
    missing: list[str] = []
    for row in rows:
        for src in row.get("sources", []):
            must = src.get("must_contain", "")
            if not must:
                continue
            found = locate(texts, must, src["file"], src.get("line", 1))
            if found is None:
                missing.append(f"{row['id']}  {src['file']}  |{must}|")
                continue
            new_file, new_line = found
            if new_file != src["file"] or new_line != src.get("line"):
                print(f"{row['id']}  {src['file']}:{src.get('line')}  ->  {new_file}:{new_line}")
                src["file"], src["line"] = new_file, new_line
                changed += 1

    print(f"\n改动 {changed} 条出处，搜不到 {len(missing)} 条")
    for line in missing:
        print("  搜不到：", line)

    if write:
        with TASKS_PATH.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"已写回 {TASKS_PATH}")
    else:
        print("（预演，没写盘；加 --write 真写）")
    return 0 if not missing else 2


if __name__ == "__main__":
    raise SystemExit(main())
