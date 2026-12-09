# -*- coding: utf-8 -*-
"""核对：题目的出处文件在 agent 实际可读的资料根（VIKING_DOCS_DIR）里是什么情况。

被评测的 agent 走的不是 WRITE_OUTPUT_DIR，而是 viking 工具：
    backend/viking/tools.py:20  DOCS_ROOT = Path(VIKING_DOCS_DIR).resolve()
    backend/config.py:680-682    VIKING_DOCS_DIR 默认 <repo>/viking_data/docs

所以「题能不能答」取决于 viking_data/docs 里有没有那份文件、内容跟真实语料一致不一致。
这个脚本只做一件事：逐题把 file 在两个根里都找出来，报「缺 / 在但内容不同 / 完全一致」。
"""

import json
from pathlib import Path

from config import OUTPUT_DIR, TASKS_PATH

VIKING_DOCS = Path(r"D:\Ai_chat\viking_data\docs")


def index(root: Path) -> dict[str, list[Path]]:
    """按文件名建索引。viking 把文件重排进了子目录，所以必须递归找。"""
    out: dict[str, list[Path]] = {}
    for p in root.rglob("*"):
        if p.is_file():
            out.setdefault(p.name, []).append(p)
    return out


def text_of(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")


def main() -> None:
    tasks = [json.loads(l) for l in TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    real = index(OUTPUT_DIR)
    vik = index(VIKING_DOCS)

    missing: list[str] = []
    differ: list[str] = []
    same: list[str] = []

    for t in tasks:
        for src in t.get("sources") or []:
            name = src["file"]
            lineno = src["line"]
            needle = src["must_contain"]

            hit_real = real.get(name)
            if not hit_real:
                print(f"  !! 真实语料里就没有 {name}（题写错了）")
                continue

            body = text_of(hit_real[0])

            v = vik.get(name)
            if not v:
                missing.append(f"{t['id']} {name}")
                continue

            vb = text_of(v[0])
            if vb == body:
                # 内容一致 → 行号也必然一致
                same.append(f"{t['id']} {name}")
            else:
                # 内容不同：看看第 lineno 行还对不对
                lines = vb.splitlines()
                ok_line = lineno <= len(lines) and needle in lines[lineno - 1]
                differ.append(f"{t['id']} {name}  L{lineno} 命中={ok_line}  "
                              f"(真实{len(body.splitlines())}行 / viking{len(lines)}行)")

    print("\n=== 完全一致的出处 ===")
    for x in same:
        print("  ✓", x)
    print(f"  ({len(same)} 条)")

    print("\n=== 有文件但内容不同 ===")
    for x in differ:
        print("  ~", x)
    print(f"  ({len(differ)} 条)")

    print("\n=== viking 里根本没有 ===")
    for x in missing:
        print("  ✗", x)
    print(f"  ({len(missing)} 条)")


if __name__ == "__main__":
    main()
