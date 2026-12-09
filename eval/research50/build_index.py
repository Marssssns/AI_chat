# -*- coding: utf-8 -*-
"""把评测语料做成一份隔离的资料库副本，供 agent 检索。

为什么要有这一步：被评测的 agent 根本不读 corpus/ 里的文件，它只认两个 viking 工具，
而那两个工具被钉在 VIKING_DOCS_DIR 上（生产是 viking_data/docs，12-05 的快照）。
50 道题里有一批事实写在那之后新建的文件里，库里没有 —— 不补，那些题必然判失败，
失败原因却是「资料不在」，不是「agent 不会」。所以先把库补齐，再谈成绩。

做法是「照生产的做法重来一遍」，不是发明新流程：
    1. 拿生产那份副本整份复制过来（保留人工分好的目录、已经拆开的节文件）
    2. 把 corpus 里有、库里没有的 12 个文件放到对应目录
    3. 跑 split_all()，跟生产一样按 h2 拆长文件
写卡与入库在另外两步（summarize / store），它们要调模型，单独起进程更干净。

生产那两个目录一个字节都不碰：这里只读 viking_data/docs，只往 eval/research50/ 下写。

用法:
    python build_index.py            复制 + 补文件 + 拆分，然后打印计数
"""

import shutil
import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent
SOURCE_DOCS = EVAL_ROOT.parent.parent / "viking_data" / "docs"
CORPUS_DIR = EVAL_ROOT / "corpus"
VDOCS_DIR = EVAL_ROOT / "vdocs"

# 库里没有、但题问到的文件 → 它们在资料库里该待的位置。
# 归属判据照 production 的 skill.md：「以后还会被反复读到」进长期分区，
# 「只对那一天那一周有用」进 06-一次性产物。
MISSING_FILES = {
    # 日 / 周 / 月 一次性产物
    "2026-12-04-日任务.md": "06-一次性产物/日任务",
    "2026-12-05-日任务.md": "06-一次性产物/日任务",
    "2026-12-06-日任务.md": "06-一次性产物/日任务",
    "2026-12-07-日任务.md": "06-一次性产物/日任务",
    "2026-12-06-日总结.md": "06-一次性产物/日总结",
    "2026-W49-周任务.md": "06-一次性产物/周任务",
    "2026-W50-周任务.md": "06-一次性产物/周任务",
    "2026-12-月任务.md": "06-一次性产物/月任务",
    # 四六级冲刺是「一周内有效」的方案，过期即废，跟日周月同类
    "四六级一周冲刺-2026-12.md": "06-一次性产物",
    # 这三份是以后还会反复读的：收集箱（速记本）、计划手册（操作手册）、
    # 给 AI 的文档要求（写文档时的规程），归长期工具与小约定
    "收集箱.md": "05-工具约定",
    "计划体系手册.md": "05-工具约定",
    "读开源项目-给AI的文档要求.md": "05-工具约定",
}


def copy_base() -> int:
    """把生产的资料库副本整份复制过来。返回复制的文件数。"""
    if VDOCS_DIR.exists():
        shutil.rmtree(VDOCS_DIR)
    shutil.copytree(SOURCE_DOCS, VDOCS_DIR)
    return sum(1 for _ in VDOCS_DIR.rglob("*.md"))


def add_missing() -> int:
    """把库里没有的文件按映射放进 vdocs。返回补进去的文件数。

    只从 corpus 取，不从桌面取：corpus 是这轮评测冻结的数据面，桌面还在变
    （12-08 又多了两个文件），拿桌面的会让结果没法复现。
    """
    added = 0
    for name, dest in MISSING_FILES.items():
        src = CORPUS_DIR / name
        if not src.is_file():
            raise SystemExit(f"corpus 里找不到 {name}，先跑 prepare.py --copy")
        target = VDOCS_DIR / dest / name
        if target.exists():
            raise SystemExit(f"{dest}/{name} 已经存在，映射表写错了")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        added += 1
    return added


def count(kind: str) -> int:
    """数 vdocs 里的 .md 或目录。"""
    if kind == "md":
        return sum(1 for _ in VDOCS_DIR.rglob("*.md"))
    return sum(1 for item in VDOCS_DIR.rglob("*") if item.is_dir())


def main() -> int:
    # 拆分那一步 import backend.config 时就会读环境变量，所以必须先把它指到 vdocs，
    # 否则 split_all() 会去拆生产那份（那就是改生产了）
    import os

    os.environ["VIKING_DOCS_DIR"] = str(VDOCS_DIR)
    sys.path.insert(0, str(EVAL_ROOT.parent.parent))

    print(f"底库：{SOURCE_DOCS}")
    copied = copy_base()
    print(f"  复制完成，md {copied} 个")

    added = add_missing()
    print(f"  补入 {added} 个文件")

    from backend.viking.split import split_all

    results = split_all()
    print(f"  拆分 {len(results)} 个文件，拆出节文件 "
          f"{sum(item['section_count'] for item in results)} 个")

    print()
    print("=" * 50)
    print(f"vdocs 的 .md      {count('md')}")
    print(f"vdocs 的目录      {count('dir')}")
    print("=" * 50)
    print("下一步：summarize（写卡）→ store（入库）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
