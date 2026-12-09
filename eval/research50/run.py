# -*- coding: utf-8 -*-
"""逐题实跑：把题发给被评测的后端，收回答 + process_trace，落盘，删会话。

设计上的三条硬约束：
1. **串行**。共享 MySQL / 向量库 / 子 agent 的全局锁，并发跑出来的数没法看。
2. **每题一个独立 session_id，跑完立即删**。不然上一题的对话污染下一题
   （跟当初查空回复那个坑同源）。
3. **打不通就早退**。后端没起来就别挨个题等超时，先把启动方式打出来。

用法：
    python run.py               跑全部 50 题
    python run.py --only Q01    只跑某一题
    python run.py --layer A     只跑某一层
    python run.py --dry         不调后端，只打印要发的请求
"""

import argparse
import json
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import httpx

from config import BASE_HTTP, EVAL_ROOT, RUNS_DIR, TASK_TIMEOUT, TASKS_PATH


def load_tasks() -> list[dict]:
    """50 题基线 + 20 题多步（tasks_e.jsonl）。两份都跑。"""
    tasks: list[dict] = []
    for path in (TASKS_PATH, EVAL_ROOT / "tasks_e.jsonl"):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as fh:
            tasks += [json.loads(line) for line in fh if line.strip()]
    return tasks


def run_stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def ask(client: httpx.Client, sid: str, question: str) -> dict:
    """发一轮对话，返回后端原始响应。"""
    resp = client.post(
        f"{BASE_HTTP}/chat",
        json={"message": question, "session_id": sid},
        timeout=TASK_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def fetch_trace(client: httpx.Client, sid: str) -> list[dict]:
    """取这个会话的最近一轮，拿回 process_trace 与各种元数据。"""
    resp = client.get(
        f"{BASE_HTTP}/history",
        params={"session_id": sid, "limit": 1},
        timeout=TASK_TIMEOUT,
    )
    resp.raise_for_status()
    rows = resp.json()
    if not rows:
        return []
    return rows[-1:]


def drop_session(client: httpx.Client, sid: str) -> None:
    """删掉这条会话。失败只记一笔，不中断整轮跑。"""
    try:
        client.delete(f"{BASE_HTTP}/sessions/{sid}", timeout=TASK_TIMEOUT)
    except Exception as exc:
        print(f"    ! 删会话失败 {sid}: {exc}")


def _done(out_dir: Path, tid: str) -> bool:
    """这题在这一轮里已经有答案了吗（有 answer 且没 error 才算）。"""
    p = out_dir / f"{tid}.json"
    if not p.is_file():
        return False
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(rec.get("answer")) and not rec.get("error")


def wait_backend(client: httpx.Client, tries: int = 10) -> bool:
    """探测后端。项目没有 /health，用 GET / 当就绪信号。"""
    for i in range(tries):
        try:
            if client.get(f"{BASE_HTTP}/", timeout=5).status_code < 500:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="只跑某个题号，如 Q01")
    ap.add_argument("--layer", help="只跑某一层，如 A")
    ap.add_argument("--dry", action="store_true", help="不调后端，只打印请求")
    # 补跑：写回指定那一轮目录，已有答案（且没 error）的题直接跳过。
    # 一次跑不完（后端崩、超时）时用它，不必把已经跑好的题再跑一遍。
    ap.add_argument("--resume", help="补跑进哪一轮，如 20261208-235454")
    args = ap.parse_args()

    tasks = load_tasks()
    if args.only:
        tasks = [t for t in tasks if t["id"] == args.only]
    if args.layer:
        tasks = [t for t in tasks if t["layer"] == args.layer]
    if not tasks:
        print("没有匹配的题。")
        return 1

    if args.dry:
        for t in tasks:
            print(f"{t['id']} [{t['layer']}] {t['question']}")
        return 0

    if args.resume:
        out_dir = RUNS_DIR / args.resume
        if not out_dir.is_dir():
            print(f"没有这一轮：{out_dir}")
            return 1
        stamp = args.resume
    else:
        stamp = run_stamp()
        out_dir = RUNS_DIR / stamp
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        todo = [t for t in tasks if not _done(out_dir, t["id"])]
        print(f"补跑 {stamp}：共 {len(tasks)} 题，已有 {len(tasks) - len(todo)} 题跳过")
        tasks = todo
        if not tasks:
            print("全都有答案了，不用补。")
            return 0

    with httpx.Client() as client:
        if not wait_backend(client):
            print(f"后端没起来：{BASE_HTTP}")
            print("先起第二份后端（不要让评测碰生产那份）：")
            print("  python start_backend.py --bg")
            return 2

        print(f"本轮落盘：{out_dir}")
        for i, task in enumerate(tasks, 1):
            tid = task["id"]
            sid = f"eval-{tid}-{uuid.uuid4().hex[:8]}"
            print(f"[{i}/{len(tasks)}] {tid} [{task['layer']}] {task['question'][:40]}…")

            started = time.time()
            record = {
                "id": tid,
                "layer": task["layer"],
                "question": task["question"],
                "session_id": sid,
                "started_at": datetime.now().isoformat(timespec="seconds"),
            }

            try:
                body = ask(client, sid, task["question"])
                record["answer"] = body.get("response", "")
                record["elapsed_ms"] = int((time.time() - started) * 1000)
                record["history"] = fetch_trace(client, sid)
                print(f"    ok {record['elapsed_ms']}ms  answer={record['answer'][:50]!r}")
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["elapsed_ms"] = int((time.time() - started) * 1000)
                print(f"    ✗ {record['error']}")
            finally:
                drop_session(client, sid)

            (out_dir / f"{tid}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    print(f"\n跑完，落盘在 {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
