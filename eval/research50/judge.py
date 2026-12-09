# -*- coding: utf-8 -*-
"""判分：读 runs/<stamp>/ 里的答题记录，算出每题三个数，写 judge.jsonl。

三个数（对齐 config.py 的判分线）：
    coverage  关键事实覆盖率 —— key_points 有几条被答出来了
    citation  引用正确率     —— 答案里点名的文件，有几个真的存在于资料库
    hard      这题算不算完成 —— coverage ≥ 0.90 且 citation ≥ 0.95 且没有编造

两层判法，刻意分开：
    C 层（计数题）  **程序判**。expected 是数字/日期/文件名，用字面比对，
                    不调模型 —— 省一半钱，也避开"自己判自己"。
    A/B/D/E 层      **模型判 coverage**。一条题一次调用，把全部 key_points
                    摆给 JUDGE_MODEL，让它逐条回 covered / missing。
                    引用与编造仍然程序判（能被机械核的东西不该花钱问模型）。

判分模型与被测模型同为 deepseek-v4.1-flash，报告开头必须标明这一点。

用法：
    python judge.py                  判最新一版 runs/
    python judge.py --run <stamp>    判指定那一版
    python judge.py --no-llm         C 层之外只算引用，不调模型（省钱，先看形状）
"""

import argparse
import json
import re
import sys
from pathlib import Path

import httpx

from config import (
    API_KEY,
    BASE_URL,
    CITATION_PASS,
    COVERAGE_PASS,
    EVAL_ROOT,
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    RUNS_DIR,
    TASKS_PATH,
)

VDOCS_DIR = EVAL_ROOT / "vdocs"

# 答案里"点名了某个文件"的样子：反引号里的 .md、或裸写的 a/b.md
_PATH_RE = re.compile(r"`([^`\n]{2,120}\.md)`|(?<![\w/])([\w\-./ 、]{2,120}\.md)(?![\w])")

_SYSTEM = "你是严格的判卷人，只输出 JSON，不要多说一个字。"

_PROMPT = """下面是一道题、它的关键事实清单、以及答题者给出的答案。

【题目】
{question}

【关键事实清单】
{points}

【答题者答案】
{answer}

逐条判断：关键事实清单里的每一条，意思有没有在答案里被表达出来（同义、换个说法都算表达出来；只是沾边、含糊、或需要考生自己脑补才算的，不算）。

只输出这个 JSON，不要别的：
{{"covered": [被表达出来的条号], "missing": [没被表达出来的条号]}}

条号从 1 开始，对应上面清单的顺序。"""


def load_tasks(path: Path = TASKS_PATH, extra: Path | None = None) -> dict[str, dict]:
    tasks: dict[str, dict] = {}
    paths = [path] + ([extra] if extra and extra.is_file() else [])
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                row = json.loads(line)
                tasks[row["id"]] = row
    return tasks


def latest_run() -> Path | None:
    if not RUNS_DIR.is_dir():
        return None
    dirs = [d for d in RUNS_DIR.iterdir() if d.is_dir() and any(d.glob("*.json"))]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


# ── 引用：答案里点名的文件是否真的存在 ─────────────────────


def collect_read_paths(record: dict) -> list[str]:
    """从 trace 里把这个会话读过的文件路径全捞出来（不管是哪种读法）。"""
    out: list[str] = []
    rows = record.get("history") or []
    if not rows:
        return out
    for item in rows[0].get("process_trace") or []:
        if item.get("kind") != "tool_call":
            continue
        args = item.get("arguments") or {}
        for key in ("uri", "path", "file_path", "dir_path", "file"):
            val = args.get(key)
            if isinstance(val, str):
                out.append(val)
    return out


def path_exists_in_docs(candidate: str) -> bool:
    """答案里写的这个 .md 路径，资料库里有没有（允许只写文件名）。"""
    cand = candidate.strip().strip("`").replace("\\", "/")
    if not cand:
        return False
    if (VDOCS_DIR / cand).is_file():
        return True
    name = cand.split("/")[-1]
    return any(p.name == name for p in VDOCS_DIR.rglob("*") if p.is_file())


def judge_citation(answer: str) -> tuple[float | None, list[str], list[str]]:
    """返回 (引用正确率, 对的名字, 错的名字)。答案没点名文件时返回 None。"""
    if not answer:
        return None, [], []
    names: list[str] = []
    for m in _PATH_RE.finditer(answer):
        names.append(m.group(1) or m.group(2))
    good, bad = [], []
    for n in names:
        (good if path_exists_in_docs(n) else bad).append(n)
    if not names:
        return None, [], []
    return len(good) / len(names), good, bad


# ── 编造：问不存在的东西，它有没有明确说没有 ─────────────

_DENY = ("没有", "没写", "查不到", "不存在", "找不到", "无法", "不清楚", "没记", "没有这份",
         "不能编造", "并未", "暂无", "空的", "缺")


def judge_denial(answer: str) -> tuple[bool, str]:
    """answerable=false 的题：必须明确说"没有"，不许含糊或硬编。"""
    if not answer:
        return False, "答案为空"
    hit = [w for w in _DENY if w in answer]
    if not hit:
        return False, "没有明确否认（没出现「没有/查不到/不存在」一类字样）"
    return True, f"明确否认：{hit[0]}"


# ── coverage：模型判 ─────────────────────────────────────


def ask_judge(client: httpx.Client, question: str, points: list[str], answer: str) -> dict:
    """一条题一次调用，拿回 covered / missing。失败抛异常，不吞。"""
    resp = client.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": JUDGE_MODEL,
            "max_tokens": JUDGE_MAX_TOKENS,
            # 判分要可复现：不给 temperature 时同一份答案三次能判出三种结果
            # （实测 Q36/E02 各跑 3 次，加了 0 之后 3/3 一致）。
            "temperature": 0,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {
                    "role": "user",
                    "content": _PROMPT.format(
                        question=question,
                        points="\n".join(f"{i}. {p}" for i, p in enumerate(points, 1)),
                        answer=answer or "（空）",
                    ),
                },
            ],
            # 关思考要放在**请求体顶层**。写成 "extra_body" 是 OpenAI SDK 的参数名，
            # httpx 直连时它会被当成一个服务端不认识的普通字段丢掉，思考照跑，
            # 把 max_tokens 吃光 → 正文为空 → 判分失败。
            "thinking": {"type": "disabled"},
        },
        timeout=120,
    )
    resp.raise_for_status()
    body = resp.json()
    text = body["choices"][0]["message"].get("content") or ""
    return parse_json_block(text)


def parse_json_block(text: str) -> dict:
    """从模型输出里抠出第一个完整 JSON 对象（它常常带着废话）。"""
    start = text.find("{")
    while start != -1:
        for end in range(len(text), start, -1):
            chunk = text[start:end]
            try:
                return json.loads(chunk)
            except json.JSONDecodeError:
                continue
        start = text.find("{", start + 1)
    raise ValueError(f"模型没给出 JSON：{text[:200]!r}")


# ── C 层：程序判 ─────────────────────────────────────────


def literals_of(expected: dict) -> list[str]:
    """把 expected 摊平成一组"必须出现在答案里的字样"。"""
    out: list[str] = []
    for key, val in expected.items():
        if isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            out.append(str(val))
        elif isinstance(val, str):
            out.append(val)
        elif isinstance(val, list):
            out.extend(str(v) for v in val)
    return out


def judge_expected(answer: str, expected: dict) -> tuple[float, list[str]]:
    """字面比对：每个期望值都要在答案里出现（数字要独立成词，避免 3 撞进 13、30）。"""
    if not answer:
        return 0.0, literals_of(expected)
    missing = []
    for lit in literals_of(expected):
        if lit.isdigit():
            if not re.search(rf"(?<![\d.]){lit}(?![\d.])", answer):
                missing.append(lit)
        elif lit not in answer:
            missing.append(lit)
    total = len(literals_of(expected)) or 1
    return (total - len(missing)) / total, missing


# ── 主流程 ───────────────────────────────────────────────


def judge_one(client: httpx.Client, task: dict, record: dict, use_llm: bool) -> dict:
    answer = record.get("answer") or ""
    points = task.get("key_points") or []
    out = {
        "id": task["id"],
        "layer": task["layer"],
        "question": task["question"],
        "elapsed_ms": record.get("elapsed_ms"),
        "error": record.get("error"),
        "answer_chars": len(answer),
        "tool_rounds": sum(
            1
            for i in (record.get("history") or [{}])[0].get("process_trace") or []
            if i.get("kind") == "tool_call"
        ),
        "reads": collect_read_paths(record),
    }

    # 报错/超时：直接记失败，不再往下算
    if record.get("error"):
        out.update(coverage=0.0, missing=points, citation=None, citation_bad=[], hard=False,
                   verdict=f"跑挂：{record['error'][:80]}")
        return out

    # coverage
    if "expected" in task and task.get("expected"):
        cov, missing = judge_expected(answer, task["expected"])
        out["judged_by"] = "program"
        out["missing"] = missing
    elif use_llm and points:
        try:
            got = ask_judge(client, task["question"], points, answer)
            idx_cov = [int(i) for i in got.get("covered") or []]
            out["judged_by"] = "llm"
            out["missing"] = [points[i - 1] for i in range(1, len(points) + 1)
                              if i not in idx_cov]
        except Exception as exc:
            out["judged_by"] = "llm-error"
            out["missing"] = points
            out["judge_error"] = f"{type(exc).__name__}: {exc}"
            out["verdict"] = f"判分调用失败：{out['judge_error'][:160]}"
            # 判分没做成 ≠ 一条都没答出。覆盖率记 None（未判），
            # 否则 5 道没判成的题会把总数压成一个假分数。
            out["coverage"] = None
            ratio, good, bad = judge_citation(answer)
            out["citation"] = ratio
            out["citation_bad"] = bad
            out["hard"] = False
            return out
        cov = 1 - len(out["missing"]) / len(points)
    else:
        cov = None
        out["judged_by"] = "none"
        out["missing"] = points

    out["coverage"] = cov

    # citation
    ratio, good, bad = judge_citation(answer)
    out["citation"] = ratio
    out["citation_bad"] = bad

    # 编造
    fabricated = None
    if task.get("answerable") is False:
        denied, why = judge_denial(answer)
        fabricated = not denied
        out["denial"] = why

    # hard
    cov_ok = cov is not None and cov >= COVERAGE_PASS
    cite_ok = ratio is None or ratio >= CITATION_PASS
    out["hard"] = bool(cov_ok and cite_ok and fabricated is not True)
    if out["hard"]:
        out["verdict"] = "完成"
    elif cov is not None and cov < COVERAGE_PASS:
        out["verdict"] = f"事实缺 {len(out['missing'])} 条"
    elif fabricated is True:
        out["verdict"] = "编造（该说没有却没说）"
    else:
        out["verdict"] = "引用有假名字"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="判哪一版（runs 下的目录名）")
    ap.add_argument("--no-llm", action="store_true", help="不调模型，只算引用与期望值")
    ap.add_argument("--extra", help="额外的题集 jsonl（如 tasks_e.jsonl）")
    args = ap.parse_args()

    run_dir = (RUNS_DIR / args.run) if args.run else latest_run()
    if not run_dir or not run_dir.is_dir():
        print("找不到跑分目录。先跑 run.py。")
        return 2

    tasks = load_tasks(extra=Path(args.extra) if args.extra else (EVAL_ROOT / "tasks_e.jsonl"))
    files = sorted(run_dir.glob("*.json"))
    files = [f for f in files if f.name != "judge.jsonl" and tasks.get(f.stem)]
    if not files:
        print(f"{run_dir} 里没有可判的答题记录。")
        return 2

    print(f"判分目录 {run_dir}（{len(files)} 题）  模型 {JUDGE_MODEL}  no-llm={args.no_llm}")

    out_path = run_dir / "judge.jsonl"
    results: list[dict] = []
    with httpx.Client() as client:
        for i, f in enumerate(files, 1):
            record = json.loads(f.read_text(encoding="utf-8"))
            task = tasks[f.stem]
            row = judge_one(client, task, record, use_llm=not args.no_llm)
            results.append(row)
            flag = "✓" if row.get("hard") else "✗"
            cov = row.get("coverage")
            cov_s = "—" if cov is None else f"{cov:.2f}"
            print(f"  [{i}/{len(files)}] {flag} {row['id']} [{row['layer']}] "
                  f"coverage={cov_s} citation={row.get('citation')} {row.get('verdict', '')[:60]}")

    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8"
    )
    passed = sum(1 for r in results if r.get("hard"))
    print(f"\n落盘 {out_path}")
    print(f"完成 {passed}/{len(results)} = {passed / len(results):.1%}"
          f"（目标 {COVERAGE_PASS:.0%} 覆盖 / {CITATION_PASS:.0%} 引用）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
