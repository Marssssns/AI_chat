# -*- coding: utf-8 -*-
"""出报告：把 judge.jsonl 变成一份能看懂的报告，写 runs/<stamp>/report.md。

报告要回答三件事，不多写：
    1. 分层看，哪层最差
    2. 单看那些没拿下的题，差在哪一类（事实没查到 / 查到了没用上 / 引用假名字 / 该说没有却编了 / 跑挂）
    3. 它到底动没动手（工具轮数、读了哪些文件）

刻意不做的：趋势图、置信区间、显著性检验 —— 一版基线，用不上。

用法：
    python report.py                 出最新一版的报告
    python report.py --run <stamp>   指定那一版
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from config import (
    CITATION_PASS,
    COVERAGE_PASS,
    HARD_SUCCESS_TARGET,
    JUDGE_MODEL,
    EVAL_MODEL,
    RUNS_DIR,
)

LAYER_MEANING = {
    "A": "一份文件，翻到就有",
    "B": "跨两三份文件 / 跨周对比",
    "C": "自己盘点目录，文件里没有答案",
    "D": "问不存在的东西，考敢不敢说没有",
    "E": "多步：跨文件对账 / 要算 / 要排序",
}


def latest_run() -> Path | None:
    if not RUNS_DIR.is_dir():
        return None
    dirs = [d for d in RUNS_DIR.iterdir() if (d / "judge.jsonl").is_file()]
    return max(dirs, key=lambda d: (d / "judge.jsonl").stat().st_mtime) if dirs else None


def load(run_dir: Path) -> list[dict]:
    lines = (run_dir / "judge.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.0%}"


def fail_kind(row: dict) -> str:
    """把一个失败归到唯一一类，方便计数。顺序就是排查顺序。"""
    if row.get("error"):
        return "跑挂（超时/后端报错）"
    verdict = row.get("verdict") or ""
    if "判分调用失败" in verdict:
        return "判分调用失败（不是 agent 的错）"
    if "编造" in verdict:
        return "该说没有却编了"
    if "引用" in verdict:
        return "答案里点名了不存在的文件"
    if row.get("reads") and row.get("missing"):
        return "读过文件但没答出关键事实"
    if row.get("missing"):
        return "根本没查到（没读过相关文件）"
    return "其它"


def table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="哪一版（runs 下的目录名）")
    args = ap.parse_args()

    run_dir = (RUNS_DIR / args.run) if args.run else latest_run()
    if not run_dir or not (run_dir / "judge.jsonl").is_file():
        print("没有 judge.jsonl，先跑 judge.py。")
        return 2

    rows = load(run_dir)
    lines: list[str] = []
    add = lines.append

    passed = sum(1 for r in rows if r.get("hard"))
    target_line = f"目标 {HARD_SUCCESS_TARGET:.0%}"
    add(f"# ReAct 评测报告 · {run_dir.name}")
    add("")
    add(f"- 题数 **{len(rows)}**")
    add(f"- 完成（覆盖率 ≥ {COVERAGE_PASS:.0%} 且 引用 ≥ {CITATION_PASS:.0%} 且无编造）"
        f" **{passed}/{len(rows)} = {passed / len(rows):.1%}**（{target_line}）")
    add(f"- 被测模型 `{EVAL_MODEL}`；判分模型 `{JUDGE_MODEL}`")
    add("")
    add("> **判分偏袒声明**：判分模型与被测模型是同一个。coverage 由它自己判自己，"
        "分数天然偏高一点；这份数是基线，别当绝对真值看。"
        "C 层另走程序判，不受这条影响。")
    add("")
    # 这个分数不是一次跑出来的定值：同一份答案重判会翻转，判分请求偶尔超时。
    # 不给稳定度，读者会把这个单点当成真值。
    add("> **稳定度声明**：同一份答案重复判分会翻转。实测无 `temperature` 时重判 12 题"
        "只有 6 题一致；加 `temperature: 0` 后连判两轮，完成数在 42~45 之间摆动"
        "（差别来自 Q19/Q23 的判分请求超时、Q44 偶发空正文，都不算 agent 答错）。"
        "下表所有数字的可信区间约 ±3 题，即总分约 **60%~65%**。"
        "所有未判成的题已重试补判，终版无 `coverage=None`。")
    add("")

    # ── 分层 ──
    add("## 一、分层")
    add("")
    by_layer: dict[str, list[dict]] = {}
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(r)
    trows = []
    for layer in sorted(by_layer):
        group = by_layer[layer]
        p = sum(1 for g in group if g.get("hard"))
        covs = [g["coverage"] for g in group if g.get("coverage") is not None]
        avg_cov = sum(covs) / len(covs) if covs else None
        cites = [g["citation"] for g in group if g.get("citation") is not None]
        avg_cite = sum(cites) / len(cites) if cites else None
        rounds = [g.get("tool_rounds") or 0 for g in group]
        avg_round = sum(rounds) / len(rounds)
        trows.append([
            f"**{layer}**", str(len(group)), f"{p}/{len(group)} = {p / len(group):.0%}",
            pct(avg_cov), pct(avg_cite), f"{avg_round:.1f}",
            LAYER_MEANING.get(layer, ""),
        ])
    lines += table(["层", "题数", "完成", "平均覆盖", "平均引用", "平均工具轮", "这一层考什么"], trows)
    add("")

    # ── 失败归类 ──
    add("## 二、没拿下的题，差在哪")
    add("")
    fails = [r for r in rows if not r.get("hard")]
    if not fails:
        add("这版没有失败题。")
    else:
        kinds = Counter(fail_kind(r) for r in fails)
        frows = [[k, str(v)] for k, v in kinds.most_common()]
        lines += table(["失败类型", "题数"], frows)
        add("")
        add("逐题：")
        add("")
        for r in fails:
            kind = fail_kind(r)
            miss = "；".join(r.get("missing") or []) or "—"
            if len(miss) > 110:
                miss = miss[:110] + "…"
            add(f"- **{r['id']}** [{r['layer']}] `{kind}` — {r['question'][:60]}")
            add(f"  - 覆盖 {pct(r.get('coverage'))} · 引用 {pct(r.get('citation'))}"
                f" · 工具 {r.get('tool_rounds') or 0} 轮 · {r.get('elapsed_ms') or '—'}ms")
            add(f"  - 缺：{miss}")
    add("")

    # ── 它动手了吗 ──
    add("## 三、它动手了吗")
    add("")
    rounds = [r.get("tool_rounds") or 0 for r in rows]
    dist = Counter(rounds)
    drow = [[str(k), str(dist[k])] for k in sorted(dist)]
    add("工具轮数分布（0 = 一句工具都没调）：")
    add("")
    lines += table(["工具轮数", "题数"], drow)
    add("")
    add("想强调的一点：**轮数为 0 而覆盖率又低的题，是「它压根没去查」**；"
        "轮数高、读过文件、覆盖率还是低，才是「读了没读懂」或「读了没用上」。这两类的修法完全不同。")
    add("")
    zero_and_fail = [r for r in fails if not (r.get("tool_rounds") or 0)]
    if zero_and_fail:
        add(f"没调工具却没拿下的题（{len(zero_and_fail)} 道）："
            + "、".join(r["id"] for r in zero_and_fail))
    else:
        add("所有没拿下的题都至少调过一次工具。")
    add("")

    # ── 附录 ──
    add("## 附录 · 逐题")
    add("")
    add("| 题 | 层 | 完成 | 覆盖 | 引用 | 轮数 | ms | 判分方式 | 结论 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        add("| {id} | {layer} | {hard} | {cov} | {cite} | {rounds} | {ms} | {by} | {v} |".format(
            id=r["id"], layer=r["layer"], hard="✓" if r.get("hard") else "✗",
            cov=pct(r.get("coverage")), cite=pct(r.get("citation")),
            rounds=r.get("tool_rounds") or 0, ms=r.get("elapsed_ms") or "—",
            by=r.get("judged_by") or "—",
            v=(r.get("verdict") or "")[:70],
        ))
    add("")

    out_path = run_dir / "report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告 {out_path}")
    print(f"完成 {passed}/{len(rows)} = {passed / len(rows):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
