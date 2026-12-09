"""四/五组结果的统一指标计算。

口径（与之前三组一致，才能横向比较）：
- 文件召回率：expected_files 里有多少份真的出现在取回集合里
- 平均噪声文件：取回文件里不属于 expected_files 的份数
- 证据命中率：evidence 里的「」引言有多少能在取回的正文里逐字找到
- 平均块数：retrieved_contexts 的条数

两个特殊处理：
1. evidence 的格式是 "文件名:行号 — 「原文」"。旧版拿来整个字符串匹配，
   必然 0/67，所以这里改成只取「」里的原文去比对，和之前三组的算法一致。
2. full-context 组给了全部 87 份文件，「文件召回」必然 100%、「噪声」必然
   87 减去命中之数。这两个数字对它没有意义，看它只看证据命中。
"""

import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

RESULTS = Path(r"D:\Ai_chat\eval\ragas_results")

FILES = {
    "full-context": "full_context_ctx.jsonl",
    "no-rag(工具)": "no_rag_neutral_new.jsonl",
    "basic-rag": "basic_rag_only.jsonl",
    "basic-rag(k=8)": "basic_rag_only_k8.jsonl",
    "ctx+dense": "new_chunk_dense_ranked_ctx.jsonl",
    "ctx+hybrid": "new_chunk_hybrid_ctx.jsonl",
}

QUESTIONS = Path(r"D:\Ai_chat\eval\ragas_questions.jsonl")

_EV_RE = re.compile(r"「(.+?)」")


def load_evidence() -> dict[str, list[str]]:
    """从题库里抽出每题的证据原文（只保留「」里的部分）。

    做什么的: evidence 是 "文件:行 — 「原文」" 这种给人看的字符串，
             机器比对要的是原文本身。
    return: {题目 id: [证据原文, ...]}
    """
    out = {}
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        raw = item.get("evidence") or []
        quotes = []
        for text in raw:
            found = _EV_RE.findall(str(text))
            quotes.extend(found)
        out[item["id"]] = quotes
    return out


EVIDENCE = load_evidence()


def norm(text: str) -> str:
    """去掉 markdown 记号与所有空白，只留字符本身。

    做什么的: 模型返回的正文会带 `**` `#` 之类的记号，逐字比对前要抹平。
    return: str
    """
    for ch in "#>*_`[]()（）—…「」\"'":
        text = text.replace(ch, "")
    return "".join(text.split())


def stats(path: Path) -> dict:
    """算一个结果文件的四指标。

    param: path - JSONL 结果文件
    做什么的: 逐题比 expected_files 与 retrieved_files，去正文里找证据原文。
    return: dict
    """
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    file_hit = file_total = ev_hit = ev_total = 0
    noise = 0.0
    blocks = 0
    for rec in recs:
        exp = rec.get("expected_files") or []
        got = set(rec.get("retrieved_files") or [])
        file_total += len(exp)
        file_hit += sum(1 for f in exp if f in got)
        # full-context 给了全部文件，噪声按「超出期望的部分」照实算，不做特殊处理。
        noise += len(got - set(exp))
        blocks += len(rec.get("retrieved_contexts") or [])
        body = norm("\n".join(rec.get("retrieved_contexts") or []))
        for item in EVIDENCE.get(rec.get("id"), []):
            ev_total += 1
            if norm(item) in body:
                ev_hit += 1
    n = len(recs)
    ctx_chars = sum(sum(len(c) for c in (r.get("retrieved_contexts") or [])) for r in recs)
    ans_chars = sum(len(r.get("response") or "") for r in recs)
    return {
        "题数": n,
        "文件召回": f"{file_hit}/{file_total} = {file_hit/file_total*100:.1f}%",
        "平均噪声文件": round(noise / n, 2),
        "证据命中": f"{ev_hit}/{ev_total} = {ev_hit/ev_total*100:.1f}%",
        "平均块数": round(blocks / n, 2),
        "平均上下文字数": round(ctx_chars / n),
        "平均答案字数": round(ans_chars / n),
        "空回答": sum(1 for r in recs if not (r.get("response") or "").strip()),
    }


def main() -> None:
    rows = []
    for label, name in FILES.items():
        path = RESULTS / name
        if not path.is_file():
            rows.append((label, {"状态": "未跑完"}))
            continue
        rows.append((label, stats(path)))

    keys = ["文件召回", "平均噪声文件", "证据命中", "平均块数", "平均上下文字数", "平均答案字数", "空回答", "状态"]
    header = f"{'组':<16}" + "".join(f"{k:<20}" for k in keys)
    print(header)
    print("-" * 110)
    for label, s in rows:
        print(f"{label:<16}" + "".join(f"{str(s.get(k, '-')):<20}" for k in keys))


if __name__ == "__main__":
    main()
