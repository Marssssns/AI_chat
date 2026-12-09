"""promptfoo 的 python provider：直接复用 backend/config.py 的人格与 API 配置。

用法（在 promptfooconfig.yaml 里）：

    providers:
      - id: "python:eval/provider.py:call_api"
        label: "现在的提示词"
        config:
          persona: current        # 原样的 PERSONA_PROMPT
      - id: "python:eval/provider.py:call_api"
        label: "加反 AI 腔约束"
        config:
          persona: antifish       # PERSONA_PROMPT + persona_patch.txt

promptfoo 会把渲染好的 prompt（这里就是 {{user_message}} 的值）传进来，
这里负责拼 system，然后把回复当 output 返回。
"""

from __future__ import annotations

import pathlib
import sys

_REPO = pathlib.Path(__file__).resolve().parent.parent
_HERE = pathlib.Path(__file__).resolve().parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from backend.config import API_KEY, BASE_URL, MODEL_NAME, PERSONA_PROMPT  # noqa: E402

_PATCH_PATH = _HERE / "persona_patch.txt"


def _system_prompt(persona: str) -> str:
    if persona != "antifish":
        return PERSONA_PROMPT
    patch = _PATCH_PATH.read_text(encoding="utf-8").strip()
    return f"{PERSONA_PROMPT.rstrip()}\n\n{patch}\n"


def call_api(prompt: str, options: dict, context: dict) -> dict:
    from openai import OpenAI

    cfg = options.get("config") or {}
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [
        {"role": "system", "content": _system_prompt(str(cfg.get("persona", "current")))},
        {"role": "user", "content": prompt},
    ]

    resp = client.chat.completions.create(
        model=cfg.get("model") or MODEL_NAME,
        messages=messages,
        temperature=float(cfg.get("temperature", 0.9)),
        max_tokens=int(cfg.get("max_tokens", 800)),
    )
    text = (resp.choices[0].message.content or "").strip()

    return {
        "output": text,
        "tokenUsage": {
            "total": resp.usage.total_tokens if resp.usage else 0,
            "prompt": resp.usage.prompt_tokens if resp.usage else 0,
            "completion": resp.usage.completion_tokens if resp.usage else 0,
        },
    }
