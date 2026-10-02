"""让 langchain-openai 的 ChatOpenAI 能读到 / 写回 DeepSeek 的 reasoning_content。

背景：deepseek-v4-flash 是原生深度思考模型，一次响应先出推理（reasoning_content）
再出正文（content）或工具调用（tool_calls，此时 content 为空）。但 langchain-openai
适配器有几个缺口：
  1. 读取（流式）：_convert_delta_to_message_chunk 只认 content/tool_calls/function_call，
     推理增量被整块丢弃（usage 却计入 reasoning token）→ 前端面板与入库拿不到 CoT。
  2. 读取（非流式）：_convert_dict_to_message 同样不解析 reasoning_content，/chat 的
     ainvoke 路径拿不到推理。
  3. 写出：_convert_message_to_dict 对 assistant 消息只透传少数 additional_kwargs 键，
     挂上的推理不会随请求回传 → 无法延续“思考 + 多轮工具”的同一条思考链。

这里对 langchain_openai.chat_models.base 的这些模块级函数做等幂 monkeypatch：
  - 读：把流式增量 / 非流式整段的 reasoning_content 放进消息 additional_kwargs
        （业务节点自行累加/取用）；
  - 写：当业务显式在 assistant 消息 additional_kwargs 挂了 reasoning_content 时，
        原样写回请求体顶层 reasoning_content 字段。
必须在本进程首次发起模型请求前调用一次（由 backend.workflow 导入时调用）。
"""

import langchain_openai.chat_models.base as _lc_base
from langchain_core.messages import AIMessage

_APPLIED = False

_orig_convert_dict = _lc_base._convert_dict_to_message
_orig_convert_delta = _lc_base._convert_delta_to_message_chunk
_orig_convert_message = _lc_base._convert_message_to_dict


def _patched_convert_dict_to_message(_dict):
    """原 converter + 把非流式响应的 reasoning_content 透传到 additional_kwargs。"""
    msg = _orig_convert_dict(_dict)
    rc = _dict.get("reasoning_content")
    if rc and isinstance(msg, AIMessage):
        msg = msg.model_copy(
            update={
                "additional_kwargs": {
                    **(msg.additional_kwargs or {}),
                    "reasoning_content": rc,
                }
            }
        )
    return msg


def _patched_convert_delta(_dict, default_class):
    """原 converter + 透传本块推理增量（不累加，合并交给业务节点）。"""
    msg = _orig_convert_delta(_dict, default_class)
    rc = _dict.get("reasoning_content")
    if rc and isinstance(msg, AIMessage):
        msg = msg.model_copy(
            update={
                "additional_kwargs": {
                    **(msg.additional_kwargs or {}),
                    "reasoning_content": rc,
                }
            }
        )
    return msg


def _patched_convert_message_to_dict(message, api="chat/completions"):
    """原 serializer + 仅对 assistant 回写显式挂载的 reasoning_content。"""
    out = _orig_convert_message(message, api)
    if isinstance(message, AIMessage):
        rc = (message.additional_kwargs or {}).get("reasoning_content")
        if rc and "reasoning_content" not in out:
            out["reasoning_content"] = rc
    return out


def apply_patches() -> None:
    """幂等安装 patch（流式/非流式读取 + 写出）。进程内只生效一次。"""
    global _APPLIED
    if _APPLIED:
        return
    _lc_base._convert_dict_to_message = _patched_convert_dict_to_message
    _lc_base._convert_delta_to_message_chunk = _patched_convert_delta
    _lc_base._convert_message_to_dict = _patched_convert_message_to_dict
    _APPLIED = True
