"""芳乃微信通道：把 AstrBot 收到的微信消息转给 Ai_chat 的工作流，再把回复切段发回去。

AstrBot 在这里**只当管道，不做任何思考**：

    手机微信 → weixin_oc 适配器 → EventBus → 本插件的 handler
             → POST {后端}/chat/stream（SSE）
             → 累积 message 帧 → 切段 → N × event.send()

⚠️ 第一号地雷：event.should_call_llm(True)
    这个方法的参数名是反的。内核 process_stage 的判据是 `not event.call_llm` 才去跑
    AstrBot **自带的** LLM，而这个方法存的就是 `self.call_llm = call_llm`——所以
    **True 才是「闭嘴」**，False 是个空操作。

    参考插件 amiya_wechat_bind 里写的 should_call_llm(False) 完全没生效，它之所以看着
    正常，是因为它在调用前先 `await event.send(…)` 发了一句「正在处理」，而 send() 会把
    `_has_send_oper` 置位、那道附带保险才拦住了 LLM——跟它以为的那行代码毫无关系。

    本插件是「长任务全程静默、结束时才发」，整段执行期间 `_has_send_oper` 恒为 False，
    那道附带保险永远不会触发。所以**每一轮都必须在 handler 第一行无条件调用
    should_call_llm(True)**，否则芳乃作答的同时 AstrBot 的 deepseek 也会答一遍。

⚠️ 第二号地雷：多气泡必须插件自己切
    内核的 segmented_reply 看着是开着的，但它的 only_llm_result=true 只切 AstrBot 自己
    LLM 的产出（判据是 result.is_model_result()），插件 send 的内容不在范围内；而且还有
    150 字的门槛。所以那条路对本插件完全无效——切分见 split_reply。
"""

from __future__ import annotations

import asyncio
import json
import re
from urllib.parse import quote

import httpx

from astrbot.api import logger
from astrbot.api.all import AstrMessageEvent, MessageChain, Plain, Star
from astrbot.api.event import filter as event_filter
from astrbot.api.event.filter import EventMessageType

# 配置缺省值。AstrBot 只在插件有 _conf_schema.json 且用户保存过时才把 config 传进来
# （见 star_manager：`if plugin_config and metadata.star_cls_type`），所以每一项都必须
# 能靠这里的缺省值跑起来——配置读不到不该让插件不可用。
DEFAULTS: dict = {
    "backend_base_url": "http://127.0.0.1:8000",
    # 微信专用会话，固定一条。不跟网页共用是有意的：共用就没法按渠道分出不同的提示词与
    # 输出格式（见 Ai_chat 的 workflow.WECHAT_ANSWER_NOTE）。想回忆别的会话，
    # 芳乃有 list_conversations / recall_recent / recall_gist 三个工具。
    "session_id": "wechat",
    "session_title": "微信",
    "admin_only": True,
    "max_seg_chars": 300,
    "max_segs": 10,
    # 长任务就等，什么都不发，所以超时放宽到 10 分钟。
    "sse_timeout": 600,
}

# 句末标点。切分时用「零宽断言」切，标点因此留在前一句的尾巴上，不会跑到下一段开头。
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?…；;])")


def split_reply(text: str, max_chars: int, max_segs: int) -> list[str]:
    """把一段回复切成多条微信气泡（内容不丢，只挪切点）。

    从粗到细四层，最后一层保证一定收敛：
      1. 按空行切块——模型被要求用空行分段，这是最贴合它意图的切点；
      2. 单块超长 → 按句末标点二次切；
      3. 仍超长（整段没有标点的长英文 / URL）→ 按 max_chars 硬切；
      4. 段数超上限 → 尾部**合并**进最后一段（不是截断：宁可最后一条长一点，
         也不能把内容吃掉）。
    """
    text = (text or "").strip()
    if not text:
        return []
    max_chars = max(1, int(max_chars))
    max_segs = max(1, int(max_segs))

    segments: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if block:
            segments.extend(_split_block(block, max_chars))

    if len(segments) > max_segs:
        head = segments[: max_segs - 1]
        head.append("\n\n".join(segments[max_segs - 1 :]))
        return head
    return segments


def _split_block(block: str, max_chars: int) -> list[str]:
    """切一个超长块：先按句末标点，仍超长的单句再硬切。"""
    if len(block) <= max_chars:
        return [block]

    out: list[str] = []
    cur = ""
    for piece in _SENTENCE_SPLIT.split(block):
        if not piece:
            continue
        if cur and len(cur) + len(piece) > max_chars:
            out.append(cur)
            cur = piece
        else:
            cur += piece
        # 单句本身就超过上限（没有标点的长串）：硬切，保证这一层一定收敛
        while len(cur) > max_chars:
            out.append(cur[:max_chars])
            cur = cur[max_chars:]
    if cur.strip():
        out.append(cur)
    return out


def _payload(data_lines: list[str]) -> dict:
    """把一帧的 data 行拼回 dict；解析不了就返回空 dict 而不是抛。"""
    raw = "\n".join(data_lines).strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("芳乃微信：SSE data 不是合法 JSON，已跳过：%s", raw[:200])
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def _iter_sse(response):
    """把 SSE 响应流解析成 (事件名, payload) 序列。

    帧格式与心跳见 Ai_chat 的 backend/sse.py：`event: …\\ndata: …\\n\\n`，
    心跳是 `: hb` 注释帧（以冒号开头，跳过）。
    """
    event_name: str | None = None
    data_lines: list[str] = []
    async for raw_line in response.aiter_lines():
        line = raw_line.rstrip("\r")
        if not line:
            # 空行 = 一帧结束
            if event_name is not None or data_lines:
                yield event_name or "message", _payload(data_lines)
            event_name, data_lines = None, []
            continue
        if line.startswith(":"):
            continue  # 心跳注释帧
        if line.startswith("event:"):
            event_name = line[len("event:"):].strip()
        elif line.startswith("data:"):
            chunk = line[len("data:"):]
            data_lines.append(chunk[1:] if chunk.startswith(" ") else chunk)
    # 流恰好在没有收尾空行时断开：把攒着的半帧也交出去，别静默丢
    if event_name is not None or data_lines:
        yield event_name or "message", _payload(data_lines)


class FangnaiWechatPlugin(Star):
    """把微信消息转给 Ai_chat 的芳乃，再把回复切成短气泡发回。"""

    def __init__(self, context, config: dict | None = None):
        super().__init__(context)
        # Star.__init__ 只存 context、把 config 丢掉了，所以必须自己收下（这是 AstrBot
        # 插件的惯例写法：它对 config 的态度就是「框架给，插件自己存」）。
        self.config = config or {}

        self.base_url = str(self._cfg("backend_base_url")).rstrip("/")
        self.session_id = str(self._cfg("session_id")).strip() or "wechat"
        self.session_title = str(self._cfg("session_title")).strip() or "微信"
        self.admin_only = self._cfg_bool("admin_only")
        self.max_seg_chars = self._cfg_int("max_seg_chars")
        self.max_segs = self._cfg_int("max_segs")
        self.sse_timeout = self._cfg_int("sse_timeout")

        # 会话命名只需成功一次（幂等 + 失败可重试），进程内记住结果。
        self._named = False
        self._name_lock = asyncio.Lock()

        logger.info(
            "芳乃微信通道已加载：backend=%s session=%s 管理员限定=%s",
            self.base_url,
            self.session_id,
            self.admin_only,
        )

    # ── 配置读取 ────────────────────────────────────────────────────
    def _cfg(self, key: str):
        value = self.config.get(key, DEFAULTS[key])
        return DEFAULTS[key] if value is None else value

    def _cfg_int(self, key: str) -> int:
        try:
            return int(self._cfg(key))
        except (TypeError, ValueError):
            logger.warning("芳乃微信：配置 %s 不是整数，改用缺省 %s", key, DEFAULTS[key])
            return int(DEFAULTS[key])

    def _cfg_bool(self, key: str) -> bool:
        value = self._cfg(key)
        if isinstance(value, bool):
            return value
        # 配置经 JSON 往返后可能变成字符串
        return str(value).strip().lower() in ("1", "true", "yes", "on")

    # ── 主流程 ──────────────────────────────────────────────────────
    @event_filter.event_message_type(EventMessageType.ALL)
    async def on_message(self, event: AstrMessageEvent):
        # ⚠️ 第一号地雷，见模块 docstring：True 才是「屏蔽 AstrBot 自带的 LLM」。
        # 必须在任何 await 之前、无条件调用——包括下面每一个提前 return 的分支。
        event.should_call_llm(True)

        text = (event.message_str or "").strip()
        if not text:
            return

        if self.admin_only and not event.is_admin():
            # 静默丢弃。LLM 已被上面那行屏蔽，所以不会有人替我们作答。
            logger.info("芳乃微信：非管理员消息，已忽略 sender=%s", event.get_sender_id())
            return

        try:
            await event.send_typing()
        except Exception:
            logger.debug("芳乃微信：发送「正在输入」失败", exc_info=True)

        try:
            reply = await self._ask_backend(text, event)
        except httpx.HTTPError as exc:
            logger.warning("芳乃微信：后端请求失败 %s", exc)
            reply = "（我这边连不上后端，等一下再跟我说）"
        except Exception:
            logger.exception("芳乃微信：处理消息时出错")
            reply = "（我这边出了点问题，等一下再试试）"
        finally:
            try:
                await event.stop_typing()
            except Exception:
                logger.debug("芳乃微信：结束「正在输入」失败", exc_info=True)

        if not reply.strip():
            # 空回复也必须发点什么：本插件全程不发的话，_has_send_oper 会一直是 False——
            # 那正是「另一个 LLM 可能被放行」的边界条件，不给它留这个口子。
            reply = "……（我没想出要说什么）"

        for segment in split_reply(reply, self.max_seg_chars, self.max_segs):
            await event.send(MessageChain([Plain(segment)]))

    async def _ask_backend(self, text: str, event: AstrMessageEvent) -> str:
        """跑一轮后端工作流，返回要发给用户的文本。"""
        await self._ensure_session_named()

        chunks: list[str] = []
        need_web_confirm = False
        errors: list[str] = []

        # 长任务就等，所以超时给得很宽；连接超时单独收紧，免得后端没起来时干等十分钟。
        timeout = httpx.Timeout(self.sse_timeout, connect=15.0)
        payload = {
            "message": text,
            "session_id": self.session_id,
            "channel": "wechat",
        }

        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", f"{self.base_url}/chat/stream", json=payload
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace").strip()
                    logger.error(
                        "芳乃微信：后端返回 %s：%s", resp.status_code, body[:300]
                    )
                    return "（后端拒绝了我的请求，状态码 %s）" % resp.status_code

                async for name, data in _iter_sse(resp):
                    # 子 agent 的事件带 sub_ 前缀（见 sse.py），天然不会落进 chunks——
                    # 那是 task 的返回值，不是本轮答案。
                    if name == "message":
                        chunks.append(str(data.get("text") or ""))
                    elif name == "approval_required":
                        # v1 不做「回同意/拒绝」的回环：这一轮会停在后端等网页端确认。
                        # 记下来给一句提示，别让它静默悬着。
                        need_web_confirm = True
                        logger.info(
                            "芳乃微信：本轮停在人工审批 file=%s", data.get("file_path")
                        )
                    elif name == "error":
                        errors.append(str(data.get("message") or "未知错误"))
                    elif name == "done" and data.get("awaiting_approval"):
                        need_web_confirm = True

        reply = "".join(chunks).strip()
        if need_web_confirm:
            notice = (
                "⚠️ 我这边有个操作需要你确认（微信上确认不了），"
                "麻烦你到网页端打开「%s」这条会话跟我说一声。" % self.session_title
            )
            reply = "%s\n\n%s" % (reply, notice) if reply else notice
        elif not reply and errors:
            logger.warning("芳乃微信：本轮以错误收尾：%s", errors)
            reply = "（这一轮出错了：%s）" % errors[0][:200]
        return reply

    async def _ensure_session_named(self) -> None:
        """给微信专用会话报个名——**只在这条会话还没有名字时**写一次。

        会话名存在 conversation_session 表里，rename_session 按 id upsert，所以微信这条
        会话即使还没有任何历史也能先把名字写上；之后第一轮对话落库，GET /sessions 就会用它。
        带 only_if_unnamed：会话已经有名字（用户手动改过，或首轮落库时先定了一行）就原样保留——
        否则 AstrBot 每次重启都会把用户改的名字覆盖回「微信」，那正是「改过的名字又变了」的
        来源之一。失败只记日志——命名失败不该让对话失败。
        """
        if self._named:
            return
        async with self._name_lock:
            if self._named:
                return
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.patch(
                        "%s/sessions/%s"
                        % (self.base_url, quote(self.session_id, safe="")),
                        json={"title": self.session_title, "only_if_unnamed": True},
                    )
                resp.raise_for_status()
                # "kept"（会话已有名字）同样是 200：不是失败，标记已处理、不必重试。
                # 老后端没有这个字段时按「写进去了」理解即可，行为退回改动前那样。
                kept = False
                try:
                    kept = not resp.json().get("renamed", True)
                except Exception:
                    pass
                self._named = True
                if kept:
                    logger.info("芳乃微信：会话 %s 已有名字，保留不动", self.session_id)
                else:
                    logger.info(
                        "芳乃微信：会话 %s 已命名为「%s」",
                        self.session_id,
                        self.session_title,
                    )
            except Exception:
                logger.warning("芳乃微信：会话命名失败（不影响对话，下轮会重试）", exc_info=True)
