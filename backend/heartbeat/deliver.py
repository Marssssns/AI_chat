"""投递层：把「想说的话」变成「真正发出去的话」。

拆成两个半场，中间隔着一次主图调用：

  入队（执行层调 heartbeat_notify）→ outbox 一行 pending，text 为空
  worker（这里）→ 取 pending、置 claimed、调主图生成文案、回填 text、置 ready
  QQ 插件 → 拉 ready、send_message、ack 成 sent

为什么中间要绕一次主图：执行层知道“该说什么事实”，但不知道“用芳乃的语气怎么说”。
让执行层直接写台词会得到系统通知腔（“提醒您：任务即将到期”）。所以执行层只写 intent，
文案交给带人格和历史的主图现生成——顺带那一轮会走 store_context，于是这条消息
自然出现在 QQ 会话里，主人翻聊天记录能看见上下文。
"""

import asyncio
import logging

from backend.heartbeat import config as hb_config
from backend.heartbeat import store

logger = logging.getLogger(__name__)

_workflow = None
_checkpointer = None
_deliver_lock = asyncio.Lock()
_stopping = False

TASK_NAME = "heartbeat-deliver"


def bind(workflow, checkpointer) -> None:
    """由 scheduler 在启动时注入主图与 checkpointer。"""
    global _workflow, _checkpointer
    _workflow = workflow
    _checkpointer = checkpointer


async def _purge_thread(session_id: str) -> None:
    """清掉本轮残留的 checkpoint。

    和 main._purge_thread 同一个道理：不传 checkpointer 时 delete_file 的 interrupt()
    会直接报错，传了又会把未决状态永久留在内存里。这里无条件清，且吞掉异常——
    清不掉的后果只是内存多占一点，不该让投递因此失败。
    """
    saver = _checkpointer
    if saver is None:
        return
    try:
        await saver.adelete_thread(session_id)
    except Exception:
        logger.warning("[heartbeat] 清理 thread 失败 session=%s", session_id, exc_info=True)


async def generate(intent: str, session_id: str) -> tuple[str | None, str]:
    """调一次主图，让它用芳乃的口吻把这件事说出来。

    返回 (文案, 失败原因)。文案为 None 表示这轮没拿到（被占用 / 中断 / 超时）。
    """
    if _workflow is None:
        return None, "主图未就绪"

    # 主人在 QQ 里正说着话，别插队——他那一轮跑完下一轮再说，消息不会丢。
    from backend.main import _RUNNING

    if session_id in _RUNNING:
        return None, "QQ 会话正在进行中"

    from backend.workflow import CHANNEL_HEARTBEAT

    try:
        result = await asyncio.wait_for(
            _workflow.ainvoke(
                {"user_message": intent, "session_id": session_id},
                config={
                    "configurable": {
                        "thread_id": session_id,
                        "channel": CHANNEL_HEARTBEAT,
                    }
                },
            ),
            timeout=hb_config.HEARTBEAT_DELIVER_TIMEOUT_SEC,
        )
    except asyncio.TimeoutError:
        logger.warning("[heartbeat] 生成超时 %ss，放弃本轮", hb_config.HEARTBEAT_DELIVER_TIMEOUT_SEC)
        return None, "生成超时"
    except Exception as exc:
        logger.exception("[heartbeat] 生成失败")
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        await _purge_thread(session_id)

    if result.get("__interrupt__"):
        # 主图这轮撞上了要人工确认的工具（正常路径上心跳工具表里没有 delete_file，
        # 但主图是全量工具表，模型理论上仍可能调它）
        return None, "命中人工确认中断"

    text = (result.get("ai_response") or "").strip()
    if text:
        logger.info("[heartbeat] 主图生成文案（%d 字）：%s", len(text), text[:120].replace("\n", " "))
    return (text or None), ("空文案" if not text else "")


async def run_once() -> bool:
    """一轮投递。返回 False 表示这一轮什么都没做（方便测试断言）。"""
    if _stopping:
        return False

    async with _deliver_lock:
        # 免打扰：不生成、不发、也不丢——留在 pending，天亮自然被取走
        if hb_config.in_quiet_hours():
            return False

        row = await asyncio.to_thread(store.claim_next_pending)
        if row is None:
            return False

        out_id = row["id"]
        intent = row["intent"]
        session_id = row.get("session_id") or hb_config.HEARTBEAT_WECHAT_SESSION_ID

        # 固定文本任务（scheduler 的 message）原样发送，不经过主图
        if row.get("text"):
            await asyncio.to_thread(store.mark_ready, out_id, row["text"])
            logger.info("[heartbeat] outbox %s 固定文本已就绪（%d 字）", out_id, len(row["text"]))
            return True

        text, reason = await generate(intent, session_id)

        if text:
            await asyncio.to_thread(store.mark_ready, out_id, text)
            logger.info("[heartbeat] outbox %s 已就绪（%d 字）", out_id, len(text))
            return True

        await asyncio.to_thread(store.mark_terminal, out_id, "failed", reason)
        logger.warning("[heartbeat] outbox %s 生成失败：%s", out_id, reason)
        return True


async def loop() -> None:
    """常驻的投递循环。调度器启动时拉起，停服时 cancel。"""
    global _stopping
    _stopping = False
    logger.info("[heartbeat] 投递 worker 启动，间隔 %ss", hb_config.HEARTBEAT_DELIVER_INTERVAL_SEC)
    while not _stopping:
        try:
            await asyncio.sleep(hb_config.HEARTBEAT_DELIVER_INTERVAL_SEC)
        except asyncio.CancelledError:
            break
        if _stopping:
            break
        try:
            await run_once()
        except asyncio.CancelledError:
            break
        except Exception:
            # 单轮失败不能让循环退出，否则一次数据库抖动就永久停摆
            logger.exception("[heartbeat] 投递 worker 本轮异常")
    logger.info("[heartbeat] 投递 worker 退出")


def stop() -> None:
    global _stopping
    _stopping = True
