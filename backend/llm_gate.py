"""进程级 LLM 并发闸。

为什么需要它：
    网页、QQ 桥接、心跳执行层、上下文压缩，走的是**同一个 API key**。真正卡人的不是
    本机 CPU，而是服务端的并发 / RPM 限制。早先各会话各发各的，一起涌上来就会被判限流，
    报错还会直接落在用户的句子里。

怎么用：
    包一层 async with，锁只在 await（也就是真正等网络）的那段时间里held：

        from backend.llm_gate import llm_slot

        async with llm_slot("think"):
            resp = await model.ainvoke(messages)

    流式也一样，**整个 for 循环**放进 with 里——请求没结束锁就不该放：

        async with llm_slot("think-stream"):
            async for chunk in model.astream(messages):
                ...

注意：
    - 信号量是**模块级单例**，所以主图 / 子图 / 心跳 / 压缩共用同一个额度。新增调用点
      一定要走这里，否则闸就形同虚设。
    - LLM_MAX_CONCURRENCY <= 0 时直接放行（_semaphore 为 None），用于应急排查
      「是不是闸卡住了」——不加锁就能立刻分辨。
    - 排队等待没有单独的硬超时：调用方自己的 timeout（REQUEST_TIMEOUT /
      HEARTBEAT_EXEC_TIMEOUT_SEC / asyncio.timeout(COMPRESSION_LOCK_TIMEOUT)）才是
      真正的兜底。这里再套一层会让正常的长回复被误杀。
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from backend.config import LLM_MAX_CONCURRENCY

logger = logging.getLogger(__name__)

# 模块级单例。<=0 表示不限制（见上面的「注意」）。
_semaphore: "asyncio.Semaphore | None" = (
    asyncio.Semaphore(LLM_MAX_CONCURRENCY) if LLM_MAX_CONCURRENCY > 0 else None
)

# 排队计数，只用于日志——能一眼看出「慢」是模型慢还是在等闸。
_waiting = 0


@asynccontextmanager
async def llm_slot(label: str = ""):
    """占用一个 LLM 并发额度，退出 with 时归还。

    param: label - 调用点标识（think / think-stream / compress / heartbeat / viking），
                   只进日志，不进业务逻辑
    """
    global _waiting

    if _semaphore is None:
        yield
        return

    name = label or "?"

    # 先记排队再等：卡住时日志里能看到是谁在等，而不是只看到「没有请求在进行」。
    _waiting += 1
    logger.debug("[llm-gate] %s 开始排队（排队数 %d / 上限 %d）",
                 name, _waiting, LLM_MAX_CONCURRENCY)
    acquired = False
    try:
        async with _semaphore:
            acquired = True
            _waiting -= 1          # 排队结束，进入「持有中」
            logger.debug("[llm-gate] %s 拿到额度", name)
            yield
    finally:
        # 兜住「等锁期间被取消 / 被中断」：正常路径上面已经减过了，这条只管没拿到锁就退出的，
        # 否则 _waiting 会虚高，日志越看越像大家都在排队，实际根本没人排。
        if not acquired:
            _waiting -= 1
        logger.debug("[llm-gate] %s 结束（剩余排队 %d）", name, _waiting)
