"""
调度器：心跳的主循环。跑在 uvicorn 那一个事件循环上。

为什么不是线程、不是独立进程：执行层要碰已经连好的对象——MCP 的 stdio
会话、MySQL 连接池、Chroma、编译好的 LangGraph。这些全绑在启动时的那个 loop 上，
扔进新线程再 `asyncio.run()` 会在第一次碰到它们时报 `got Future attached to a
different loop`，而且是半夜才炸。所以就在主 loop 里跑，靠 `asyncio.Task` 做并发。

任务库是 scheduler.md（见 tasks.py）。每轮读启用的任务，到点的串行执行，
执行完睡固定周期再读下一轮。
"""

import asyncio
import logging
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler

from backend.heartbeat import config as hb_config
from backend.heartbeat import deliver, store
from backend.heartbeat.tasks import (
    format_scheduled_time,
    normalize_task,
    next_run_from,
    task_store,
)

logger = logging.getLogger(__name__)

# 定义调度器状态：空闲
PHASE_IDLE = "idle"
# 定义调度器状态：运行中
PHASE_RUNNING = "running"

# 宽限期：过期不超过 10 分钟照常执行
DUE_GRACE_SEC = 10 * 60


def setup_file_logging() -> None:
    """
    param: 无
    做什么的: 给 backend.heartbeat.* 挂一个滚动文件 handler，日志同时写 logs/heartbeat.log。
    大致流程与解释:
        1. 检查是否已经挂载了 RotatingFileHandler，防止重复添加
        2. 确保日志目录存在
        3. 创建滚动文件处理器，设置最大字节数和备份数量，编码为 utf-8
        4. 设置日志格式并绑定到指定的 logger 上
    为什么要这么做:
        心跳跑在后台，没人盯着终端。只写 stderr 的话，一次 traceback 随日志刷过去就没了；
        数据库里那几列只记结果，记不了原因。
    return: 无
    """
    # 获取 heartbeat 包的 logger
    pkg_logger = logging.getLogger("backend.heartbeat")
    # 如果已经存在 RotatingFileHandler，说明已经初始化过了，直接返回
    if any(isinstance(h, RotatingFileHandler) for h in pkg_logger.handlers):
        return
    try:
        # 获取日志目录
        log_dir = hb_config.HEARTBEAT_LOG_DIR
        # 确保日志目录存在
        log_dir.mkdir(parents=True, exist_ok=True)
        # 创建滚动文件处理器
        handler = RotatingFileHandler(
            log_dir / "heartbeat.log",
            maxBytes=hb_config.HEARTBEAT_LOG_MAX_BYTES,
            backupCount=hb_config.HEARTBEAT_LOG_BACKUPS,
            encoding="utf-8",
        )
        # RotatingFileHandler 返回: RotatingFileHandler 实例
    except Exception:
        # 如果初始化失败，记录警告并返回
        logger.warning("[heartbeat] 文件日志初始化失败，之后只看得到控制台输出", exc_info=True)
        return
    # 设置日志格式
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    # 设置日志级别为 INFO
    handler.setLevel(logging.INFO)
    # 将 handler 加入 logger
    pkg_logger.addHandler(handler)
    # 如果 logger 的级别未设置或高于 INFO，则设置为 INFO
    if pkg_logger.level == logging.NOTSET or pkg_logger.level > logging.INFO:
        pkg_logger.setLevel(logging.INFO)


# 初始化文件日志
setup_file_logging()
# setup_file_logging 返回: None


class HeartbeatScheduler:
    def __init__(self) -> None:
        """
        param: 无
        做什么的: 初始化调度器实例，设置各项状态、事件和内部变量
        大致流程与解释: 初始化任务句柄、运行标志、阶段状态、唤醒事件、间隔、时间戳以及防并发集合
        return: 无
        """
        # 主循环任务句柄
        self._task: asyncio.Task | None = None
        # 投递循环任务句柄
        self._deliver_task: asyncio.Task | None = None
        # 调度器是否在运行
        self._running = False
        # 当前运行阶段（idle / running）
        self._phase = PHASE_IDLE
        # 唤醒事件，用于中断休眠
        self._wakeup = asyncio.Event()
        # 轮询间隔（秒）
        self._interval = hb_config.HEARTBEAT_INTERVAL_SEC
        # 上次运行时间
        self._last_run_at: datetime | None = None
        # 上次决策结果
        self._last_decision: str | None = None
        # 上次错误信息
        self._last_error: str | None = None
        # 执行回调函数
        self._execute_fn = None
        # 记录被阻塞时的起始时间
        self._blocked_from: datetime | None = None
        # 正在执行的任务 ID 集合
        self._claimed: set[str] = set()
        # 任务存储实例
        self.task_store = task_store

    # ── 对外 ────────────────────────────────────────────────────

    def status(self) -> dict:
        """
        param: 无
        做什么的: 返回调度器当前的状态字典，供外部监控
        大致流程与解释: 收集所有状态字段并格式化返回
        return: dict，包含运行状态、当前阶段、上次运行时间等
        """
        return {
            "enabled": hb_config.HEARTBEAT_ENABLED,
            "running": self._running,
            "phase": self._phase,
            "interval_sec": self._interval,
            "quiet_hours": hb_config.HEARTBEAT_QUIET_HOURS or None,
            "in_quiet_hours": hb_config.in_quiet_hours(),
            "last_run_at": self._last_run_at.isoformat() if self._last_run_at else None,
            "last_decision": self._last_decision,
            "last_error": self._last_error,
        }

    def trigger_now(self, reason: str = "manual") -> None:
        """
        param: reason - 触发唤醒的原因描述
        做什么的: 叫醒调度器。正在睡就立刻醒，正在跑就排队等下轮
        大致流程与解释: 设置唤醒事件，唤醒休眠中的循环
        return: 无
        """
        # 记录唤醒日志
        logger.info("[heartbeat] 收到唤醒信号：%s", reason)
        # 设置事件，唤醒休眠
        self._wakeup.set()

    # ── 生命周期 ────────────────────────────────────────────────

    def start(self, workflow, checkpointer, execute_fn) -> None:
        """
        param: workflow - 工作流对象
        param: checkpointer - 状态检查点对象
        param: execute_fn - 执行 AI 任务的回调函数
        做什么的: 启动调度器和投递循环的后台任务
        大致流程与解释:
            1. 检查是否启用，未启用直接返回
            2. 检查是否已在运行，已在运行则忽略
            3. 绑定工作流和检查点
            4. 创建并启动主循环和投递循环的 asyncio.Task
        return: 无
        """
        # 如果未启用，记录日志并返回
        if not hb_config.HEARTBEAT_ENABLED:
            logger.info("[heartbeat] 未启用（HEARTBEAT_ENABLED=0）")
            return
        # 如果已经在运行，警告并返回
        if self._task is not None:
            logger.warning("[heartbeat] 已在运行，忽略重复启动")
            return

        # 保存执行回调
        self._execute_fn = execute_fn
        # 绑定投递模块的依赖
        deliver.bind(workflow, checkpointer)
        # 标记为运行中
        self._running = True
        # 创建主循环任务
        self._task = asyncio.create_task(self._loop(), name="heartbeat-scheduler")
        # 创建投递循环任务
        self._deliver_task = asyncio.create_task(deliver.loop(), name=deliver.TASK_NAME)
        # 记录启动日志
        logger.info(
            "[heartbeat] 调度器启动：间隔 %ss，免打扰 %s",
            self._interval,
            hb_config.HEARTBEAT_QUIET_HOURS or "关",
        )

    async def stop(self) -> None:
        """
        param: 无
        做什么的: 停止调度器及其后台任务，优雅退出
        大致流程与解释:
            1. 取消运行标志并设置唤醒事件以中断休眠
            2. 停止投递循环
            3. 取消所有任务并等待它们退出（带超时）
            4. 清理任务句柄
        return: 无
        """
        # 如果任务不存在，直接返回
        if self._task is None:
            return
        # 记录停止日志
        logger.info("[heartbeat] 正在停止…")
        # 标记为不运行
        self._running = False
        # 唤醒休眠，让循环尽早退出
        self._wakeup.set()
        # 停止投递循环
        deliver.stop()

        # 收集需要取消的任务
        tasks = [t for t in (self._task, self._deliver_task) if t is not None]
        # 遍历取消所有任务
        for task in tasks:
            task.cancel()
        # 等待所有任务完成退出
        for task in tasks:
            try:
                # 等待任务结束，最多等 10 秒
                await asyncio.wait_for(task, timeout=10)
                # asyncio.wait_for 返回: 任务结果（此处忽略）
            except (asyncio.CancelledError, asyncio.TimeoutError):
                # 捕获取消和超时异常
                pass
            except Exception:
                # 捕获其他异常并记录
                logger.exception("[heartbeat] 停止时任务异常")

        # 清理任务句柄
        self._task = None
        self._deliver_task = None
        # 记录已停止日志
        logger.info("[heartbeat] 已停止")

    # ── 主循环 ──────────────────────────────────────────────────

    async def _sleep(self, timeout: float, *, interruptible: bool = True) -> bool:
        """
        param: timeout - 休眠时长（秒）
        param: interruptible - 是否允许被唤醒事件打断
        做什么的: 休眠指定时间，或直到被 trigger_now 唤醒
        大致流程与解释:
            1. 使用 asyncio.wait_for 等待唤醒事件，设置超时时间
            2. 如果超时，捕获异常返回 False
            3. 最终清空唤醒事件，准备下一次等待
        return: bool，True 表示被外部唤醒，False 表示正常超时
        """
        try:
            # 等待唤醒事件或超时
            await asyncio.wait_for(self._wakeup.wait(), timeout=timeout)
            # 如果是被唤醒的，返回 interruptible 标志
            return interruptible
        except asyncio.TimeoutError:
            # 超时则返回 False
            return False
        finally:
            # 无论如何，清空事件
            self._wakeup.clear()

    async def _loop(self) -> None:
        """
        param: 无
        做什么的: 调度器的主循环，不断执行任务并等待下一轮
        大致流程与解释:
            1. 当调度器在运行时，持续循环
            2. 调用 _run_once 执行一轮任务
            3. 捕获取消异常并向上抛出
            4. 捕获其他异常，防止循环终止
            5. 睡眠一段时间，或等待被唤醒
        return: 无
        """
        # 当调度器处于运行状态时循环
        while self._running:
            try:
                # 执行一轮调度
                await self._run_once()
                # _run_once 返回: None
            except asyncio.CancelledError:
                # 捕获取消异常，必须抛出以正常退出
                raise
            except Exception:
                # 一轮塌了不能让调度器退出——否则一次数据库抖动就永久停摆
                self._last_error = "调度循环异常"
                # 记录异常日志并继续下一轮
                logger.exception("[heartbeat] 本轮异常，继续下一轮")

            # 将阶段设为空闲
            self._phase = PHASE_IDLE
            # 如果不满足运行条件，退出循环
            if not self._running:
                break

            # 跑完再等下一轮；期间 trigger_now() 可以提前叫醒
            woken = await self._sleep(self._interval)
            # _sleep 返回: bool，是否被唤醒
            if not self._running:
                break
            if woken:
                # 记录被唤醒日志
                logger.info("[heartbeat] 被外部叫醒，提前执行下一轮")

    async def _run_once(self) -> None:
        """
        param: 无
        做什么的: 执行一轮任务检查，读取任务、判断到期、执行并更新状态
        大致流程与解释:
            1. 打开运行记录（run）
            2. 读取所有启用的任务
            3. 遍历任务，判断是否到期，抢占并执行
            4. 根据执行结果更新任务状态（排定下次或删除）
            5. 关闭运行记录，汇总本轮结果
        return: 无
        """
        # 记录本轮开始时间
        started = time.monotonic()
        # 更新上次运行时间
        self._last_run_at = datetime.now()

        # 异步打开运行记录
        run_id = await asyncio.to_thread(store.open_run)
        # store.open_run 返回: int，运行记录 ID
        logger.info("")
        logger.info("[heartbeat] ══════ 第 %s 轮 ──────", run_id)
        # 更新阶段为运行中
        self._phase = PHASE_RUNNING

        # 获取当前时间
        now = datetime.now()
        # 获取上次阻塞的起始时间
        blocked_from = self._blocked_from
        # 清空当前阻塞状态
        self._blocked_from = None

        try:
            # 获取所有启用的任务
            raw_tasks = self.task_store.list_tasks(enabled_only=True)
            # task_store.list_tasks 返回: list[dict]，任务字典列表
        except Exception as exc:
            # 读取任务库失败，记录异常
            logger.exception("[heartbeat] 读取任务库失败")
            self._last_error = f"读取任务库异常：{exc}"
            # 异步关闭运行记录并标记为错误
            await asyncio.to_thread(
                store.close_run, run_id, phase="error", decision="error",
                error=str(exc), duration_ms=int((time.monotonic() - started) * 1000),
            )
            # store.close_run 返回: None
            return

        # 已执行的任务 ID 列表
        ran: list[str] = []
        # 执行结果摘要列表
        summaries: list[str] = []
        # 新入队的 outbox ID 列表
        outbox_ids: list[int] = []
        # 执行中出现的错误列表
        errors: list[str] = []

        # 遍历所有原始任务
        for observed_task in raw_tasks:
            # 获取任务 ID
            task_id = observed_task.get("id")
            try:
                # 规范化任务数据
                task = normalize_task(observed_task)
                # normalize_task 返回: dict，规范化后的任务

                # 判断是否到期
                if not self._is_task_due(task, observed_task, now, blocked_from):
                    # 未到期则跳过
                    continue

                # 尝试抢占任务锁
                if not self._claim_task(task_id):
                    # 已有人在执行，跳过
                    logger.info("[heartbeat] 任务 %s 已在执行，本轮跳过", task_id)
                    continue

                # 记录本轮第一个阻塞任务的开始时间：之后到期的任务算“被阻塞错过”
                if self._blocked_from is None:
                    self._blocked_from = datetime.now()

                try:
                    # 执行任务
                    ok, summary, ids = await self._execute_task(task, run_id)
                    # _execute_task 返回: tuple[bool, str, list[int]]，成功与否、摘要、outbox id 列表
                finally:
                    # 释放任务锁
                    self._release_task(task_id)

                # 如果执行失败
                if not ok:
                    # 记录失败日志
                    logger.warning("[heartbeat] 任务 %s 执行失败，下一轮重试：%s", task_id, summary)
                    # 记录错误信息
                    errors.append(f"{task_id}: {summary}")
                    continue

                # 记录成功信息
                ran.append(task_id)
                summaries.append(summary)
                outbox_ids.extend(ids)

                # 执行成功：按完成时刻算下一次；once 直接删除
                finished = datetime.now()
                schedule = task.get("schedule") or {}
                next_run = None
                # 如果不是一次性任务，计算下次运行时间
                if schedule.get("type") != "once":
                    next_run = next_run_from(schedule, finished)
                    # next_run_from 返回: datetime 或 None
                # 格式化上次运行时间
                last_run_at = format_scheduled_time(finished)
                # format_scheduled_time 返回: str

                if next_run:
                    # 异步更新任务的下次运行时间
                    await asyncio.to_thread(
                        self.task_store.finish_scheduled_run,
                        task_id,
                        observed_task,
                        {"next_run_at": format_scheduled_time(next_run)},
                        last_run_at=last_run_at,
                    )
                    # task_store.finish_scheduled_run 返回: bool
                    # 记录排期日志
                    logger.info("[heartbeat] 任务 %s 已排到 %s", task_id, format_scheduled_time(next_run))
                else:
                    # 一次性任务，执行完直接删除
                    await asyncio.to_thread(
                        self.task_store.finish_scheduled_run,
                        task_id,
                        observed_task,
                        None,
                        last_run_at=last_run_at,
                    )
                    # task_store.finish_scheduled_run 返回: bool
                    # 记录删除日志
                    logger.info("[heartbeat] 一次性任务 %s 已完成并删除", task_id)
            except asyncio.CancelledError:
                # 捕获取消异常，向上抛出
                raise
            except Exception as exc:
                # 捕获处理任务时的异常，记录错误
                logger.exception("[heartbeat] 处理任务 %s 异常", task_id)
                errors.append(f"{task_id}: {type(exc).__name__}: {exc}")

        # 更新阶段为空闲
        self._phase = PHASE_IDLE
        # 设置决策结果
        self._last_decision = "action" if ran else "idle"
        # 汇总错误信息
        error = "\n".join(errors) or None
        self._last_error = error
        try:
            # 异步关闭运行记录，写入最终状态
            await asyncio.to_thread(
                store.close_run,
                run_id,
                phase="error" if error else "done",
                decision=self._last_decision,
                intent="\n".join(ran) or None,
                detail="\n".join(summaries) or None,
                outbox_ids=outbox_ids or None,
                duration_ms=int((time.monotonic() - started) * 1000),
                error=error,
            )
            # store.close_run 返回: None
        except Exception:
            # 收尾写库失败，记录异常并返回
            logger.exception(
                "[heartbeat] 收尾写库失败 run_id=%s，该行会停留在 running 阶段", run_id
            )
            return
        # 记录本轮结束日志
        logger.info(
            "[heartbeat] 本轮结束：执行 %d 件，入队 %d 条，耗时 %.1fs",
            len(ran),
            len(outbox_ids),
            time.monotonic() - started,
        )

    # ── 到期判断 ────────────────────────────────────────────────

    def _is_task_due(self, task: dict, observed_task: dict, now: datetime, blocked_from) -> bool:
        """
        param: task - 规范化后的任务字典
        param: observed_task - 原始任务字典
        param: now - 当前时间
        param: blocked_from - 上次被阻塞的时间点
        做什么的: 判断任务在当前时刻是否应该执行
        大致流程与解释:
            1. 缺少下次运行时间：计算初始时间并写入，本轮不执行
            2. 时间未到：不执行
            3. 在 10 分钟宽限期内：执行
            4. 因被长任务阻塞而错过：执行
            5. 严重过期：跳过本次，重新排期（一次性任务删除）
        return: bool，True 表示需要执行，False 表示不需要
        """
        # 获取任务 ID
        task_id = task.get("id")
        # 获取下次运行时间
        next_at = task.get("next_run_at")

        # 1. 没有 next_run_at：算初始时间写回，本轮不执行
        if next_at is None:
            # 根据调度配置计算初始运行时间
            initial = next_run_from(task.get("schedule") or {}, now)
            # next_run_from 返回: datetime 或 None
            if initial is None:
                # 计算失败，记录错误
                logger.error("[heartbeat] 任务 %s 缺少 next_run_at 且算不出初始时间", task_id)
                return False
            # 异步将初始时间写回存储
            self.task_store.finish_scheduled_run(
                task_id,
                observed_task,
                {"next_run_at": format_scheduled_time(initial)},
                last_run_at=observed_task.get("last_run_at") or "",
            )
            # task_store.finish_scheduled_run 返回: bool
            # 记录写入日志
            logger.info(
                "[heartbeat] 任务 %s 缺少 next_run_at，已写入初始时间 %s",
                task_id,
                format_scheduled_time(initial),
            )
            return False

        # 2. 还没到时间
        if now < next_at:
            return False

        # 3a. 宽限期内
        if (now - next_at).total_seconds() <= DUE_GRACE_SEC:
            return True

        # 3b. 到点时被上一轮的长任务挡住了
        if blocked_from is not None and next_at >= blocked_from:
            return True

        # 3c. 严重过期：跳过本次，重排（once 删除）
        self._reschedule_stale(task, observed_task, now)
        # _reschedule_stale 返回: None
        return False

    def _reschedule_stale(self, task: dict, observed_task: dict, now: datetime) -> None:
        """
        param: task - 规范化后的任务字典
        param: observed_task - 原始任务字典
        param: now - 当前时间
        做什么的: 处理严重过期的任务，重新计算下次运行时间或删除一次性任务
        大致流程与解释:
            1. 如果是 once 任务，直接删除
            2. 如果计算得出下次运行时间，更新存储
            3. 否则记录错误，保持原样
        return: 无
        """
        # 获取任务 ID
        task_id = task.get("id")
        # 获取上次运行时间
        last_run_at = observed_task.get("last_run_at") or ""
        # 获取调度配置
        schedule = task.get("schedule") or {}

        # 如果是一次性任务
        if schedule.get("type") == "once":
            # 直接删除任务
            self.task_store.finish_scheduled_run(task_id, observed_task, None, last_run_at=last_run_at)
            # task_store.finish_scheduled_run 返回: bool
            # 记录删除日志
            logger.warning("[heartbeat] 一次性任务 %s 严重过期，已删除", task_id)
            return

        # 计算下次运行时间
        next_run = next_run_from(schedule, now)
        # next_run_from 返回: datetime 或 None
        if next_run is None:
            # 计算失败，记录错误并返回
            logger.error("[heartbeat] 任务 %s 严重过期且算不出下次时间，保持原样", task_id)
            return
        # 更新任务的下次运行时间
        self.task_store.finish_scheduled_run(
            task_id,
            observed_task,
            {"next_run_at": format_scheduled_time(next_run)},
            last_run_at=last_run_at,
        )
        # task_store.finish_scheduled_run 返回: bool
        # 记录重排日志
        logger.warning(
            "[heartbeat] 任务 %s 严重过期，已改到 %s", task_id, format_scheduled_time(next_run)
        )

    # ── 任务锁 ──────────────────────────────────────────────────

    def _claim_task(self, task_id: str) -> bool:
        """
        param: task_id - 任务 ID
        做什么的: 尝试抢占任务，防止并发执行
        大致流程与解释: 如果任务已在集合中，返回 False；否则加入集合并返回 True
        return: bool，成功返回 True
        """
        # 如果任务已在集合中，返回 False
        if task_id in self._claimed:
            return False
        # 将任务加入集合
        self._claimed.add(task_id)
        return True

    def _release_task(self, task_id: str) -> None:
        """
        param: task_id - 任务 ID
        做什么的: 释放任务锁，从集合中移除
        大致流程与解释: 从集合中安全丢弃元素
        return: 无
        """
        # 从集合中移除任务
        self._claimed.discard(task_id)

    # ── 执行分派 ────────────────────────────────────────────────

    async def _execute_task(self, task: dict, run_id: int) -> tuple[bool, str, list[int]]:
        """
        param: task - 规范化后的任务字典
        param: run_id - 运行记录 ID
        做什么的: 根据任务类型（固定文本或 AI 任务）分派执行
        大致流程与解释:
            1. 如果任务是固定文本，创建 outbox 记录并返回成功
            2. 如果任务是 AI 任务，调用执行回调，带超时限制
            3. 捕获超时异常并返回失败
        return: tuple[bool, str, list[int]]，成功与否、摘要、outbox id 列表
        """
        # 获取任务 ID
        task_id = task.get("id")
        # 获取固定文本消息
        message = task.get("message")
        if message:
            # 异步创建 outbox 记录
            out_id = await asyncio.to_thread(
                store.create_outbox,
                message,
                run_id=run_id,
                session_id=hb_config.HEARTBEAT_WECHAT_SESSION_ID,
                text=message,
            )
            # store.create_outbox 返回: int，outbox ID
            # 记录日志
            logger.info("[heartbeat] 任务 %s 固定文本已入队 outbox=%s", task_id, out_id)
            return True, f"固定文本：{message}", [out_id]

        # 获取 AI 任务描述
        ai_task = task.get("ai_task")
        if not ai_task:
            return False, "任务既没有 message 也没有 ai_task", []
        # 如果执行回调未注入，返回失败
        if self._execute_fn is None:
            return False, "执行回调未注入", []

        try:
            # 执行 AI 任务，设置超时时间
            summary, ids = await asyncio.wait_for(
                self._execute_fn(ai_task, run_id=run_id),
                timeout=hb_config.HEARTBEAT_EXEC_TIMEOUT_SEC,
            )
            # asyncio.wait_for 返回: tuple[str, list[int]]
        except asyncio.TimeoutError:
            # 捕获超时异常
            return False, f"执行超时（{hb_config.HEARTBEAT_EXEC_TIMEOUT_SEC}s）", []
        return True, summary or "（无摘要）", list(ids or [])


# 实例化全局调度器
scheduler = HeartbeatScheduler()
# HeartbeatScheduler 返回: HeartbeatScheduler 实例