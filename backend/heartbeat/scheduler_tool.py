"""scheduler 工具：AI 用它在对话里增删查改定时任务。"""

import json
import logging
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from backend.heartbeat.tasks import task_store

logger = logging.getLogger(__name__)

SCHEDULER_DESCRIPTION = (
    "创建、查询和管理定时任务（提醒、周期性任务等）。\n\n"
    "⚠️ 重要：仅当需要「定时/提醒/每天/每周/X分钟后/X点」等延迟或周期执行时才使用此工具。"
    "使用方法：\n"
    "- 创建：action='create', name='任务名', message/ai_task='内容', schedule_type='once/interval/cron', schedule_value='...'\n"
    "- 查询：action='list' / action='get', task_id='任务ID'\n"
    "- 管理：action='delete/enable/disable', task_id='任务ID'\n\n"
    "调度类型：\n"
    "- once: 一次性任务，支持相对时间(+5s,+10m,+1h,+1d)或ISO时间\n"
    "- interval: 固定间隔(秒)，如3600表示每小时\n"
    "- cron: cron表达式，如'0 8 * * *'表示每天8点\n\n"
    "注意：'X秒后'用once+相对时间，'每X秒'用interval\n"
    "message 是到点原样发送的固定文本；ai_task 是到点交给后台 AI 执行并决定说什么的任务描述，二者只能填一个。"
)


class SchedulerArgs(BaseModel):
    action: Literal["create", "list", "get", "delete", "enable", "disable"] = Field(
        description="要执行的操作"
    )
    name: str | None = Field(default=None, description="任务名，create 必填")
    message: str | None = Field(default=None, description="到点原样发送的固定文本")
    ai_task: str | None = Field(default=None, description="到点交给后台 AI 执行的任务描述")
    schedule_type: Literal["once", "interval", "cron"] | None = Field(
        default=None, description="调度类型，create 必填"
    )
    schedule_value: str | None = Field(
        default=None, description="once 给时间，interval 给秒数，cron 给表达式"
    )
    task_id: str | None = Field(default=None, description="任务 ID，查询和管理时必填")


def _format_task(task: dict) -> str:
    schedule = task.get("schedule") or {}
    return (
        f"id={task.get('id')} | {task.get('name')} | "
        f"{schedule.get('type')} {schedule.get('value')} | "
        f"下次 {task.get('next_run_at')} | "
        f"{'启用' if task.get('enabled') else '停用'} | "
        f"{task.get('message') or task.get('ai_task') or ''}"
    )


@tool("scheduler", args_schema=SchedulerArgs, description=SCHEDULER_DESCRIPTION)
def scheduler_tool(
    action: Literal["create", "list", "get", "delete", "enable", "disable"],
    name: str | None = None,
    message: str | None = None,
    ai_task: str | None = None,
    schedule_type: Literal["once", "interval", "cron"] | None = None,
    schedule_value: str | None = None,
    task_id: str | None = None,
) -> str:
    if action == "list":
        rows = task_store.list_tasks()
        if not rows:
            return "当前没有定时任务。"
        return "\n".join(_format_task(t) for t in rows)

    if action == "get":
        if not task_id:
            return "缺少 task_id。"
        task = task_store.get_task(task_id)
        if task is None:
            return f"没有 id={task_id} 的任务。"
        return json.dumps(task, ensure_ascii=False, indent=2)

    if action == "create":
        if not name:
            return "缺少 name。"
        if bool(message) == bool(ai_task):
            return "message 和 ai_task 必须且只能填一个。"
        if not schedule_type or not schedule_value:
            return "缺少 schedule_type 或 schedule_value。"
        try:
            task = task_store.create_task(
                name=name,
                schedule_type=schedule_type,
                schedule_value=schedule_value,
                message=message,
                ai_task=ai_task,
            )
        except Exception as exc:
            logger.exception("[scheduler] 创建任务失败")
            return f"创建失败：{exc}"
        return f"已创建。{_format_task(task)}"

    if action in ("delete", "enable", "disable"):
        if not task_id:
            return "缺少 task_id。"
        if action == "delete":
            ok = task_store.delete_task(task_id)
            return f"已删除 {task_id}。" if ok else f"没有 id={task_id} 的任务。"
        ok = task_store.set_enabled(task_id, action == "enable")
        if not ok:
            return f"没有 id={task_id} 的任务。"
        return f"已{'启用' if action == 'enable' else '停用'} {task_id}。"

    return f"不认识的 action：{action}"
