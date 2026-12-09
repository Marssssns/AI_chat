"""定时任务库：scheduler.md 的读写层。

文件格式 = 人类可读摘要 + 一个 ```json 代码块。AI 通过 scheduler 工具增删查改，
心跳循环只负责读、算到期、执行完写回。

写入机制照参考实现：
  - 同一路径全局共用一把 RLock（key 是 normcase(realpath)）；
  - 先写同目录临时文件再 os.replace；
  - 写之前把上一版留成 .bak，主文件读坏了自动从 .bak 恢复；
  - 执行完回写用乐观锁，执行期间被改过的任务绝不覆盖。
"""

import json
import logging
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from croniter import croniter

from backend.heartbeat import config as hb_config

logger = logging.getLogger(__name__)

_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_JSON_BLOCK = re.compile(r"```json\s*\n(.*?)\n```", re.S)
_RELATIVE_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}

_CORRUPTION_ALERT = "scheduler.md 和 .bak 都读不了，定时任务文件可能损坏。请检查 output 目录。"


# ── 文件写入 ────────────────────────────────────────────────────

_store_locks = {}
_store_locks_guard = threading.Lock()


def _lock_for_path(store_path: str):
    # 把路径转成绝对路径和规范格式，防止 "../a.json" 和 "a.json" 拿到两把不同的锁
    normalized_path = os.path.normcase(os.path.realpath(store_path))
    with _store_locks_guard:
        # 针对同一个文件路径，全局永远只返回同一把 RLock（可重入锁）
        return _store_locks.setdefault(normalized_path, threading.RLock())


def write_text_atomic(path: str | Path, text: str) -> None:
    """先写同目录临时文件，再 os.replace 顶掉原文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_tasks(path: str | Path) -> tuple[str, dict]:
    """返回 (原文, 任务表)。文件不存在或为空 → 空表。"""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "", {}
    if not text.strip():
        return text, {}
    match = _JSON_BLOCK.search(text)
    if match is None:
        raise ValueError(f"{path} 里没有 json 代码块")
    data = json.loads(match.group(1))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 的 json 不是对象")
    return text, data


def _render_tasks(tasks: dict) -> str:
    ordered = sorted(tasks.values(), key=lambda t: str(t.get("next_run_at") or ""))
    lines = ["# 定时任务", ""]
    if ordered:
        lines.append(f"共 {len(ordered)} 个任务。")
        lines.append("")
        for task in ordered:
            schedule = task.get("schedule") or {}
            state = "启用" if task.get("enabled") else "停用"
            content = str(task.get("message") or task.get("ai_task") or "").splitlines()
            brief = content[0][:50] if content else ""
            lines.append(
                f"- [{state}] {task.get('name')}（id={task.get('id')}，"
                f"{schedule.get('type')} {schedule.get('value')}，"
                f"下次 {task.get('next_run_at')}）{brief}"
            )
    else:
        lines.append("（暂无任务）")
    lines.extend(
        [
            "",
            "```json",
            json.dumps(tasks, ensure_ascii=False, indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


# ── 时间 ────────────────────────────────────────────────────────


def format_scheduled_time(value: datetime) -> str:
    return value.replace(microsecond=0).strftime(_TIME_FORMAT)


def parse_time(value) -> datetime | None:
    """把任务里的时间字段解析成本地 naive datetime。解析不了返回 None。"""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    text = str(value).strip()
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in (_TIME_FORMAT, "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def normalize_task(task: dict) -> dict:
    """复制一份，把时间字段换成 datetime。"""
    normalized = dict(task)
    normalized["next_run_at"] = parse_time(task.get("next_run_at"))
    normalized["last_run_at"] = parse_time(task.get("last_run_at"))
    return normalized


def next_run_from(schedule: dict, reference: datetime) -> datetime | None:
    """从 reference 往后算下次执行时间。算不出来返回 None。"""
    stype = (schedule or {}).get("type")
    value = (schedule or {}).get("value")
    if stype == "once":
        return parse_time(value)
    if stype == "interval":
        try:
            seconds = int(value)
        except (TypeError, ValueError):
            return None
        if seconds <= 0:
            return None
        return reference + timedelta(seconds=seconds)
    if stype == "cron":
        try:
            return croniter(str(value), reference).get_next(datetime)
        except Exception:
            return None
    return None


def _resolve_once_value(value: str, now: datetime) -> str | None:
    """once 的 value 允许 "+5s/+10m/+1h/+1d" 或绝对时间，统一存成绝对时间。"""
    text = str(value).strip()
    if text.startswith("+"):
        unit = text[-1:].lower()
        amount = text[1:-1]
        if unit in _RELATIVE_UNITS and amount.isdigit():
            target = now + timedelta(seconds=int(amount) * _RELATIVE_UNITS[unit])
            return format_scheduled_time(target)
        return None
    parsed = parse_time(text)
    return format_scheduled_time(parsed) if parsed else None


# ── TaskStore ───────────────────────────────────────────────────


class TaskStore:
    def __init__(self, store_path: str | Path):
        self.store_path = str(store_path)
        self.lock = _lock_for_path(self.store_path)
        self._corruption_reported = False

    def _report_corruption_once(self) -> None:
        if self._corruption_reported:
            return
        self._corruption_reported = True
        try:
            from backend.heartbeat import store as outbox_store

            outbox_store.create_outbox(
                _CORRUPTION_ALERT,
                session_id=hb_config.HEARTBEAT_WECHAT_SESSION_ID,
                text=_CORRUPTION_ALERT,
            )
        except Exception:
            logger.exception("[scheduler] 损坏告警入队失败")

    def load_tasks(self, strict: bool = False) -> dict:
        with self.lock:
            try:
                return _read_tasks(self.store_path)[1]
            except Exception as e:
                logger.error("读取任务错误: %s", e)
            try:
                backup_text, tasks = _read_tasks(f"{self.store_path}.bak")
            except Exception as e:
                logger.error("读取任务备份错误: %s", e)
                if strict:
                    raise
                self._report_corruption_once()
                return {}
            # 从备份读成功了，顺手把好的数据写回主文件（修复主文件），
            # 防止下次保存时用坏的主文件去覆盖好的备份
            write_text_atomic(self.store_path, backup_text)
            return tasks

    def save_tasks(self, tasks: dict) -> None:
        with self.lock:
            backup_text = None
            try:
                current = Path(self.store_path).read_text(encoding="utf-8")
                if current.strip():
                    _read_tasks(self.store_path)
                    backup_text = current
            except FileNotFoundError:
                pass
            except Exception:
                logger.warning("[scheduler] 当前任务文件不可解析，跳过备份")
            if backup_text:
                write_text_atomic(f"{self.store_path}.bak", backup_text)
            write_text_atomic(self.store_path, _render_tasks(tasks))

    def list_tasks(self, enabled_only: bool = False) -> list[dict]:
        with self.lock:
            tasks = self.load_tasks()
            rows = list(tasks.values())
            if enabled_only:
                rows = [t for t in rows if t.get("enabled")]
            rows.sort(key=lambda t: str(t.get("next_run_at") or ""))
            return rows

    def get_task(self, task_id: str) -> dict | None:
        with self.lock:
            task = self.load_tasks().get(task_id)
            return dict(task) if task else None

    def create_task(
        self,
        *,
        name: str,
        schedule_type: str,
        schedule_value: str,
        message: str | None = None,
        ai_task: str | None = None,
    ) -> dict:
        with self.lock:
            tasks = self.load_tasks(strict=True)
            now = datetime.now()

            stype = str(schedule_type or "").strip()
            raw_value = str(schedule_value or "").strip()
            if stype == "once":
                value = _resolve_once_value(raw_value, now)
                if value is None:
                    raise ValueError(f"once 的时间解析不了：{raw_value}")
            elif stype == "interval":
                try:
                    value = int(raw_value)
                except ValueError:
                    raise ValueError(f"interval 的秒数解析不了：{raw_value}") from None
                if value <= 0:
                    raise ValueError(f"interval 必须大于 0：{raw_value}")
            elif stype == "cron":
                value = raw_value
            else:
                raise ValueError(f"不认识的调度类型：{schedule_type}")

            schedule = {"type": stype, "value": value}
            next_run_at = next_run_from(schedule, now)
            if next_run_at is None:
                raise ValueError(f"算不出首次执行时间：{stype} {value}")

            task_id = uuid.uuid4().hex[:8]
            task = {
                "id": task_id,
                "name": str(name or "").strip(),
                "message": message or None,
                "ai_task": ai_task or None,
                "schedule": schedule,
                "next_run_at": format_scheduled_time(next_run_at),
                "last_run_at": None,
                "enabled": True,
                "updated_at": format_scheduled_time(now),
            }
            tasks[task_id] = task
            self.save_tasks(tasks)
            return task

    def delete_task(self, task_id: str) -> bool:
        with self.lock:
            tasks = self.load_tasks(strict=True)
            if task_id not in tasks:
                return False
            del tasks[task_id]
            self.save_tasks(tasks)
            return True

    def set_enabled(self, task_id: str, enabled: bool) -> bool:
        with self.lock:
            tasks = self.load_tasks(strict=True)
            task = tasks.get(task_id)
            if task is None:
                return False
            task["enabled"] = bool(enabled)
            task["updated_at"] = format_scheduled_time(datetime.now())
            self.save_tasks(tasks)
            return True

    def finish_scheduled_run(
        self,
        task_id: str,
        expected: dict,
        updates: dict | None,
        *,
        last_run_at: str,
    ) -> bool:
        with self.lock:
            tasks = self.load_tasks()
            current = tasks.get(task_id)
            if current is None:
                return False  # 任务已经被用户删了
            # 当前配置和刚开始执行时的配置不一样 → 执行期间用户改了，绝不覆盖
            if any(current.get(key) != expected.get(key) for key in ("schedule", "next_run_at")):
                current["last_run_at"] = last_run_at
                current["updated_at"] = datetime.now().isoformat()
                self.save_tasks(tasks)
                return False
            if updates is None:
                del tasks[task_id]  # 一次性任务，执行完直接删
            else:
                current.update(updates)
                current["last_run_at"] = last_run_at
            self.save_tasks(tasks)
            return True


task_store = TaskStore(hb_config.HEARTBEAT_SCHEDULER_PATH)
