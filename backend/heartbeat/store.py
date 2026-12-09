"""心跳的持久化访问层。

全部是同步函数——项目里的 SessionLocal 就是同步 engine（backend/database.py:24）。
在异步侧调用时用 `await asyncio.to_thread(...)` 包一层：这些语句都是单行索引更新，
毫秒级，但直接裸调会卡住 uvicorn 的 loop。
"""

import logging
from datetime import datetime, timedelta

from backend.database import SessionLocal
from backend.heartbeat.schema import HeartbeatOutbox, HeartbeatRun

logger = logging.getLogger(__name__)


# ── heartbeat_runs ──────────────────────────────────────────────


def open_run() -> int:
    """开一行运行记录，返回 id。"""
    s = SessionLocal()
    try:
        run = HeartbeatRun(started_at=datetime.now(), phase="running")
        s.add(run)
        s.commit()
        return run.id
    finally:
        s.close()


def close_run(
    run_id: int,
    *,
    phase: str = "done",
    decision: str | None = None,
    intent: str | None = None,
    detail: str | None = None,
    outbox_ids: list[int] | None = None,
    tokens: int | None = None,
    duration_ms: int | None = None,
    error: str | None = None,
) -> None:
    s = SessionLocal()
    try:
        run = s.get(HeartbeatRun, run_id)
        if run is None:
            return
        run.finished_at = datetime.now()
        run.phase = phase
        run.decision = decision
        run.intent = intent
        run.detail = detail
        run.outbox_ids = ",".join(str(i) for i in outbox_ids) if outbox_ids else None
        run.tokens = tokens
        run.duration_ms = duration_ms
        run.error = error
        s.commit()
    except Exception:
        logger.exception("[heartbeat] 回填运行记录失败 run_id=%s", run_id)
        s.rollback()
    finally:
        s.close()


def mark_run_phase(run_id: int, phase: str) -> None:
    s = SessionLocal()
    try:
        run = s.get(HeartbeatRun, run_id)
        if run is not None:
            run.phase = phase
            s.commit()
    finally:
        s.close()


# ── heartbeat_outbox ────────────────────────────────────────────


def create_outbox(
    intent: str,
    run_id: int | None = None,
    session_id: str = "wechat",
    text: str | None = None,
) -> int:
    s = SessionLocal()
    try:
        row = HeartbeatOutbox(
            created_at=datetime.now(),
            session_id=session_id,
            intent=intent,
            text=text,
            status="pending",
            tries=0,
            run_id=run_id,
        )
        s.add(row)
        s.commit()
        return row.id
    finally:
        s.close()


def claim_next_pending() -> dict | None:
    """原子取一条 pending 并置 claimed。

    先 SELECT 再 UPDATE ... WHERE status='pending'，靠 rowcount 判断有没有抢到——
    两个 worker 同时进来时只有一个能把 rowcount 拿到 1，另一个空手回去。
    """
    s = SessionLocal()
    try:
        row = (
            s.query(HeartbeatOutbox)
            .filter(HeartbeatOutbox.status == "pending")
            .order_by(HeartbeatOutbox.id.asc())
            .first()
        )
        if row is None:
            return None
        now = datetime.now()
        affected = (
            s.query(HeartbeatOutbox)
            .filter(HeartbeatOutbox.id == row.id, HeartbeatOutbox.status == "pending")
            .update(
                {
                    "status": "claimed",
                    "claimed_at": now,
                    "tries": HeartbeatOutbox.tries + 1,
                },
                synchronize_session=False,
            )
        )
        s.commit()
        if affected != 1:
            return None
        return {
            "id": row.id,
            "intent": row.intent,
            "text": row.text,
            "session_id": row.session_id,
            "tries": row.tries + 1,
        }
    except Exception:
        logger.exception("[heartbeat] 领取 outbox 失败")
        s.rollback()
        return None
    finally:
        s.close()


def mark_ready(out_id: int, text: str) -> None:
    s = SessionLocal()
    try:
        s.query(HeartbeatOutbox).filter(HeartbeatOutbox.id == out_id).update(
            {"status": "ready", "text": text, "claimed_at": None, "error": None},
            synchronize_session=False,
        )
        s.commit()
    finally:
        s.close()


def mark_sent(out_id: int) -> None:
    s = SessionLocal()
    try:
        s.query(HeartbeatOutbox).filter(HeartbeatOutbox.id == out_id).update(
            {"status": "sent", "sent_at": datetime.now()}, synchronize_session=False
        )
        s.commit()
    finally:
        s.close()


def mark_terminal(out_id: int, status: str, error: str | None = None) -> None:
    """置终态：failed / skipped。"""
    s = SessionLocal()
    try:
        s.query(HeartbeatOutbox).filter(HeartbeatOutbox.id == out_id).update(
            {"status": status, "error": error, "claimed_at": None}, synchronize_session=False
        )
        s.commit()
    finally:
        s.close()




def list_ready(after_id: int, limit: int = 20) -> list[dict]:
    """给 QQ 插件拉的：只给 ready，按 id 升序（游标语义）。"""
    s = SessionLocal()
    try:
        rows = (
            s.query(HeartbeatOutbox)
            .filter(HeartbeatOutbox.status == "ready", HeartbeatOutbox.id > after_id)
            .order_by(HeartbeatOutbox.id.asc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "text": r.text or "",
                "session_id": r.session_id,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ]
    finally:
        s.close()


def get_outbox(out_id: int) -> dict | None:
    s = SessionLocal()
    try:
        r = s.get(HeartbeatOutbox, out_id)
        if r is None:
            return None
        return {
            "id": r.id,
            "status": r.status,
            "intent": r.intent,
            "text": r.text,
            "tries": r.tries,
            "session_id": r.session_id,
        }
    finally:
        s.close()



def count_pending() -> int:
    s = SessionLocal()
    try:
        return s.query(HeartbeatOutbox).filter(HeartbeatOutbox.status == "pending").count()
    finally:
        s.close()

