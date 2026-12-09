"""心跳两张表的 ORM 定义。

刻意继承 backend.database.Base 而不是另建一套 metadata——这样 init_db() 里的
create_all 会顺手把这两张表建出来，不用改启动流程。

与主表的关系：没有关系。heartbeat_runs 记的是“这次醒来做了什么”，不是对话；
heartbeat_outbox 记的是“要发但还没发的话”。执行层既不读也不写 conversation_history，
隔离靠“不碰”，不靠过滤。
"""

from sqlalchemy import Column, DateTime, Index, Integer, String, Text

from backend.database import Base


class HeartbeatRun(Base):
    """一次心跳一行。从醒来那一刻创建，跑完回填结果。"""

    __tablename__ = "heartbeat_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    started_at = Column(DateTime, nullable=False)
    finished_at = Column(DateTime, nullable=True)
    # judging / running / done / skipped / error —— 与调度器状态机对齐，便于对账
    phase = Column(String(16), nullable=False, default="judging")
    # ok（没事）/ action（要动）/ skip（清单空或免打扰）/ error
    decision = Column(String(16), nullable=True)
    intent = Column(Text, nullable=True)          # 判断层给出的动作描述
    detail = Column(Text, nullable=True)          # 执行层的过程摘要
    outbox_ids = Column(String(255), nullable=True)  # 本轮入队的 outbox id，逗号分隔
    tokens = Column(Integer, nullable=True)
    duration_ms = Column(Integer, nullable=True)
    error = Column(Text, nullable=True)


class HeartbeatOutbox(Base):
    """待发消息。状态机：

    pending  —— 刚入队，还没生成文案（text 为空）
    claimed  —— worker 正在生成（防并发/重入）
    ready    —— 文案已生成，等 QQ 插件拉
    sent     —— 插件已发送（终态）
    failed   —— 重试耗尽（终态）
    skipped  —— 主动丢弃：空文案 / 超限流（终态）

    两个轮询各看各的值：worker 只取 pending，插件只拉 ready。
    """

    __tablename__ = "heartbeat_outbox"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, nullable=False)
    session_id = Column(String(200), nullable=False, default="wechat")
    intent = Column(Text, nullable=False)  # 执行层写的“想说什么”，只是一句意图
    text = Column(Text, nullable=True)     # worker 调主图后回填的最终文案
    status = Column(String(16), nullable=False, default="pending", index=True)
    tries = Column(Integer, nullable=False, default=0)
    claimed_at = Column(DateTime, nullable=True)
    sent_at = Column(DateTime, nullable=True)
    error = Column(Text, nullable=True)
    run_id = Column(Integer, nullable=True)

    __table_args__ = (
        Index("ix_hb_outbox_status_id", "status", "id"),
    )
