"""数据库连接、ORM 模型与对话历史存取。

使用 SQLAlchemy + PyMySQL 连接 MySQL，定义对话历史表 conversation_history，
并提供 store_conversation / fetch_history 两个数据访问函数。
"""

from datetime import datetime, timedelta

from sqlalchemy import JSON, BigInteger, Column, DateTime, Integer, String, Text, create_engine, inspect, text
from sqlalchemy.dialects.mysql import LONGTEXT, TINYINT
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.sql import func

from backend.config import DATABASE_URL

# ── 引擎与会话 ─────────────────────────────────────────────
# pool_pre_ping：取连接前先 ping，避免 MySQL 空闲断连后报错
# pool_recycle：定期回收连接，规避 MySQL wait_timeout 断开
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=3600,
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

Base = declarative_base()


class ConversationHistory(Base):
    """对话历史表 conversation_history。"""

    __tablename__ = "conversation_history"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    is_active = Column(TINYINT, nullable=False, default=1, comment="是否使用（1=使用，0=废除）")
    user_message = Column(Text, comment="用户输入")
    assistant_message = Column(Text, comment="AI 回复（最终答案）")
    # 该轮有序过程记录（思考/工具调用/工具结果），供前端刷新还原 + 跨轮工具结果回带；
    # assistant_message 仍只存最终答案，思考与工具只进此列。
    process_trace = Column(JSON, nullable=True, comment="本轮过程记录（JSON 数组，见 workflow.trace）")
    created_at = Column(DateTime, nullable=False, server_default=func.now(), comment="入库时间")
    updated_at = Column(DateTime, nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class LongTermMemory(Base):
    """长期记忆表 long_term_memory：负责原文溯源与管理。

    Chroma 负责向量检索，本表负责原文溯源与软删除管理。
    chroma_ids(JSON) 存放该条内容在 Chroma 中对应的所有 Document id，
    软删除时据此物理清除向量。content_hash 用于手动存库的去重校验。
    """

    __tablename__ = "long_term_memory"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    source = Column(String(128), nullable=False, comment="内容摘要（这段讲什么）")
    topic = Column(String(128), nullable=False, comment="对话场景标签（来自哪个场景）")
    content = Column(Text().with_variant(LONGTEXT, "mysql"), nullable=False, comment="原始完整文本（存入 Chroma 前的内容）")
    chunk_count = Column(Integer, nullable=False, default=0, comment="该内容拆分出的语义块数量")
    # 归一化内容 sha256，唯一索引用于精确去重（需求要点 3）
    content_hash = Column(String(64), nullable=False, unique=True, comment="归一化内容 sha256（去重用）")
    is_active = Column(TINYINT, nullable=False, default=1, comment="是否使用（1=使用中，0=已废除）")
    chroma_ids = Column(JSON, nullable=False, default=list, comment="该内容在 Chroma 中对应的所有 Document id")
    created_at = Column(DateTime, nullable=False, server_default=func.now(), comment="存库时间")
    updated_at = Column(DateTime, nullable=False, server_default=func.now(), onupdate=func.now(), comment="修改时间")


def _ensure_process_trace_column() -> None:
    """给已存在的 conversation_history 表补 process_trace 列（幂等）。

    SQLAlchemy 的 create_all 只建新表、从不改已有表结构，因此补列要走显式
    ALTER：先查 information_schema，缺列才执行，保证多次启动不重复。
    老行该列保持 NULL → 前端按纯文本兜底渲染（向后兼容）。
    """
    if "conversation_history" not in inspect(engine).get_table_names():
        return  # 新库：create_all 已带该列
    col_names = {c["name"] for c in inspect(engine).get_columns("conversation_history")}
    if "process_trace" in col_names:
        return
    with engine.begin() as conn:
        conn.execute(
            text(
                "ALTER TABLE conversation_history "
                "ADD COLUMN process_trace JSON NULL COMMENT '本轮过程记录（JSON）'"
            )
        )


def init_db() -> None:
    """建表（幂等）+ 已存在表的增量迁移。应用启动时调用一次。"""
    Base.metadata.create_all(bind=engine)
    _ensure_process_trace_column()


def store_conversation(user_msg: str, assistant_msg: str, process_trace: list | None = None) -> None:
    """将一轮对话（用户输入 + AI 最终回复 + 可选过程记录）写入数据库。

    process_trace 为 workflow 的 trace 列表（有序过程事件），由 JSON 列序列化；
    为 None（老调用方 / 无过程）时存 NULL。
    """
    with SessionLocal() as session:
        session.add(
            ConversationHistory(
                user_message=user_msg,
                assistant_message=assistant_msg,
                process_trace=process_trace,
            )
        )
        session.commit()


def fetch_history(limit: int = 20) -> list:
    """检索 is_active=1 的最近 limit 条历史，按时间正序返回消息列表。

    返回格式（正序，旧 → 新，user/assistant 交替）：
        [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            ...
        ]
    """
    with SessionLocal() as session:
        rows = (
            session.query(ConversationHistory)
            .filter(ConversationHistory.is_active == 1)
            .order_by(
                ConversationHistory.created_at.desc(),
                ConversationHistory.id.desc(),  # 同秒内以 id 兜底，保证顺序稳定
            )
            .limit(limit)
            .all()
        )

    # 反转为正序（旧 → 新），保证 LLM 理解对话的时序逻辑
    messages = []
    for row in reversed(rows):
        messages.append({"role": "user", "content": row.user_message})
        messages.append({"role": "assistant", "content": row.assistant_message})
    return messages


def fetch_history_rows(limit: int = 20) -> list:
    """检索 is_active=1 的最近 limit 轮，返回结构化行（含过程记录），旧 → 新正序。

    返回每轮一个 dict（process_trace 为 JSON 数组或 None）：
        [
            {"user_message": "...", "assistant_message": "...",
             "process_trace": [{...}, ...] | None, "created_at": datetime, "id": int},
            ...
        ]
    供 /history 还原展示，以及 prepare_context 组跨轮对话（需按轮回带工具结果）。
    """
    with SessionLocal() as session:
        rows = (
            session.query(ConversationHistory)
            .filter(ConversationHistory.is_active == 1)
            .order_by(
                ConversationHistory.created_at.desc(),
                ConversationHistory.id.desc(),  # 同秒内以 id 兜底，保证顺序稳定
            )
            .limit(limit)
            .all()
        )
    return [
        {
            "id": row.id,
            "user_message": row.user_message,
            "assistant_message": row.assistant_message,
            "process_trace": row.process_trace,   # JSON 列：SQLAlchemy 反序列化为 list/None
            "created_at": row.created_at,
        }
        for row in reversed(rows)
    ]


# ── 长期记忆表 long_term_memory 的数据访问 ─────────────────────────────


def store_long_term(
    source: str,
    topic: str,
    content: str,
    chunk_count: int,
    content_hash: str,
    chroma_ids: list,
) -> int:
    """插入一条长期记忆记录，返回自增 id。"""
    with SessionLocal() as session:
        row = LongTermMemory(
            source=source,
            topic=topic,
            content=content,
            chunk_count=chunk_count,
            content_hash=content_hash,
            chroma_ids=chroma_ids or [],
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return row.id


def find_long_term_by_hash(content_hash: str):
    """按归一化内容哈希查找长期记忆记录（去重校验入口）。

    返回任意状态（含已废除）的一条记录；找不到返回 None。
    """
    with SessionLocal() as session:
        return (
            session.query(LongTermMemory)
            .filter(LongTermMemory.content_hash == content_hash)
            .order_by(LongTermMemory.id.desc())
            .first()
        )


def reactivate_long_term(
    memory_id: int,
    source: str,
    topic: str,
    content: str,
    chunk_count: int,
    chroma_ids: list,
) -> None:
    """重新启用一条已废除（is_active=0）的长期记忆记录。

    内容哈希是唯一索引，复查已软删除的内容不能新建记录，否则会撞唯一约束；
    这里直接复用原行，覆盖新内容并恢复为使用中。
    """
    with SessionLocal() as session:
        row = session.get(LongTermMemory, memory_id)
        if row is None:
            raise ValueError(f"长期记忆记录不存在：id={memory_id}")
        row.source = source
        row.topic = topic
        row.content = content
        row.chunk_count = chunk_count
        row.chroma_ids = chroma_ids or []
        row.is_active = 1
        session.commit()


def soft_delete_long_term(memory_id: int) -> list:
    """软删除：置 is_active=0，返回其 chroma_ids 供调用方物理清除 Chroma 向量。

    记录不存在或已删除时抛出 ValueError。
    """
    with SessionLocal() as session:
        row = session.get(LongTermMemory, memory_id)
        if row is None:
            raise ValueError(f"长期记忆记录不存在：id={memory_id}")
        if row.is_active == 0:
            raise ValueError(f"长期记忆记录已删除：id={memory_id}")
        row.is_active = 0
        session.commit()
        return row.chroma_ids or []


def list_long_term_memories(active_only: bool = True) -> list:
    """列出长期记忆记录（默认仅使用中的），按 id 正序。"""
    with SessionLocal() as session:
        query = session.query(LongTermMemory)
        if active_only:
            query = query.filter(LongTermMemory.is_active == 1)
        return query.order_by(LongTermMemory.id.asc()).all()


def cleanup_long_term(days: int = 30) -> int:
    """物理删除 is_active=0 且软删时间超过 days 天的记录。

    返回删除条数。启动时调用（定时清理钩子）。
    """
    cutoff = datetime.now() - timedelta(days=days)
    with SessionLocal() as session:
        rows = (
            session.query(LongTermMemory)
            .filter(LongTermMemory.is_active == 0)
            .filter(LongTermMemory.updated_at < cutoff)
            .all()
        )
        for row in rows:
            session.delete(row)
        session.commit()
        return len(rows)
