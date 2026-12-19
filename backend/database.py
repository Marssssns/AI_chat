"""数据库连接、ORM 模型与对话历史存取。

使用 SQLAlchemy + PyMySQL 连接 MySQL，定义对话历史表 conversation_history，
并提供 store_conversation / fetch_history 两个数据访问函数。
"""

import hashlib
import logging
import re
from datetime import datetime, timedelta

from sqlalchemy import JSON, BigInteger, Column, DateTime, Float, Integer, String, Text, UniqueConstraint, create_engine, inspect, or_, text, tuple_
from sqlalchemy.dialects.mysql import LONGTEXT, MEDIUMTEXT, TINYINT
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.sql import func

from backend.config import DATABASE_URL

logger = logging.getLogger(__name__)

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

# 侧边栏会话标题取该会话首轮用户输入的前 N 个字符（超出加省略号）。
# 前端的 TITLE_MAX_CHARS 必须与它相同：首轮提问的名字由前端先显示、由服务端在落库时定死
# （见 freeze_derived_title），差一个字用户就会看到名字在刷新后变样。
SESSION_TITLE_MAX_CHARS = 30

# 会话 id 列宽。取值依据是它的实际组成——「父会话 id + '#' + tool_call_id」
# （见 workflow._sub_session_id）：父 id 是 32 位 hex 或前端传入的 36 字符 UUID，
# tool_call_id 由模型侧生成、长度没有契约（实测 32）。最坏 36 + 1 + 64 = 101，
# 取 200 留一倍余量。utf8mb4 下索引键 200×4 = 800 字节，远低于 InnoDB 3072 上限；
# VARCHAR 只按实际长度存储与索引，声明得宽不会多占空间，所以这份余量是白送的。
# 旧值 64 是子 agent 上线之前定的，只够装父会话 id —— 69 字的子会话 id 撞上去报
# 1406 Data too long，整份子 agent 结论被丢弃（加宽见 _ensure_conversation_history_widened，
# 结论不再受落库牵连见 workflow.store_context 的 best_effort）。
SESSION_ID_MAX_CHARS = 200

# 用户自定义会话名的长度上限（conversation_session.title）。
# 与 SESSION_TITLE_MAX_CHARS 不是一回事：那个是**派生标题**的截断长度（30），只影响
# 侧边栏显示；这个是用户手动改名时真正存进库的容量。名称本身不参与任何唯一约束或
# 索引，60 字纯属「够用且不会撑爆侧边栏」的选择——前端列表本来就靠 CSS 省略号收尾。
SESSION_NAME_MAX_CHARS = 60


class ConversationHistory(Base):
    """对话历史表 conversation_history。"""

    __tablename__ = "conversation_history"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    is_active = Column(TINYINT, nullable=False, default=1, comment="是否使用（1=使用，0=废除）")
    # 会话维度：同一会话的历史才进同一份 LLM 上下文（见 fetch_history_rows）。
    # NULL 表示不归属任何会话（多会话上线前的历史数据），静默隔离、不回填。
    session_id = Column(
        String(SESSION_ID_MAX_CHARS), nullable=True, index=True,
        comment="会话 ID（NULL=老数据，不归属任何会话）",
    )
    # 正文两列用 MEDIUMTEXT 而不是裸 Text：MySQL 的 TEXT 上限是 65535 **字节**，
    # 而 utf8mb4 下一个中文字约 3 字节 —— 也就是约 2.1 万字就到顶。长回复、或模型把
    # read_file_full 的全文当答案写回来，都会撞上 1406 Data too long（与 session_id
    # 那次同一类）。口径与下方 think_content / tool_output 统一。
    user_message = Column(
        Text().with_variant(MEDIUMTEXT, "mysql"), comment="用户输入",
    )
    assistant_message = Column(
        Text().with_variant(MEDIUMTEXT, "mysql"), comment="AI 回复（最终答案）",
    )
    # 该轮有序过程记录（思考/工具调用/工具结果），供前端刷新还原 + 跨轮工具结果回带；
    # assistant_message 仍只存最终答案，思考与工具只进此列。
    process_trace = Column(JSON, nullable=True, comment="本轮过程记录（JSON 数组，见 workflow.trace）")
    # 以下三列是 process_trace 的「喂回上下文」规范化投影：process_trace 服务前端展示，
    # 这三列服务 prepare_context 重建跨轮上下文（见 workflow._history_* 系列）。
    # 两处同时写，前端旧字段零改动。
    think_content = Column(
        Text().with_variant(MEDIUMTEXT, "mysql"), nullable=True,
        comment="本轮 think 节点深度思考全文（多轮 reasoning 拼接）",
    )
    tool_output = Column(
        Text().with_variant(MEDIUMTEXT, "mysql"), nullable=True,
        comment="本轮工具调用（名称+参数）与返回结果文本",
    )
    # 文件地址列表 [{"path": 规范化绝对路径, "name": 文件名}]；重建上下文时按路径重新读盘，
    # 读不到再回退到本行 process_trace 里同路径的 full_text（见 _load_history_file_text）。
    file_refs = Column(JSON, nullable=True, comment="本轮读取到的文件地址（JSON 数组）")
    # 用户这轮发来的图片：/images/ 下的文件名列表（如 ["a1b2c3.png"]）。
    # 存文件名不存绝对路径，也不存 data URL（data URL 进 DB 会把行撑得很大）；
    # 组装上下文时按文件名去 IMAGE_DIR 读盘再转 data URL 喂给模型（见 workflow）。
    images = Column(JSON, nullable=True, comment="本轮用户发的图片（/images/ 下的文件名列表）")
    # 上下文压缩标记（见 workflow.compress_history）。两个布尔位组合出四种状态：
    #   (0,0) 正常轮次        → 参与组装
    #   (1,0) 已被压掉        → 不参与组装，但历史仍在、前端可见
    #   (0,1) 活跃摘要        → 参与组装（每会话至多 1 条）
    #   (1,1) 旧摘要          → 已并入新摘要，不参与组装
    # 组装条件 = is_active==1 AND is_compressed==0 —— 只看 is_compressed，
    # 于是「每会话只有 1 条活跃摘要」是结构性不变量，无需额外维护。
    # 注意 is_active 不参与压缩（它回归「启用/废弃」语义），压缩不再把行标记为 0，
    # 否则前端 /history 与 /sessions 会整段丢失已压缩的历史。
    is_compressed = Column(
        TINYINT, nullable=False, default=0,
        comment="是否已被并入摘要（1=已压缩，不参与上下文组装）",
    )
    is_summary = Column(
        TINYINT, nullable=False, default=0,
        comment="本行是否为压缩摘要（1=摘要，user_message 留空）",
    )
    created_at = Column(DateTime, nullable=False, server_default=func.now(), comment="入库时间")
    updated_at = Column(DateTime, nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class ConversationSession(Base):
    """会话元数据表 conversation_session：把「会话名」和「会话 id」绑在一起。

    会话本身没有独立表——一条会话存不存在，由 conversation_history 按 session_id
    聚合而来（见 list_sessions），这样「有历史才算有会话」不需要额外维护。但**会话名**
    恰恰是这个聚合给不出来的：聚合只能拿首轮提问现算标题，于是名字没有落脚点——只在
    localStorage 里的话，换设备/清缓存就丢；而现算的标题还会因为「重新生成首轮」把
    min(id) 那一轮作废而变样。故单开这张表，存聚合做不到的那件事：**这个会话叫什么**。
    有行 = 名字已定死（两条来路：用户手动改，或首轮落库时定名，见 freeze_derived_title），
    list_sessions 认行不认现算。

    session_id 直接当主键、不另设自增 id：整张表的查询方式只有「按会话 id 取/写标题」
    一种，主键即查询键，省掉一条额外的唯一索引，也天然保证一个会话至多一行——重命名
    因此退化成一次幂等 upsert，不用管并发插入。

    is_active 只是记账（1=使用，0=已删除），**不参与 list_sessions 的过滤**：那边认的是
    conversation_history.is_active，因为「这个会话还活着吗」的真相在历史行上（软删就是
    把该会话所有历史行置 0，见 soft_delete_session）。这里跟着置 0，是为了让「已删除」
    本身也留痕可查——将来要做「回收站/恢复」时，标题还在。
    """

    __tablename__ = "conversation_session"

    session_id = Column(
        String(SESSION_ID_MAX_CHARS), primary_key=True,
        comment="会话 ID（与 conversation_history.session_id 同域）",
    )
    title = Column(
        String(SESSION_NAME_MAX_CHARS), nullable=False,
        comment="会话名（用户手动改的，或首轮落库时定死的派生名）",
    )
    is_active = Column(TINYINT, nullable=False, default=1, comment="是否使用（1=使用，0=已删除）")
    created_at = Column(DateTime, nullable=False, server_default=func.now(), comment="建行时间")
    updated_at = Column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now(),
        comment="最后改名时间",
    )


class SessionSubscription(Base):
    """会话订阅表 session_subscription：target 会话把 source 会话的历史并进自己的上下文。

    就是前端那个「通道」按钮勾出来的东西：一条会话可以订阅若干**来源会话**，组装上下文时
    把来源的轮次按时间混进自己的时间线（见 workflow._merge_rows）。**这张表是来源的唯一
    权威**——不再有环境变量名单。

    不设外键：会话本身没有独立表、删除是软删（conversation_history.is_active=0），物理上
    并不存在可引用的「会话」行。悬空行是有意的——软删的来源读出来是空的（fetch_* 都过滤
    is_active=1），自动失效；真被恢复又能立刻生效。因此软删会话时也不级联清理这些行。

    **不落库标签快照**：混排时那个 [会话名] 标记取自来源会话**当前**的显示名（见
    get_session_display_titles），来源改名后标记跟着变。存快照就会重演
    conversation_session 那条「名字改了旧名字还在」的毛病。
    """

    __tablename__ = "session_subscription"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    target_session_id = Column(
        String(SESSION_ID_MAX_CHARS), nullable=False, index=True,
        comment="订阅方会话 ID（把别人的历史并进这条会话）",
    )
    source_session_id = Column(
        String(SESSION_ID_MAX_CHARS), nullable=False,
        comment="来源会话 ID（被并入的历史所属会话）",
    )
    created_at = Column(DateTime, nullable=False, server_default=func.now(), comment="建立时间")

    # 唯一约束让「去重」成为结构性的：整体替换退化成一次 DELETE + INSERT，
    # 不会有读改写的竞态，也不可能存出两行一样的 (target, source)。
    __table_args__ = (
        UniqueConstraint(
            "target_session_id", "source_session_id",
            name="uq_session_subscription_target_source",
        ),
    )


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


class FileIndex(Base):
    """已读取文件索引表 file_index：向量化内容的原文溯源 + 变更检测。

    每份被 read_file 读过的文件在此留一行，路径唯一（由 path_hash=sha256(规范化路径) 保证）。
    file_uid 是文件指纹 sha256("{file_path}:{file_size}:{file_mtime}")：重读时指纹相同 → 只刷新
    last_read_at（不重复向量化）；指纹变化（内容/大小/时间戳改变）→ 调用方先按
    file_path 物理清除旧 Chroma 块再重索引。chroma_ids(JSON) 记录该文件全部块。
    """

    __tablename__ = "file_index"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    # file_path 最长 1024 字符，直接在其上建 UNIQUE 会超 MySQL utf8mb4 3072 字节键长上限
    # （1024×4=4096 > 3072，报 1071 Specified key was too long），故唯一键改用路径 sha256 指纹。
    path_hash = Column(String(64), nullable=False, unique=True, comment="sha256(规范化路径) 唯一去重键")
    file_path = Column(String(1024), nullable=False, comment="规范化绝对路径")
    file_name = Column(String(512), nullable=False, comment="文件名")
    file_size = Column(BigInteger, nullable=False, default=0, comment="文件字节数")
    file_mtime = Column(Float, nullable=False, default=0, comment="修改时间戳（秒）")
    file_uid = Column(String(64), nullable=False, comment="sha256(path:size:mtime) 变更指纹")
    content_hash = Column(String(64), nullable=True, comment="提取全文归一化哈希（预留）")
    chunk_count = Column(Integer, nullable=False, default=0, comment="该文件分出的语义块数")
    chroma_ids = Column(JSON, nullable=False, default=list, comment="该文件在 Chroma 中的全部块 id")
    is_active = Column(TINYINT, nullable=False, default=1, comment="是否使用（1=使用中，0=已废除）")
    created_at = Column(DateTime, nullable=False, server_default=func.now(), comment="建行时间")
    updated_at = Column(DateTime, nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")
    last_read_at = Column(DateTime, nullable=True, comment="最近一次读取/索引时间")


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


def _ensure_session_id_column() -> None:
    """给已存在的 conversation_history 表补 session_id 列与索引（幂等）。

    与 _ensure_process_trace_column 同一套路：create_all 只建新表、从不改已有表
    结构，所以补列/补索引都要走显式 DDL，先 inspect 查缺再执行。
    老行该列保持 NULL → 不归属任何会话（多会话上线前的历史不参与检索）。
    索引名用 SQLAlchemy 的默认命名 ix_<表>_<列>，与新建库时 create_all 生成的
    那份保持一致，避免两条路径产生两个名字的重复索引。
    """
    if "conversation_history" not in inspect(engine).get_table_names():
        return  # 新库：create_all 已带该列与索引

    inspector = inspect(engine)
    col_names = {c["name"] for c in inspector.get_columns("conversation_history")}
    index_names = {i["name"] for i in inspector.get_indexes("conversation_history")}

    with engine.begin() as conn:
        if "session_id" not in col_names:
            conn.execute(
                text(
                    "ALTER TABLE conversation_history "
                    f"ADD COLUMN session_id VARCHAR({SESSION_ID_MAX_CHARS}) NULL "
                    "COMMENT '会话 ID（NULL=老数据，不归属任何会话）'"
                )
            )
        # 列与索引分开判断：半途失败/手工补过列的库也能被这里补齐索引
        if "ix_conversation_history_session_id" not in index_names:
            conn.execute(
                text(
                    "CREATE INDEX ix_conversation_history_session_id "
                    "ON conversation_history (session_id)"
                )
            )


# conversation_history 的增量列（列名 → ALTER 片段）。新增列时往这里加一条即可。
# 顺序无要求：每个都是独立的 ADD COLUMN，缺哪个补哪个。
_CONVERSATION_HISTORY_COLUMNS: tuple[tuple[str, str], ...] = (
    (
        "think_content",
        "ADD COLUMN think_content MEDIUMTEXT NULL "
        "COMMENT '本轮 think 节点深度思考全文（多轮拼接）'",
    ),
    (
        "tool_output",
        "ADD COLUMN tool_output MEDIUMTEXT NULL "
        "COMMENT '本轮工具调用（名称+参数）与返回结果文本'",
    ),
    (
        "file_refs",
        "ADD COLUMN file_refs JSON NULL COMMENT '本轮读取到的文件地址（JSON 数组）'",
    ),
    (
        "images",
        "ADD COLUMN images JSON NULL COMMENT '本轮用户发的图片（/images/ 下的文件名列表）'",
    ),
    (
        "is_compressed",
        "ADD COLUMN is_compressed TINYINT NOT NULL DEFAULT 0 "
        "COMMENT '是否已被并入摘要（1=已压缩，不参与上下文组装）'",
    ),
    (
        "is_summary",
        "ADD COLUMN is_summary TINYINT NOT NULL DEFAULT 0 "
        "COMMENT '本行是否为压缩摘要（1=摘要，user_message 留空）'",
    ),
)


def _ensure_conversation_history_columns() -> None:
    """给已存在的 conversation_history 表补齐 _CONVERSATION_HISTORY_COLUMNS（幂等）。

    与 _ensure_process_trace_column / _ensure_session_id_column 同一套路：create_all
    只建新表、从不改已有表结构，故补列走显式 ALTER，先 inspect 查缺再执行。
    各列共用一次 inspect 与一次事务，省掉逐列重复探测。
    补充列（think_content 等）老行保持 NULL / 默认值 → prepare_context 退回只带
    assistant_message（向后兼容）；is_compressed / is_summary 老行填 0，即「正常轮次」。
    """
    if "conversation_history" not in inspect(engine).get_table_names():
        return  # 新库：create_all 已带这些列

    col_names = {c["name"] for c in inspect(engine).get_columns("conversation_history")}
    missing = [(n, ddl) for n, ddl in _CONVERSATION_HISTORY_COLUMNS if n not in col_names]
    if not missing:
        return
    with engine.begin() as conn:
        for _name, ddl in missing:
            conn.execute(text(f"ALTER TABLE conversation_history {ddl}"))


# TEXT 系的容量等级（tinytext 255 字节 → longtext 4GB）。用来判断「这一列够不够宽」。
_TEXT_RANK = {"tinytext": 0, "text": 1, "mediumtext": 2, "longtext": 3}

# 正文列要升到的等级（依据见模型里 user_message 的注释）。
_WANT_MEDIUMTEXT = _TEXT_RANK["mediumtext"]


def _ensure_conversation_history_widened() -> None:
    """把 conversation_history 里「比模型定义窄」的列加宽（幂等）。

    与补列（_ensure_*）同一套路——先查再执行、可反复启动——但判据不同：补列问「有没有」，
    这里问「够不够宽」。两件事必须分开判断，混在一起就会把「列已存在」当成「已就绪」，
    1406 事故正是如此：session_id 一直是 VARCHAR(64)，子 agent 的命名（父id#tool_call_id）
    需要更宽，而没有任何一条路径会去改 64 —— create_all 从不改已有列，
    补列逻辑只在缺列时动手。

    判据走 information_schema 而不是 inspector.get_columns()：VARCHAR 的字符长度与
    TEXT 系的容量落在 CHARACTER_MAXIMUM_LENGTH 同一个字段上（64 / 65535 / 16777215），
    一个数字就能覆盖两种比较，不必去猜 inspector 返回的 SQLAlchemy 类型类名。
    只加宽、从不收窄——收窄只会截断或报错，没有任何收益。无语句可发时直接返回，
    之后的每次启动都在这里秒过。
    """
    if "conversation_history" not in inspect(engine).get_table_names():
        return  # 新库：create_all 已按模型定义建好

    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT COLUMN_NAME, DATA_TYPE, CHARACTER_MAXIMUM_LENGTH "
                "FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = DATABASE() "
                "AND TABLE_NAME = 'conversation_history'"
            )
        ).fetchall()
    kinds = {r[0]: str(r[1] or "").lower() for r in rows}
    lengths = {r[0]: r[2] for r in rows}

    stmts: list[str] = []
    # 会话 id：子会话 id 是「父id#tool_call_id」，旧列宽 64 装不下（见 SESSION_ID_MAX_CHARS）。
    # 改列宽不影响建在该列上的 ix_conversation_history_session_id —— MODIFY 只重定义列本身，
    # 不像 DROP COLUMN + ADD COLUMN 那样把索引一起带走。
    if kinds.get("session_id") == "varchar" and (lengths.get("session_id") or 0) < SESSION_ID_MAX_CHARS:
        stmts.append(
            "ALTER TABLE conversation_history "
            f"MODIFY COLUMN session_id VARCHAR({SESSION_ID_MAX_CHARS}) NULL "
            "COMMENT '会话 ID（NULL=老数据，不归属任何会话）'"
        )
    # 正文两列：TEXT(65535 字节) 对中文只有约 2.1 万字，升到 MEDIUMTEXT。
    # MODIFY 会用给出的定义整体替换原列（注释也一起替换），所以注释必须原样带上。
    for name, comment in (("user_message", "用户输入"), ("assistant_message", "AI 回复（最终答案）")):
        kind = kinds.get(name, "")
        if kind in _TEXT_RANK and _TEXT_RANK[kind] < _WANT_MEDIUMTEXT:
            stmts.append(
                "ALTER TABLE conversation_history "
                f"MODIFY COLUMN {name} MEDIUMTEXT NULL COMMENT '{comment}'"
            )

    if not stmts:
        return
    with engine.begin() as conn:
        for stmt in stmts:
            conn.execute(text(stmt))


def init_db() -> None:
    """建表（幂等）+ 已存在表的增量迁移。应用启动时调用一次。"""
    Base.metadata.create_all(bind=engine)
    _ensure_process_trace_column()
    _ensure_session_id_column()
    _ensure_conversation_history_columns()
    _ensure_conversation_history_widened()  # 必须最后：它假定该有的列都已经存在


def store_conversation(
    user_msg: str,
    assistant_msg: str,
    process_trace: list | None = None,
    session_id: str | None = None,
    think_content: str | None = None,
    tool_output: str | None = None,
    file_refs: list | None = None,
    images: list | None = None,
) -> int | None:
    """将一轮对话（用户输入 + AI 最终回复 + 可选过程记录）写入数据库。

    process_trace 为 workflow 的 trace 列表（有序过程事件），由 JSON 列序列化；
    为 None（老调用方 / 无过程）时存 NULL。
    session_id 标识本轮属于哪个会话；为 None 时存 NULL（不归属任何会话）。
    think_content / tool_output / file_refs 是 process_trace 的规范化投影，供
    prepare_context 重建跨轮上下文；无内容时存 NULL（空串也归为 NULL）。
    images 是用户本轮发的图片文件名列表（/images/ 下），无图时存 NULL。

    return: 新行的自增主键 id。前端要拿它做「修改 / 重新生成」的定位锚点
            （回退时按 id 判定该轮及其之后，见 rewind_session），故 workfow 会把它
            经 done 事件回传给前端。
    """
    with SessionLocal() as session:
        row = ConversationHistory(
            user_message=user_msg,
            assistant_message=assistant_msg,
            process_trace=process_trace,
            session_id=session_id,
            think_content=think_content or None,
            tool_output=tool_output or None,
            file_refs=file_refs or None,
            images=images or None,
        )
        session.add(row)
        session.commit()
        new_id = row.id

    # 首轮定名（见 freeze_derived_title）：会话还没有名字就把此刻显示的派生名写死一行，
    # 此后改名只剩「用户手动改」一条路。放在这里而不是 workflow 里，是因为本函数是
    # conversation_history 唯一的写入口，这是「第一次落库就定名」这条不变量的落点。
    # 单独一层 try：定名是附带动作，失败绝不能牵连「这一轮到底存下了没有」这个事实
    # （父轮的 stored_id 要如实回传，见 workflow.store_context）。
    try:
        freeze_derived_title(session_id)
    except Exception:
        logger.warning(
            "会话首轮定名失败 session=%s（不影响本轮落库）", session_id, exc_info=True
        )
    return new_id


def rewind_session(session_id: str, row_id: int) -> dict:
    """回退：把该会话里「这一轮及其之后」的轮次置 is_active=0。

    服务「修改」与「重新生成」两个动作（见 main.chat_edit / chat_edit_stream）：两者都
    先把当前轮及之后的历史作废，再用新的用户输入重新跑一遍工作流。置 0 之后这些行
    同时从上下文组装（fetch_context_rows）、/history 与侧边栏计数里消失——即「重来」。
    行本身不物理删除：留着可审计，也让误操作还有回旋余地。

    排序键用 (created_at, id) 元组而不是单纯比时间：同一秒内只有 id 能确定先后，
    与 fetch_context_rows / list_sessions 的排序口径一致；只比 created_at 会漏掉或误伤
    同一秒内的兄弟行。MySQL 支持行值比较，SQLAlchemy 的 tuple_ 会生成 (a,b) >= (x,y)。

    **摘要行也在回退范围内**（曾按 is_summary == 0 排除，那是错的）：摘要覆盖的轮次若被
    作废，摘要本身就必须一起走——否则 fetch_context_rows 照样把它喂给模型，模型于是继续
    引用一段用户刚删掉的对话，而这个渗漏在 /history 里完全看不见（摘要行不在那里展示）。
    当初担心「连回退点**之前**的记忆一起丢」是多余的：那些原文行 is_active 仍为 1、照常
    进上下文，只是从压缩版退回原文版（代价是上下文变长，越阈值自然会重新压缩一次）。

    而且 (created_at, id) >= 锚点 这个判据本身就已经分好了两种情况：摘要在它所覆盖的轮次
    **之后**才写入，所以锚点落在覆盖区间内 → 摘要的 created_at 更大 → 一并作废；
    锚点在摘要之后 → 摘要的 created_at 更小 → 不受影响。

    return: {"rewound": 实际作废的行数, "row_id": 锚点 id}
    raise: ValueError —— 锚点行不存在，或不属于该会话（跨会话回退必须挡住）
    """
    with SessionLocal() as session:
        target = (
            session.query(ConversationHistory)
            .filter(
                ConversationHistory.id == row_id,
                ConversationHistory.session_id == session_id,
            )
            .first()
        )
        if target is None:
            raise ValueError(f"轮次不存在或不属于该会话：id={row_id}")

        affected = (
            session.query(ConversationHistory)
            .filter(
                ConversationHistory.session_id == session_id,
                # 刻意不过滤 is_summary：摘要覆盖的轮次被作废时它必须一起走，理由见 docstring
                ConversationHistory.is_active == 1,
                tuple_(
                    ConversationHistory.created_at, ConversationHistory.id
                ) >= (target.created_at, target.id),
            )
            .update({ConversationHistory.is_active: 0}, synchronize_session=False)
        )
        session.commit()

    return {"rewound": int(affected or 0), "row_id": row_id}


def fetch_turn_user_message(session_id: str, row_id: int) -> str | None:
    """取某一轮的用户输入原文（「重新生成」用它重跑工作流，不必信前端回传的内容）。"""
    with SessionLocal() as session:
        row = (
            session.query(ConversationHistory.user_message)
            .filter(
                ConversationHistory.id == row_id,
                ConversationHistory.session_id == session_id,
            )
            .first()
        )
    return row[0] if row is not None else None


def fetch_turn_images(session_id: str, row_id: int) -> list | None:
    """取某一轮用户发的图片文件名列表（「重新生成」时把原来的图一起带上）。"""
    with SessionLocal() as session:
        row = (
            session.query(ConversationHistory.images)
            .filter(
                ConversationHistory.id == row_id,
                ConversationHistory.session_id == session_id,
            )
            .first()
        )
    return list(row[0]) if row is not None and row[0] else None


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


def fetch_history_rows(limit: int = 20, session_id: str | None = None) -> list:
    """检索 is_active=1 的最近 limit 轮，返回结构化行（含过程记录），旧 → 新正序。

    session_id 是会话一致性约束：给了就只取该会话的行，会话之间互不可见；
    为 None 时只取不归属任何会话的行（session_id IS NULL，即多会话上线前的历史）。
    注意这里没有「传 None 取全部」的语义——工作流侧 session_id 恒非空。

    返回每轮一个 dict（结构见 _row_to_dict）。**不过滤 is_compressed**——已压缩的轮次
    照常返回，这样 /history 才能把完整历史交给前端（压缩对用户不可见）。

    **is_summary 行在 SQL 层就排除**，而不是取回来再由调用方跳过：摘要行不是一轮对话，
    若参与 limit 计数，压缩次数一多，limit=30 会越取越少真实轮次。它本身也只喂模型，
    /history 从不展示。返回 dict 里仍带 is_summary 键（此时恒为 0），保持行结构稳定。
    供 /history 还原展示；跨轮上下文组装请改用 fetch_context_rows（它按压缩状态过滤）。
    """
    with SessionLocal() as session:
        query = session.query(ConversationHistory).filter(
            ConversationHistory.is_active == 1,
            ConversationHistory.is_summary == 0,
        )
        if session_id is None:
            query = query.filter(ConversationHistory.session_id.is_(None))
        else:
            query = query.filter(ConversationHistory.session_id == session_id)
        rows = (
            query.order_by(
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
            "think_content": row.think_content,
            "tool_output": row.tool_output,
            "file_refs": row.file_refs,           # JSON 列：同上
            "images": row.images,                 # JSON 列：图片文件名列表，无图为 None
            "is_compressed": int(row.is_compressed or 0),
            "is_summary": int(row.is_summary or 0),
            "created_at": row.created_at,
        }
        for row in reversed(rows)
    ]


def fetch_context_rows(session_id: str) -> list:
    """取某个会话**参与上下文组装**的全部行，摘要在前、其余按时间正序。

    组装条件 = is_active==1 AND is_compressed==0（见 ConversationHistory 的列注释）：
    正常轮次与「唯一那条活跃摘要」都满足，被压掉的轮次和旧摘要都落到集合外。

    **不传 limit**：压缩机制保证活跃行数有界（1 条摘要 + RECENT_ROUNDS_KEEP 轮），
    未触发压缩时行数本身也不大。原先的「最近 20 轮」截断已由压缩取代。

    排序 is_summary DESC 是刻意的：摘要行的 created_at 晚于它概括的那些轮次，单纯按时间
    排会把它塞到历史中间。先按 is_summary 降序把摘要顶到最前，再按时间正序铺开其余轮次。
    """
    with SessionLocal() as session:
        rows = (
            session.query(ConversationHistory)
            .filter(
                ConversationHistory.session_id == session_id,
                ConversationHistory.is_active == 1,
                ConversationHistory.is_compressed == 0,
            )
            .order_by(
                ConversationHistory.is_summary.desc(),
                ConversationHistory.created_at.asc(),
                ConversationHistory.id.asc(),
            )
            .all()
        )
    return [
        {
            "id": row.id,
            "user_message": row.user_message,
            "assistant_message": row.assistant_message,
            "process_trace": row.process_trace,
            "think_content": row.think_content,
            "tool_output": row.tool_output,
            "file_refs": row.file_refs,
            "images": row.images,
            "is_compressed": int(row.is_compressed or 0),
            "is_summary": int(row.is_summary or 0),
            "created_at": row.created_at,
        }
        for row in rows
    ]


def store_compaction(
    session_id: str, summary_text: str, compressed_ids: list[int]
) -> None:
    """一次压缩落库：写入新摘要行 + 把被并入的行标记为已压缩（**单事务**）。

    两步必须同事务：否则中途失败会留下「新摘要已存在但旧行没标记」的状态，
    下一轮两张内容会同时进上下文，摘要与原文重复。

    只写 is_compressed，**不动 is_active**——被压掉的历史仍要能被 /history 与
    /sessions 读到，前端不该因为压缩而丢掉一段对话。
    """
    with SessionLocal() as session:
        session.add(
            ConversationHistory(
                session_id=session_id,
                user_message=None,          # 摘要行没有对应用户输入
                assistant_message=summary_text,
                is_compressed=0,            # 活跃摘要：参与组装
                is_summary=1,
            )
        )
        if compressed_ids:
            session.query(ConversationHistory).filter(
                ConversationHistory.id.in_(compressed_ids)
            ).update(
                {ConversationHistory.is_compressed: 1},
                synchronize_session=False,
            )
        session.commit()


def _like_prefix(session_id: str) -> str:
    """把会话 id 转成「以它开头」的 LIKE 模式串（`<id>#%`），并转义通配符。

    实际 id 是 UUID / 32 位 hex，不含 % _ \\ 三者，但这是要拼进 SQL 模式串的，
    转义一次的成本是零；不转义就等于把 id 当模式用，哪天 id 生成方式一变（比如允许
    用户自定义会话 id）这里就是注入面。配套的 escape="\\" 见 soft_delete_session。
    """
    escaped = session_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"{escaped}#%"


def rename_session(session_id: str, title: str, only_if_unnamed: bool = False) -> bool:
    """设置会话名（upsert：没有就插一行，有就覆盖）。

    幂等 upsert 而不是「先查再决定 insert/update」：session_id 是主键，一个会话至多
    一行，两条分支合并成 get-or-create 就够了，不会撞唯一键。
    顺手把 is_active 置回 1——给已删除的会话改名（理论上前端不会这么干）等于让它复活，
    与其留下「元数据说删了、历史行还活着」的错位，不如让这一列跟历史行的口径一致。

    only_if_unnamed：只在**还没有名字**的会话上写。QQ 插件用它——插件每个进程启动都会
    给 `wechat` 这条会话报一次名，纯覆盖的 upsert 会把用户手动改的名冲掉（这正是
    「改过的名字又变了」的来源之一）。有行就直接返回 False，连软删的行也不复活：
    「这个会话已经有名字了」这个判断不该因为 is_active 而例外。

    return: 是否真的写入了。
    """
    with SessionLocal() as session:
        row = session.get(ConversationSession, session_id)
        if row is None:
            session.add(
                ConversationSession(session_id=session_id, title=title, is_active=1)
            )
        elif only_if_unnamed:
            return False
        else:
            row.title = title
            row.is_active = 1
        session.commit()
        return True


def get_session_title(session_id: str) -> str | None:
    """取这个会话已定死的名字；还没定过（没有行）返回 None。

    与 list_sessions 的「有行就用行」同源，所以返回值就是侧边栏此刻显示的那个名字。
    """
    if not session_id:
        return None
    with SessionLocal() as session:
        row = session.get(ConversationSession, session_id)
    if row is None:
        return None
    return (row.title or "").strip() or None


def _derive_title(user_message: str | None) -> str:
    """把首轮提问派生成侧边栏标题：压缩空白 → 截断 SESSION_TITLE_MAX_CHARS → 补省略号。

    前端的 titleOf() 是同一套规则（同长度、同省略号、同样压缩空白），两处要逐字一致：
    这个名字前端先显示、服务端随后定死（见 freeze_derived_title），差一个字用户就会
    看到刷新后名字变样——那正是这次要修的毛病。
    """
    text = re.sub(r"\s+", " ", user_message or "").strip()
    if not text:
        return "新会话"
    if len(text) > SESSION_TITLE_MAX_CHARS:
        text = text[:SESSION_TITLE_MAX_CHARS] + "…"
    return text


def freeze_derived_title(session_id: str | None) -> bool:
    """首轮定名：给还没有名字的会话把**此刻显示的**派生标题写死一行。

    「名字定下来了」必须是服务端的事实，不能只是前端的约定——否则侧边栏的名字会被三件
    事悄悄改掉：① 派生标题的截断规则前端（20 字无省略号）与后端（30 字加省略号）不一致；
    ② QQ 插件每次进程启动的 upsert 覆盖用户改的名；③ 派生标题取自该会话 min(id) 那一轮，
    而「修改 / 重新生成」会把锚点及其之后的轮次作废（rewind_session），重新生成首轮就
    让 min(id) 前移、名字跟着变。写下一行之后 list_sessions 走「改过名就用改的」那条路，
    这三条一次性全断。

    口径与 list_sessions 的派生路径完全一致（该会话**最早一条活跃非摘要行**的
    user_message），所以本函数只会把用户此刻看到的名字原样固化，绝不改名；有行就返回
    False（用户改过的名、软删会话留下的行都不动）。子会话（id 含 `#`）不是独立会话，
    不参与命名——与 list_sessions 的过滤口径一致。
    """
    if not session_id or "#" in session_id:
        return False
    with SessionLocal() as session:
        if session.get(ConversationSession, session_id) is not None:
            return False
        first = (
            session.query(ConversationHistory.user_message)
            .filter(
                ConversationHistory.session_id == session_id,
                ConversationHistory.is_active == 1,
                ConversationHistory.is_summary == 0,
            )
            .order_by(ConversationHistory.id.asc())
            .first()
        )
        if first is None:
            return False  # 刚被作废（删除 / 回退），没有可派生的首轮
        session.add(
            ConversationSession(
                session_id=session_id, title=_derive_title(first.user_message), is_active=1
            )
        )
        session.commit()
        return True


def soft_delete_session(session_id: str) -> int:
    """软删除整个会话：该会话（含其子会话）的所有历史行 is_active 置 0，返回作废行数。

    「软删」即 is_active=0——与 rewind_session 同一个语义位（1=使用，0=废除），行本身
    留在库里可审计。置 0 之后这些行会同时从三处消失：上下文组装（fetch_context_rows）、
    /history、以及侧边栏聚合（list_sessions 只认 is_active=1），也就是「删除」在用户
    眼里的全部含义。conversation_session 里那一行也跟着置 0（留痕，见该表注释）。

    连子会话一起删：子会话 id 是「父id#tool_call_id」（见 workflow._sub_session_id），
    它们不单独出现在侧边栏，但确实是这条对话的一部分（父对话里那些折叠的子 agent 卡片
    就是它们）。只删父会话的话，这些行仍是 is_active=1，仍会被 prepare_context 读进
    上下文——成了一段「用户以为删掉了、模型却还记得」的残留。
    """
    with SessionLocal() as session:
        affected = (
            session.query(ConversationHistory)
            .filter(
                ConversationHistory.is_active == 1,
                or_(
                    ConversationHistory.session_id == session_id,
                    ConversationHistory.session_id.like(
                        _like_prefix(session_id), escape="\\"
                    ),
                ),
            )
            .update({ConversationHistory.is_active: 0}, synchronize_session=False)
        )
        meta = session.get(ConversationSession, session_id)
        if meta is not None:
            meta.is_active = 0
        session.commit()

    return int(affected or 0)


def list_sessions() -> list:
    """列出所有会话（session_id 非空的 is_active=1 行），按最近活跃倒序。

    会话没有独立表，直接从 conversation_history 聚合：一个 session_id 一条。
    供前端侧边栏渲染。返回：
        [
            {"session_id": "...", "title": "...",
             "updated_at": "..." | None, "turn_count": int},
            ...
        ]
    title 分两种来源：conversation_session 里有行 → 用那一行（用户手动改的名，或首轮落库时
    定死的派生名，见 freeze_derived_title）；没有行才现取该会话最早一轮的 user_message 派生
    （截断 SESSION_TITLE_MAX_CHARS，空则回退「新会话」）。
    老数据（session_id IS NULL）不属于任何会话，因此不会出现在这里。

    软删的会话自然不出现：它那些历史行的 is_active 已为 0，压根进不了下面的聚合。
    """
    with SessionLocal() as session:
        agg = (
            session.query(
                ConversationHistory.session_id.label("session_id"),
                # 最早一轮的 id：id 自增，等价于该会话的首轮，用来取标题
                func.min(ConversationHistory.id).label("first_id"),
                func.max(ConversationHistory.created_at).label("updated_at"),
                func.count().label("turn_count"),
            )
            .filter(
                ConversationHistory.is_active == 1,
                ConversationHistory.session_id.isnot(None),
                # 排除摘要行：它不是一轮对话，不该计入 turn_count。
                # 压缩不改 is_active，所以被压掉的轮次仍计入（它们确实是发生过的一轮），
                # min(id) 也仍指向最初的提问 → 标题不会因压缩而漂移。
                ConversationHistory.is_summary == 0,
                # 排除子 agent 会话。子会话 id 是「父id#tool_call_id」（见 workflow.
                # _sub_session_id），它确实要落库、也要能从 /history 按 id 取到——但那是
                # 父对话里一张折叠卡的内容，不是一条独立对话，摆进侧边栏会让用户看到一堆
                # 自己从没发起过的会话。'#' 是这里唯一的判据，父会话 id 是 UUID，不含它。
                ~ConversationHistory.session_id.contains("#"),
            )
            .group_by(ConversationHistory.session_id)
            .order_by(func.max(ConversationHistory.created_at).desc())
            .all()
        )
        if not agg:
            return []
        # 一次查出所有首轮的用户输入，避免按会话逐个查询（N+1）
        title_rows = (
            session.query(ConversationHistory.id, ConversationHistory.user_message)
            .filter(ConversationHistory.id.in_([r.first_id for r in agg]))
            .all()
        )
        # 会话名同样一次查完（一张表、一次 IN 查询）。没有对应的行 = 这个会话还没定过名
        # （既没被用户改过，也没走过首轮定名），标题仍需按首轮提问现派生。
        named_rows = (
            session.query(ConversationSession.session_id, ConversationSession.title)
            .filter(ConversationSession.session_id.in_([r.session_id for r in agg]))
            .all()
        )
    titles = {row.id: row.user_message for row in title_rows}
    custom_titles = {
        row.session_id: (row.title or "").strip() for row in named_rows
    }

    sessions = []
    for row in agg:
        # 有行就用那一行（原样，不再截断加省略号——用户自己写的名字截掉反而像 bug，
        # 而首轮定名写进去的派生名本来就已按 _derive_title 收过尾；长度上限已在
        # 改名入口按 SESSION_NAME_MAX_CHARS 卡住）。
        custom = custom_titles.get(row.session_id)
        if custom:
            title = custom
        else:
            title = _derive_title(titles.get(row.first_id))
        sessions.append(
            {
                "session_id": row.session_id,
                "title": title,
                "updated_at": row.updated_at.isoformat()
                if row.updated_at is not None
                else None,
                "turn_count": row.turn_count,
            }
        )
    return sessions


# ── 会话订阅表 session_subscription 的数据访问（见 workflow._merge_rows）─────
# 这张表是「通道」的来源，读它的地方只有一个：组装上下文前的 _merge_specs_for。
# 它把关的是每轮父对话的热路径，所以按 target_session_id 走索引区间扫一次就够。


def get_session_subscriptions(target_session_id: str) -> list[str]:
    """取 target 会话订阅的来源会话 id，按建立顺序（表主键）返回。

    只读不判存在性：来源会话还没写过任何东西也照样返回——空来源在取数那一步自然没有
    内容可得，不需要在这里过滤（真过滤了，QQ 插件还没跑起来时反而勾不上）。
    """
    target = (target_session_id or "").strip()
    if not target:
        return []
    with SessionLocal() as session:
        rows = (
            session.query(SessionSubscription.source_session_id)
            .filter(SessionSubscription.target_session_id == target)
            .order_by(SessionSubscription.id.asc())
            .all()
        )
    return [row[0] for row in rows]


def set_session_subscriptions(target_session_id: str, source_ids: list[str]) -> list[str]:
    """整体替换 target 会话的订阅集合，返回真正落库的集合。

    「整体替换」而不是增删：前端的勾选窗提交的是完整状态，替换式幂等、没有顺序语义、
    也不可能存出与用户所见不一致的半截状态。清洗掉空串、自己订阅自己、重复项。
    删除与插入在同一个事务里一次提交，中途失败不会留下半个集合。
    """
    target = (target_session_id or "").strip()
    if not target:
        return []
    cleaned: list[str] = []
    for raw in source_ids or []:
        sid = (raw or "").strip()
        if sid and sid != target and sid not in cleaned:
            cleaned.append(sid)
    with SessionLocal() as session:
        session.query(SessionSubscription).filter(
            SessionSubscription.target_session_id == target
        ).delete(synchronize_session=False)
        if cleaned:
            session.add_all(
                [
                    SessionSubscription(target_session_id=target, source_session_id=sid)
                    for sid in cleaned
                ]
            )
        session.commit()
    return cleaned


def get_session_display_titles(session_ids: list[str]) -> dict[str, str]:
    """批量取这些会话**此刻**的显示名，口径与 list_sessions 完全一致。

    有 conversation_session 行就用那一行（用户改的名或首轮定名），没有就取该会话最早
    一条活跃非摘要行的 user_message 过 _derive_title。一次 IN 查询拿完，避免混排时
    按来源逐个查询（N+1）。

    取不到名字的会话**不出现在返回值里**（不是给个空串）——调用方据此回退成会话 id，
    这比让调用方去分辨「空串 vs 没有」少一处出错的地方。
    """
    ids = [sid for sid in dict.fromkeys(session_ids or []) if sid]
    if not ids:
        return {}
    with SessionLocal() as session:
        named = (
            session.query(ConversationSession.session_id, ConversationSession.title)
            .filter(ConversationSession.session_id.in_(ids))
            .all()
        )
        titles = {
            row.session_id: (row.title or "").strip()
            for row in named
            if (row.title or "").strip()
        }
        misses = [sid for sid in ids if sid not in titles]
        if misses:
            firsts = (
                session.query(
                    ConversationHistory.session_id.label("session_id"),
                    func.min(ConversationHistory.id).label("first_id"),
                )
                .filter(
                    ConversationHistory.session_id.in_(misses),
                    ConversationHistory.is_active == 1,
                    ConversationHistory.is_summary == 0,
                )
                .group_by(ConversationHistory.session_id)
                .all()
            )
            if firsts:
                messages = {
                    row.id: row.user_message
                    for row in session.query(
                        ConversationHistory.id, ConversationHistory.user_message
                    )
                    .filter(ConversationHistory.id.in_([r.first_id for r in firsts]))
                    .all()
                }
                for row in firsts:
                    titles[row.session_id] = _derive_title(messages.get(row.first_id))
    return titles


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


# ── 文件索引表 file_index 的数据访问 ─────────────────────────────


def _path_hash(file_path: str) -> str:
    """路径唯一键：sha256(规范化绝对路径) 的 hex 摘要。"""
    return hashlib.sha256(file_path.encode("utf-8")).hexdigest()


def get_file_index_by_path(file_path: str):
    """按规范化路径取文件索引行（is_active=1），找不到返回 None。"""
    phash = _path_hash(file_path)
    with SessionLocal() as session:
        return (
            session.query(FileIndex)
            .filter(FileIndex.path_hash == phash, FileIndex.is_active == 1)
            .first()
        )


def upsert_file_index(
    file_path: str,
    file_name: str,
    file_size: int,
    file_mtime: float,
    file_uid: str,
    chunk_count: int = 0,
    chroma_ids: list | None = None,
    content_hash: str | None = None,
) -> None:
    """存在则整行更新（含 last_read_at），否则插入。文件索引完成后调用。

    路径唯一由 path_hash=sha256(file_path) 保证，直接按哈希 upsert：
    指纹不变时调用方也会借此刷新 last_read_at。
    """
    now = datetime.now()
    phash = _path_hash(file_path)
    with SessionLocal() as session:
        row = (
            session.query(FileIndex)
            .filter(FileIndex.path_hash == phash)
            .first()
        )
        if row is None:
            session.add(
                FileIndex(
                    path_hash=phash,
                    file_path=file_path,
                    file_name=file_name,
                    file_size=file_size,
                    file_mtime=file_mtime,
                    file_uid=file_uid,
                    content_hash=content_hash,
                    chunk_count=chunk_count,
                    chroma_ids=chroma_ids or [],
                    is_active=1,
                    last_read_at=now,
                )
            )
        else:
            row.file_name = file_name
            row.file_size = file_size
            row.file_mtime = file_mtime
            row.file_uid = file_uid
            if content_hash is not None:
                row.content_hash = content_hash
            row.chunk_count = chunk_count
            row.chroma_ids = chroma_ids or []
            row.is_active = 1
            row.last_read_at = now
        session.commit()


def cleanup_file_index(days: int = 30) -> list:
    """物理删除「最近一次读取/索引」早于 days 天的 file_index 行。

    返回被删行的 file_path 列表——调用方据此按 file_path 清除对应 Chroma 块，
    保持 DB 与向量库一致。启动时调用（定时清理钩子）。
    """
    cutoff = datetime.now() - timedelta(days=days)
    with SessionLocal() as session:
        rows = (
            session.query(FileIndex)
            .filter(FileIndex.last_read_at < cutoff)
            .all()
        )
        paths = [row.file_path for row in rows]
        for row in rows:
            session.delete(row)
        session.commit()
        return paths
