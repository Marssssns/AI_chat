"""FastAPI 入口：定义 /chat 路由并启动服务。

启动（在 backend 目录下运行）：
    uvicorn main:app --host 127.0.0.1 --port 8000
"""

import asyncio
import hashlib
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import (
    DEFAULT_MEMORY_SOURCE,
    DEFAULT_MEMORY_TOPIC,
    LONG_TERM_MAX_LEN,
    RAG_CLEANUP_DAYS,
    RAG_ENABLED,
)
from backend.database import (
    cleanup_long_term,
    fetch_history_rows,
    find_long_term_by_hash,
    init_db,
    list_long_term_memories,
    reactivate_long_term,
    soft_delete_long_term,
    store_long_term,
)
from backend.rag.chroma_store import get_chroma_store
from backend.rag.chunker import get_chunker
from backend.rag.embeddings import get_embedder
from backend.sse import HEARTBEAT, sse_frame
from backend.workflow import build_workflow

logger = logging.getLogger(__name__)


def _preload_rag_models() -> None:
    """启动时把两个 RAG 嵌入模型载入内存（预热懒加载单例）。

    预热失败只记日志、不阻断启动——届时会在首次使用记忆时按原懒加载路径
    再尝试一次（同样的失败那时才会真实暴露，例如模型被删除/断网）。
    """
    for label, loader in (
        ("向量模型 bge-large(存/检索)", get_embedder),
        ("分句模型 bge-small(语义分块)", get_chunker),
    ):
        try:
            loader()
            logger.info("RAG 模型预热完成：%s", label)
        except Exception:
            logger.exception("RAG 模型预热失败：%s，将延迟到首次使用时加载", label)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动时建表（幂等）、执行长期记忆清理，并异步编译 LangGraph 工作流。

    LangGraph 工作流需要连接 MCP 文件服务器获取工具（异步操作），
    因此放到 lifespan 里构建一次，编译结果挂在 app.state.workflow 供请求复用。
    MCP 连接失败会在此抛出，导致应用启动失败（需求约定）。
    """
    init_db()
    if RAG_ENABLED:
        cleanup_long_term(days=RAG_CLEANUP_DAYS)
        logger.info("长期记忆清理完成（%s 天内软删除记录已物理清除）", RAG_CLEANUP_DAYS)

    # 编译 LangGraph 工作流（进程启动时编译一次，后续请求复用）
    app.state.workflow = await build_workflow()
    logger.info("LangGraph 工作流构建完成（含 MCP 文件读取工具）")

    if RAG_ENABLED:
        _preload_rag_models()   # 预热两个嵌入模型，消除首次使用记忆的加载卡顿
    yield


app = FastAPI(title="AI 对话系统", lifespan=lifespan)

# ── CORS 配置：允许前端跨域调用 ───────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # 允许所有来源；生产环境建议收紧为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 前端第三方库目录（marked / highlight.js / DOMPurify，本地 vendor，离线可用）
FRONTEND_VENDOR = Path(__file__).resolve().parent.parent / "frontend" / "vendor"
if FRONTEND_VENDOR.is_dir():
    app.mount("/vendor", StaticFiles(directory=FRONTEND_VENDOR), name="vendor")

# 前端静态页面路径（backend/../frontend/index.html）
FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@app.get("/")
def index():
    """在浏览器访问根路径时，直接返回前端页面。"""
    return FileResponse(FRONTEND_INDEX)


class ChatRequest(BaseModel):
    """前端请求体。"""

    message: str


@app.post("/chat")
async def chat(req: ChatRequest, request: Request) -> dict:
    """对话接口：接收消息 → 调用工作流 → 返回 AI 回复。

    非流式接口：等待大模型完整生成后一次性返回。
    工作流在启动时（lifespan）异步编译，存放于 request.app.state.workflow。
    """
    # 1. 创建初始状态
    initial_state = {"user_message": req.message}

    # 2. 异步调用 LangGraph 工作流（内部会组装历史、调用模型、执行 MCP/检索工具、写入历史）
    result = await request.app.state.workflow.ainvoke(initial_state)

    # 3. 取出 ai_response 返回
    return {"response": result.get("ai_response", "")}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """SSE 流式对话接口：思考(thinking) → 工具(tool_call/tool_result) → 答案(message) → done。

    与 /chat 共用同一个工作流，区别是：
      1. 每请求建一个 asyncio.Queue，把 emit 回调经 config.configurable 注入工作流节点；
      2. 工作流在后台任务里 ainvoke，节点边流式执行边把事件压入队列；
      3. StreamingResponse 的异步生成器消费队列，逐帧 `event:…/data:…` 下发；
      4. 图正常跑完推 done；异常推 error+done 而非断开；客户端断开则取消后台任务。
    心跳：队列超过 15s 无事件（长工具/长延迟）时下发 SSE 注释帧保活，不改事件契约。
    """
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: str, payload: dict) -> None:
        await queue.put((event, payload))

    # 每请求独立 emitter；不经 state，避免污染可序列化状态
    run_config = {"configurable": {"emit": emit}}

    async def run_graph() -> None:
        """驱动工作流；无论成败都以 error(+done) 或 done 收尾，保证流不悬空。"""
        try:
            result = await request.app.state.workflow.ainvoke(
                {"user_message": req.message}, config=run_config
            )
            await emit("done", {"response": result.get("ai_response", "")})
        except asyncio.CancelledError:
            raise  # 客户端断开：取消向上传播，让工具/LLM 调用一并停止
        except Exception as exc:
            logger.exception("chat/stream 工作流执行失败")
            await emit("error", {"message": str(exc)})
            await emit("done", {"response": ""})

    task = asyncio.create_task(run_graph())

    async def event_source():
        try:
            while True:
                try:
                    event, payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield HEARTBEAT  # 长工具/长延迟期间的保活注释帧
                    continue
                yield sse_frame(event, payload)
                if event == "done":
                    break
        finally:
            # 客户端断开 / 生成器提前退出时取消后台图任务，避免孤立请求继续跑
            if not task.done():
                task.cancel()
                try:
                    await task
                except Exception:
                    pass

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 关闭反向代理缓冲，保证逐字下发
        },
    )


@app.get("/history")
def chat_history(limit: int = Query(30, ge=1, le=200)) -> list:
    """最近对话记录，供前端刷新后恢复聊天历史（含思考/工具过程，结构化还原）。

    limit 以「轮」计（1 轮 = 用户 + AI 一条记录）；过滤掉没有有效回复的行。
    返回每轮一个对象，process_trace 为 null（老数据）或事件数组：
        [
            {"user_message": "...", "assistant_message": "...",
             "process_trace": [...] | None, "created_at": "..."},
            ...
        ]
    """
    return [
        {
            "user_message": row["user_message"],
            "assistant_message": row["assistant_message"],
            "process_trace": row["process_trace"],
            "created_at": row["created_at"].isoformat()
            if row["created_at"] is not None
            else None,
        }
        for row in fetch_history_rows(limit)
        if (row["assistant_message"] or "").strip()
    ]


# ── 前端静态页面路径（backend/../frontend/memory.html）──────────────
FRONTEND_MEMORY = Path(__file__).resolve().parent.parent / "frontend" / "memory.html"


@app.get("/memory")
def memory_page():
    """在浏览器访问 /memory 时，返回长期记忆存储页面。"""
    return FileResponse(FRONTEND_MEMORY)


class MemoryStoreRequest(BaseModel):
    """前端存储长期记忆的请求体。source/topic 可选，留空使用默认值。"""

    content: str
    source: str = ""
    topic: str = ""


def _normalize_content(text: str) -> str:
    """归一化内容（用于去重哈希）：去首尾空白、压缩连续空白与空行为单个空格。"""
    text = re.sub(r"\s+", " ", text.strip())
    return text


# 使用 FastAPI 的装饰器声明一个 POST 路由，路径为 /store-memory
@app.post("/store-memory")
# 定义路由处理函数 store_memory，接收一个 MemoryStoreRequest 类型的请求体，返回字典
def store_memory(req: MemoryStoreRequest) -> dict:
    # 函数的文档字符串，简要说明整个流程
    """手动存库：校验 → 去重 → 语义分块 → 写入 Chroma → 记录 MySQL。"""

    # 从请求体中获取 content 字段，如果为 None 则用空字符串，然后去除首尾空白
    raw = (req.content or "").strip()
    # 如果去除空白后的内容为空，抛出 400 错误，提示内容不能为空
    if not raw:
        raise HTTPException(status_code=400, detail="内容不能为空")

    # 如果内容长度超过预设的最大长度限制，抛出 400 错误
    if len(raw) > LONG_TERM_MAX_LEN:
        # 抛出异常，错误信息中包含当前允许的最大长度
        raise HTTPException(
            status_code=400,
            detail=f"内容过长（超过 {LONG_TERM_MAX_LEN} 字），请拆分后分批保存",
        )

    # 获取 source 字段，如果为空则使用默认来源；同样去除空白
    source = (req.source or "").strip() or DEFAULT_MEMORY_SOURCE
    # 获取 topic 字段，如果为空则使用默认主题；去除空白
    topic = (req.topic or "").strip() or DEFAULT_MEMORY_TOPIC

    # 计算内容归一化后的 SHA-256 哈希，用于去重校验
    content_hash = hashlib.sha256(_normalize_content(raw).encode("utf-8")).hexdigest()
    # 根据内容哈希在数据库中查找是否已存在相同的记录
    existing = find_long_term_by_hash(content_hash)

    # 如果已有记录且处于激活状态（is_active == 1），说明内容已存在且未被删除
    if existing is not None and existing.is_active == 1:
        # 直接返回重复状态，包括已存在记录的 id 和分块数，不进行后续处理
        return {
            "status": "duplicate",
            "id": existing.id,
            "chunk_count": existing.chunk_count,
            "message": "该内容已存在于长期记忆库，未重复保存",
        }

    # 获取语义分块器实例（单例）
    chunker = get_chunker()
    # 使用分块器将原始内容切割成多个 Document 对象，同时携带 source 和 topic 元数据
    docs = chunker.chunk_documents(raw, source=source, topic=topic)

    # 获取 Chroma 向量存储实例（单例）
    store = get_chroma_store()
    # 将文档写入 Chroma，返回每个分块对应的唯一 ID 列表
    chroma_ids = store.add_documents(docs)

    # 开始数据库事务相关操作，使用 try 捕获可能的异常
    try:
        # 如果已有记录但处于软删除状态（is_active == 0）
        if existing is not None and existing.is_active == 0:
            # 调用 reactivate_long_term 重新激活旧记录，并更新其分块信息
            # 复用原记录避免唯一键冲突
            reactivate_long_term(
                memory_id=existing.id,
                source=source,
                topic=topic,
                content=raw,
                chunk_count=len(docs),
                chroma_ids=chroma_ids,
            )
            # 设置 memory_id 为原有记录的 id
            memory_id = existing.id
        else:
            # 否则是全新内容，调用 store_long_term 创建新记录
            memory_id = store_long_term(
                source=source,
                topic=topic,
                content=raw,
                chunk_count=len(docs),
                content_hash=content_hash,
                chroma_ids=chroma_ids,
            )
    except Exception:
        # 如果数据库写入失败，执行补偿操作：删除刚才写入 Chroma 的向量数据
        store.delete_by_ids(chroma_ids)
        # 重新抛出异常，让上层处理
        raise

    # 返回成功结果，包含新记录 id、分块数量和提示信息
    return {
        "status": "ok",
        "id": memory_id,
        "chunk_count": len(docs),
        "message": f"已保存长期记忆，共 {len(docs)} 个分块",
    }


@app.get("/memories")
def list_memories(active: bool = Query(True)):
    """列出长期记忆记录（管理接口）。"""
    rows = list_long_term_memories(active_only=active)
    return [
        {
            "id": r.id,
            "source": r.source,
            "topic": r.topic,
            "chunk_count": r.chunk_count,
            "is_active": r.is_active,
            "created_at": r.created_at,
            "updated_at": r.updated_at,
        }
        for r in rows
    ]


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: int) -> dict:
    """删除长期记忆：先软删 MySQL（is_active=0），再按 chroma_ids 物理清除 Chroma 向量。"""
    try:
        chroma_ids = soft_delete_long_term(memory_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    try:
        get_chroma_store().delete_by_ids(chroma_ids)
    except Exception as exc:
        # MySQL 已置废，Chroma 删除失败仅记日志，不影响接口返回值
        logger.error("删除 Chroma 向量失败 id=%s: %s", memory_id, exc, exc_info=True)

    return {"status": "deleted", "id": memory_id}
