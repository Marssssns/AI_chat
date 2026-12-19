"""FastAPI 入口：定义 /chat 路由并启动服务。

启动（在 backend 目录下运行）：
    uvicorn main:app --host 127.0.0.1 --port 8000
"""

import asyncio
import hashlib
import logging
import os
import re
import secrets
import socket
import subprocess
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout
from langgraph.types import Command
from pydantic import BaseModel, Field

from backend.config import (
    DEFAULT_MEMORY_SOURCE,
    DEFAULT_MEMORY_TOPIC,
    IMAGE_DIR,
    LONG_TERM_MAX_LEN,
    MINDMAP_OUTPUT_DIR,
    RAG_CLEANUP_DAYS,
    RAG_ENABLED,
    TOOL_APPROVAL_ENABLED,
    TRACE_REPLAY_ENABLED,
    VIKING_AUTORECALL_ENABLED,
)
from backend.database import (
    SESSION_NAME_MAX_CHARS,
    cleanup_file_index,
    cleanup_long_term,
    fetch_history_rows,
    fetch_turn_images,
    fetch_turn_user_message,
    find_long_term_by_hash,
    get_session_display_titles,
    get_session_subscriptions,
    get_session_title,
    init_db,
    list_long_term_memories,
    list_sessions,
    reactivate_long_term,
    rename_session,
    rewind_session,
    set_session_subscriptions,
    soft_delete_long_term,
    soft_delete_session,
    store_long_term,
)
from backend.rag.chroma_store import SOURCE_TYPE_USER_MEMORY, get_chroma_store
from backend.rag.chunker import get_chunker
from backend.rag.embeddings import get_embedder
from backend.sse import HEARTBEAT, sse_frame
from backend.workflow import CHANNEL_WEB, build_workflow, history_file_texts

logger = logging.getLogger(__name__)

# 应用自己的日志（本模块与 backend.* 各模块的 logger.info/warning/exception）默认无处可去：
# uvicorn 只给自己的 logger 配 handler 且 propagate=False，root 没有 handler，
# 于是 INFO 被 Python 的 lastResort 兜底（只认 WARNING 及以上）全部丢掉——
# 启动日志里「工作流构建完成」「长期记忆清理完成」「RAG 模型预热」等一行都看不到。
# 这里给 root 挂一个 handler，让 backend.* 的日志真正落到 stderr。
# 不会与 uvicorn 的日志重复：那些 logger 的 propagate 为 False，不会冒泡到 root。
# basicConfig 在 root 已有 handler 时是空操作，故重复导入不会叠加 handler。
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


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


def _preload_viking_reranker() -> None:
    """启动时预热资料库的重排模型。

    只在自动检索开着的时候预热：那是个两 GB 的模型，不开自动检索就没人会用到它，
    白占两 GB 内存、白等十几秒启动。关着的时候保持懒加载，真要用时再载。
    """
    if not VIKING_AUTORECALL_ENABLED:
        return
    try:
        from backend.viking.retrieve import get_reranker

        get_reranker()
        logger.info("资料库重排模型预热完成")
    except Exception:
        logger.exception("资料库重排模型预热失败，将延迟到首次检索时加载")


# ── AstrBot：后端启动时一并拉起（QQ 通道靠它收消息）───────────────────
# QQ 那边要靠 AstrBot 收消息再转给本后端，两个进程分开起很容易漏掉一个，所以这里顺手拉起来。
#
# **必须走带单实例锁的 run_astrbot.py，不能直接 Popen(main.py)**：本后端用 uvicorn --reload
# 跑，每热重载一轮都会重跑一遍 lifespan；直接跑 main.py 会让 AstrBot 实例越堆越多，而多个
# 实例抢同一个 QQ 连接会重复回复。锁由 AstrBot 进程自己持有，所以这里的重复调用是幂等的。
ASTRBOT_HOME = Path(__file__).resolve().parent.parent / "AstrBot"
ASTRBOT_PYTHON = ASTRBOT_HOME / "AstrBot" / "venv" / "Scripts" / "python.exe"
ASTRBOT_LAUNCHER = ASTRBOT_HOME / "run_astrbot.py"
ASTRBOT_LOCK = ASTRBOT_HOME / ".astrbot_aichat.lock"


def _start_astrbot() -> None:
    """拉起 AstrBot（幂等）。所有「不启动」的出口都只记日志，绝不拖垮后端。

    设 AICHAT_NO_ASTRBOT=1 可整体跳过——例如只想跑后端做接口测试、或想自己
    单独开一个 AstrBot 窗口调试时。
    """
    if os.environ.get("AICHAT_NO_ASTRBOT") == "1":
        logger.info("AICHAT_NO_ASTRBOT=1，跳过 AstrBot 启动")
        return

    missing = [p for p in (ASTRBOT_LAUNCHER, ASTRBOT_PYTHON) if not p.is_file()]
    if missing:
        logger.warning("未找到 AstrBot（缺 %s），跳过启动；QQ 通道将不可用", missing[0])
        return

    # 先探一次锁：已经在跑就别再开一个控制台，否则每轮热重载都会闪一个窗口出来。
    # 探测完立刻释放，好让随后拉起的子进程自己去持有它。
    # （探测与子进程真正拿锁之间有极小的空窗，最坏情况是两个实例同时起、其中一个拿不到
    #   锁自行退出——真正的裁决者始终是子进程手里那把锁，这里只是省掉一次无谓的进程创建。）
    probe = FileLock(str(ASTRBOT_LOCK))
    try:
        probe.acquire(timeout=0)
    except Timeout:
        logger.info("AstrBot 已在运行，跳过启动")
        return
    else:
        # 只探不占：立刻放掉，让下面拉起的子进程自己去持有它。用 else 而不是 finally，
        # 是因为 Timeout 时 acquire 已经回滚过状态，再 release 会抛 LockException。
        probe.release()

    try:
        # CREATE_NEW_CONSOLE：给 AstrBot 一个独立窗口。这样它的日志不会和 uvicorn 的
        # 混在一起，Ctrl+C 也能单独关它。非 Windows 上取不到这个常量，退回 0。
        subprocess.Popen(
            [str(ASTRBOT_PYTHON), str(ASTRBOT_LAUNCHER)],
            cwd=str(ASTRBOT_HOME),
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
        logger.info("AstrBot 已拉起（独立窗口），QQ 通道稍后就绪")
    except Exception:
        logger.exception("启动 AstrBot 失败；QQ 通道将不可用")


# ── NapCat：后端启动时一并拉起（QQ 客户端要注入 NapCat 才收得到消息）───
# 整条链路是「QQ → NapCat 注入 → 反向 WS 连 AstrBot(6199) → 本后端」，NapCat 没起
# 就等于断在第一步；跟 AstrBot 一样，开服顺手拉起来。
#
# 走 NapCat 自带的 launcher.bat：注入 QQ 要管理员权限，它会自己弹 UAC，然后开一个
# Windows Terminal 跑注入——NapCat 的日志就在那个窗口里。带上 `-q QQ号` 走快速登录；
# 没配 NAPCAT_QQ 就不带这个参数，退回扫码登录。
#
# **不能每轮热重载都起一次**：NapCat 注入的 QQ 是常驻 GUI 进程，重启它等于把人踢下线。
# 所以已经在跑就直接跳过——uvicorn --reload 每改一次代码都会重跑 lifespan，不跳过的话
# 会反复弹 UAC、反复抢登录。判断依据是 NapCatWinBootMain.exe（launcher 的后端进程，
# 只有 NapCat 注入的实例才带它）：本机还常驻着别的 QQ 账号（SnowLuma 那套），只看
# 「QQ.exe 在不在」会永远判成已在运行、NapCat 反而拉不起来。
NAPCAT_HOME = Path(os.environ.get("NAPCAT_HOME") or r"D:\NapCat")
NAPCAT_LAUNCHER = NAPCAT_HOME / "launcher.bat"
NAPCAT_QQ = (os.environ.get("NAPCAT_QQ") or "").strip()


def _napcat_running() -> bool:
    """NapCat 注入的实例是否在跑（以 NapCatWinBootMain.exe 为准）。

    查询失败时按「没在跑」处理——宁可多试一次，也别卡住启动。
    """
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq NapCatWinBootMain.exe", "/NH"],
            capture_output=True,
            text=True,
        ).stdout
    except Exception:
        logger.warning("查询 NapCatWinBootMain.exe 进程失败，按未运行处理", exc_info=True)
        return False
    return "NapCatWinBootMain.exe" in out


def _start_napcat() -> None:
    """拉起 NapCat（即 QQ）。设 AICHAT_NO_NAPCAT=1 可整体跳过。

    本后端通常不是管理员，launcher.bat 会自己弹 UAC 再提权；拒绝 UAC 的话脚本
    静默退出，这里看不到失败——NapCat 有没有起来，以那个 Windows Terminal 窗口为准。
    """
    if os.environ.get("AICHAT_NO_NAPCAT") == "1":
        logger.info("AICHAT_NO_NAPCAT=1，跳过 NapCat 启动")
        return
    if not NAPCAT_LAUNCHER.is_file():
        logger.warning("未找到 NapCat 启动器 %s，跳过；QQ 通道将不可用", NAPCAT_LAUNCHER)
        return
    if _napcat_running():
        logger.info("NapCat 实例已在运行，跳过启动")
        return

    cmd = ["cmd", "/c", str(NAPCAT_LAUNCHER)]
    if NAPCAT_QQ:
        cmd += ["-q", NAPCAT_QQ]
    else:
        logger.info("未配置 NAPCAT_QQ，本次 NapCat 走扫码登录")

    try:
        # CREATE_NEW_CONSOLE：给自己一个独立窗口。后端本来不是管理员时，这个窗口只
        # 负责弹 UAC；后端本身就是管理员时，NapCat 直接在这里跑，日志也就看得见。
        subprocess.Popen(
            cmd,
            cwd=str(NAPCAT_HOME),
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
        logger.info("NapCat 已拉起（QQ %s），登录完成后会自动连上 AstrBot", NAPCAT_QQ or "扫码")
    except Exception:
        logger.exception("启动 NapCat 失败；QQ 通道将不可用")


# ── LM Studio：后端启动时一并拉起（开机顺手起一个本地模型服务）────────
# 心跳已不调它（2026-10-27 决定），这里保留单纯是为了开机少一步手动操作。
#
# 走 `lms server start`（官方 CLI）而不是直接开 GUI：GUI 是 Electron 应用，从
# uvicorn 这个进程里 spawn 出来后活不过几秒（Start-Process / cmd start / --headless
# 都试过），而且这里只需要那个 OpenAI 兼容接口，界面反而不需要。
LMS_CLI = Path(os.environ.get("LMS_CLI") or (Path.home() / ".lmstudio" / "bin" / "lms.exe"))
LM_STUDIO_PORT = 1234


def _port_open(port: int) -> bool:
    """探一下本机端口有没有人在听。同步阻塞 0.5 秒上限，只在启动时用一次。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _start_lm_studio() -> None:
    """拉起 LM Studio 的本地服务（幂等）。失败只记日志，不拖垮后端。

    设 AICHAT_NO_LMSTUDIO=1 可整体跳过——例如想自己手动开 GUI 调试时。
    """
    if os.environ.get("AICHAT_NO_LMSTUDIO") == "1":
        logger.info("AICHAT_NO_LMSTUDIO=1，跳过 LM Studio 启动")
        return

    if _port_open(LM_STUDIO_PORT):
        logger.info("LM Studio 服务已在运行（端口 %s），跳过启动", LM_STUDIO_PORT)
        return

    if not LMS_CLI.is_file():
        logger.warning("未找到 lms CLI（%s），跳过启动；心跳判断层将不可用", LMS_CLI)
        return

    try:
        # 不等待：server 可能要几秒才起来，心跳那边自然会重试下一轮。
        subprocess.Popen(
            [str(LMS_CLI), "server", "start"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        logger.info("LM Studio 服务已拉起（端口 %s）", LM_STUDIO_PORT)
    except Exception:
        logger.exception("启动 LM Studio 失败；本机需要本地模型时请手动拉起")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动时建表（幂等）、执行长期记忆清理，并异步编译 LangGraph 工作流。

    LangGraph 工作流需要连接 MCP 文件服务器获取工具（异步操作），
    因此放到 lifespan 里构建一次，编译结果挂在 app.state.workflow 供请求复用。
    MCP 连接失败会在此抛出，导致应用启动失败（需求约定）。
    """
    # 放在最前：AstrBot 要花几秒才连上 QQ，先把它甩出去，让它和下面的建表、工作流编译
    # 并行跑。它是纯 fire-and-forget，不 await——AstrBot 起不来不该拖住后端。
    _start_astrbot()
    # NapCat（QQ 客户端）也甩出去：扫码/快速登录要人花时间，不能让后端干等。
    # 它连的是 AstrBot 的 6199，而 AstrBot 刚被甩出去、可能还没开始监听；
    # NapCat 的 ws 客户端会自己重连，不必在这里等它。
    _start_napcat()
    # 同上：LM Studio 的 server 也要几秒才就绪，先甩出去，别挡后面的建表和工作流编译。
    # 判断层 / 整理层每轮都会重连，起来晚一点不影响。
    _start_lm_studio()

    init_db()
    if RAG_ENABLED:
        cleanup_long_term(days=RAG_CLEANUP_DAYS)
        logger.info("长期记忆清理完成（%s 天内软删除记录已物理清除）", RAG_CLEANUP_DAYS)

        # 文件索引 TTL：清掉过期行，并同步清除对应 Chroma 文件块，保持 DB 与向量库一致
        stale_paths = cleanup_file_index(days=RAG_CLEANUP_DAYS)
        store = get_chroma_store()
        for p in stale_paths:
            try:
                store.delete_by_where({"file_path": p})
            except Exception:
                logger.exception("清理过期文件 Chroma 块失败 file_path=%s", p)
        if stale_paths:
            logger.info("文件索引清理完成：%s 天未读的文件已清除 %s 个", RAG_CLEANUP_DAYS, len(stale_paths))

    # 编译 LangGraph 工作流（进程启动时编译一次，后续请求复用）
    app.state.workflow = await build_workflow()
    # 取出图上的 checkpointer 备用：每轮跑完要把该 thread 的检查点删掉，否则整个对话
    # 历史的每一轮都会留在内存里（delete_file 的 interrupt 依赖它，见 workflow.build_workflow）。
    app.state.checkpointer = app.state.workflow.checkpointer
    logger.info("LangGraph 工作流构建完成（含 MCP 文件读取工具）")

    if RAG_ENABLED:
        _preload_rag_models()   # 预热两个嵌入模型，消除首次使用记忆的加载卡顿

    _preload_viking_reranker()  # 自动检索开着时预热重排模型（关着就跳过，省两 GB）

    # 心跳调度器：跟在主图之后启动（它要复用 build_workflow 里那批工具实例，
    # 见 workflow.get_bound_tools），且在 uvicorn 的主 loop 上跑——不是线程也不是子进程，
    # 理由见 backend/heartbeat/scheduler.py 的模块 docstring。
    from backend.heartbeat import execute as heartbeat_execute
    from backend.heartbeat.scheduler import scheduler as heartbeat_scheduler

    heartbeat_scheduler.start(
        app.state.workflow, app.state.checkpointer, heartbeat_execute.run
    )

    try:
        yield
    finally:
        # 原版 yield 后面是空的，进程退出时直接丢掉挂着的任务；心跳是常驻后台任务，
        # 不显式收掉会在 --reload 重跑 lifespan 时越积越多，也会让 asyncio.run 在
        # 关闭时打印「Task was destroyed but it is pending」。
        await heartbeat_scheduler.stop()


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

# 用户发来的图片：POST /images 往这里落盘，前端用 /images/<文件名> 显示。
# 目录先建出来——StaticFiles 要求挂载时目录存在，缺了会在启动报错。
IMAGE_DIR_PATH = Path(IMAGE_DIR)
IMAGE_DIR_PATH.mkdir(parents=True, exist_ok=True)


@app.post("/images")
async def upload_images(files: list[UploadFile] = File(...)) -> dict:
    """收用户发来的图片，落盘后返回文件名列表（前端随消息一起回传给 /chat/stream）。

    为什么先上传再发消息，而不是把图片塞进消息体一起发：图片是二进制，塞进 JSON 只会
    变成 base64 大字符串，SSE 那一侧也带不动。分两步后，消息体里只是一个（或多个）短
    文件名，模型上下文里再由后端按文件名读盘转成多模态块。

    文件名由这里生成（uuid + 原后缀），不用客户端传来的名字：客户端名字可能重名、
    可能带路径分隔符，拿它拼路径等于把写盘位置交给调用方。
    """
    saved: list[str] = []
    for f in files:
        suffix = Path(f.filename or "").suffix.lower()
        name = f"{uuid.uuid4().hex}{suffix}"
        data = await f.read()
        (IMAGE_DIR_PATH / name).write_bytes(data)
        saved.append(name)
    return {"images": saved}


# 静态目录挂在路由之后：Mount 会吞掉 /images 下的全部方法，
# 先挂会让上面的 POST /images 变成 405。
app.mount("/images", StaticFiles(directory=IMAGE_DIR_PATH), name="images")

# 思维导图 HTML：markmap MCP 生成的文件落在这里，前端用 /mindmaps/<文件名> 嵌 iframe。
MINDMAP_DIR_PATH = Path(MINDMAP_OUTPUT_DIR)
MINDMAP_DIR_PATH.mkdir(parents=True, exist_ok=True)
app.mount("/mindmaps", StaticFiles(directory=MINDMAP_DIR_PATH), name="mindmaps")

# 前端静态页面路径（backend/../frontend/index.html）
FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@app.get("/")
def index():
    """在浏览器访问根路径时，直接返回前端页面。"""
    return FileResponse(FRONTEND_INDEX)


class ChatRequest(BaseModel):
    """前端请求体。"""

    message: str
    # 会话 ID。前端发起新会话时会带一个自己生成的；不带（或空串）则由后端随机生成，
    # 并通过响应 / SSE 的 session 事件回传，前端据此登记。
    session_id: str | None = None
    # 渠道标识：网页前端不带（默认 web），QQ 插件带 "qq"。它决定 head 里的渠道说明
    # 与用哪一份输出约定（见 workflow.QQ_ANSWER_NOTE / _channel_block）。
    channel: str | None = None
    # 本轮用户发来的图片文件名（POST /images 返回的那一串，如 ["a1b2c3.png"]）。
    # 只是文件名，不是 URL：后端按名字去 IMAGE_DIR 读盘、转成多模态块喂模型。
    images: list[str] | None = None


def _resolve_session_id(raw: str | None) -> str:
    """规范化会话 ID：去空白；为空则随机生成一个 32 位 hex。

    必须在请求入口就定下来——落库（store_context）与历史检索都要用它，
    晚于图执行就没意义了。
    """
    sid = (raw or "").strip()
    return sid or secrets.token_hex(16)


@app.post("/chat")
async def chat(req: ChatRequest, request: Request) -> dict:
    """对话接口：接收消息 → 调用工作流 → 返回 AI 回复。

    非流式接口：等待大模型完整生成后一次性返回。
    工作流在启动时（lifespan）异步编译，存放于 request.app.state.workflow。
    响应同时回带 session_id，供前端登记本次会话。
    """
    session_id = _resolve_session_id(req.session_id)

    # 1. 创建初始状态（session_id 决定历史检索范围与落库归属）
    initial_state = {
        "user_message": req.message,
        "session_id": session_id,
        "images": req.images or [],
    }

    # 2. 异步调用 LangGraph 工作流（内部会组装历史、调用模型、执行 MCP/检索工具、写入历史）
    #    图挂了 checkpointer，thread_id 因此是必填项；复用 session_id 作为线程标识。
    result = await request.app.state.workflow.ainvoke(
        initial_state, config={"configurable": {"thread_id": session_id}}
    )
    await _purge_thread(request, session_id)

    # 3. 本路径没有前端可交互，delete_file 的审批走不通：如实告知而不是谎报已删除
    if result.get("__interrupt__"):
        logger.info("非流式 /chat 命中人工审批中断，已放弃本轮 session=%s", session_id)
        return {"response": "（这个请求需要你人工确认后才能继续，请到网页端跟我说一声）", "session_id": session_id}

    # 4. 取出 ai_response 返回
    return {"response": result.get("ai_response", ""), "session_id": session_id}


# 在跑的工作流任务：session_id → asyncio.Task。供 /chat/pause 精确定位要取消的那一个。
# 前端一个会话同时只跑一轮（生成期间输入框被冻结），故按 session_id 建键足够。
# 用 setdefault/直接赋值而非加锁：单线程事件循环里 dict 操作是原子的。
_RUNNING: dict[str, asyncio.Task] = {}
# 被用户**主动**暂停的会话。run_graph 靠它区分「用户点暂停」（要推收尾事件、正常结束）
# 与「客户端断开」（没人收了，直接让取消向上传播）。
_PAUSED: set[str] = set()
# 等用户答复的删除审批：session_id → interrupt 的 payload（见 delete_file）。
# 它同时也是 /answer 的准入凭证：图会为不存在的 thread 从头重跑并再弹一次审批，
# 单靠 thread_id 判断不出「这一轮到底有没有在等答复」，所以必须在这里登记一次。
_PENDING: dict[str, dict] = {}


async def _purge_thread(request: Request, session_id: str) -> None:
    """删掉该 thread 的全部检查点。

    每轮跑完都要清：图挂了内存版 checkpointer，不清的话整个对话历史的每一轮都会一直
    压在内存里。清理失败只记日志——它影响的是内存占用，不该让请求失败。
    """
    saver = getattr(request.app.state, "checkpointer", None)
    if saver is None:
        return
    try:
        await saver.adelete_thread(session_id)
    except Exception:
        logger.exception("清理检查点失败 session=%s", session_id)


# ── 心跳内部接口 ────────────────────────────────────────────────────────
# 只给同机的 AstrBot 插件调用，不属于前端 API 面。鉴权走共享 token（.env 的
# HEARTBEAT_TOKEN）：没配 token 时退化成「只允许本机回环」，避免 uvicorn 绑 0.0.0.0
# 时把发送队列暴露给局域网。


def _require_internal(request: Request) -> None:
    from backend.heartbeat.config import HEARTBEAT_TOKEN, HEARTBEAT_TOKEN_HEADER

    if HEARTBEAT_TOKEN:
        got = request.headers.get(HEARTBEAT_TOKEN_HEADER, "")
        if not secrets.compare_digest(got, HEARTBEAT_TOKEN):
            raise HTTPException(status_code=403, detail="invalid internal token")
        return
    host = (request.client.host if request.client else "") or ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(status_code=403, detail="internal token not configured")


class OutboxAckRequest(BaseModel):
    id: int
    status: str = "sent"          # sent / failed
    error: str | None = None


@app.get("/internal/outbox")
async def internal_outbox(request: Request, after_id: int = 0, limit: int = 20):
    """QQ 插件拉取待发消息。只给 ready——pending 还在等 worker 生成文案。"""
    _require_internal(request)
    from backend.heartbeat import store as hb_store

    limit = max(1, min(limit, 50))
    items = await asyncio.to_thread(hb_store.list_ready, after_id, limit)
    next_after = items[-1]["id"] if items else after_id
    return {"items": items, "next_after_id": next_after}


@app.post("/internal/outbox/ack")
async def internal_outbox_ack(request: Request, payload: OutboxAckRequest):
    """插件发完（或发失败）后回执。"""
    _require_internal(request)
    from backend.heartbeat import store as hb_store

    if payload.status == "sent":
        await asyncio.to_thread(hb_store.mark_sent, payload.id)
    elif payload.status in ("failed", "skipped"):
        await asyncio.to_thread(hb_store.mark_terminal, payload.id, payload.status, payload.error)
    else:
        raise HTTPException(status_code=400, detail=f"unknown status: {payload.status}")
    return {"ok": True}


@app.post("/internal/heartbeat/trigger")
async def internal_heartbeat_trigger(request: Request):
    """手动叫醒一次。"""
    _require_internal(request)
    from backend.heartbeat.scheduler import scheduler as hb_scheduler

    hb_scheduler.trigger_now("api")
    return {"ok": True, "status": hb_scheduler.status()}


@app.get("/internal/heartbeat/status")
async def internal_heartbeat_status(request: Request):
    _require_internal(request)
    from backend.heartbeat.scheduler import scheduler as hb_scheduler

    return hb_scheduler.status()


async def _stream_workflow(
    request: Request,
    session_id: str,
    message: str | None = None,
    resume=None,
    channel: str = CHANNEL_WEB,
    images: list[str] | None = None,
):
    """SSE 流式跑一轮工作流：/chat/stream、/chat/edit、/chat/regenerate 共用。

    事件契约：session → thinking/tool_call/tool_result/message → done。
    三者的差别**只在进来之前做了什么**（普通对话什么都不做；修改/重新生成先回退本轮
    及其之后的历史），从这里往下完全一致，故合并到一处，避免三份雨伞代码各自漂移。

    删除审批（delete_file 在工具内部 interrupt）：本轮挂起时推
    approval_required → done(awaiting_approval=true) 收尾。它复用了既有的 done 终止帧，
    所以 event_source 的收尾判断不用动；区别只在于这一轮**没有结束**——不发 row_id、
    不清理 thread，等前端把用户答复 POST 到 /answer，再用 resume=Command(resume=…) 进
    同一个函数续跑（此时带 resume，message 为 None）。

    与 /chat（非流式）共用同一个工作流，流式部分的机制：
      1. 每请求建一个 asyncio.Queue，把 emit 回调经 config.configurable 注入工作流节点；
      2. 工作流在后台任务里 ainvoke，节点边流式执行边把事件压入队列；
      3. StreamingResponse 的异步生成器消费队列，逐帧 `event:…/data:…` 下发；
      4. 图正常跑完推 done；异常推 error+done 而非断开；客户端断开则取消后台任务；
         用户暂停推 paused+done（见 run_graph）。
    心跳：队列超过 15s 无事件（长工具/长延迟）时下发 SSE 注释帧保活，不改事件契约。

    首帧固定为 session 事件（图启动前就压入队列）：前端即使后续断流也能拿到会话 ID。
    done 事件带 row_id（本轮落库的自增 id），前端据此把「修改 / 重新生成」按钮锚定到具体行。
    paused 也带 row_id，且它非空是有含义的：取消落得太晚、这一轮其实已经落库（见 chat_pause）。
    """
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: str, payload: dict) -> None:
        await queue.put((event, payload))

    # 每请求独立 emitter；不经 state，避免污染可序列化状态。
    # result 是「结果信箱」：store_context 写库后会把 (id, 答案) 投进来，
    # 使取消路径也能知道这一轮究竟存没存（见 workflow._get_result_sink）。
    result_box: dict = {}
    # thread_id 是 checkpointer 的硬要求（见 workflow.build_workflow），复用 session_id：
    # 一个会话就是一个图执行线程，interrupt 的挂起状态也挂在这个键上。
    # channel 与它们同路：都是「每请求的元数据」，进 configurable 而不进 state
    # （state 要可序列化，且节点间不需要共享它）。
    run_config = {
        "configurable": {
            "emit": emit,
            "result": result_box,
            "thread_id": session_id,
            "channel": channel,
        }
    }

    # 本轮是否停在「等用户审批」。决定收尾时要不要保留 thread 与 _PENDING 登记。
    awaiting_approval = False

    async def run_graph() -> None:
        """驱动工作流；无论成败都以 error(+done) / paused+done / done 收尾，保证流不悬空。"""
        nonlocal awaiting_approval
        try:
            if resume is not None:
                # 续跑：带上用户答复，从 delete_file 的 interrupt() 处接着往下执行
                result = await request.app.state.workflow.ainvoke(resume, config=run_config)
            else:
                result = await request.app.state.workflow.ainvoke(
                    {
                        "user_message": message,
                        "session_id": session_id,
                        "images": images or [],
                    },
                    config=run_config,
                )
            interrupts = result.get("__interrupt__")
            if interrupts:
                # 图停在人工审批上：本轮没结束，不发 row_id、不清 thread，等 /answer 续跑
                awaiting_approval = True
                _PENDING[session_id] = interrupts[0].value
                await emit("approval_required", {**interrupts[0].value, "session_id": session_id})
                await emit(
                    "done",
                    {"response": "", "session_id": session_id, "awaiting_approval": True},
                )
                return
            await emit(
                "done",
                {
                    "response": result.get("ai_response", ""),
                    "session_id": session_id,
                    "row_id": result.get("stored_id"),
                },
            )
        except asyncio.CancelledError:
            if session_id not in _PAUSED:
                raise  # 客户端断开：取消向上传播，让工具/LLM 调用一并停止
            # 用户点了暂停：给前端一个明确的收尾，流不能悬空。
            # 这里刻意不 await emit——任务正处于被取消状态，await 可能再次被打断；
            # put_nowait 是同步的，必定送达。之后 return 而非 raise：这次取消是我们
            # 主动发起的「正常终止」，不是异常。
            # row_id 取自结果信箱：取消若落在 store_context 之后，这一轮其实已经落库，
            # 带上 id 前端才能如实告诉用户「存下了」并把按钮挂到那一行，而不是谎报没保存。
            row_id = result_box.get("stored_id")
            queue.put_nowait(
                ("paused", {"session_id": session_id, "row_id": row_id})
            )
            queue.put_nowait(
                (
                    "done",
                    {
                        "response": result_box.get("ai_response", ""),
                        "session_id": session_id,
                        "row_id": row_id,
                        "paused": True,
                    },
                )
            )
        except Exception as exc:
            logger.exception("chat/stream 工作流执行失败")
            await emit("error", {"message": str(exc)})
            await emit("done", {"response": "", "session_id": session_id})

    # 图启动前先登记会话：前端首帧即可拿到 ID 并建侧边栏条目
    await queue.put(("session", {"session_id": session_id}))

    task = asyncio.create_task(run_graph())
    _RUNNING[session_id] = task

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
            # 收尾登记，并兜住「生成器提前退出」（客户端断开）这一路：
            # 此时图任务还活着，取消它，避免孤立请求继续烧 token。
            _RUNNING.pop(session_id, None)
            _PAUSED.discard(session_id)
            if not task.done():
                task.cancel()
                try:
                    await task
                except Exception:
                    pass
            if not awaiting_approval:
                # 本轮真结束了（或客户端断开），检查点与待审批登记都该清掉。
                # 反过来，停在等审批的那一轮必须原样留着：thread 是 /answer 续跑的凭据，
                # _PENDING 是它「确实在等答复」的凭证。客户端此时断开就等于放弃这次删除，
                # 走这个分支清干净——这是内存态 checkpointer 的既定代价（见计划）。
                _PENDING.pop(session_id, None)
                await _purge_thread(request, session_id)

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 关闭反向代理缓冲，保证逐字下发
        },
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    """SSE 流式对话接口：会话(session) → 思考(thinking) → 工具(tool_call/tool_result) → 答案(message) → done。

    事件契约与其余细节见 _stream_workflow。
    """
    return await _stream_workflow(
        request,
        _resolve_session_id(req.session_id),
        req.message,
        channel=(req.channel or "").strip() or CHANNEL_WEB,
        images=req.images,
    )


class AnswerRequest(BaseModel):
    """删除审批的答复（前端审批卡「同意 / 不同意」提交上来的）。"""

    session_id: str
    approved: bool
    # 拒绝理由，选填；只有在 approved=False 时有意义（会转述给模型）。
    reason: str | None = None


@app.post("/answer")
async def chat_answer(req: AnswerRequest, request: Request):
    """人工审批答复 → 续跑被 interrupt 挂起的那一轮（SSE）。

    入参就是 delete_file 里 interrupt() 的返回值：{"approved": …, "reason": …}。
    用 Command(resume=…) 回到工具内的中断点继续执行，之后的 SSE 事件与普通对话完全一致
    （同一套 queue/emitter/心跳），前端沿用同一套回调接着本轮渲染。
    """
    session_id = (req.session_id or "").strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="缺少 session_id")

    # 准入校验必须在这里做，不能只看 thread 存不存在：LangGraph 对不存在的 thread 会
    # 从头重跑整张图（而不是报错），那会让模型再弹一次审批，看起来像答复没生效。
    if _PENDING.pop(session_id, None) is None:
        raise HTTPException(
            status_code=409,
            detail="没有待处理的审批（可能已处理过、已经刷新过页面，或服务重启过）",
        )

    # 续跑按网页端走（channel 缺省）。当前只有网页端能提交审批——QQ 端那一侧不做
    # 「回同意/拒绝」的回环，插件遇到审批只提示用户去网页端处理（见插件说明）。
    return await _stream_workflow(
        request,
        session_id,
        resume=Command(resume={"approved": req.approved, "reason": req.reason or ""}),
    )


class PauseRequest(BaseModel):
    """暂停请求体。"""

    session_id: str


@app.post("/chat/pause")
async def chat_pause(req: PauseRequest) -> dict:
    """优雅暂停某个会话正在跑的工作流。

    「优雅」体现在三处，缺一不可：
      1. 只取消图任务，不碰别的：取消会沿着 await 一路传到 LLM 调用与工具调用，让它们
         立刻停手（而不是跑完再丢结果）；
      2. 不落半截数据：本轮唯一的写入点是最后一跳 store_context，取消落在它之前的任何
         位置都不会碰数据库，所以「暂停」不会留下一轮只有半句话的记录；
      3. 有明确收尾：被暂停的任务会推 paused + done 两个事件（见 _stream_workflow），
         前端因此能正常关流，而不是挂到心跳超时。
    代价（有意接受）：不能续跑。要接着来得重新发一次——真正的可续暂停需要 LangGraph
    checkpointer 把图状态持久化，代价远大于收益。

    幂等：没有在跑的任务时返回 idle，不报错（前端可能重复点，或任务刚好已自然结束）。

    「停得太晚」这一路也如实上报：若取消恰好落在 store_context 已经开始之后（同步写库
    可能被 LangGraph 丢进线程池执行，此时存在 await 点），该轮其实已经落库。此时图任务的
    最终 state 已经拿不到了（没有 checkpointer），但 store_context 会把结果投进端点的
    结果信箱，paused/done 两个事件因此都能带上这个 row_id：前端据此告诉用户「这一轮已经
    存下了」并把「修改 / 重新生成」按钮挂到那一行，而不是谎报没保存、让刷新后又冒出一轮。
    """
    session_id = (req.session_id or "").strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="缺少 session_id")

    task = _RUNNING.get(session_id)
    if task is None or task.done():
        return {"status": "idle", "session_id": session_id}

    # 先登记意图再取消：run_graph 的 CancelledError 分支要读这个标记来决定是否推收尾事件。
    # 顺序反了会退化成「客户端断开」那条路，前端就收不到 paused 了。
    _PAUSED.add(session_id)
    task.cancel()
    logger.info("用户暂停工作流 session=%s", session_id)
    return {"status": "paused", "session_id": session_id}


class ChatEditRequest(BaseModel):
    """修改请求体：row_id 是锚定哪一轮（该轮及之后的同会话轮次都会被作废）。"""

    session_id: str
    row_id: int
    message: str
    # 修改后这一轮带的图片：前端把原轮次的图片原样回传（没删就还是那些文件名）。
    images: list[str] | None = None


class ChatRegenerateRequest(BaseModel):
    """重新生成请求体。message 可选：不传则由后端按 row_id 取回该轮原始用户输入。"""

    session_id: str
    row_id: int
    message: str | None = None


async def _rewind_and_stream(
    request: Request,
    session_id: str,
    row_id: int,
    message: str,
    images: list[str] | None = None,
):
    """回退历史 → 用给定输入重跑一轮。修改与重新生成的公共部分。

    **顺序不能反**：必须先回退再跑。若先跑，新轮次会先落库，随即被回退规则连带作废
    （它的 (created_at, id) 正是 >= 锚点），白跑一轮还留下一堆废行。
    """
    session_id = _resolve_session_id(session_id)
    try:
        stats = rewind_session(session_id, row_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    logger.info(
        "回退历史 session=%s 锚点 id=%s：作废 %s 轮，将重新生成",
        session_id,
        row_id,
        stats["rewound"],
    )
    # 回退后重新入图：prepare_context 走 fetch_context_rows，锚点及之后的行已不在
    # 组装范围内，模型看到的历史正好停在修改点之前。
    return await _stream_workflow(request, session_id, message, images=images)


@app.post("/chat/edit")
async def chat_edit(req: ChatEditRequest, request: Request):
    """修改：把某一轮的用户输入改成新内容，并作废该轮及其之后的历史后重新生成。

    对应前端的「修改」按钮——用户在气泡里就地编辑自己发过的那条消息。
    """
    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="修改后的内容不能为空")
    return await _rewind_and_stream(
        request, req.session_id, req.row_id, message, images=req.images
    )


@app.post("/chat/regenerate")
async def chat_regenerate(req: ChatRegenerateRequest, request: Request):
    """重新生成：用户输入不变，作废该轮及其之后的历史后重跑一遍。

    对应前端的「重新生成」按钮。用户输入优先取后端库里那一轮的原文（不信前端回传，
    也省得前端为很早的历史去拼内容）；req.message 是非必填的回退来源。
    images 同样从库里那一轮取回（重新生成 = 用同样的输入再跑一遍，图也照旧）。
    """
    session_id = _resolve_session_id(req.session_id)
    message = (req.message or "").strip()
    if not message:
        message = (fetch_turn_user_message(session_id, req.row_id) or "").strip()
    images = fetch_turn_images(session_id, req.row_id)
    # 纯图片的一轮没有文字，只要还有图就能重新生成；两样都没有才是「找不到这一轮」
    if not message and not images:
        raise HTTPException(status_code=404, detail="找不到该轮的原始用户输入")
    return await _rewind_and_stream(
        request, session_id, req.row_id, message, images=images
    )


@app.get("/history")
def chat_history(
    limit: int = Query(30, ge=1, le=200),
    session_id: str | None = Query(None),
) -> list:
    """某个会话的最近对话记录，供前端切/刷新会话后恢复聊天历史（含思考/工具过程）。

    limit 以「轮」计（1 轮 = 用户 + AI 一条记录）；过滤掉没有有效回复的行。
    session_id 必传（前端每个会话都有 ID）；省略时只返回不归属任何会话的老数据
    （session_id IS NULL），与 fetch_history_rows 的语义一致。
    返回每轮一个对象，process_trace 为 null（老数据）或事件数组：
        [
            {"id": 12, "user_message": "...", "assistant_message": "...",
             "process_trace": [...] | None,
             "think_content": "..." | None, "tool_output": "..." | None,
             "file_refs": [{"path", "name"}] | None,
             "file_texts": [{"path", "name", "text"}],
             "created_at": "..."},
            ...
        ]
    id 是本轮在库里的主键，前端「修改 / 重新生成」按钮靠它定位要回退到哪一轮。
    think_content / tool_output 是本轮深度思考与工具调用结果的正文（老行为 null，
    前端仍可用 process_trace 现算）；file_refs 是文件地址，file_texts 是**按这些地址
    解析出的正文**（重新读盘，读不到则回退 process_trace 里当时的全文），与
    prepare_context 回带进模型的文本同源。

    上下文压缩不改本接口的可见性：被压缩的轮次 is_active 仍为 1，照常出现在这里
    （用户不会觉得历史缺了一段）；摘要行（is_summary=1）是在 fetch_history_rows 的
    SQL 里就排除掉的——它是喂给模型的内部产物，不是用户与 AI 真实说过的话。
    """
    history = []
    for row in fetch_history_rows(limit, session_id):
        if not (row["assistant_message"] or "").strip():
            continue
        history.append(
            {
                # 本轮在 conversation_history 里的主键。前端「修改 / 重新生成」按钮
                # 靠它定位要回退到哪一轮（见 /chat/edit、/chat/regenerate）。
                "id": row["id"],
                "user_message": row["user_message"],
                "assistant_message": row["assistant_message"],
                "process_trace": row["process_trace"],
                "think_content": row["think_content"],
                "tool_output": row["tool_output"],
                "file_refs": row["file_refs"],
                "file_texts": history_file_texts(row),
                "images": row["images"] or [],
                "created_at": row["created_at"].isoformat()
                if row["created_at"] is not None
                else None,
            }
        )
    return history


@app.get("/sessions")
def sessions_list() -> list:
    """会话列表（前端侧边栏用），按最近活跃倒序。

    会话没有独立表，由 conversation_history 按 session_id 聚合得来。
    返回：
        [
            {"session_id": "...", "title": "...",
             "updated_at": "..." | None, "turn_count": 3},
            ...
        ]
    不归属任何会话的老数据不出现在这里。
    已软删的会话同样不出现（见 delete_session）。
    """
    return list_sessions()


class SessionRenameRequest(BaseModel):
    """会话重命名请求体。"""

    title: str
    # 为真时只在**还没有名字**的会话上写（已有行就原样返回）。QQ 插件用它：
    # 插件每个进程启动都要给 `wechat` 那条会话报一次名，普通 upsert 会把用户手动改的名
    # 冲掉（「改过的名字又变了」的来源之一）。
    only_if_unnamed: bool = False


@app.patch("/sessions/{session_id}")
def session_rename(session_id: str, req: SessionRenameRequest) -> dict:
    """重命名会话：把名字落到 conversation_session（按会话 id upsert）。

    标题存服务端而不是只存 localStorage：会话列表（GET /sessions）与历史都是服务端的，
    标题只活在浏览器里的话，换设备/清缓存后就只剩首轮提问派生的旧标题，看上去像改名没生效。

    only_if_unnamed 为真而该会话已有名字时，**不改也不报错**：返回 200 + renamed=false，
    并回带库里实际生效的名字。调用方（插件）只把非 200 当失败，200 就不再重试——
    报「已经有名字了」不该被当成错误。
    """
    sid = (session_id or "").strip()
    title = (req.title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="会话名不能为空")
    if len(title) > SESSION_NAME_MAX_CHARS:
        # 提前挡住而不是截断：截断是静默改用户输入，用户看到的名字和写的不一样更费解
        raise HTTPException(
            status_code=400, detail=f"会话名过长（超过 {SESSION_NAME_MAX_CHARS} 字）"
        )

    renamed = rename_session(sid, title, only_if_unnamed=req.only_if_unnamed)
    if renamed:
        logger.info("会话重命名 session=%s title=%s", sid, title)
        return {"status": "renamed", "session_id": sid, "title": title, "renamed": True}

    kept = get_session_title(sid) or title
    logger.info("会话已有名字，跳过重命名 session=%s（保留「%s」）", sid, kept)
    return {"status": "kept", "session_id": sid, "title": kept, "renamed": False}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    """删除会话：该会话（含子会话）的历史行统一软删（is_active 置 0）。

    接口是幂等的——重复删、删一个本来就不存在的会话都返回 200 与 deleted_rows=0，
    不报 404。前端可能连点、也可能本地列表里还留着一个服务端已删的条目，
    为这些情况返回错误只会让前端多写一条「忽略这个错」的分支。
    返回 deleted_rows：本次真正被作废的轮数（0 说明本来就删过了）。
    """
    sid = (session_id or "").strip()

    # 生成中不允许删：本轮最后一跳 store_context 会把新行以 is_active=1 写进来，
    # 落在这个软删之后，于是「已删除」的会话又冒出一轮——静默地半删，比拒绝难查得多。
    task = _RUNNING.get(sid)
    if task is not None and not task.done():
        raise HTTPException(
            status_code=409, detail="该会话正在生成回复，请先暂停或等这一轮结束再删除"
        )

    deleted = soft_delete_session(sid)
    logger.info("会话已删除 session=%s 作废轮数=%s", sid, deleted)
    return {"status": "deleted", "session_id": sid, "deleted_rows": deleted}


class SessionSubscriptionSetRequest(BaseModel):
    """通道订阅设置请求体：整体替换该会话的来源集合。"""

    sources: list[str] = Field(default_factory=list)


@app.get("/sessions/{session_id}/subscriptions")
def session_subscriptions_get(session_id: str) -> dict:
    """读这条会话当前订阅了哪些来源会话（前端通道选择器打开时用）。

    sources 里回带来源会话**此刻**的显示名供前端显示（来源可能已经被改过名）。
    空会话 id 直接 400——不像 /chat 的 _resolve_session_id 会现造一个 id：在这里造 id
    等于静默配置一条根本不存在的会话。
    """
    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="会话 ID 不能为空")
    sources = get_session_subscriptions(sid)
    titles = get_session_display_titles(sources)
    return {
        "target_session_id": sid,
        "source_session_ids": sources,
        "sources": [{"session_id": s, "title": titles.get(s) or s} for s in sources],
    }


@app.put("/sessions/{session_id}/subscriptions")
def session_subscriptions_put(
    session_id: str, req: SessionSubscriptionSetRequest
) -> dict:
    """设置这条会话的通道订阅：**整体替换**来源集合。

    替换式而不是增删：选择器提交的是完整状态，替换天然幂等、没有顺序语义，也不可能存出
    「前端看到的与库里存的不一致」。请求体里带的是这条会话**现在**应该订阅的完整清单。

    清洗规则（都是静默丢弃、不报错）：
      - 空串 / 只有空白；
      - 自己订阅自己——组装上下文时本来就会挡掉（workflow._merge_specs_for），在这里
        报错只会让前端多写一条「忽略这个错」的分支；
      - 含 '#' 的会话 id——那是子 agent 的子会话（父id#tool_call_id），从不进会话列表，
        也不可能是一个来源；
      - 重复项（表的唯一约束挡着，去重只是为了让回显干净）。

    **不检查来源会话是否存在**：来源还没写过任何东西（比如 QQ 插件还没跑过）必须能被订阅，
    与今天那份环境变量名单的做法一致；空来源、已软删的来源在取数那一步自然什么都取不到
    （fetch_* 都过滤 is_active=1），按构造就是惰性的。**别把这条「修」成 404。**
    """
    sid = (session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="会话 ID 不能为空")

    cleaned: list[str] = []
    for raw in req.sources or []:
        source = (raw or "").strip()
        if not source or source == sid or "#" in source or source in cleaned:
            continue
        cleaned.append(source)

    effective = set_session_subscriptions(sid, cleaned)
    logger.info("通道订阅已更新 target=%s sources=%s", sid, effective)
    return {"status": "ok", "target_session_id": sid, "source_session_ids": effective}


# ── 前端静态页面路径（backend/../frontend/memory.html）──────────────
FRONTEND_MEMORY = Path(__file__).resolve().parent.parent / "frontend" / "memory.html"


@app.get("/memory")
def memory_page():
    """在浏览器访问 /memory 时，返回长期记忆存储页面。"""
    return FileResponse(FRONTEND_MEMORY)


# ── 前端静态页面路径（backend/../frontend/plan.html）───────────────
FRONTEND_PLAN = Path(__file__).resolve().parent.parent / "frontend" / "plan.html"


@app.get("/plan")
def plan_page():
    """在浏览器访问 /plan 时，返回计划管理页面（MVP：纯前端 + localStorage）。"""
    return FileResponse(FRONTEND_PLAN)


# ── 前端静态页面路径（backend/../frontend/replay.html）──────────────
FRONTEND_REPLAY = Path(__file__).resolve().parent.parent / "frontend" / "replay.html"


@app.get("/replay")
def replay_page():
    """trace 回放页：选一轮历史，把那一轮的思考 / 工具调用 / 结果逐条重演。

    默认关（TRACE_REPLAY_ENABLED=0）：直接 404，聊天页也不会出现入口（见 /features）。
    开关是装配期的环境变量，改完要重启服务才生效——与其它 *_ENABLED 开关同口径。
    """
    if not TRACE_REPLAY_ENABLED:
        raise HTTPException(status_code=404, detail="trace 回放未开启（TRACE_REPLAY_ENABLED=0）")
    return FileResponse(FRONTEND_REPLAY)


@app.get("/features")
def features() -> dict:
    """给前端看的开关清单：哪些可选入口该显示。

    只暴露「要不要显示按钮」这一层信息，不放任何配置细节——前端拿它决定侧边栏底部
    要不要多一个「回放」入口，仅此而已。
    """
    return {
        "tool_approval": TOOL_APPROVAL_ENABLED,
        "trace_replay": TRACE_REPLAY_ENABLED,
    }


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
    # 打上 user_memory 类别标记：与文件内容块（source_type="tool_result"）在同一个
    # Chroma collection 内按元数据隔离，retrieve_memory 只检索到长期记忆、反之亦然。
    for d in docs:
        d.metadata["source_type"] = SOURCE_TYPE_USER_MEMORY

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
