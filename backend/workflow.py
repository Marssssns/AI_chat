"""LangGraph 工作流：原生深度思考（reasoning_content）+ 工具多轮 + SSE 流式。

模型是原生思考型（deepseek-v4-flash）：一次生成先出推理（reasoning_content），
后出正文（content，最终答案）或工具调用（tool_calls，content 为空）。因此工作流
把「思考 + 作答」收敛在一条链上，不再有旧的伪思考二次调用（think 再单独 generate）：

    prepare_context ─► think_node ──┬─(有 tool_calls 且 tool_rounds<MAX)──► tools_node
       (装对话黑板)    (原生思考:推理→面板,        │                          │
                        工具调用→路由, content→答案)│                          │
                                                  └─(其余: content 即最终答案)──► store_context
                                                       (tools_node 结束后无条件回 think_node 继续；
                                                        到达 MAX 后 think 不带工具、强制出答案)
                                                          │
                                                          ▼
                                                   check_compression ─► END
                                                    (越阈值→后台压缩,本轮不等)

思考面板的推理与最终答案从同一次流式里分开取：reasoning_content → thinking 事件
（并记 trace），content → message 事件（并累积 ai_response）。工具轮的推理在
工具结果回喂后的下一次 think 里延续，仍先推理后作答 → 时间线自然呈现
「思考①→工具→思考②→答案」。

事件推送走 emitter（见 sse.py 说明）：FastAPI 端点把 per-request 的 asyncio.Queue
塞进 RunnableConfig.configurable["emit"]；节点 await emit(event, payload)。
没有 emitter（旧 /chat 的 ainvoke 路径）时退化为内部消费、不推送，行为与从前一致。

黑板 ChatState（本轮图内，结束即随 store_context 落库）：
    dialogue   跨轮对话正文：[persona] + 活跃摘要 + 历史(user + 该轮回带块 + 最终答案)
               + 当前 user，由 prepare_context 一次组装、本轮不再变；每轮 think 都基于
               它 + tool_ctx。回带块 = 深度思考 + 工具调用与结果 + 按地址取回的文件正文
               （见 _history_block，各自限长；上限见 config.HISTORY_*_CAP）。
               历史不再有轮数上限：早期轮次会被压成摘要（见下），未压缩的轮次全量带上。
    tool_ctx   仅当轮工具往返：AIMessage(tool_calls…) + ToolMessage…（工具结果以对象形态
               喂回下一轮 think，模型可精确引用）。
    trace      有序过程记录 [{kind:reasoning|think_text|tool_call|tool_result, …}] → 入库
               process_trace，供前端刷新还原；assistant_message 仍只存最终答案。
               （think_text = 有工具的那轮模型先吐出的前置正文，非最终答案。）
    ai_response 最终答案文本；tool_rounds 工具轮次计数器；user_message 本轮用户输入。

「轮内思考回喂」：think 决定调用工具时，把该次推理放回其 AIMessage 的
reasoning_content（经 llm_patch 写回请求体），使工具结果后的下一次 think 能延续
同一条思考链。跨轮同样回带思考/工具/文件正文，但走的是 DB 三列（think_content /
tool_output / file_refs）拼成的文本块，不是 reasoning_content 字段——回带块是
「上一轮发生过什么」的存档，不是让模型接着那条思维链往下想。

「上下文压缩」：历史无轮数上限，全靠压缩兜住规模。每轮结束由 check_compression
按字符数估算本轮上下文，达到窗口的 COMPRESSION_THRESHOLD 就把「活跃摘要 + 除最近
RECENT_ROUNDS_KEEP 轮以外的全部轮次」交给 LLM 归纳成新摘要（见 compress_history）。
压缩**不做任何物理删除**：被压掉的原始行仍在库里、is_active 仍为 1，前端照常可见，
只是 is_compressed=1 而退出上下文组装；每会话至多一条活跃摘要（旧摘要在写入新摘要的
同一事务里被标记）。压缩在后台跑，触发它的那一轮不等；但 assemble 侧持同一把会话锁，
所以下一轮会挂起等压缩完成，确保读到的是压缩后的新鲜上下文。

框架约定（见「标准」文件）：
    LLM 调用统一走 langchain 标准（ChatOpenAI + bind_tools + astream/ainvoke）；
    工具直接以 @tool 对象绑定，不手工拼装 openai tools schema；
    状态中的消息一律使用 langchain 消息对象。
"""

import asyncio
import base64
import functools
import json
import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables.config import RunnableConfig
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode, ToolRuntime

from backend.agent_tools import todo_write
from backend.heartbeat.scheduler_tool import scheduler_tool

from backend.config import (
    API_KEY,
    BASE_URL,
    COMPRESSION_LOCK_TIMEOUT,
    COMPRESSION_MODEL_THINKING,
    COMPRESSION_TARGET_RATIO,
    COMPRESSION_THRESHOLD,
    CONTEXT_MAX_CHARS,
    CONTEXT_MERGE_PLAINTEXT_SESSIONS,
    HISTORY_FILE_TEXT_CAP,
    HISTORY_REASONING_CAP,
    HISTORY_TOOL_CAP,
    HISTORY_TOOL_RESULT_CAP,
    IMAGE_DIR,
    MCP_FILE_READER_ENABLED,
    MCP_FILE_READER_MODULE,
    MCP_FILESYSTEM_EDIT_ENABLED,
    MCP_MARKDOWN_WRITER_ENABLED,
    MCP_MINDMAP_ENABLED,
    MCP_OFFICIAL_SERVERS_ENABLED,
    MCP_SERVERS_DIR,
    MCP_TIME_LOCAL_TIMEZONE,
    MARKDOWN_WRITER_BIN,
    FILESYSTEM_EDIT_NODE_BIN,
    FILESYSTEM_EDIT_SERVER_ENTRY,
    MCP_WEB_SEARCH_ENABLED,
    WEB_FETCH_ENABLED,
    WEB_SEARCH_ALLOWED_TOOL_SET,
    WEB_SEARCH_DEFAULT_ENGINE,
    WEB_SEARCH_NODE_BIN,
    WEB_SEARCH_PROXY_URL,
    WEB_SEARCH_SERVER_ENTRY,
    WEB_SEARCH_USE_PROXY,
    MINDMAP_ALLOWED_TOOL_SET,
    MINDMAP_NODE_BIN,
    MINDMAP_OUTPUT_DIR,
    MINDMAP_SERVER_ENTRY,
    MAX_TOOL_ROUNDS,
    MODEL_NAME,
    MODEL_REASONING_EFFORT,
    MODEL_THINKING,
    PERSONA_PROMPT,
    QQ_GROUP_SCENE_PROMPT,
    QQ_GROUP_SESSION_ID,
    RAG_ENABLED,
    RECENT_ROUNDS_KEEP,
    REQUEST_TIMEOUT,
    REWRITE_API_KEY,
    REWRITE_BASE_URL,
    REWRITE_ENABLED,
    REWRITE_MODEL,
    REWRITE_TIMEOUT,
    SUB_AGENT_ENABLED,
    TODO_WRITE_ENABLED,
    TOOL_APPROVAL_ENABLED,
    VIKING_AUTORECALL_ENABLED,
    WRITE_OUTPUT_DIR,
    WRITE_TRACE_CONTENT_CAP,
)
from backend.database import (
    fetch_context_rows,
    get_session_display_titles,
    get_session_subscriptions,
    store_compaction,
    store_conversation,
)
from backend.llm_patch import apply_patches
from backend.llm_gate import llm_slot
from backend.rag.file_tools import (
    _canonical_path,  # 与 file_tools 索引/回读共用同一套路径规范化，避免两边算出不同键
    WRITE_FILE_TOOL_NAME,
    DELETE_FILE_TOOL_NAME,
    EDIT_FILE_TOOL_NAME,
    build_edit_file_tool,
    delete_file,
    handle_read_file_result,
    is_file_read_error,
    list_files,
    read_file,            # 旧 RAG 版读文件工具：代码保留、当前不绑定（见 build_workflow）
    read_file_full,
    read_file_preview,
    search_file_content,  # 旧 RAG 文件片段检索：代码保留、当前不绑定（见 build_workflow）
    set_mcp_edit_file_tool,
    set_mcp_read_file_tool,
    set_mcp_write_file_tool,
    write_file,
    write_output_dir,
)
from backend.rag.tools import retrieve_memory
from backend.session_tools import list_conversations, recall_gist, recall_recent
from backend.tool_approval import maybe_wrap
from backend.viking.tools import VIKING_TOOLS, VIKING_WRITE_TOOL
from backend.web_tools import fetch_rendered_full, fetch_rendered_preview

logger = logging.getLogger(__name__)

# 让 langchain-openai 能读到/写回 DeepSeek 的 reasoning_content（进程内幂等）。
apply_patches()

# 只绑给父 agent 的工具名（子工具表按名字扣除，见 build_workflow）。两条不同的理由：
#   - delete_file：它内部 interrupt() 挂起等人工审批，而 /answer 的 Command(resume=...)
#     只作用于**父的** thread；父被 resume 时 task 会整个重跑一遍，子 agent 的进度全丢，
#     还会再弹一次审批。
#   - 跨会话回忆三件套：子 agent 的产出有 1500 字上限，让它吞下 20 轮原文只会把预算撑爆，
#     而它又写不进结论里——回忆是父 agent 的活。
#   - scheduler：定时任务写进 scheduler.md 后由心跳跨轮执行，属于长期安排；任务名、
#     时间点写歪了没人当场发现，不该交给只看得到单轮的子 agent。
#   - viking_write：它会真改资料库，而且一次写入会连带重算三张卡（要花十几秒）。
#     子 agent 只看得到单轮、写完也没人当场核对，出问题要等下一次检索发现。
_PARENT_ONLY_TOOL_NAMES = frozenset({
    DELETE_FILE_TOOL_NAME,
    "list_conversations",
    "recall_recent",
    "recall_gist",
    "scheduler",
    "viking_write",
})

# 跨轮回带时允许「按地址重新读盘」的纯文本后缀。非此列的（docx/pdf/xlsx 等）直接走
# process_trace 里的 full_text 兜底——按 utf-8 硬读二进制只会得到乱码，比读不到更糟。
_TEXT_FILE_SUFFIXES = frozenset({
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv",
    ".py", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs",
    ".c", ".h", ".cpp", ".css", ".html", ".htm", ".xml", ".json",
    ".yml", ".yaml", ".toml", ".ini", ".cfg", ".sql", ".sh", ".bat", ".ps1",
})

# LLM：模型在首次调用时才建立 OpenAI 客户端，模块加载不发起网络请求。
# 思考模式默认开启（deepseek-v4 不传参也返回 reasoning_content），故默认不传思考参数；
# 仅当显式关闭思考 / 调整思考强度时才按需注入（见 config 注释）。
_llm_extra: dict = {}
if MODEL_THINKING == "disabled":
    _llm_extra["extra_body"] = {"thinking": {"type": "disabled"}}
if MODEL_REASONING_EFFORT:
    _llm_extra["reasoning_effort"] = MODEL_REASONING_EFFORT
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=REQUEST_TIMEOUT,
    **_llm_extra,
)

# 压缩专用客户端：把早期对话机械归纳成摘要，带上推理只会白烧 token 与时间，
# 故默认显式关思考（COMPRESSION_MODEL_THINKING=disabled）。与主 llm 分开是因为
# 主 llm 走的是「原生思考开启」的默认路径，二者不能共用一份 extra_body。
_llm_compress_extra: dict = {}
if COMPRESSION_MODEL_THINKING == "disabled":
    _llm_compress_extra["extra_body"] = {"thinking": {"type": "disabled"}}
_llm_compress = ChatOpenAI(
    model=MODEL_NAME,
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=REQUEST_TIMEOUT,
    **_llm_compress_extra,
)

# 改写客户端：把 agent 的最终答案再送一遍微调模型重说。只在 REWRITE_ENABLED 时用得上，
# 关着就当它不存在（照样建对象，因为 ChatOpenAI 这里不连网，建着不花钱）。
# 它连的是本机 llama-server，所以 timeout 用 REWRITE_TIMEOUT（短），api_key 是占位的
# "local"——那个 server 不验 key，但 OpenAI 客户端要求必须有一个。
_llm_rewrite = ChatOpenAI(
    model=REWRITE_MODEL,
    api_key=REWRITE_API_KEY,
    base_url=REWRITE_BASE_URL,
    timeout=REWRITE_TIMEOUT,
)

# 压缩提示词：要求输出结构化摘要，且明确「只保留结论」——原始工具输出已在
# _trace_tool_calls 里压成结论，这里再收一道，避免摘要本身又长回去。
COMPRESS_SYSTEM_PROMPT = (
    "你是对话历史压缩器。把给定的早期对话压缩成一份结构化摘要，供后续对话直接复用。\n"
    "要求：\n"
    "1. 按主题分段，保留：用户的目标与偏好、已达成的结论与决定、未解决的问题、"
    "关键事实与专有名词（人名/文件名/数值）。\n"
    "2. 工具调用只保留结论，不复述调用过程与原始返回内容。\n"
    "3. 丢弃寒暄、重复表述与推理过程。\n"
    "4. 直接输出摘要正文，不要任何前言、解释或代码块包裹。"
)

# 工具集 / 工具节点不放模块全局，而是由 make_nodes() 按角色各造一套（见其说明）。
# 原先它们是模块级全局（_llm_with_tools / _tool_node），全进程只有一份：子图复用同一批
# 节点函数就会读到父图写进去的那一份——那是含 task 的模型，于是子 agent 能无限套娃。

# 追加到 persona SystemMessage 的输出约定（只在组本次调用局部消息时拼上，不写回黑板/入库）。
ANSWER_NOTE = (
    "\n\n【输出约定】先充分深度思考；需要补充信息时调用工具（长期记忆检索 / 文件读取 / 文件写入）。"
    "文件写入只在用户明确要求保存、导出或整理成文件时使用——不要为了给自己留记录而擅自写文件；"
    "write_file 只用来新建文件（目标已存在会被拒绝）；改已有文件一律用 edit_file——"
    "oldText 是文件里现成的一段原文，newText 是替换后的内容，多写几行就是插入、留空就是删除；"
    "末尾追加就把锚点放在最后一行。两者 file_path 都只要文件名或相对子路径"
    "即可（会落在专用输出目录内）。"
    "delete_file 只在用户明确要求删除某个具体文件时调用，且必须单独占一轮、不要和别的工具一起调用"
    "（同一轮的工具会在用户答复后重新执行一遍）；被用户拒绝后不要再重试，把拒绝理由转述给用户即可。"
    "最终 content 只输出以朝武芳乃口吻、面向用户的 Markdown 回答，紧扣用户最近的问题；"
    "如需引用检索或读取到的内容自然融入即可，但不要复述你的推理过程，也不要罗列工具名。"
    "正文里不要出现任何小节标题或过程记录（例如「本轮深度思考」「工具调用与结果」"
    "之类），也不要把推理过程翻译成中文写进正文——思考只发生在推理里，正文只写回答。"
)

# ── 规划与委派：追加在 ANSWER_NOTE 之后的段落 ────────────────────────
# 分开写是为了能按开关摘掉：教模型去用一个没绑定的工具，比不教更糟——它会反复尝试一个
# 必然失败的名字，白烧好几轮。
_PLANNING_NOTE = (
    "\n\n【本轮规划】如果这件事要多步才做得完（要连着查好几处、要批量处理一批文件、"
    "要按几个维度逐个过一遍），先调用 todo_write 把任务拆开。"
    "**不要为了规划单独占一轮**——把它和你本来就要用的第一个探查工具（列目录、读文件预览）"
    "放在同一轮一起发出。"
    "一步就能答上来的小事（闲聊、单个事实、直接照做就行的指令）**不要**建清单——"
    "为它拆解只是多一张没用的卡片。"
)

_DELEGATE_NOTE = (
    "拆分的时候一并预判哪几步该交给子 agent：凡是「过程很长、但你只需要一个结论」的步骤"
    "——批量读一批文件、读网页取梗概、要连着检索好几轮才出结论——把那一项的 delegate 标成 "
    "true，然后用 task 工具执行它。一步就能查到的小事不要标，直接查比派人去查更快。"
    "\n"
    "task 只接收一个 prompt，那个 prompt 必须**自包含**：子 agent 看不到你和用户的对话，"
    "也不知道你之前查过什么，每一次 task 调用都是一个全新的、空白的执行者。"
    "**后面还要反复引用的正文不要委派**——需要你逐字核对细节的内容（编码、格式、具体数值）"
    "自己读；委派出去的是「取一份结论回来」这类活，不是把事实来源扔掉。"
    "子 agent 交回的是它的结论而不是它的过程：结论不够用时再派一次，prompt 里说清上次缺什么。"
)


def _planning_note() -> str:
    """拼出规划/委派段落（缺开关时返回空串）。

    委派那段只在规划也在的时候才加：它是通过 todo 清单的 delegate 字段来表达的，
    没有 todo_write 就没有地方标「这一步该委派」。
    """
    if not TODO_WRITE_ENABLED:
        return ""
    if not SUB_AGENT_ENABLED:
        return _PLANNING_NOTE
    return _PLANNING_NOTE + _DELEGATE_NOTE


# ── 子 agent 的 system 与输出约定 ────────────────────────────────────
# 它面对的不是用户，是父 agent 派下来的一条任务。prepare_context 在 role == "sub" 时
# 整条 head 换成 SUB_SYSTEM_PROMPT：persona（朝武芳乃）与 skill 索引（那是给「和用户
# 对话」用的输出目录导航）都与它无关；压缩摘要同样不该有——子会话 id 带 tool_call_id，
# 每次调用都是全新的空会话，本来就没有历史可摘要。
SUB_SYSTEM_PROMPT = (
    "你是一个子 agent：被父 agent 派来执行一个具体的子任务，做完把结论交回去。\n\n"
    "你和用户之间没有直接联系——用户看不到你，你也看不到用户说过什么，更没有人可以追问。"
    "你的全部输入就是下面这条任务描述。所以：\n"
    "- 不要称呼用户，不要寒暄，不要反问「您想要什么」；需要什么就自己用工具去查。\n"
    "- 查不到就说查不到，并说清卡在哪一步——不要编一个看起来合理的答案。\n"
    "- 交回去的是一份结论文档，不是过程记录。\n\n"
    "工具按需使用：多余的探索会浪费预算，但猜错比多读一次更糟。"
)

SUB_ANSWER_NOTE = (
    "\n\n【交回要求】\n"
    "- 结论要**自包含**：结论 + 关键证据 + 不确定性。你的过程没有人看得到，"
    "对方只看得到你这段文字，所以别写「如上所述」这种需要上下文才读得懂的指代。\n"
    "- 控制在 1500 字内。超出的部分在后续轮次会被截断，写长了等于白写。\n"
    "- 只回答被问到的那件事，不要顺手做扩大化的调研。"
)


# ── 渠道 ────────────────────────────────────────────────────────────
# 同一个工作流服务两条前端：网页（前端页面）与手机 QQ（AstrBot 插件）。
# 渠道由端点在 config.configurable["channel"] 注入，与 emit / result / thread_id 同一条路
# ——都是每请求的元数据，不进 state（state 要可序列化，且节点间不需要共享它）。
CHANNEL_WEB = "web"
CHANNEL_QQ = "qq"
# 心跳的投递 worker 复用主图替主人主动发消息时走这条。它和 QQ 是同一套输出约束
# （纯文本、短句、不要 Markdown），但 persona 那边要能分辨“这是我自己醒过来说话，
# 不是在回主人刚发的消息”——两者混在一起会让语气跑偏。
CHANNEL_HEARTBEAT = "heartbeat"

# QQ 渠道的输出约定。与 ANSWER_NOTE 是**替代**关系而不是叠加：QQ 不渲染 Markdown，
# 且回复会被插件按空行/句末标点切成短气泡，"面向用户的 Markdown 回答"那套要求在这里
# 只会产出满屏的井号与星号。
#
# 也**不带 _planning_note()**：QQ 端当前不暴露任何工具调用过程，去教它用 todo_write
# 拆解任务，用户只会觉得回复莫名变慢了。
QQ_ANSWER_NOTE = (
    "\n\n【输出约定】先充分深度思考，然后只输出你**要对主人说的话**。"
    "主人是在手机 QQ 上跟你聊天，你写出来的每个字都会被直接发到他手机上：\n"
    "- 用纯文本，不要 Markdown——不写 # 标题、不写 ** 加粗、不用 ` 代码块、不画表格。"
    "要分点就用「1. 2. 3.」或「- 」。\n"
    "- 说人话，像面对面聊天那样，不要「首先 / 其次 / 综上所述」这类书面收尾。\n"
    "- 一段别太长（尽量 200 字以内）。长回复会被切成好几条气泡依次发出去，"
    "所以段落之间用空行隔开，让切分点落在你希望的地方。\n"
    "- 不要复述你的推理过程，不要罗列你用过的工具名，也不要写「本轮深度思考」"
    "这类小节标题——正文只写回答本身。\n\n"
    # QQ 端目前没有人工审批回环（delete_file 会挂起整轮、在网页端等确认，从 QQ 答不了）。
    # 这里先在提示词层面拦住，插件侧另有一道「请到网页端确认」的兜底。
    "【本渠道限制】不要调用 delete_file——QQ 端没有人工确认的入口，这一轮会卡死。"
    "主人要删文件时，让他到网页端跟你说。"
)


def _noop(event: str, payload: dict) -> None:
    """无 emitter（旧 /chat 路径）时的占位，直接吞掉事件。"""


def _get_emitter(config: RunnableConfig | None):
    """从运行配置里取出端点注入的 emit 回调；缺省用 noop（不推送、不打断）。"""
    cfg = (config or {}).get("configurable") or {}
    return cfg.get("emit") or _noop


def _get_channel(config: RunnableConfig | None) -> str:
    """从运行配置里取出本轮渠道；认不出时按网页端处理。

    网页是功能最全的那条路径（有 Markdown、有过程展示、有审批入口），退到它不会丢能力，
    只是格式不合适；反过来误判成 QQ 则会平白阉掉 delete_file。
    """
    cfg = (config or {}).get("configurable") or {}
    channel = cfg.get("channel")
    return channel if isinstance(channel, str) and channel else CHANNEL_WEB


def _channel_block(channel: str) -> str:
    """按渠道追加的头部说明。网页端返回空串——它是基准形态，不需要额外解释。

    放在 head 而不是只靠 _with_answer_note 的尾部约定：head 是「你是谁、在跟谁说话」，
    和 persona 同一层，读到的位置最靠前；尾部约定则是「这次输出要守什么格式」。
    两者重复一句渠道说明是有意的——长 system 里关键约束说一遍容易淹掉。
    """
    if channel not in (CHANNEL_QQ, CHANNEL_HEARTBEAT):
        return ""
    if channel == CHANNEL_HEARTBEAT:
        return (
            "【当前渠道】这是你自己醒过来、主动跟主人说话，不是在回他刚发的消息。"
            "你写出的内容会被切成多条短气泡发到他 QQ 上，所以回复要短、要口语化、"
            "不要用 Markdown 语法。具体格式见下面的【输出约定】。"
            "另外：这次没有人问你任何事，所以不要以“你刚才说……”“回答你的问题”这类"
            "接话的口吻开头，也不要复述系统给你的任务描述——像平时那样直接开口就行。"
        )
    return (
        "【当前渠道】你现在是通过**手机 QQ**跟主人对话，不是网页。"
        "你写出的内容会被切成多条短气泡依次发到他手机上，所以回复要短、要口语化、"
        "不要用 Markdown 语法。具体格式见下面的【输出约定】。"
    )


def _get_result_sink(config: RunnableConfig | None) -> dict | None:
    """从运行配置里取出端点的结果信箱（一个可变 dict），缺省 None。

    用途只有一个：取消（用户暂停）时图任务拿不到最终 state，端点却能从这个信箱里读到
    store_context 已经写下的结果，从而如实回答「这一轮到底存下了没有」——取消恰好落在
    写库之后时，说「没保存」就是在骗用户（见 main.chat_pause 的已知边界）。
    信箱是每请求新建的普通 dict，不进 state：state 要可序列化，且节点间不需要共享它。
    """
    cfg = (config or {}).get("configurable") or {}
    sink = cfg.get("result")
    return sink if isinstance(sink, dict) else None


def _text_of(content) -> str:
    """抽取消息/块的文本：兼容纯 str 与 OpenAI content-block 列表形式。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _str(value) -> str:
    """统一把字段转字符串（additional_kwargs 里的值可能是 None/str 等）。"""
    return value if isinstance(value, str) else ("" if value is None else str(value))


# 图片扩展名 → MIME。模型只认 data URL 里的 MIME，不认文件扩展名；表外的按 png 兜底
# （选文件/粘贴进来的图片绝大多数是这几种；没讨论过的格式不做拒绝）。
_IMAGE_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


def _user_content(text: str, image_names: list | None):
    """把「用户说的话 + 这轮的图片」组装成模型侧 content。

    没有图时原样返回 text（老的纯字符串路径，一字不变）；有图时返回 OpenAI 兼容的
    content-block 列表：一条 text 块 + 每张图一条 image_url 块（data URL）。
    为什么不把图片路径直接给模型：它读不了本地文件，视觉输入必须是图像块。

    文件名只接受「光秃秃的名字」（不含路径分隔符）：这些名字从请求体里来，
    后端拿它拼 IMAGE_DIR 下的路径，放行 ../ 等于让请求方指定读哪个文件。
    读不到（文件被删/名字不对）就跳过这张并记 warning——少一张图还能聊，
    整轮组装失败就什么都没了。
    """
    names = [
        n
        for n in (image_names or [])
        if isinstance(n, str) and n and Path(n).name == n
    ]
    blocks: list = []
    for name in names:
        path = Path(IMAGE_DIR) / name
        try:
            raw = path.read_bytes()
        except OSError:
            logger.warning("[图片] 读不到本轮图片，已跳过：%s", name)
            continue
        mime = _IMAGE_MIME_BY_SUFFIX.get(path.suffix.lower(), "image/png")
        encoded = base64.b64encode(raw).decode("ascii")
        blocks.append(
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
        )
    if not blocks:
        return text
    content: list = []
    if text:
        content.append({"type": "text", "text": text})
    content.extend(blocks)
    return content


def _group_scene_block(session_id) -> str:
    """群聊场合说明：session_id 以 QQ_GROUP_SESSION_ID 开头时返回，其余返回空串。

    插件给每个群各开一条会话，id 形如 `qq_group_<群号>`；旧配置下也可能就是裸的
    `qq_group`。所以这里按键前缀判定，而不是精确相等——精确相等会让按群隔离后的
    群消息全部退回「私聊场合」。

    和 _channel_block 同属「你是谁、在跟谁说话」这一层。放在它**之后**是有意的：
    渠道块里“跟主人对话”的说法在群里要由这段重新界定——长 system 里后出现的才作数。
    人格（PERSONA_PROMPT）原样保留；纯文本与短气泡的格式约定仍只由 _channel_block(qq)
    与 QQ_ANSWER_NOTE 负责，这里不复制。
    """
    sid = _str(session_id).strip()
    if not sid.startswith(QQ_GROUP_SESSION_ID):
        return ""
    return QQ_GROUP_SCENE_PROMPT.strip()


def _with_answer_note(messages: list, note: str = ANSWER_NOTE) -> list:
    """返回局部副本：把输出约定并入头部 SystemMessage（不污染黑板/入库）。

    OpenAI 兼容接口对「位于消息列表最前的 system」兼容性最好，故只并入 index 0。
    note 由调用方给：父 agent 用 ANSWER_NOTE，子 agent 用 SUB_ANSWER_NOTE
    （两份在 make_nodes 里按角色选定，见那里的说明）。
    """
    if messages and isinstance(messages[0], SystemMessage):
        return [SystemMessage(content=messages[0].content + note)] + list(messages[1:])
    return [SystemMessage(content=note)] + list(messages)


# ── 微调模型改稿（可选出口，默认关）─────────────────────────────────
# 开着时：主模型把答案写完之后，再让本机那个微调过的小模型把这段话换种说法重写一遍，
# 重写后的才是最终答案（前端看到的、库里存的都是它）。
# 关着时：一个字都不改，整条数据流跟从前完全一样。
REWRITE_SYSTEM_PROMPT = (
    "你是改稿的编辑。下面会给你「用户说的话」和「已经写好的回复」。\n"
    "你的活儿只有一件：把这段回复换一种说法重写一遍，只输出重写后的正文。\n"
    "要求：\n"
    "1. 意思不能变。数字、文件名、代码、链接、命令一律照抄，不许删也不许改。\n"
    "2. 长度跟原来差不多，别扩写也别缩写。\n"
    "3. 只输出正文本身。不要写「好的」「以下是」这类开场白，不要复述用户的问题，"
    "也不要用任何标题或分隔线把它切成小节。"
)


async def _rewrite_answer(question: str, answer: str) -> str:
    """把最终答案交给微调模型重说一遍，返回它写出来的正文。

    为什么要 question：只给答案的话，模型会把这段话当成一段没头没尾的独白，
    容易顺着往下续写（这个 2B 模型本来就有「把对话当续写」的毛病）。
    带上用户那一句，它至少知道自己在回谁。
    """
    messages = [
        SystemMessage(content=REWRITE_SYSTEM_PROMPT),
        HumanMessage(content=f"【用户说的话】\n{question}\n\n【已经写好的回复】\n{answer}"),
    ]
    resp = await _llm_rewrite.ainvoke(messages)
    text = _text_of(resp.content).strip()
    # 改稿模型一个字没吐时退回原答案：空答案落库会让这一轮在刷新后凭空消失
    # （main.chat_history 跳过 assistant_message 为空的行）。
    return text or answer



# ── 正文清洗：剥掉被带偏的过程小节标题 ──────────────────────────────
# 历史轮次一旦被模型照着「回带块」的格式模仿，正文就会以这些标题开头再写一遍过程，
# 随后入库、又被当范例带回去，形成正反馈（实测已出现：assistant_message 3787 字，
# 开头就是「本轮深度思考」，其中那段推理还是正文里现编的，与真正的 think_content 无关）。
# 根治靠 prepare_context 不再回带任何标签（见 _native_turn）；这里是在入口处再兜一道，
# 顺带把存量污染行清掉——纯读时处理，不动数据库。
_LEAK_HEADERS = ("【本轮深度思考】", "【工具调用与结果】", "【读取到的文件内容】")
_LEAK_HEADER_MAX_LEN = max(len(h) for h in _LEAK_HEADERS)


def _strip_leaked_sections(text: str) -> str:
    """剥掉正文开头模仿回带块而写出的过程小节标题行（纯函数，前缀单调）。

    只吃「开头的连续标题行 + 它们之间的空行」，碰到第一行真实正文立刻停。
    为什么不一路剥到下一处标题：'小节正文到哪结束、真正的回答从哪开始'在纯文本上
    不可判定，宁漏剥也不误吃用户真正要看的回答。

    为什么剥空就返回空串（由调用方决定是否退回原文）：流式侧按本函数的增量推送，
    只有输出恒为输入的「延长前缀」，增量才等于最终文本。若这里自作主张在剥空时
    返回原文，一次「先只收到标题行、再收到正文」的流就会出现「先吐标题、又收回去」
    的非单调跳变。要退回原文的调用方用 _strip_or_keep。
    """
    if not text:
        return text
    lines = text.split("\n")
    index = 0
    saw_header = False
    for line in lines:
        stripped = line.strip()
        if stripped in _LEAK_HEADERS:
            saw_header = True
            index += 1
        elif not stripped and saw_header:
            index += 1  # 标题之间/之后的空行跟着标题一起吃掉，免得留一串前导空行
        else:
            break
    if not saw_header:
        return text
    return "\n".join(lines[index:])


def _strip_or_keep(text: str) -> str:
    """剥离分节标题；若剥完为空则退回原文。

    为什么不能剥成空串：main.chat_history 会跳过 assistant_message 为空的行，
    落库成空串等于让这一轮在刷新后凭空消失。剥空只可能是整条消息都是标题行，
    那种情况下留着原文（哪怕不好看）也比丢一轮强。
    """
    stripped = _strip_leaked_sections(text)
    return stripped if stripped.strip() else text


def _strip_leaked_lines(text: str) -> str:
    """把正文里**单独成行**的禁用标题整行删掉（历史回带专用，不用于流式）。

    与 _strip_leaked_sections 的分工：后者只吃开头的连续标题行——那是为了前缀单调，
    好让流式按增量推送；这里是全量文本已知的场合（历史行已在库里定型），可以更彻底。
    被带偏的行常把「工具调用与结果」写在正文中间，只剥开头会把它原样当范例带回去。
    只删标题那一行，不碰它周围任何内容：「小节到哪结束」不可判定，但「哪一行是标记」
    是确定的。
    """
    if not text:
        return text
    return "\n".join(ln for ln in text.split("\n") if ln.strip() not in _LEAK_HEADERS)


def _clean_history_text(text: str) -> str:
    """历史回带用的清洗：删掉所有单独成行的禁用标题，剥空则退回原文。"""
    cleaned = _strip_leaked_sections(_strip_leaked_lines(text)).strip()
    return cleaned if cleaned else text


def _settled_len(text: str) -> int:
    """流式用：返回 text 里「剥离结论已冻结」的前缀长度。

    剥离只作用于开头连续的标题行，而一行必须**整行逐字**等于某个标题才算数，所以只有
    两种时刻能判定首行已定型：
      - 首行已经收到换行；
      - 首行已长过最长标题（不可能再变成标题）。
    否则（首行还在增长且还不够长）整段押后，等下一块——最多多等 _LEAK_HEADER_MAX_LEN
    个字符。没有这一步，流式会在「【本轮深度」还没成形时就先把它推出去」。
    """
    if "\n" in text:
        return len(text)
    if len(text.strip()) > _LEAK_HEADER_MAX_LEN:
        return len(text)
    return 0


# ── 黑板（ChatState）── ─────────────────────────────────────────────
class ChatState(TypedDict):
    """LangGraph 状态。

    dialogue/tool_ctx/trace 语义见模块 docstring。本轮思考正文不进 dialogue（只在
    tool_ctx 里以 reasoning_content 延续）；只有该轮工具往返进 tool_ctx；推理/工具的
    有序记录进 trace，落库时投影成 process_trace 与 think_content/tool_output/file_refs。
    """

    user_message: str      # 用户本次输入
    images: list           # 本轮用户发的图片文件名（/images/ 下，见 main.upload_images）
    session_id: str        # 本轮所属会话，决定历史检索范围与落库归属
    dialogue: list         # 跨轮对话正文：[persona]+历史+当前 user（prepare 一次组装）
    tool_ctx: list         # 仅当轮工具往返（BaseMessage），初值 []
    trace: list            # 有序过程记录（JSON 可序列化），最终入 process_trace
    ai_response: str       # 本轮最终答案（think 的最后一次调用 content）
    tool_rounds: int       # 已执行的工具调用轮数（限制循环上限）
    stored_id: int | None  # 本轮落库后的自增 id（store_context 写入，供 done 事件回传前端）


def _truncate(text: str, cap: int) -> str:
    """按上限截断并加省略标记（cap<=0 表示不限长）。"""
    if cap > 0 and len(text) > cap:
        return text[:cap] + "…（已截断）"
    return text


def _trace_think_text(process_trace) -> str:
    """拼接本轮所有 reasoning 正文——即 think 节点的深度思考全文（不截断）。

    一轮里可能有多次 think（工具往返各一次推理），全部按序拼上。
    """
    if not process_trace:
        return ""
    parts = [
        _str(e.get("text"))
        for e in process_trace
        if isinstance(e, dict) and e.get("kind") == "reasoning"
    ]
    return "\n\n".join(p for p in parts if p)


def _trace_tool_text(process_trace, cap: int = 0) -> str:
    """把一轮的 process_trace 里工具调用/结果抽成紧凑文本（不含思考）。

    cap>0 时**逐条**截断工具返回正文：保留全部调用的骨架，只压短单条结果。相比对
    整段做一次截断，这样后面的工具轮不会被前面一条长结果整个挤掉。
    DB 的 tool_output 列取全量（cap=0），跨轮回带时传 HISTORY_TOOL_CAP。
    """
    if not process_trace:
        return ""
    lines = []
    for entry in process_trace:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        if kind == "tool_call":
            args = entry.get("arguments") or {}
            try:
                arg_text = json.dumps(args, ensure_ascii=False)
            except (TypeError, ValueError):
                arg_text = str(args)
            lines.append(f"[调用了工具「{entry.get('name', '')}」：{arg_text}]")
        elif kind == "tool_result":
            out = _truncate(_str(entry.get("output")), cap)
            lines.append(f"[工具「{entry.get('name', '')}」返回：{out}]")
    return "\n".join(lines)


# 定义函数 _trace_tool_calls，用于把一轮的 process_trace 里的工具调用与结果配对
def _trace_tool_calls(process_trace) -> list:
    """
    param: process_trace - 有序过程记录列表，每个元素是字典，包含 kind、name、arguments、output 等字段
    做什么的: 把一轮的 process_trace 里的工具调用（tool_call）与随后的工具结果（tool_result）配对，
              返回结构化列表，供压缩提示词使用
    大致流程与解释:
        1. 若 process_trace 为空，直接返回空列表
        2. 第一遍：把所有 tool_call 收进 out，并记下 id → 在 out 里的下标
        3. 第二遍：tool_result 按 tool_call_id 找回它那条 call，填上结果摘要；
           对不上（老数据没有 id）就退回「挂到最后一条还没结果的 call 上」
    为什么要这么做:
        - 压缩历史时只需保留工具调用的结论，不需要原始输出过程
        - 从 process_trace 现算配对，避免在数据库中冗余存储 tool_calls 列
        - result_summary 按 HISTORY_TOOL_CAP 截断，防止摘要本身过长
        - **必须按 id 配，不能按位置**：tools_node 是「先把所有 call 推完、再把所有
          result 推完」（见其内的两段循环），同轮并行时 trace 的顺序是
          [callA, callB, resultA, resultB]。原先「结果挂到 out 最后一条」会让 resultA
          落到 B 上、resultB 因为 B 已有摘要被整个丢掉——两条都错，摘要里工具结论张冠李戴。
          平时不易察觉，但同轮并行会把它从偶发变成每轮必发。
        - 不把两条合并成 {callA: resultA} 那种形状：直播流里 tool_call 是执行**前**推的、
          tool_result 是执行**后**推的，是两个真实时刻，合并会让实时与存储两种形状分叉。
    return: list，每个元素为 {"name": str, "args": dict, "result_summary": str}
    """
    # 如果传入的 process_trace 为空（None 或空列表），直接返回空列表
    if not process_trace:
        return []
    # 初始化用于存放配对结果的列表
    out: list = []
    # id → out 下标。tool_call 与 tool_result 都带 id，配对照它，不看位置。
    by_id: dict = {}
    # 遍历 process_trace 中的每一个条目（第一遍：只收 call）
    for entry in process_trace:
        # 如果条目不是字典，跳过（防御非法数据）
        if not isinstance(entry, dict):
            continue
        # 取出条目的类型字段
        kind = entry.get("kind")
        # entry.get 返回: 任意类型，若键不存在则返回 None
        # 只处理工具调用条目
        if kind != "tool_call":
            continue
        # 将工具调用信息追加到 out，result_summary 先留空
        out.append(
            {
                # 工具名称，转为字符串
                "name": _str(entry.get("name")),
                # _str 返回: str，统一转成字符串
                # 工具参数，若为 None 则用空字典
                "args": entry.get("arguments") or {},
                # entry.get 返回: 任意类型，若键不存在则返回 None
                # 结果摘要，初始为空字符串
                "result_summary": "",
            }
        )
        # out.append 返回: None
        call_id = entry.get("id")
        # 同 id 覆盖时后者获胜：重复 id 本身就是异常，但报错无从报起（这函数只服务压缩
        # 提示词），取后者至少让「最后一次调用」的结果有着落。
        if call_id:
            by_id[call_id] = len(out) - 1

    # 第二遍：只收 result，按 id 归位
    for entry in process_trace:
        if not isinstance(entry, dict) or entry.get("kind") != "tool_result":
            continue
        call_id = entry.get("tool_call_id")
        idx = by_id.get(call_id) if call_id else None
        if idx is None:
            # 老数据（trace 里还没有 id 字段）或结果对不上任何 call：退回位置配对。
            # 从后往前找第一条还没结果的——比原先只看 out[-1] 好一点，至少不丢结果。
            idx = next(
                (i for i in range(len(out) - 1, -1, -1) if not out[i]["result_summary"]),
                None,
            )
            if idx is None:
                continue
        # 同一个 call 出现第二个结果时保留先到的（正常不会发生，防御 ToolNode 重放）
        if out[idx]["result_summary"]:
            continue
        # 从结果条目中取出 output，截断后填入该工具调用的 result_summary
        out[idx]["result_summary"] = _truncate(_str(entry.get("output")), HISTORY_TOOL_CAP)
        # _str 返回: str
        # _truncate 返回: str，按上限截断并加省略标记
    # 返回配对后的结构化列表
    return out

def _context_chars(state: ChatState) -> int:
    """估算本轮实际发给模型的内容规模（字符数）。

    dialogue + tool_ctx 就是 think_node 每次调用时可见的全集。必须把 reasoning_content
    与 tool_calls 的参数一并算上：它们和 content 一样进请求体（历史轮的原生推理更是
    一等 payload），漏算会让压缩在窗口实际溢出之后才触发。
    字符数 ≈ token×3 已足够判定是否越阈值——精确 tokenizer 不值得为此引入依赖。
    """
    total = 0
    messages = list(state.get("dialogue") or []) + list(state.get("tool_ctx") or [])
    for msg in messages:
        total += len(_text_of(getattr(msg, "content", "")))
        kwargs = getattr(msg, "additional_kwargs", None) or {}
        total += len(_str(kwargs.get("reasoning_content")))
        for call in getattr(msg, "tool_calls", None) or []:
            try:
                total += len(json.dumps(call.get("args") or {}, ensure_ascii=False))
            except (TypeError, ValueError):
                total += len(_str(call.get("args")))
    return total


def _canonical(raw_path) -> str:
    """规范化文件地址为绝对路径；空串或非法路径（含 NUL 等）时原样返回，绝不抛。

    与 file_tools 的索引/回读共用 _canonical_path，保证同一条路径在「写入 file_refs」
    与「从 process_trace 取 file_path」两侧算出的键逐字一致。
    """
    path = _str(raw_path).strip()
    if not path:
        return ""
    try:
        return _canonical_path(path)
    except Exception as exc:  # noqa: BLE001 —— 路径规范化失败必须降级而非中断整轮上下文
        logger.debug("文件地址规范化失败，按原样使用：%s（%s）", path, exc)
        return path


def _trace_file_refs(process_trace) -> list:
    """抽出本轮读到的文件地址：[{"path": 规范化绝对路径, "name": 文件名}]。

    取自 tool_call 的参数（覆盖 read_file_full / read_file_preview，两者的地址都在
    arguments.file_path 里）与 tool_result 显式记录的 file_path；按规范化路径去重保序。
    """
    if not process_trace:
        return []
    refs: list = []
    seen: set[str] = set()

    def _add(raw_path) -> None:
        canonical = _canonical(raw_path)
        if not canonical or canonical in seen:
            return
        seen.add(canonical)
        refs.append({"path": canonical, "name": Path(canonical).name})

    for entry in process_trace:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        if kind == "tool_call":
            # 写入的文件不计入 file_refs：它是模型自己的产物，正文就在同轮 tool_call
            # 参数里。计入会导致此后每一轮都按地址重新读盘、把自己的输出重复灌回上下文
            # （每个文件每轮最高 HISTORY_FILE_TEXT_CAP 字）。edit_file 的参数名是 path
            # 不是 file_path，本来就取不到，不必单列。
            if _str(entry.get("name")) == WRITE_FILE_TOOL_NAME:
                continue
            _add((entry.get("arguments") or {}).get("file_path"))
        elif kind == "tool_result":
            _add(entry.get("file_path"))
    return refs


def _trace_file_full_text(process_trace, canonical_path: str) -> str:
    """从 process_trace 里取某个文件当时读到的全文（按地址读盘失败时的兜底）。

    新版 read_file_full 与旧版 read_file 的 tool_result 都带 file_path + full_text，
    路径都经 _canonical_path 规范化，故能与此处入参逐字比对。
    """
    if not process_trace:
        return ""
    for entry in process_trace:
        if not isinstance(entry, dict) or entry.get("kind") != "tool_result":
            continue
        if _str(entry.get("file_path")) != canonical_path:
            continue
        full = _str(entry.get("full_text"))
        if full:
            return full
    return ""


def _load_history_file_text(ref: dict, process_trace) -> str:
    """按地址取一份文件的正文（供跨轮回带），带截断与兜底。

    主路径是重新读盘（文件改了就读到新内容）；以下情况改用本行 process_trace 里
    该文件当时的 full_text：
      - 文件已删除 / 无权限 / 路径失效；
      - 非纯文本后缀（docx、pdf 等，硬按 utf-8 读只会得到乱码）；
      - 读到了但内容为空。
    任何异常都不外抛——单份文件读不到不该拖垮整轮上下文组装。
    """
    path = _str(ref.get("path"))
    if not path:
        return ""
    if Path(path).suffix.lower() in _TEXT_FILE_SUFFIXES:
        try:
            # 只读到截断上限的两倍：够判断是否截断，又不会把超大文件整个读进内存。
            read_limit = HISTORY_FILE_TEXT_CAP * 2 if HISTORY_FILE_TEXT_CAP > 0 else -1
            with Path(path).open("r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read(read_limit)
            if text.strip():
                return _truncate(text, HISTORY_FILE_TEXT_CAP)
        except Exception as exc:  # noqa: BLE001 —— 见 docstring：绝不外抛
            logger.info("跨轮回带：按地址读取 %s 失败（%s），改用过程记录兜底", path, exc)
    return _truncate(_trace_file_full_text(process_trace, path), HISTORY_FILE_TEXT_CAP)


def history_file_texts(row: dict) -> list:
    """把一行历史的文件地址解析成正文：[{path, name, text}]（按地址取不到则 text 为空串）。

    供 /history 直接给出「通过地址获取到的文件文本」，与 prepare_context 的回带同源，
    保证接口看到的就是模型将看到的。新行读 file_refs 列，老行现算 process_trace。
    """
    refs = row.get("file_refs") or _trace_file_refs(row.get("process_trace"))
    out = []
    for ref in refs:
        if not isinstance(ref, dict):
            continue
        out.append(
            {
                "path": _str(ref.get("path")),
                "name": _str(ref.get("name")),
                "text": _load_history_file_text(ref, row.get("process_trace")),
            }
        )
    return out

def _tool_args(entry: dict) -> dict:
    """把 trace 里的工具参数归一成 dict。

    langchain 序列化 tool_calls 时对 args 直接 json.dumps：args 若是字符串，会写出
    「"{\\"query\\":…}"」这种双重编码的假 JSON。老行的 arguments 可能是字符串，故统一
    解析成 dict；解析不出就给空 dict（宁可少一次参数，也不要送出结构非法的请求）。
    """
    args = entry.get("arguments")
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _reasoning_kwargs(reasoning: str) -> dict:
    """把一段推理挂成 additional_kwargs（llm_patch 据此写回请求体的 reasoning_content）。

    空串等于不挂：llm_patch 的判据是 `if rc`，挂空串既不会进请求体，又让「这一轮到底
    有没有推理」在本地看起来像有。
    """
    if not reasoning:
        return {}
    return {"reasoning_content": _truncate(reasoning, HISTORY_REASONING_CAP)}


def _tool_message_content(entry: dict, cap: int) -> str:
    """还原「当时那次工具返回的原文」——即真正喂回模型的那段文本。

    read_file_full 是例外：它的 output 只是「已读取全文 N 字：xxx」的短摘要，真正喂回
    模型的全文在 full_text 里（见 tools_node）。旧 read_file 正好相反——喂回模型的是
    digest（存在 output 里），full_text 反而只是存档。两个工具方向相反，不区分就会
    回带错内容。
    """
    if _str(entry.get("name")) == "read_file_full":
        full = _str(entry.get("full_text"))
        if full:
            return _truncate(full, cap)
    return _truncate(_str(entry.get("output")), cap)


def _attach_result(calls: list, entry: dict) -> None:
    """把一条 tool_result 挂到它对应的调用上。

    配对优先级：显式 tool_call_id > 同名的未配对调用 > 最早的未配对调用。
    新行有 id，第一条就命中。老行没存 id，只能按位置猜——「同名的第一个」比老写法
    「永远填最后一条」更接近真相：一个单元里连调 4 次 retrieve_memory 时，老写法会把
    4 条结果全算到最后一次调用上，前三次反而没有结果。
    猜错也不会拼出非法消息：没配上结果的调用在 _native_turn 里会被整条丢掉。
    """
    call_id = _str(entry.get("tool_call_id"))
    if call_id:
        for call in calls:
            if call["id"] == call_id:
                if call["result"] is None:
                    call["result"] = entry
                return
        # id 对不上（不应发生）：落到下面的按位置兜底，绝不新造一条无主调用
    name = _str(entry.get("name"))
    for call in calls:
        if call["result"] is None and call["name"] == name:
            call["result"] = entry
            return
    for call in calls:
        if call["result"] is None:
            call["result"] = entry
            return


def _trace_tool_groups(process_trace, row_id) -> tuple:
    """把一行 trace 切成「思考单元」序列，并给出尾段推理。

    一个思考单元 = 一次 think 的产物：它的推理 +（带工具时的）前置正文 + 它发起的工具
    调用及结果。trace 的形状由 think_node/tools_node 决定，恒为：

        reasoning → [think_text] → tool_call… → tool_result… → reasoning → …

    故「遇到 reasoning 就开新单元」。最后一个没有工具调用的单元就是出最终答案的那次
    think，它的推理单独返回（正文由 assistant_message 承担，不在 trace 里）。

    return: (groups, tail_reasoning)
        groups[i] = {"reasoning": str, "content": str,
                     "calls": [{"id","name","args","result": 结果条目或 None}]}
    """
    groups: list = []
    call_seq = 0

    def _current() -> dict:
        if not groups:
            groups.append({"reasoning": "", "content": "", "calls": []})
        return groups[-1]

    for entry in process_trace:
        if not isinstance(entry, dict):
            continue
        kind = entry.get("kind")
        if kind == "reasoning":
            groups.append(
                {"reasoning": _str(entry.get("text")), "content": "", "calls": []}
            )
        elif kind == "think_text":
            _current()["content"] += _str(entry.get("text"))
        elif kind == "tool_call":
            call_seq += 1
            _current()["calls"].append(
                {
                    # 老行的 trace 没存 id，而 langchain 序列化 tool_calls 时 id 是必填
                    # （_lc_tool_call_to_openai_tool_call 直接取 tool_call["id"]）。故按
                    # 「行号 + 本行序号」合成一个确定性 id——它是协议标识符，不是伪造的
                    # 过程内容，且同一行每次算出来都一样，可重复。
                    "id": _str(entry.get("id")) or f"call_hist_{row_id}_{call_seq}",
                    "name": _str(entry.get("name")),
                    "args": _tool_args(entry),
                    "result": None,
                }
            )
        elif kind == "tool_result":
            _attach_result(_current()["calls"], entry)

    tail_reasoning = ""
    if groups and not groups[-1]["calls"]:
        tail_reasoning = groups.pop()["reasoning"]
    return groups, tail_reasoning


def _validate_tool_pairing(messages: list) -> str:
    """校验一批消息的工具配对合法性：合法返回空串，否则返回人话原因。

    这是硬约束：assistant.tool_calls 的每个 id 必须在紧随其后有且仅有一条 tool 消息
    应答，且不允许无主的 tool 消息。违反就是 400，而 400 会让**该会话此后每一轮**都发
    不出去（那几行历史永远在）。离线验证与线上兜底共用这一份判据，避免「离线过了线上
    400」。
    另外要求「带 tool_calls 的 assistant 必须挂着非空推理」：官方要求历史轮次的
    reasoning_content 完整回传，缺了可能被拒。真遇到就整轮降级（见 _native_turn），
    而不是编一段占位推理——那正是本次要拆掉的反模式。
    """
    pending: list = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            calls = msg.tool_calls or []
            if calls and not (msg.additional_kwargs or {}).get("reasoning_content"):
                return "带 tool_calls 的 assistant 没有 reasoning_content"
            for call in calls:
                call_id = call.get("id")
                if not call_id:
                    return "tool_call 缺 id"
                if not isinstance(call.get("args"), dict):
                    return f"tool_call {call_id} 的 args 不是 dict"
                pending.append(call_id)
        elif isinstance(msg, ToolMessage):
            call_id = getattr(msg, "tool_call_id", None)
            if call_id not in pending:
                return f"tool 消息 {call_id} 找不到对应的 tool_call"
            pending.remove(call_id)
    if pending:
        return f"有 {len(pending)} 个 tool_call 没有收到结果"
    return ""


def _native_turn(row: dict, row_id) -> list:
    """把一行历史还原成原生消息序列（不含该行的用户输入）。

    L0 轨迹完整 → [assistant(tool_calls) + tool…]… + assistant(最终答案)，
    推理挂在 reasoning_content 上，由 llm_patch 写回请求体。
    老行（无 process_trace）→ 只有最后一条 assistant，推理取 think_content 列；
    **绝不凭空造 tool 消息**——造不出合法的 tool_call_id，也违背「不伪造过程记录」。
    轨迹残缺时按降级阶梯走，最差退化为「只有最终答案的一条 assistant」。

    只用于**本会话自己的行**。外来行（跨会话共享来的）走 _visible_turn：那边不带
    tool_calls、不带推理，因此也不存在跨会话撞 tool_call id 的问题。
    """
    assistant = _clean_history_text(_str(row.get("assistant_message")).strip())
    think = _clean_history_text(
        _str(row.get("think_content") or _trace_think_text(row.get("process_trace")))
    )
    process_trace = row.get("process_trace")
    if not process_trace:
        return [AIMessage(content=assistant, additional_kwargs=_reasoning_kwargs(think))]

    groups, tail_reasoning = _trace_tool_groups(process_trace, row_id)
    messages: list = []
    for group in groups:
        # L1/L2：只还原「拿到了结果的调用」。同组里没结果的调用当作没发生过——因为
        # assistant.tool_calls 与 tool 消息必须一一对应，少一条结果就得连那条调用一起丢。
        paired = [c for c in group["calls"] if c["result"] is not None]
        if not paired:
            continue
        messages.append(
            AIMessage(
                content=_str(group["content"]),
                tool_calls=[
                    {
                        "name": call["name"],
                        "args": call["args"],
                        "id": call["id"],
                        "type": "tool_call",
                    }
                    for call in paired
                ],
                additional_kwargs=_reasoning_kwargs(
                    _clean_history_text(group["reasoning"])
                ),
            )
        )
        messages.extend(
            ToolMessage(
                content=_tool_message_content(call["result"], HISTORY_TOOL_RESULT_CAP),
                tool_call_id=call["id"],
                name=call["name"],
            )
            for call in paired
        )
    messages.append(
        AIMessage(
            content=assistant,
            additional_kwargs=_reasoning_kwargs(_clean_history_text(tail_reasoning)),
        )
    )

    # L3：仍然不合法就整轮退化。工具配对是链式约束，局部修只会把非法形态往后推，
    # 退化成 [user, assistant(最终答案)] 反而是唯一稳定的形态（老行的老待遇）。
    reason = _validate_tool_pairing(messages)
    if reason:
        logger.warning(
            "跨轮还原降级：第 %s 行工具轨迹不合法（%s），本轮只回带最终答案",
            row_id,
            reason,
        )
        return [AIMessage(content=assistant, additional_kwargs=_reasoning_kwargs(think))]
    return messages


def _visible_turn(row: dict) -> list:
    """把一行**外来会话**的历史还原成那一条 AI 正文消息（不含用户输入）。

    跨会话共享（通道）专用。与 _native_turn 一样**不含该行的用户输入**——那条由
    prepare_context 的渲染循环统一产出（外来行还要带上 [会话名] 前缀），这里只负责
    AI 那一侧，否则用户的话会在时间线里出现两遍。

    与 _native_turn 的差别不只是「少还原一点」：

    1. **不带 process_trace**。那是本轮的过程记录，工具结果可以无上限
       （fetch_rendered_full 的 WEB_FETCH_FULL_MAX_CHARS 默认 0 = 不限，整页正文都能进来）。
       这些体积会被 _context_chars 算进**本会话**的压缩阈值，而 compress_history 又只压
       本会话自己的行——压不动外来内容，于是它是一段结构性无界的尾巴。只取用户可见正文，
       体积就交给来源会话自己的压缩去管（见 compress_history 的 only_if_stale_before）。
    2. **不带 reasoning**。推理是来源会话那条思路的内部产物，对本会话没有意义。上面第 2 段
       那句「reasoning 缺了可能被拒」只针对**带 tool_calls** 的 assistant（见
       _validate_tool_pairing 的要求），外来轮次没有 tool_calls，因此不受它约束——
       **已用一次真跑验证过**（后端起在项目根目录、勾一条有内容的来源、发一轮，HTTP 200，
       没被拒）。所以这里不是「赌服务端宽松」，是不在那条规则的适用范围内。
    3. **没有 tool_calls**，因此也不存在跨会话撞 tool_call id 的问题——曾经的 id_prefix
       命名空间因此可以整个撤掉。

    字段口径照 session_tools._format_turn（只取 user_message + assistant_message 的正文），
    仓库里已有的「只取用户可见正文」先例。
    """
    assistant = _clean_history_text(_str(row.get("assistant_message")).strip())
    if not assistant:
        return []
    return [AIMessage(content=assistant)]


_COMPRESSED_PREFIX = "[COMPRESSED_HISTORY]"


def _strip_summary_prefix(text: str) -> str:
    """剥掉摘要正文开头的 [COMPRESSED_HISTORY] 前缀。

    写入侧（compress_history）保留这个前缀是有用的审计标记——DB 里一眼看出这行是摘要。
    但它对模型没有意义，进 system 之前去掉。
    """
    if text.startswith(_COMPRESSED_PREFIX):
        text = text[len(_COMPRESSED_PREFIX):]
    return text.strip()


def _summary_block(summary: str) -> str:
    """把压缩摘要包装成 system 里的一段（不单独成条，见 prepare_context）。"""
    if not summary:
        return ""
    return (
        "以下是本次对话早期的压缩摘要，用于延续更早的记忆。它是对早期对话的归纳，"
        "不是用户说过的话：不要向用户复述它，也不要模仿它的格式。\n"
        f"{summary}"
    )


def _skill_block() -> str:
    """每轮现读输出目录的 skill.md，包装成 system 里的一段。

    整份注入而不是走工具：skill.md 本身就是「最小化目录」，把它藏到工具后面，AI 得先
    调一次工具才知道该调哪个工具，甚至可能压根不调——那就连地图都没有了。每轮现读
    （而不是启动时读一次）是为了改了立刻生效，不必重启服务；文件不大，内容不变时
    KV 缓存照常命中。
    """
    path = Path(WRITE_OUTPUT_DIR) / "skill.md"
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        # 软失败：读不到就当没有这一块，绝不让对话挂掉（照 _preload_rag_models 的口径）
        logger.warning("读取 skill.md 失败，本轮跳过：%s", exc)
        return ""
    if not text:
        return ""
    return f"以下是输出目录的索引 skill.md，里面写清了每个文件什么时候该读。\n{text}"


def _plaintext_source_ids() -> frozenset:
    """解析 CONTEXT_MERGE_PLAINTEXT_SESSIONS：哪些来源会话在那边只收纯文本（QQ）。

    只影响 _merge_note 里那句格式说明要不要出现、点谁的名，**不影响取数**。
    """
    return frozenset(
        sid.strip() for sid in CONTEXT_MERGE_PLAINTEXT_SESSIONS.split(",") if sid.strip()
    )


async def _merge_specs_for(session_id) -> tuple:
    """取本会话订阅的来源会话，合成 (来源 id, 标签, 是否纯文本来源) 序列。

    来源**只有表 session_subscription 一个权威**（前端会话行上的「通道」按钮勾选，
    见 main.session_subscriptions_put）——不再有环境变量名单：新会话默认不共享任何东西，
    勾选是真的开关。标签取来源会话**此刻**的显示名（来源改名后标记跟着变，不存快照），
    取不到名字就退回会话 id。

    读表出错时返回空序列：通道是锦上添花，数据库抖一下就该退化成「本轮不混排」，
    与 _merge_rows 外层软失败同一个口径，绝不抛到 prepare_context。
    """
    sid = _str(session_id)
    try:
        source_ids = await asyncio.to_thread(get_session_subscriptions, sid)
        # 自注入在这里再挡一道：接口侧已经校验过（main.session_subscriptions_put），
        # 但库里可能存着早于那道校验的脏数据，真放进去会让本会话刚说过的话在时间线里
        # 再看一遍。
        source_ids = [s for s in source_ids if s and s != sid]
        if not source_ids:
            return ()
        titles = await asyncio.to_thread(get_session_display_titles, source_ids)
    except Exception:
        logger.exception("读取会话订阅失败，本轮只带本会话的上下文 session=%s", sid)
        return ()
    plaintext = _plaintext_source_ids()
    return tuple(
        (source, titles.get(source) or source, source in plaintext)
        for source in source_ids
    )


def _row_chars(row: dict) -> int:
    """一行历史折进上下文的体积（只算两侧正文，与混排的体积日志同口径）。"""
    return len(_str(row.get("user_message"))) + len(_str(row.get("assistant_message")))


async def _compress_source(session_id: str, today) -> None:
    """按天给一个来源会话压一次；失败只记日志，绝不影响这一轮的混排。

    单独包一层而不是把 compress_history 塞进 _merge_rows 的大 try：压缩失败时应该
    「按未压缩的内容继续混排」，而不是整轮不混排——两者对用户的价值差得远。
    """
    try:
        await compress_history(
            session_id, visible_only=True, only_if_stale_before=today
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("来源会话按天压缩失败，按未压缩内容继续 session=%s", session_id)


async def _merge_rows(session_id) -> dict:
    """取要混排进**本**会话的外来轮次与摘要（来源见 session_subscription 那张表）。

    返回 {"turns": [(row, 标签), …], "summaries": [(标签, 摘要正文), …],
          "labels": (标签, …), "plaintext_labels": (标签, …)}。

    整体软失败：混排只是锦上添花，任何一步出错都退回「只看本会话」，绝不拖垮这一轮对话。

    每个来源都**先按天压一次、再读一次**（顺序不能反）：压在前是为了收口源头——外来内容
    不参与本会话的压缩（compress_history 只压自己的行），只能在来源那边压；await 等它跑完
    是刻意的，当天第一次混排因此吃到的就是压后的上下文（见 compress_history 的
    only_if_stale_before）。读只读一次 fetch_context_rows——它返回的恰好是「活跃摘要 +
    所有未被压缩的轮次」。

    顺序读各来源、不快并发（不 asyncio.gather）：一次只持一把外来会话的锁，是今天
    「不会循环等待」的结构性保证。
    """
    empty: dict = {"turns": [], "summaries": [], "labels": (), "plaintext_labels": ()}
    specs = await _merge_specs_for(session_id)
    if not specs:
        return empty

    turns: list[tuple[dict, str]] = []
    summaries: list[tuple[str, str]] = []
    labels: list[str] = []
    plaintext_labels: list[str] = []
    today = datetime.now().date()
    try:
        for sid, label, is_plaintext in specs:
            # 先等来源会话当天第一次压缩跑完。它自带会话锁，天然串行化并发触发，
            # 所以直接 await，不牵动 _COMPRESS_TASKS 那套后台任务记账。
            await _compress_source(sid, today)

            # 读一次就够：fetch_context_rows 在 SQL 层只给「is_active=1 AND
            # is_compressed=0」的行，摘要与未被摘要覆盖的轮次都在这里了。
            ctx_rows = await _read_locked(sid, lambda sid=sid: fetch_context_rows(sid))
            text = ""
            for row in ctx_rows:
                if row.get("is_summary"):
                    text = _strip_summary_prefix(_str(row.get("assistant_message")))
                    break
            got = [(row, label) for row in ctx_rows if not row.get("is_summary")]
            if text:
                summaries.append((label, text))
            turns.extend(got)
            # 标签只在**真取到东西**时才记：会话还没写过任何东西（或 id 已失效）时
            # 一个字符都进不来，却因为表里躺着一行订阅而往 head 里写一段「带 [QQ]
            # 前缀的话…」——凭空解释一个时间线里根本不存在的标记。
            if text or got:
                labels.append(label)
                if is_plaintext:
                    plaintext_labels.append(label)
    except Exception:
        logger.exception("读取待混排的来源会话失败，本轮只带本会话的上下文")
        return empty

    # 体积记一笔：混排的轮次会被 _context_chars 计入本会话的压缩阈值，量级得看得见。
    chars = sum(_row_chars(row) for row, _ in turns)
    logger.debug(
        "跨会话混排：%d 轮 + %d 份摘要（约 %d 字符）→ session=%s",
        len(turns),
        len(summaries),
        chars,
        session_id,
    )
    return {
        "turns": turns,
        "summaries": summaries,
        "labels": tuple(labels),
        "plaintext_labels": tuple(plaintext_labels),
    }


def _foreign_summary_block(summaries: list) -> str:
    """把**其它会话**共享过来的压缩摘要包装成 system 里的一段（不单独成条）。"""
    if not summaries:
        return ""
    body = "\n\n".join(f"【{label}】{text}" for label, text in summaries)
    return (
        "以下是主人在**其它会话**里留下的压缩摘要（会话名标在方括号里），用于延续那边的"
        "记忆。它同样是对早期对话的归纳，不是主人说过的话：不要向用户复述它，也不要模仿它的格式。\n"
        f"{body}"
    )


def _merge_note(labels, plaintext_names=()) -> str:
    """解释时间线里的会话标记；没有外来轮次时返回空串。

    plaintext_names 是**在那边只收纯文本**的来源（QQ：_channel_block 会给它加纯文本约束，
    回复也会被切成短气泡）。最后那句格式说明只对它们说、且只在这个集合非空时才说：
    _channel_block 只给 QQ 渠道加纯文本约束，而混排会把大段纯文本样式直接摆到网页端眼前
    ——正是 _strip_leaked_sections / _with_answer_note 那两次踩过的格式反馈环，边界必须
    在这儿划清：那边的限制只属于那边。反过来，来源全是网页会话时这句话整句省略，
    否则等于对着一段普通的 Markdown 材料说「它是纯文本格式的」。
    """
    unique = tuple(dict.fromkeys(labels))
    if not unique:
        return ""
    marks = "、".join(f"[{name}]" for name in unique)
    names = "、".join(unique)
    parts = [
        f"下面这段对话里带 {marks} 前缀的话，是主人在{names}上说的：前缀由系统加上，"
        "不是主人打的字。那不是别人，是同一个主人、同一个你，只是换了个会话说话，"
        "按时间顺序和别的话一起理解就行。"
    ]
    plain = tuple(dict.fromkeys(plaintext_names))
    if plain:
        parts.append(
            f"另有一点：{'、'.join(plain)}那边只收纯文本、排版上不加 Markdown，那是**那边**"
            "的限制，不代表你在当前渠道也要写成那样——你在当前渠道照常用你本来的格式回答。"
        )
    return "\n".join(parts)


def _render_cards(hits: list[dict]) -> str:
    """把检索到的资料卡排成本轮输入前面的一段参考。

    param: hits - viking 检索结果，每项含 uri / kind / title / text
    做什么的: 拼成一段带来源路径的纯文本
    大致流程与解释:
        1. 每条都写明 uri：模型想深挖就照这个路径调 viking_read，不用猜
        2. 开头明说「未必相关、自己判断」——自动检索一定会翻出些不着边的，
           不把话说在前面，模型会拿一条无关经验当依据往下推
        3. 只给摘要不给全文：全文要模型自己决定要不要看，这一层不替它决定
    return: 可直接拼进 HumanMessage 的文本
    """
    lines = [
        "【资料库 · 自动检索】",
        "下面几段是从主人自己的资料库里按这句话翻出来的，可能相关也可能不相关，",
        "用不用、信多少你自己判断。要看全文就用 viking_read 按路径去读。",
        "",
    ]
    for hit in hits:
        lines.append(f"── {hit['uri']}")
        lines.append(hit["text"].strip())
        lines.append("")
    return "\n".join(lines).rstrip()


async def prepare_context(
    state: ChatState,
    config: RunnableConfig | None = None,
    role: str = "main",
) -> dict:
    """节点一：组装对话黑板 dialogue（一次完成，本轮不再变）。

    role 只有 "main"（默认）与 "sub" 两种，决定头部 system 用哪一份：父 agent 是 persona +
    skill 索引 + 压缩摘要 + 跨渠道合并的说明，子 agent 整条换成 SUB_SYSTEM_PROMPT。这个参数**不必
    经 state 传递**——它产生自图的装配期，子图用 functools.partial(role="sub") 绑好后
    add_node（见 build_workflow）。默认值让独立调用方（_native_context_probe.py）零改动。
    config 只读其中的 channel（决定 head 里要不要加渠道说明）；本节点不推事件、不读信箱。

    历史按**原生消息**还原，不再把过程压成散文塞进 assistant 正文——那样做会让模型看到
    一组「我上轮说过的话恰好长这样」的格式范例，于是模仿着把过程和推理写进 content，
    再入库、再被当范例回带（实测已发生的正反馈，见 _strip_leaked_sections）。

    - persona SystemMessage（非空才注入），**活跃摘要并入这一条**：摘要不是「某个用户
      说了什么」，独自成条会造出第二条 system；
    - 跨轮历史：**只取未被压缩的行**（is_active=1 AND is_compressed=0），每轮 = 用户
      HumanMessage + 原生消息序列（见 _native_turn）：assistant(tool_calls) + tool… +
      assistant(最终答案)，推理挂在 reasoning_content 上；
    - **跨会话共享 / 通道**（仅 role="main"）：把**这条会话在 session_subscription 里
      订阅的来源会话**的轮次按 (created_at, id) 与上面的历史混成**同一条时间线**，外来轮次
      的用户输入带 [会话名] 前缀、只还原用户可见正文（见 _merge_rows / _visible_turn）。
      两边的轮次各归各的会话——共享只影响本次请求里看到什么，谁的压缩也不会把对方吞进
      自己的摘要；
    - 末尾追加当前用户输入。
    同时把 tool_ctx / trace 复位、tool_rounds 归零。

    组装前先取本会话的压缩锁：若上一轮触发了后台压缩且尚未完成，本轮在此挂起等待，
    保证读到的是压缩后的新鲜上下文（超时则放行，见下）。
    """
    session_id = state.get("session_id")
    # 只锁「读历史」这一段，不锁整轮——整轮持锁会把同会话对话串行化。锁的细节见 _read_locked。
    rows = await _read_locked(session_id, lambda: fetch_context_rows(session_id))

    own_rows: list[tuple[dict, str | None]] = []
    summary_text = ""
    for row in rows:
        if row.get("is_summary"):
            # 每会话至多一条活跃摘要。不在这里单独成条，而是并进下面的头部 system。
            summary_text = _strip_summary_prefix(_str(row.get("assistant_message")))
            continue
        own_rows.append((row, None))

    # 跨会话共享：本会话订阅的来源会话的轮次按时间插进同一条时间线，摘要并入头部。
    # 只给父 agent 做：子 agent 面对的是父 agent 派下来的一条任务，别的会话的上下文与它无关
    # （它的 head 整条换成 SUB_SYSTEM_PROMPT，也不该看到那些说明），白读几趟数据库更没道理。
    #
    # 排序键里的 id 是 conversation_history 的主键、全表自增：同秒内也能定序，跨会话混排
    # 用不着担心并列。created_at 兜底成 datetime.min：老行若缺这一列，宁可全排到最前面，
    # 也不能让排序抛 TypeError 把整轮对话打死。
    merged = (
        await _merge_rows(session_id)
        if role == "main"
        else {"turns": [], "summaries": [], "labels": (), "plaintext_labels": ()}
    )
    timeline = own_rows + list(merged["turns"])
    timeline.sort(
        key=lambda item: (item[0].get("created_at") or datetime.min, item[0].get("id") or 0)
    )

    dialogue: list = []
    for row, label in timeline:
        user = (row.get("user_message") or "").strip()
        assistant = (row.get("assistant_message") or "").strip()
        if not user and not assistant:
            continue
        # 会话标记只打在用户输入上：_native_turn 产出的 assistant(tool_calls) 消息 content
        # 可能是空的，往里塞前缀纯属噪声；而每条外来轮次都以带标记的用户输入开头，归属
        # 已经够清楚。旧行可能压根没有 user_message，此时就只剩一条 assistant，不加标记。
        # 本会话自己发的图按存下的文件名还原成多模态块（下一轮追问「刚才那张图」还认得出）；
        # 外来会话行本来就不含用户输入，只带标记文字，不带图。
        if label and user:
            dialogue.append(HumanMessage(content=f"[{label}] {user}"))
        else:
            dialogue.append(
                HumanMessage(content=_user_content(user, None if label else row.get("images")))
            )
        # 按**有没有标记**分流还原方式：有标记的就是共享来的外来行，只用 _visible_turn 出
        # 两条纯文本（不带工具轨迹、不带推理）；本会话自己的行（label 为空）走 _native_turn
        # 全量原生还原，逐字不变。外来行既然不带 tool_calls，跨会话撞 tool_call id 的问题
        # 也就从根上不存在了。
        if label:
            dialogue.extend(_visible_turn(row))
        else:
            dialogue.extend(_native_turn(row, row.get("id")))

    # 头部 system = persona + skill 索引 + 压缩摘要 + 混排说明，合成同一条：请求里保持
    # 「恰好一条 system 且在首位」——DeepSeek 文档示例只有这一种形态。_with_answer_note 追加
    # 的输出约定会落在它的末尾，作为最后一条指令反而更利。
    # 排序：persona 与 skill 都是「长期成立」的，压缩摘要是「本轮状态」，状态贴着对话；
    # 两份摘要在前、解释标记的话在后——先给事实，再给「怎么读这些事实」。
    if role == "sub":
        # 子 agent 的 head 整条换掉：persona（朝武芳乃）和 skill 索引都是「和用户对话」
        # 才需要的东西，它面对的是父 agent 派下来的一条任务（见 SUB_SYSTEM_PROMPT）。
        # summary_text 不拼：子会话 id 带 tool_call_id，每次调用都是全新空会话，
        # 这个循环本来就不会取到任何行，也就没有摘要可言。
        head = SUB_SYSTEM_PROMPT
    else:
        # 渠道说明紧跟在 persona 之后：它和 persona 同属「你是谁、在跟谁说话」
        # 这一层，排在 skill 索引与压缩摘要（都是「本轮状态」）之前。
        # 群聊场合说明再排在其后：渠道块里“跟主人对话”的说法在群里要由它重新界定。
        channel = _get_channel(config)
        head = "\n\n".join(
            part
            for part in (
                PERSONA_PROMPT,
                _channel_block(channel),
                _group_scene_block(session_id),
                _skill_block(),
                _summary_block(summary_text),
                _foreign_summary_block(merged["summaries"]),
                _merge_note(merged["labels"], merged["plaintext_labels"]),
            )
            if part
        )
    if head:
        dialogue.insert(0, SystemMessage(content=head))

    # 资料库自动检索：拿主人这句话去 viking 库里翻最像的几张卡，垫在本轮输入前面。
    # 默认关（VIKING_AUTORECALL_ENABLED=0）——每轮都翻意味着「在吗」也能翻出三张卡，
    # 先让人看着日志判断值不值，再决定常开。
    # 只给主对话做：子 agent 拿到的是父 agent 派的一条任务，心跳那轮是系统给的意图，
    # 两者都不是「主人在问什么」，检索出来的东西跟它无关。
    cards_block = ""
    if (
        role == "main"
        and VIKING_AUTORECALL_ENABLED
        and _get_channel(config) != CHANNEL_HEARTBEAT
    ):
        try:
            # 检索要跑嵌入和重排，纯 CPU 计算，放线程池里跑，别把事件循环卡住。
            from backend.viking.retrieve import search as viking_search

            hits = await asyncio.to_thread(viking_search, state["user_message"])
        except Exception:
            # 检索坏了不能拖累对话：这一轮当没检索到，照常往下走。
            logger.exception("[资料库] 检索失败，本轮不注入 session=%s", session_id)
            hits = []
        if hits:
            cards_block = _render_cards(hits)

    # 当前用户输入单独放在末尾（不重复进入历史块）。
    # 心跳那轮没有用户输入——state 里装的是系统给的意图。原样拼成 HumanMessage 会让模型
    # 以为主人刚说了这句话，于是按「回答他」的语气开口。包一层内部提示，让它明白这是
    # 自己醒来时看到的东西，而不是谁对它说的话。
    if _get_channel(config) == CHANNEL_HEARTBEAT:
        dialogue.append(
            HumanMessage(
                content=(
                    "【内部提示·后台自检】你刚刚自己醒过来检查了一遍，发现这件事需要处理：\n"
                    f"{state['user_message']}\n"
                    "现在决定怎么跟主人说。没有人正在等你回答。"
                )
            )
        )
    elif cards_block:
        # 资料卡和主人这句话放进同一条 HumanMessage：多插一条同角色消息，各家 API 对
        # 连续同角色消息的合并规则不一致，而分清楚「哪段是资料、哪段是他说的」只要
        # 一个显眼的分隔就够。带图时图片块接在这段文字后面（同一轮）。
        dialogue.append(
            HumanMessage(
                content=_user_content(
                    f"{cards_block}\n\n"
                    "【主人本轮说的话】\n"
                    f"{state['user_message']}",
                    state.get("images"),
                )
            )
        )
    else:
        dialogue.append(
            HumanMessage(content=_user_content(state["user_message"], state.get("images")))
        )

    # 线上兜底：每一行还原时已各自校验过，这里再对整条请求验一次——跨行 id 串味、日后
    # 新增的拼接逻辑都只会在这一层露头。真报出来就是 400 前夜的信号，用 error 级别。
    pairing = _validate_tool_pairing(dialogue)
    if pairing:
        logger.error(
            "组装出的请求工具配对不合法（%s），本轮可能被 API 拒绝 session=%s",
            pairing,
            session_id,
        )

    # 上下文体量诊断：只记一行，不改任何行为。空回复排查用（2026-11-02）。
    try:
        _chars = sum(len(_str(m.content)) for m in dialogue)
        _think_chars = sum(
            len(_str((m.additional_kwargs or {}).get("reasoning_content"))) for m in dialogue
        )
        logger.info(
            "[上下文] session=%s 消息=%d 条 总字数=%d 其中推理=%d 外来轮次=%d 本轮输入=%d 字",
            session_id,
            len(dialogue),
            _chars,
            _think_chars,
            len(merged["turns"]),
            len(_str(state.get("user_message"))),
        )
    except Exception:
        logger.exception("[上下文] 体量统计失败")

    return {
        "dialogue": dialogue,
        "tool_ctx": [],
        "trace": [],
        "ai_response": "",
        "tool_rounds": 0,
    }


def make_nodes(tool_node: ToolNode, llm_with_tools, role: str = "main"):
    """按角色造一套节点函数——父图、子图各调一次，两套互不相干。

    工具表走形参而不是模块全局，这是**子 agent 不能递归**的结构性保证：Python 的 LEGB
    规则下，内层函数引用外层函数的形参时会把它放进 cell，而**每次调用 make_nodes 都创建
    一批新的 cell**。于是子图拿到的 think_node 里压根不存在一个绑了 task 的模型对象——
    不是「检查后拦住」，是作用域链里根本解析不到别的值。

    为什么用工厂而不是复制两份节点：两张图必须共用同一套节点实现，否则
    `_validate_tool_pairing` 的硬约束、trace 的形状、SSE 事件契约会在父子之间各自漂移。

    **破坏条件**：谁把工具表改回模块全局、或在 make_nodes 里 global 一下，隔离就没了。

    llm（无工具模型）不在形参里：父子共用同一个，直接读模块级即可。
    """
    # 输出约定按角色定一次（不放在每次调用里算）：父 agent 用 persona 版叠上规划/委派段，
    # 子 agent 用任务版。子图里**不能**出现规划段——它没有 todo_write 也没有 task，
    # 教它去用不存在的工具只会白烧轮次。
    #
    # 渠道也只在父 agent 这一侧分：子 agent 面对的是父派下来的一条任务，跟用户在哪个端
    # 说话无关，它的产出必须自包含，格式由 SUB_ANSWER_NOTE 定死，所以两个槽位填同一份。
    # 两串都在装配期算好、每轮只挑一个用，为的是保住「按角色定一次」这个性质——
    # _planning_note() 的结果不该每一轮重新拼一遍。
    if role == "sub":
        note_default = note_qq = SUB_ANSWER_NOTE
    else:
        note_default = ANSWER_NOTE + _planning_note()
        note_qq = QQ_ANSWER_NOTE

    async def think_node(state: ChatState, config: RunnableConfig) -> dict:
        """节点二：原生深度思考（也是本链路的作答节点）。

        模型先推理后输出：reasoning_content → thinking 事件（记入 trace），content →
        message 事件（累积 ai_response）。结束时：
          - 有 tool_calls 且在预算内 → 把带该次推理的 AIMessage 追加进 tool_ctx，路由工具；
          - 否则 content 即最终答案 → 记 ai_response，路由落库。
        无 emitter（旧 /chat）走一次性 ainvoke，事件与推理展示退化为空。
        """
        emit = _get_emitter(config)
        rounds = state.get("tool_rounds", 0)
        model = llm_with_tools if rounds < MAX_TOOL_ROUNDS else llm
        model_messages = _with_answer_note(
            list(state.get("dialogue", [])) + list(state.get("tool_ctx", [])),
            note=note_qq
            if _get_channel(config) in (CHANNEL_QQ, CHANNEL_HEARTBEAT)
            else note_default,
        )

        if emit is _noop:
            # 非流式（/chat 兼容）：一次取回完整结果
            async with llm_slot("think"):
                resp = await model.ainvoke(model_messages)
            reasoning = _str((resp.additional_kwargs or {}).get("reasoning_content"))
            content = _text_of(resp.content)
            calls = resp.tool_calls or []
        else:
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            sent = ""  # 已推送出去的清洗后正文，流式增量推送的基准
            acc = None
            # 闸包住整个 for 循环而不是单个 await：流式请求的生命周期是整段迭代，
            # 提前放锁等于让别的会话插进这条还没结束的请求——正是要避免的。
            async with llm_slot("think-stream"):
                async for chunk in model.astream(model_messages):
                    rc = _str((chunk.additional_kwargs or {}).get("reasoning_content"))
                    if rc:
                        reasoning_parts.append(rc)
                        await emit("thinking", {"text": rc})
                    text = _text_of(chunk.content)
                    if text:
                        content_parts.append(text)
                        # 清洗必须在推送之前：前端气泡用的是流式累积文本（finalizeTurn 取
                        # turn.aiText），必须与刷新后按 DB 还原的正文是同一份，否则实时有标题、
                        # 刷新后没标题。_settled_len 保证首行定型前不判、不推。
                        raw = "".join(content_parts)
                        clean = _strip_leaked_sections(raw) if _settled_len(raw) else None
                        if clean is not None and clean.startswith(sent) and len(clean) > len(sent):
                            await emit("message", {"text": clean[len(sent):]})
                            sent = clean
                    acc = chunk if acc is None else acc + chunk
            calls = (acc.tool_calls or []) if rounds < MAX_TOOL_ROUNDS else []
            reasoning = "".join(reasoning_parts)
            content = "".join(content_parts)
            # 收尾补推：首行始终没定型（整段只有标题行）时上面一个字都没推，这里把最终
            # 文本补齐，保证气泡 == 落库值。正常情况下 sent 已是最新，这段不发事件。
            final = _strip_or_keep(content)
            if final.startswith(sent) and len(final) > len(sent):
                await emit("message", {"text": final[len(sent):]})

        # 空回复诊断（2026-11-02）：只记不判，不改任何行为。
        # 动机是「只有思考、没有正文」那批空回复——光看 think_content 分不清是模型
        # 自己停（finish_reason=stop，模型侧行为）还是预算被思考吃光（length，调
        # max_tokens 就能修）。所以把结束原因和 token 用量打出来。
        # 只在「这一轮既没工具调用也没正文」时打 warning：那正好就是 ai_response
        # 会变成空串的时刻，正常的轮次一句不吵。
        if not calls and not _text_of(content):
            try:
                if emit is _noop:
                    meta = dict(resp.response_metadata or {})
                    usage = dict(getattr(resp, "usage_metadata", None) or {})
                else:
                    meta = dict((acc.response_metadata if acc is not None else None) or {})
                    usage = dict(getattr(acc, "usage_metadata", None) or {})
            except Exception:  # 诊断自己绝不能影响主流程
                meta, usage = {}, {}
            logger.warning(
                "空回复诊断 session=%s rounds=%s finish=%s output_tokens=%s "
                "reasoning_tokens=%s reasoning_chars=%s",
                state.get("session_id"),
                rounds,
                meta.get("finish_reason"),
                usage.get("output_tokens"),
                (usage.get("output_token_details") or {}).get("reasoning"),
                len(reasoning or ""),
            )

        # 更新黑板：trace 记录本次推理（有工具时连前置正文一并记）；工具/答案二选一
        trace = list(state.get("trace", []))
        updates: dict = {"trace": trace}
        if reasoning:
            trace.append({"kind": "reasoning", "text": reasoning})

        if calls:
            # 有 tool_calls 的轮里，模型可能先吐一句面向用户的正文（如“我先查一下…”），
            # 它不是最终答案：不入 ai_response，只记 trace(think_text) 供刷新还原；同时
            # 原样作为 assistant 正文喂回下一轮，与 DeepSeek 规范
            # “assistant = content + reasoning_content + tool_calls”逐字对齐。
            # 清洗同正文：它也会跨轮回带、也会被前端面板展示。
            content = _strip_or_keep(content)
            if content:
                trace.append({"kind": "think_text", "text": content})
            kwargs = {"reasoning_content": reasoning} if reasoning else {}
            new_tool_ctx = list(state.get("tool_ctx", [])) + [
                AIMessage(content=content, tool_calls=calls, additional_kwargs=kwargs)
            ]
            updates["tool_ctx"] = new_tool_ctx
            return updates

        # 落库前清洗：剥掉模仿回带块写出的过程小节标题。这里是权威值（非流式路径也走这），
        # 与流式侧推出去的文本必须一致，否则刷新前后两个样。
        answer = _strip_or_keep(content)
        if answer != content:
            # 这是判断根因有没有修好的仪表：范式拆掉后应迅速收敛到零。持续出现说明
            # ANSWER_NOTE 压不住，或者又冒出了新的模仿源。
            logger.warning(
                "正文出现模仿回带块的分节标题，已剥离 %s 字 session=%s",
                len(content) - len(answer),
                state.get("session_id"),
            )

        # 可选改稿：开着才走。它只改「这一轮最终要说出去的那句话」，其余一概不动。
        # 三条边界，都是照着这个 2B 模型的毛病定的：
        #   1. 只认不带工具的那一轮（calls 为空的分支才到这里），带工具的轮次不进
        #      ai_response，本来就不会被改。
        #   2. 失败就当没开：连不上/超时/报错一律退回主模型原话。改写是锦上添花，
        #      不能因为它把一整轮对话搞没。
        #   3. 文本没变化就不发事件（白推一段一模一样的字，前端会闪一下）。
        if REWRITE_ENABLED and answer.strip():
            try:
                rewritten = await _rewrite_answer(state.get("user_message", ""), answer)
            except Exception as exc:
                logger.warning(
                    "改稿失败，沿用主模型原话 session=%s: %s",
                    state.get("session_id"),
                    exc,
                )
            else:
                if rewritten and rewritten != answer:
                    # 先把前端气泡里那段主模型原文抹掉，再推改稿后的文本：
                    # 前端 message 事件是累加语义，不重置就会变成两段话接在一起。
                    if emit is not _noop:
                        await emit("message_reset", {})
                        await emit("message", {"text": rewritten})
                    answer = rewritten

        updates["ai_response"] = answer
        return updates


    async def tools_node(state: ChatState, config: RunnableConfig) -> dict:
        """节点三：执行 tool_ctx 末位 AIMessage 的 tool_calls，结果以 ToolMessage 回喂。

        执行前逐条推 tool_call / 记 trace；执行后逐条推 tool_result / 记 trace。
        必须把 LangGraph 注入的 config 原样透传给 tool_node.ainvoke——ToolNode 需要从
        config 取 runtime 对象（CONFIG_KEY_RUNTIME），否则 MCP 工具报"配置键 N/A"。
        """
        emit = _get_emitter(config)
        dialogue = list(state.get("dialogue", []))
        tool_ctx = list(state.get("tool_ctx", []))
        msgs = dialogue + tool_ctx
        last = msgs[-1]
        calls = list(getattr(last, "tool_calls", None) or [])
        trace = list(state.get("trace", []))

        for c in calls:
            name = c.get("name", "")
            args = c.get("args", {}) or {}
            # write_file 的 content 是整篇正文：原样进 trace 会一路灌进
            # process_trace(DB 列)、SSE 事件、前端工具卡、浏览器 localStorage，还会被压缩提示词
            # _trace_tool_calls 读走。正文本身已经落盘，trace 只是过程记录，故只留一段摘要。
            # 必须新建 dict：args 还挂在待回喂给模型的 AIMessage 上，原地改它会毁掉下一轮的工具调用参数。
            # 截断放在 emit 之前，实时视图与「刷新后按 DB 还原」才渲染得一样。
            if name == WRITE_FILE_TOOL_NAME and isinstance(args.get("content"), str):
                args = {**args, "content": _truncate(args["content"], WRITE_TRACE_CONTENT_CAP)}
            elif name == EDIT_FILE_TOOL_NAME and isinstance(args.get("edits"), list):
                # edit_file 的 oldText 是原文锚点、newText 是替换后的整段：两个都可能上万字。
                # 与 content 同理，只截 trace 这份副本（逐条新建 dict），回喂模型的那份不动。
                edits = []
                for edit in args["edits"]:
                    if not isinstance(edit, dict):
                        edits.append(edit)
                        continue
                    one = dict(edit)
                    for key in ("oldText", "newText"):
                        if isinstance(one.get(key), str):
                            one[key] = _truncate(one[key], WRITE_TRACE_CONTENT_CAP)
                    edits.append(one)
                args = {**args, "edits": edits}
            # id 必须落 trace：跨轮回带要把这轮还原成原生 assistant(tool_calls)+tool 消息，
            # 而 tool_call_id 是配对硬约束（缺了就只能靠位置猜，某次工具抛异常写一半就错位）。
            # 也要随事件下发：同轮并行时前端拿到的是一串没有先后关系的 call/result，
            # 只能靠 id 配对（见 index.html 的 pendingCards/pendingResults）。
            entry = {"kind": "tool_call", "id": c.get("id"), "name": name, "arguments": args}
            trace.append(entry)
            if emit is not _noop:
                await emit(
                    "tool_call",
                    {"id": entry["id"], "name": entry["name"], "arguments": entry["arguments"]},
                )

        # ToolNode 会执行末位 AIMessage 的 tool_calls，返回对应 ToolMessage 列表。
        tool_output = await tool_node.ainvoke({"messages": msgs}, config)
        out_msgs = list(tool_output["messages"])

        # read_file 截断拆分：主进程 @tool 返回全文，这里把成功读取的文件把「前
        # READ_FILE_PREVIEW_CHARS 字摘要 + 截断标记」喂回模型（下轮/跨轮只看到摘要，
        # 不再全文爆炸）；全文则入 trace/SSE/DB 供前端展示与审计，并异步向量化建索引。
        trimmed = out_msgs if not calls else []
        if calls:
            id2name = {c.get("id"): c.get("name", "") for c in calls}
            id2args = {c.get("id"): (c.get("args") or {}) for c in calls}
            for m in out_msgs:
                name = getattr(m, "name", None) or id2name.get(
                    getattr(m, "tool_call_id", None), ""
                )
                output = _text_of(m.content)
                args = id2args.get(getattr(m, "tool_call_id", None)) or {}
                # read_file_full 全文直注：ToolMessage 原样全文喂回模型（本需求核心，不截断）；
                # trace/SSE 按前端既有 schema 拆两段——output=短摘要、full_text=全文。必须压短
                # output：前端 displayToolPayload 优先展示 full_text，且只对 full_text 做
                # MAX_TOOL_FULL_TEXT 截断，output 无上限且会原样进 localStorage。
                if name == "read_file_full" and output and not is_file_read_error(output):
                    # file_path 必须落 trace：跨轮回带靠它把「文件地址」存进 file_refs 列，
                    # 并在读盘失败时用它回查本条的 full_text。缺它则整个回带链路对该工具失效。
                    file_path = _canonical(args.get("file_path"))
                    fname = Path(file_path).name or "未知文件"
                    summary = f"已读取全文 {len(output)} 字：{fname}"
                    trace.append(
                        {
                            "kind": "tool_result",
                            "tool_call_id": getattr(m, "tool_call_id", None),
                            "name": name,
                            "output": summary,
                            "full_text": output,
                            "file_path": file_path,
                        }
                    )
                    if emit is not _noop:
                        await emit(
                            "tool_result",
                            {
                                "tool_call_id": getattr(m, "tool_call_id", None),
                                "name": name,
                                "output": summary,
                                "full_text": output,
                                "file_path": file_path,
                            },
                        )
                    trimmed.append(m)
                # 旧 RAG 版 read_file（当前未绑定，保留此分支以便回切）：摘要喂模型 +
                # 全文入 trace/SSE + 后台向量化索引
                elif (
                    RAG_ENABLED
                    and name == "read_file"
                    and output
                    and not is_file_read_error(output)
                ):
                    handled = await handle_read_file_result(
                        _str(args.get("file_path", "")), output
                    )
                    trace.append(
                        {
                            "kind": "tool_result",
                            "tool_call_id": getattr(m, "tool_call_id", None),
                            "name": name,
                            "output": handled["digest"],
                            "full_text": handled["full_text"],
                            "file_path": handled.get("file_path"),
                            "chunk_count": handled.get("chunk_count", 0),
                        }
                    )
                    if emit is not _noop:
                        await emit(
                            "tool_result",
                            {
                                "tool_call_id": getattr(m, "tool_call_id", None),
                                "name": name,
                                "output": handled["digest"],
                                "full_text": handled["full_text"],
                                "file_path": handled.get("file_path"),
                            },
                        )
                    trimmed.append(
                        ToolMessage(
                            content=handled["digest"],
                            tool_call_id=m.tool_call_id,
                            name=name,
                        )
                    )
                else:
                    # 其它工具 / read_file 错误串 / RAG 关闭：保持原文喂回
                    result_entry = {
                        "kind": "tool_result",
                        "tool_call_id": getattr(m, "tool_call_id", None),
                        "name": name,
                        "output": output,
                    }
                    # 子 agent 的痕迹全在另一个会话里，父的 trace 本来一点都看不到（这是隔离
                    # 的好处，也是它的代价）。把子会话 id 写进来，刷新时前端才能顺着它把折叠块
                    # 拉回来——项目要求实时与刷新后一致，缺这条链路折叠块刷新后就没了。
                    # 子任务失败时 artifact 里是 None：那时根本没有子会话行，写了会指向空会话。
                    artifact = getattr(m, "artifact", None)
                    if isinstance(artifact, dict) and artifact.get("sub_session_id"):
                        result_entry["sub_session_id"] = artifact["sub_session_id"]
                    trace.append(result_entry)
                    if emit is not _noop:
                        await emit(
                            "tool_result",
                            {
                                "tool_call_id": result_entry["tool_call_id"],
                                "name": name,
                                "output": output,
                                "sub_session_id": result_entry.get("sub_session_id"),
                            },
                        )
                    trimmed.append(m)

        return {
            "tool_ctx": tool_ctx + trimmed,
            "trace": trace,
            "tool_rounds": state.get("tool_rounds", 0) + 1,
        }

    return think_node, tools_node


# ── 子 agent：task 工具 ──────────────────────────────────────────────
# 串行闸。模型一轮里发两个 task 时，ToolNode 会把同一条 AIMessage 里的多个 tool_call
# 并发摊开执行，两个子图会同时跑。这里让第二个排队等第一个跑完。
# 不靠提示词约束模型「一轮只派一个」——s05/s06 那次实测里，模型对工具的自觉性并不足以
# 指望（0/16），这类事得用代码定死。
_TASK_LOCK = asyncio.Lock()


def _sub_session_id(parent_session_id: str, call_id: str) -> str:
    """子会话 id = 父会话 id + 分隔符 + 这次 task 调用的 tool_call_id。

    刻意不用「第几个」计数器，计数器有两个真实的坑：
      - 内存计数器在服务重启后归零，重启后第一个子任务又叫 `父id#1`，而子会话的行是
        入库且不删的——prepare_context 一读就把**重启前那次子任务**的历史取了回来，
        子 agent 带着别人的上下文开工，隔离静默失效。
      - 用「库里已有的 `父id#%` 行数 + 1」来算也不行：回退/重新生成会删或标记旧行，
        号会复用，同样撞上。
    tool_call_id 由模型侧生成、天然唯一，而且「写库归属 / SSE 关联 / 前端折叠块 / trace
    回链」四处正好需要同一个键，用它当 id 少一整套状态。
    """
    return f"{parent_session_id or 'unknown'}#{call_id}"


def make_task_tool(sub_graph):
    """造 task 工具：把子任务交给独立的子图跑完，把结论拿回来。

    用工厂而不是模块级工具，是为了让装配顺序变成**单向**的：先柱子工具表（它排除 task
    本身）→ 编译子图 → 再造出捕获了子图引用的 task → 最后组装父图。反过来写就需要一个
    可变的模块级容器去回填引用，平添一个「谁在什么时候填它」的状态。
    """

    @tool(response_format="content_and_artifact")
    async def task(prompt: str, runtime: ToolRuntime) -> tuple[str, dict]:
        """
        param: prompt - 交给子 agent 的完整任务描述，**必须自包含**
        做什么的: 把一整个子任务派给一个独立的子 agent 去执行（它有自己的一套思考和工具
                  调用循环），等它跑完，把它交回的结论拿给你。你看不到它的过程，只看得到结论。
        大致流程与解释:
            1. 子 agent 在一个**全新的空会话**里开工：它看不到你和用户的对话，也不知道
               你之前查过什么。所以 prompt 里要把背景、目标、以及你想要什么形式的答案
               都说清楚。
            2. 它在自己的循环里读文件、检索、推理，通常要跑好几轮才出结论。
            3. 跑完交回一份自包含的结论，这段文字就是本工具的返回值。
        注意: 不是所有活都值得派出去。**过程很长、但你只需要一个结论**的才适合
              （批量读一批文件、读网页取梗概、要连着检索好几轮才出结论）。一步就能查到的
              小事自己查更快。**后面还要反复引用的正文不要委派**——需要逐字核对细节的内容
              （编码、格式、具体数值）自己读；委派出去的是「取一份结论回来」，不是把事实
              来源扔掉。每次调用都是一个全新的执行者，它不会记得你上一次派过谁。
              **例外（这条由工具强制，不是建议）**：内容超过上限时，read_file_full /
              fetch_rendered_full **根本不会把正文交给你**，只回一行让你派子 agent 的警告。
              那种情况下委派是唯一路径，反复重调那两个工具不会有任何变化。确实需要逐字
              全文时，让那个工具带 confirm_large=true 再调一次；文件是 PDF / Excel 的，
              也可以改用 page_range / sheet_name 分批窄读。
        return: 子 agent 交回的结论文本；它失败时返回一段错误说明，你可以据此改写 prompt
                再派一次，或者干脆自己动手
        """
        conf = dict((runtime.config or {}).get("configurable") or {})
        sub_session = _sub_session_id(_str(conf.get("thread_id")), _str(runtime.tool_call_id))

        # 把父的 emitter 包一层。子图复用同一批节点函数，会往同一个 emitter 推
        # thinking / message / tool_call / tool_result——不包，子 agent 的推理和答案会
        # 直接流进用户的气泡里。加 sub_ 前缀，前端就能把它们挂到子 agent 的折叠块下；
        # 再带上子会话 id 与本次调用 id，前端据此把事件归到正确的那个折叠块。
        parent_emit = conf.get("emit") or _noop

        if parent_emit is _noop:
            # 非流式入口（旧 /chat 只设了 thread_id，没设 emit）：子图必须也拿到 _noop
            # 本身，不能包一层。think_node 靠 `emit is _noop` 这个身份判断走不走流式，
            # 包一层就骗它进了流式分支——那里每片都要 await emit(...)，而 _noop 是同步
            # 函数，await 它只会抛 TypeError。传 _noop 下去，子图安静地走一次性 ainvoke。
            sub_emit = _noop
        else:
            async def sub_emit(event: str, payload: dict) -> None:
                await parent_emit(
                    f"sub_{event}",
                    {**payload, "sub_session_id": sub_session, "call_id": runtime.tool_call_id},
                )

        sub_config = {
            "configurable": {
                **conf,
                "thread_id": sub_session,  # 子会话落库就落在这个 id 下
                "emit": sub_emit,
            }
        }
        # 父的「结果信箱」绝不能带进去：store_context 会把本轮的 row_id 投进去，子图一写，
        # 父的 done 事件就会带上**子会话**的 row_id，前端「修改 / 重新生成」会锚错行。
        sub_config["configurable"].pop("result", None)

        # 串行执行（见 _TASK_LOCK 的说明）。
        #
        # 这里的 await **不是并行**：await 期间整个事件循环停在子图上等它跑完，一次只有
        # 一个子 agent 活着。语义就是「父挂起 → 子跑 → 父拿结果继续」。
        async with _TASK_LOCK:
            try:
                result = await sub_graph.ainvoke(
                    {"user_message": prompt, "session_id": sub_session},
                    config=sub_config,
                )
            except Exception as e:  # noqa: BLE001 —— 子 agent 的任何失败都不该掀翻父这一轮
                # 刻意用 except Exception 而不是 BaseException / 裸 except：
                # asyncio.CancelledError 继承自 BaseException，所以这样写**不会**吞掉它，
                # /chat/pause 取消父任务时子图才能真正被中断。
                # 谁把它改成 BaseException，用户的「暂停」按钮就坏了——这条别动。
                logger.exception("子任务执行失败 session=%s", sub_session)
                return (
                    f"子任务执行失败：{type(e).__name__}: {e}。"
                    "你可以改一种说法重新委派，或者自己动手做这件事。",
                    {"sub_session_id": None},
                )

        answer = _str(result.get("ai_response")).strip()
        if not answer:
            # 子 agent 跑完了却没给出结论（例如撞满工具预算后被强制收尾）。如实说，
            # 别让父 agent 以为「空结论也是结论」。
            return (
                f"子任务没有给出结论（{sub_session}）。"
                "请换一种更具体的说法重新委派，或者自己查。",
                {"sub_session_id": None},
            )
        logger.info("子任务完成 session=%s，结论 %d 字", sub_session, len(answer))
        # 只有落库成功才把子会话 id 交给父：前端拿它去 /history 拉折叠块的内容，指向一个
        # 没写成的会话只会永远显示「这一轮没有留下子会话记录」。落库失败时如实给 None——
        # 本次调用在实时视图里仍有折叠块（按 call_id 挂），刷新后消失，比留一个拉不到内容的
        # 空壳诚实。注意 None 是本工具既有的失败路径值（上面两处 return 同款），前端已按
        # `if (e.sub_session_id && slot)` 判空处理，不新增契约。
        if result.get("stored_id") is None:
            logger.warning("子任务结论未落库，本次不带 sub_session_id session=%s", sub_session)
            return answer, {"sub_session_id": None}
        return answer, {"sub_session_id": sub_session}

    return task


def route_after_think(state: ChatState) -> str:
    """think_node 后的条件路由：有 tool_calls 且在预算内走工具，否则去落库（本轮结束）。"""
    tool_ctx = state.get("tool_ctx") or []
    if (
        state.get("tool_rounds", 0) < MAX_TOOL_ROUNDS
        and tool_ctx
        and getattr(tool_ctx[-1], "tool_calls", None)
    ):
        return "tools"
    return "store"


def store_context(
    state: ChatState,
    config: RunnableConfig,
    *,
    best_effort: bool = False,
) -> dict:
    """节点四：本轮（用户输入 + 最终答案 + 过程记录 trace）一次写入数据库。

    assistant_message 只存最终答案；思考与工具有序记录存 process_trace（JSON），
    供刷新还原与跨轮工具结果回带。
    同时把同一份 trace 投影成三列：think_content（深度思考全文）、tool_output
    （工具调用与结果）、file_refs（读到的文件地址）——prepare_context 优先读这三列
    重建跨轮上下文，读不到（老行）才现算 process_trace。两处并存是有意的：前者服务
    前端展示，后者服务上下文组装，前端因此零改动。
    老代码 fetch_history（拍平 user/assistant）不再被本工作流使用——跨轮上下文由
    prepare_context 走 fetch_context_rows 重建（它按压缩状态过滤）。
    本轮同时打上 session_id，使后续同会话的 prepare_context 能取回它。

    best_effort：子图专用开关（父图不传，见 _build_sub_graph 的注册处）。为 True 时落库
    失败只记日志、不抛出——**子 agent 的结论是经 state 直接回给父的，落库只是前端折叠块的
    留痕，不该成为结论的必经之路**。1406 那次事故里子 agent 其实已经干完了活（产出 6000
    字提纯），却因为这条留痕失败（子会话 id 69 字 > VARCHAR(64)）异常穿出 ainvoke，被 task
    的 except 兜成「子任务执行失败」——父 agent 拿到的是错误串，不是那份结论。
    父图刻意不开这个开关：父轮落库失败必须如实报错，「存下了没有」不能撒谎——done /
    paused 事件要带 stored_id 回前端，「修改 / 重新生成」按它锚定行（database.rewind_session）。
    """
    trace = state.get("trace") or []
    # 心跳那轮没有「主人的输入」，只有系统给的意图。原样落库会让历史里出现一条
    # 主人从未说过的话（下次 prepare_context 会把它当主人原话回喂给模型）。
    # 打成【心跳】前缀既保留「这轮为什么开始」，又一眼能看出不是主人说的。
    user_text = state["user_message"]
    if _get_channel(config) == CHANNEL_HEARTBEAT:
        user_text = f"【心跳】{user_text.strip()}"
    try:
        stored_id = store_conversation(
            user_text,
            state.get("ai_response", ""),
            process_trace=trace or None,
            session_id=state.get("session_id"),
            think_content=_trace_think_text(trace),
            tool_output=_trace_tool_text(trace),
            file_refs=_trace_file_refs(trace),
            images=state.get("images") or None,
        )
    except Exception:
        if not best_effort:
            raise
        # 用 logger.exception 而不是 warning：完整堆栈要留在日志里，否则事后无法区分
        # 「这一轮为什么没有折叠块」和「子 agent 为什么没落库」。
        # SessionLocal 是上下文管理器，commit 抛错时会关会话并回滚，连接池不留毒连接。
        logger.exception(
            "本轮落库失败，只丢过程记录（结论不受影响）session=%s",
            state.get("session_id"),
        )
        stored_id = None
    # 把本轮的库内 id 交给下游：/chat/stream 的 done 事件要带它回前端，前端据此把
    # 「修改 / 重新生成」按钮锚定到具体行（回退接口按 id 定位，见 database.rewind_session）。
    # 同一份结果同时投进端点的信箱：取消可能恰好落在这次写库之后，此时图任务的最终 state
    # 拿不到了（没有 checkpointer），端点只能靠这个信箱知道「已经存了」（见 _get_result_sink）。
    sink = _get_result_sink(config)
    if sink is not None:
        sink["stored_id"] = stored_id
        sink["ai_response"] = state.get("ai_response", "")
    return {"stored_id": stored_id}


# ── 上下文压缩 ──────────────────────────────────────────────────────
# 每轮结束按字符数估算上下文规模，越阈值才调一次 LLM 把早期轮次压成摘要。
#
# 并发模型：**本轮不等，下一轮等**。压缩在后台跑（触发它的那一轮照常立即回 done），
# 但 prepare_context 会取同一把会话锁，所以触发压缩之后的那一轮必定等到压缩完成
# 才组装上下文——用锁买的是「上下文新鲜度」。
#
# 顺带澄清：DB 层面本来不会因并发而紊乱。每次写入都是独立事务；压缩在 T0 读到的 id
# 是已提交的，期间 store_context 新写入的轮次 id 更大、不会被误标。「每会话至多一条
# 活跃摘要」也由 is_compressed 语义结构性地保证（新摘要写入的同时旧摘要被标记，
# 同一事务内完成）。所以跳过式并发控制的唯一代价只是下一轮读到压缩前的旧上下文。
_SESSION_LOCKS: dict[str, asyncio.Lock] = {}

# 后台压缩任务的强引用：不持有的话可能被 GC 提前回收，压缩悄悄不执行。
# 数量等于同时在跑的压缩数（极少），MVP 不清理。
_COMPRESS_TASKS: set[asyncio.Task] = set()


def _session_lock(session_id) -> asyncio.Lock:
    """取本会话的压缩锁（按需创建）。

    dict + setdefault 在单线程事件循环里是原子的，不需要额外加锁保护注册表本身。
    锁一旦创建就不移除：只能在 locked() 为假时删，而并发窗口里早删会让两轮各自
    拿到不同的锁、失去互斥，得不偿失。
    """

    # setdefault 的原子性：字典的 setdefault 在单线程事件循环中不会被打断，因此并发调用时同一会话只会得到同一把锁。
    return _SESSION_LOCKS.setdefault(_str(session_id) or "__no_session__", asyncio.Lock())


async def _read_locked(session_id, read):
    """在**指定会话**的压缩锁下读一次它的历史；等锁超时就降级为不持锁重读。

    超时放行是刻意的保险：宁可偶发读到旧上下文，也不能因一次卡死的压缩让该会话再也无法
    对话（COMPRESSION_LOCK_TIMEOUT，默认 30s）。一律用 async with（不手工 acquire/release）：
    压缩任务被取消/抛异常时也能靠 __aexit__ 释放锁，否则该会话后续每一轮都会永久挂死。

    read 是**同步**可调用（底层 DAO 都是同步的），返回什么就原样返回什么。一次 read 里
    可以读完所有要读的东西——持锁期间读到的几份数据才处于同一个时间点。
    同步 DAO 走 asyncio.to_thread：持锁这一段现在会被按天压缩拖长（见 _merge_rows 先压后读），
    直接在事件循环里跑同步 IO 会把所有会话一起卡住。
    """
    try:
        async with asyncio.timeout(COMPRESSION_LOCK_TIMEOUT):
            async with _session_lock(session_id):
                return await asyncio.to_thread(read)
    except TimeoutError:
        # 走到这里有两种可能：压根没等到锁，或取到数据之后才越界超时（此时 context manager
        # 已按序退出、锁已释放，重读一次代价可忽略）。两种情况都按「不持锁读」处理。
        logger.warning(
            "等待压缩锁超时（%.0fs），本轮按未压缩的上下文继续 session=%s",
            COMPRESSION_LOCK_TIMEOUT,
            session_id,
        )
        return await asyncio.to_thread(read)


def _format_compaction_input(summaries: list, older: list, visible_only: bool = False) -> str:
    """拼压缩提示词的正文：旧摘要（若有）+ 每条待压轮次的 user/assistant/工具结论。

    visible_only=True 时**不拼工具结论**，只留两侧正文。跨会话共享那条路要走这个开关：
    共享出去的轮次只还原用户可见正文（见 _visible_turn），摘要与它保持同一口径，
    来源会话的摘要才不会被工具结论（可以无上限）撑大。默认 False → 每轮那道闸的老路径
    逐字不变。
    """
    chunks: list = []
    for row in summaries:
        text = (row.get("assistant_message") or "").strip()
        if text:
            chunks.append(f"【已有摘要】\n{text}")

    for row in older:
        user = (row.get("user_message") or "").strip()
        assistant = (row.get("assistant_message") or "").strip()
        part = f"[用户] {user}" if user else "[用户] （空）"
        if assistant:
            part += f"\n[AI] {assistant}"
        if not visible_only:
            calls = _trace_tool_calls(row.get("process_trace"))
            if calls:
                lines = []
                for c in calls:
                    try:
                        arg_text = json.dumps(c["args"], ensure_ascii=False)
                    except (TypeError, ValueError):
                        arg_text = str(c["args"])
                    lines.append(f"  - {c['name']}（{arg_text}）：{c['result_summary']}")
                part += "\n[工具结论]\n" + "\n".join(lines)
        chunks.append(part)

    return "\n\n".join(chunks)


# 定义异步函数 compress_history，用于将会话中较早的轮次压缩成一条摘要
async def compress_history(
    session_id: str,
    *,
    visible_only: bool = False,
    only_if_stale_before: date | None = None,
) -> None:
    """
    param: session_id - 会话 ID，用于定位要压缩的上下文
    param: visible_only - 压缩输入是否**只取用户可见正文**（不拼工具结论）。跨会话共享
           那条路传 True：共享出去的轮次只还原成两侧正文（见 _visible_turn），摘要与它
           保持同一口径，来源会话的摘要才不会被工具结论撑大。默认 False → 每轮那道闸的
           老路径逐字不变。
    param: only_if_stale_before - 按天守卫。给一个日期（跨会话共享传的是「今天」），
           活跃摘要的 created_at 已经到这个日期或更晚就直接返回。用来把「每天最多压一次」
           落到实处，避免每轮共享都白调一次 LLM。默认 None = 不加守卫。
    做什么的: 把本会话较早的轮次（超出保留窗口的）压成一条摘要，并原样保留被压掉的原始行
    大致流程与解释:
        1. 获取会话锁，防止与 prepare_context 并发（下一轮会挂起等它跑完）
        2. 从数据库取出所有上下文行，分为摘要行和普通轮次行
        3. 按天守卫：今天压过就直接返回（必须在锁内、用刚读到的这份判定）
        4. 根据 RECENT_ROUNDS_KEEP 计算可压缩的较早轮次
        5. 若没有可压轮次，记录日志并返回
        6. 格式化压缩输入，调用 LLM 生成摘要
        7. 若失败或摘要为空，记录日志并返回
        8. 给摘要加前缀，收集被压缩行的 ID，存入数据库
        9. 记录完成日志
    return: None
    """
    # 使用会话锁，保证同一会话的压缩与上下文准备不会并发执行
    async with _session_lock(session_id):
        # 从数据库获取该会话的所有上下文行。同步 DAO 走线程池：本函数现在会被 _merge_rows
        # 放上请求关键路径（当天第一次共享就 await 它），直接在事件循环里跑同步 IO 会把
        # 所有会话一起卡住。
        rows = await asyncio.to_thread(fetch_context_rows, session_id)
        # fetch_context_rows 返回: List[dict]，每行包含 id、is_summary 等字段

        # 筛选出所有摘要行
        summaries = [r for r in rows if r.get("is_summary")]
        # 筛选出所有普通轮次行（非摘要）
        turns = [r for r in rows if not r.get("is_summary")]

        # 按天守卫：今天（或更晚）已经压过就什么都不做。
        # **必须在锁内、用刚读到的这份判定**（所以放在 fetch_context_rows 之后而不是
        # 函数开头）：若拆成「先读日期、再压」，两个网页会话同时共享同一条来源会话时会各自
        # 看到「昨天压的」，于是各跑一遍 LLM、各写一条摘要行，破掉「每会话至多一条活跃摘要」。
        # 放进锁里之后，并发触发只有第一个真跑 LLM，第二个拿到锁重读、看见今天的摘要就跳过。
        # 「上次压缩是哪天」由**活跃摘要行的 created_at** 回答：store_compaction 每次压缩都是
        # 插一行新摘要、把旧摘要置 is_compressed=1，所以 is_active 且未被压缩的那条摘要行的
        # created_at 就是压缩发生时刻（该列 server_default=func.now() 且无 onupdate，只在
        # INSERT 时填一次）。没有这一行就当作「从未压过」。
        if only_if_stale_before is not None and any(
            r.get("created_at") is not None
            and r["created_at"].date() >= only_if_stale_before
            for r in summaries
        ):
            logger.debug(
                "来源会话今天已压过，跳过 session=%s（守卫日期 %s）",
                session_id,
                only_if_stale_before,
            )
            return

        # 只取用户可见正文时，先滤掉两侧正文都是空的行。这一步防的是一个死循环：某批待压
        # 轮次正文全空时，压缩输入会是一串「（空）」，模型很可能回一个空串，于是下面
        # 「摘要为空就放弃」不写摘要行，而日期守卫下次又判「从未压过」——每次共享都白调一次
        # LLM。滤掉之后这批行不参与 older 计算，也就不会有那个空转。
        if visible_only:
            turns = [
                r
                for r in turns
                if (r.get("user_message") or "").strip()
                or (r.get("assistant_message") or "").strip()
            ]

        # 根据保留最近 N 轮的配置，计算哪些轮次属于“较早”可压缩部分
        # 如果 RECENT_ROUNDS_KEEP > 0，则保留最后 N 轮，其余为 older
        # 否则所有轮次都可压缩
        older = turns[:-RECENT_ROUNDS_KEEP] if RECENT_ROUNDS_KEEP > 0 else turns

        # 如果没有可压缩的轮次（都在保留窗口内）
        if not older:
            # 没有可压的轮次就什么都不做：只为了把一条旧摘要重写一遍而白调一次 LLM
            # 没有意义（摘要本身不参与「保留最近 N 轮」的计数）。
            # 记 INFO 而非 DEBUG：上面那条「已越线」是 INFO，若这里不跟进一条，日志里就会
            # 留下一个没有下文的「越线」，看不出是「没东西可压」还是「压完没记」。
            logger.info(
                "上下文越线但无可压轮次（%s 轮均在保留窗口内），跳过压缩 session=%s",
                len(turns),
                session_id,
            )
            # 直接返回，不进行压缩
            return

        # 将旧摘要和较早轮次格式化为压缩提示词（visible_only 时不拼工具结论）
        prompt = _format_compaction_input(summaries, older, visible_only)
        # _format_compaction_input 返回: str，格式化后的压缩输入文本

        # 记录压缩前输入的长度，用于后续日志对比
        before = len(prompt)

        # 尝试调用 LLM 生成摘要
        try:
            # 压缩是后台任务，最容易和用户对话抢同一份并发额度；套一层与压缩锁同长的
            # 硬超时，宁可这轮不压、下轮再压，也不要让一个后台任务无限期占着名额等着。
            async with asyncio.timeout(COMPRESSION_LOCK_TIMEOUT):
                # 调用 LLM 压缩模型，传入系统提示和用户提示
                async with llm_slot("compress"):
                    resp = await _llm_compress.ainvoke(
                        [
                            SystemMessage(content=COMPRESS_SYSTEM_PROMPT),
                            HumanMessage(content=prompt),
                        ]
                    )
            # _llm_compress.ainvoke 返回: AIMessage 对象
            # 从响应中提取文本内容并去除首尾空白
            summary_text = _text_of(resp.content).strip()
            # _text_of 返回: str，抽取出的纯文本
        except Exception:
            # 如果 LLM 调用失败（含排队超时），记录异常并保留原上下文，本轮不压缩
            logger.exception("压缩调用 LLM 失败，本轮保留原上下文 session=%s", session_id)
            return

        # 如果 LLM 返回的摘要为空
        if not summary_text:
            # 记录警告日志，放弃本轮压缩
            logger.warning("压缩返回空摘要，放弃本轮压缩 session=%s", session_id)
            return

        # 给摘要添加统一前缀，让模型能一眼看出这是一段归纳（不是某人说过的话），
        # 也便于前端/排查识别。
        stored = f"[COMPRESSED_HISTORY]\n{summary_text}"

        # 收集所有被压缩的轮次 ID 和旧摘要 ID，用于在数据库中标记为已压缩
        compressed_ids = [r["id"] for r in older] + [r["id"] for r in summaries]

        # 将新摘要存入数据库，并把这些被压缩的行标记为已压缩（同步 DAO 走线程池，理由同上）
        await asyncio.to_thread(store_compaction, session_id, stored, compressed_ids)
        # store_compaction 返回: None

        # 记录压缩完成的日志，包含压缩了多少轮、多少条旧摘要、摘要长度、输入长度等
        logger.info(
            "上下文压缩完成 session=%s：压掉 %s 轮 + %s 条旧摘要 → 摘要 %s 字"
            "（压缩输入 %s 字，目标比例 %.2f）",
            session_id,
            len(older),
            len(summaries),
            len(stored),
            before,
            COMPRESSION_TARGET_RATIO,
        )

async def _run_compression(session_id: str) -> None:
    """后台压缩任务的入口：兜住所有异常，异常不得外泄成未处理任务告警。"""
    try:
        await compress_history(session_id)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("后台压缩任务失败 session=%s", session_id)


# 定义异步函数 check_compression，作为 LangGraph 工作流的一个节点
# 节点五：本轮结束后判断上下文是否越阈值，越了就在后台启动压缩
async def check_compression(state: ChatState) -> dict:
    """param: state - 当前对话状态，包含本轮发送给模型的消息、session_id 等
    做什么的: 本轮对话结束后，估算上下文长度是否超过阈值，若超过则在后台异步启动压缩任务，不阻塞本轮响应
    大致流程与解释:
      1. 计算本轮实际送给模型的内容（dialogue + tool_ctx）的总字符数
      2. 与阈值（CONTEXT_MAX_CHARS * COMPRESSION_THRESHOLD）比较，未超则直接返回空字典
      3. 取出 session_id，若无则记录警告并跳过压缩
      4. 使用 asyncio.create_task 在后台启动压缩协程 _run_compression
      5. 将任务加入全局集合 _COMPRESS_TASKS，防止被垃圾回收，并注册完成回调在结束时移除
      6. 记录日志后立即返回空字典（不等待压缩完成）
    为什么这么设计:
      - 阈值判断很便宜，未越线时一次 LLM 都不调用
      - 压缩后台跑，本轮不等它，用户照常收到 done（/chat 与 /chat/stream 共用本节点）
      - 放在节点里而不是端点里，因为 /chat 非流式路径没有 done 事件可挂
      - 必须声明为 async def：同步节点可能被 LangGraph 丢进线程池，那里没有运行中的事件循环，create_task 会失败
    return: dict，本节点不修改状态，始终返回空字典 {}"""

    # 调用 _context_chars 估算当前状态中本轮实际送给模型的内容总字符数
    chars = _context_chars(state)
    # _context_chars 返回: int，字符总数

    # 计算压缩触发的阈值：上下文最大字符数乘以压缩阈值比例
    limit = CONTEXT_MAX_CHARS * COMPRESSION_THRESHOLD

    # 如果当前字符数小于阈值，说明不需要压缩，直接返回空字典
    if chars < limit:
        return {}

    # 从状态中取出 session_id，并用 _str 确保转为字符串（可能是 None 或其它类型）
    session_id = _str(state.get("session_id"))
    # _str 返回: str，空字符串表示缺失

    # 如果没有 session_id，记录警告日志并跳过压缩（无法定位到具体会话）
    if not session_id:
        logger.warning("上下文越阈值但无 session_id，跳过压缩（%s 字）", chars)
        return {}

    # 使用 asyncio.create_task 在后台启动压缩协程，传入 session_id
    # 这里不 await，表示本轮不等待压缩完成
    task = asyncio.create_task(_run_compression(session_id))
    # asyncio.create_task 返回: Task 对象

    # 将任务加入全局集合 _COMPRESS_TASKS，防止任务被垃圾回收（否则可能中途消失）
    _COMPRESS_TASKS.add(task)

    # 为任务添加完成回调：任务结束时从 _COMPRESS_TASKS 中移除，避免集合无限增长
    task.add_done_callback(_COMPRESS_TASKS.discard)

    # 记录信息日志，说明上下文已越线并已在后台启动压缩
    logger.info(
        "上下文 %s 字（阈值 %s 字）已越线，后台启动压缩 session=%s", chars, limit, session_id
    )

    # 返回空字典，表示本节点不修改工作流状态
    return {}


# 明确不绑定给模型的 MCP 工具（黑名单，不是白名单）。分两类，都是**写/删**类能力：
#
#   1. upload_file —— 任意路径的写入原语，必须摘掉。它的 filename 参数不做任何清洗，
#      落点是 temp_dir / f"{uuid}_{filename}"；"uuid_" 前缀挡得住绝对路径，**挡不住 ..**
#      实测 '../../../..' 系列会真的写到 temp_dir 之外（AppData\Local 等）。也就是说
#      光靠它就能绕过 WRITE_OUTPUT_DIR 沙箱写出任意内容（base64 可编任意字节），
#      把上一轮那套「AI 只能写一个目录」的保证变成空话。
#   2. delete_uploaded_file —— 不可逆的数据丢失，宠物没有任何「替用户删文件」的正当场景。
#
# read_uploaded_file / list_uploaded_files 跟着一起摘：它们只读 uploaded_files 这个
# 进程内字典，而该字典唯一的写入口就是 upload_file，摘掉它俩就是死工具，留着只会诱使
# 模型白烧一轮。至此模型对文件系统只剩**只读**能力（read_file_preview/read_file_full/
# get_file_info/search_documents/analyze_file_content），唯一的写入通道是沙箱内的
# write_file——与「读取开放、写入受限」的整体口径一致。
#
# 用黑名单而非白名单：白名单要让这里跟着 server.py 每加一个工具改一遍。代价是 server.py
# 将来新增的写/删类工具会被默认放行，所以**新增工具时要回头看这里**。
# 只在主进程这一层过滤，server.py 保持原样——子进程仍提供这些工具，只是模型看不见。
MCP_DENIED_TOOLS = frozenset(
    {
        "upload_file",
        "read_uploaded_file",
        "list_uploaded_files",
        "delete_uploaded_file",
    }
)


async def _load_mcp_tools() -> list:
    """连接 MCP 文件服务器并返回全部工具。

    连接/启动失败时直接把异常抛出——按需求约定，MCP 不可用即启动报错，
    不做静默降级。工具获取完成后无需保留 client 对象：适配器约定
    “每次工具调用都会新建 stdio 会话”。
    """
    project_root = Path(__file__).resolve().parent.parent  # D:\Ai_chat
    client = MultiServerMCPClient(
        {
            "file-reader": {
                # server.py 内含相对导入，必须用模块方式启动（python -m …）；
                # 用 sys.executable 确保子进程与当前进程共用同一解释器；
                # cwd 指到项目根，保证 -m MCP.server 能被导入。
                "command": sys.executable,
                "args": ["-m", MCP_FILE_READER_MODULE],
                "cwd": str(project_root),
                "transport": "stdio",
                "env": {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
            }
        }
    )
    tools = await client.get_tools()

    # 把原始 MCP read_file 摘出、注入主进程 read_file @tool 作内部解码器，
    # 并从绑定列表剔除：同名工具会与主进程 read_file 冲突，且它直返全文，
    # 需经 tools_node 摘要截断后才适合喂给模型（见 tools_node 拆分逻辑）。
    raw = next((t for t in tools if t.name == "read_file"), None)
    if raw is not None:
        set_mcp_read_file_tool(raw)
    else:
        logger.warning("MCP 服务器未提供 read_file 工具，主进程 read_file 将不可用")
    tools = [t for t in tools if t.name != "read_file"]

    # 剔除不该给模型的能力（见 MCP_DENIED_TOOLS）。命中的工具在此彻底消失：
    # 既不绑定给模型，也不做隐藏后端——它是「不给」，不是「换个方式给」。
    denied = sorted(t.name for t in tools if t.name in MCP_DENIED_TOOLS)
    if denied:
        tools = [t for t in tools if t.name not in MCP_DENIED_TOOLS]
        logger.info("已屏蔽 MCP 工具（不绑定给模型）：%s", denied)

    logger.info("MCP 文件读取工具已加载：%s", [t.name for t in tools])
    return tools


async def _load_write_tools() -> bool:
    """连接 markdown-writer MCP 服务器，把 write 摘成隐藏写入器注入主进程。

    return: bool —— 注入成功 True，未就绪 False（调用方据此决定是否绑定 write_file）

    与 _load_mcp_tools 有两处**有意为之**的差异（不是疏漏）：
      1. 只摘 write，其余 verify / json_read / json_write / json_query 全部丢弃
         ——本需求只给 AI「写文件」这一项能力。
      2. 连接失败只记警告并返回 False，**不**让启动失败。file-reader 是核心能力，缺了必须
         启动报错；写文件是可选增量能力，缺了不影响其它任何功能，而全新克隆的仓库本来就没有
         bin/（已被 .gitignore 排除），硬失败会让整个应用起不来。想显式关掉就设
         MCP_MARKDOWN_WRITER_ENABLED=0，而不是靠崩溃来表达。

    单独用一个 client（而不是塞进 _load_mcp_tools 的 connections）有两个原因：
      - MultiServerMCPClient.get_tools() 内部是 asyncio.gather(...) 且没有
        return_exceptions=True，一个 server 起不来会把另一个的工具一起丢掉；
      - handle_tool_errors=False 只能按 client 设，这样 Go 侧的 isError 会抛异常、
        被 _write_via_mcp 收敛成错误串，不必去嗅探 Go 的成功文案。

    另注：不要给 client 传 tool_name_prefix=True——那会让下面按 t.name 摘工具失效
    （现有 _load_mcp_tools 摘 read_file 同理）。
    """
    project_root = Path(__file__).resolve().parent.parent
    try:
        client = MultiServerMCPClient(
            {
                "markdown-writer": {
                    "command": MARKDOWN_WRITER_BIN,
                    "args": [],
                    "cwd": str(project_root),
                    "transport": "stdio",
                    # 不传 env：与 env={} 等价，都是 MCP SDK 的那份默认子集环境；
                    # Go 是静态二进制，不需要额外变量。stderr 由 SDK 继承父进程，
                    # 所以它打的 JSON 日志会直接出现在 uvicorn 控制台（顺带成了写入审计）。
                }
            },
            handle_tool_errors=False,
        )
        tools = await client.get_tools()
    except Exception:
        logger.warning(
            "markdown-writer MCP 未就绪，本次不提供写文件能力。"
            "请先构建：go build -o %s ./cmd/markdown-writer-mcp（源码在 vendor/markdown-writer-mcp）；"
            "或设 MCP_MARKDOWN_WRITER_ENABLED=0 显式关闭。",
            MARKDOWN_WRITER_BIN,
            exc_info=True,
        )
        return False

    raw = next((t for t in tools if t.name == "write"), None)
    if raw is None:
        logger.warning("markdown-writer MCP 未提供 write 工具，跳过写文件能力")
        return False

    set_mcp_write_file_tool(raw)
    logger.info("MCP 写文件工具已加载：%s", WRITE_FILE_TOOL_NAME)
    return True


async def _load_filesystem_edit_tools():
    """连接官方 filesystem MCP 服务器，只摘 edit_file，造出模型侧的编辑工具。

    return: StructuredTool（已做沙箱包装）或 None

    与 _load_write_tools 的差异：
      - **只摘 edit_file**，服务器其余工具（write_file / read_* / move_file /
        create_directory …）一律丢弃。其中 write_file / read_file 与本项目现有工具同名，
        真绑上去会顶掉经过沙箱的版本（理由见 _load_official_tools 的 docstring）。
      - 允许目录由 WRITE_OUTPUT_DIR 决定：服务器启动参数里就写着它；模型传相对路径时
        主进程先解析成绝对路径再交给它，两道门落在同一个目录上。
    与 markdown-writer / web-search 同属**可选增量能力**：连不上只记警告、不阻止启动。
    """
    project_root = Path(__file__).resolve().parent.parent
    try:
        # 服务器会因为允许目录不存在直接退出，所以先把目录准备好（与 write_file 同一个函数）
        edit_root = write_output_dir()
    except OSError:
        logger.warning("输出目录准备失败，本次不提供文件编辑能力", exc_info=True)
        return None

    try:
        client = MultiServerMCPClient(
            {
                "filesystem-edit": {
                    # 同 web-search：必须是 node 可执行文件 + 绝对路径 index.js，
                    # 不能用 npx / .CMD（stdio 底层 CreateProcess，不经 cmd.exe）。
                    "command": FILESYSTEM_EDIT_NODE_BIN,
                    "args": [FILESYSTEM_EDIT_SERVER_ENTRY, str(edit_root)],
                    "cwd": str(project_root),
                    "transport": "stdio",
                    # 服务器按 UTF-8 处理路径与正文；这两个变量沿用文件读取服务器的约定
                    "env": {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
                }
            },
            handle_tool_errors=False,
        )
        tools = await client.get_tools()
    except Exception:
        logger.warning(
            "filesystem MCP 未就绪，本次不提供文件内部编辑能力。请先安装依赖："
            "npm install --prefix vendor/mcp-filesystem --omit=dev "
            "@modelcontextprotocol/server-filesystem@2.4.3（需要 Node ≥24）；"
            "或设 MCP_FILESYSTEM_EDIT_ENABLED=0 显式关闭。",
            exc_info=True,
        )
        return None

    raw = next((t for t in tools if t.name == EDIT_FILE_TOOL_NAME), None)
    if raw is None:
        logger.warning("filesystem MCP 未提供 edit_file 工具，跳过文件内部编辑能力")
        return None

    set_mcp_edit_file_tool(raw)
    tool = build_edit_file_tool(raw)
    logger.info("MCP 文件编辑工具已加载：%s", EDIT_FILE_TOOL_NAME)
    return tool


async def _load_web_search_tools() -> list:
    """连接 open-webSearch MCP 服务器，返回可交给模型的联网搜索工具。

    return: list —— 就绪时返回白名单内的工具（默认 search / fetchWebContent）；
            未就绪返回 []（调用方直接 += 即可，不影响其它任何工具）

    与 _load_mcp_tools 的差异同 _load_write_tools：搜索是**可选增量能力**，连不上只记警告、
    不让启动失败。file-reader 是核心能力，缺了必须启动报错；而 node_modules 不入库、
    机器上也未必装了 Node，硬失败会让一个没跑过 npm install 的全新克隆整个应用起不来。
    想显式关掉就设 MCP_WEB_SEARCH_ENABLED=0，而不是靠崩溃来表达。

    单独用一个 client（而不是塞进 _load_mcp_tools 的 connections）的理由同 _load_write_tools：
    MultiServerMCPClient.get_tools() 内部是 asyncio.gather(...) 且没有 return_exceptions=True，
    一个 server 起不来会把另一个的工具一起丢掉——搜索挂掉绝不能连累文件读写。

    另注：不要给 client 传 tool_name_prefix=True——那会让下面按 t.name 白名单过滤失效
    （现有 _load_mcp_tools 摘 read_file、_load_write_tools 摘 write 同理）。
    """
    project_root = Path(__file__).resolve().parent.parent
    try:
        client = MultiServerMCPClient(
            {
                "web-search": {
                    # 必须是 node 可执行文件 + 绝对路径 index.js。Windows 上 npm 的
                    # 全局 shim 是 .CMD，而 stdio 传输底层是 CreateProcess、不经 cmd.exe，
                    # 写成 "open-websearch" 或 "npx" 都会 FileNotFoundError。
                    "command": WEB_SEARCH_NODE_BIN,
                    "args": [WEB_SEARCH_SERVER_ENTRY],
                    "cwd": str(project_root),
                    "transport": "stdio",
                    # MODE 必须锁成 stdio：默认 both 会额外起一个 HTTP 服务，
                    # 任何往 stdout 的输出都会污染 MCP 的 stdio 协议。
                    # 其余变量透传给子进程，作为默认引擎/代理配置。
                    "env": {
                        "MODE": "stdio",
                        "DEFAULT_SEARCH_ENGINE": WEB_SEARCH_DEFAULT_ENGINE,
                        "USE_PROXY": "true" if WEB_SEARCH_USE_PROXY else "false",
                        "PROXY_URL": WEB_SEARCH_PROXY_URL,
                        "PYTHONUNBUFFERED": "1",
                    },
                }
            },
            handle_tool_errors=False,
        )
        tools = await client.get_tools()
    except Exception:
        logger.warning(
            "open-webSearch MCP 未就绪，本次不提供联网搜索能力。请先安装依赖："
            "npm install --prefix vendor/open-websearch --omit=dev（源码见 vendor/open-websearch）；"
            "或设 MCP_WEB_SEARCH_ENABLED=0 显式关闭。",
            exc_info=True,
        )
        return []

    # 白名单过滤（见 config.WEB_SEARCH_ALLOWED_TOOLS）：open-webSearch 另有 4 个特定站点
    # 文章抓取器（GitHub/CSDN/掘金/linux.do），对陪伴场景是噪音、会稀释模型的选择准确率。
    # 用白名单而非黑名单：它是第三方包，工具集会随版本变，白名单能保证上游新增工具默认不暴露。
    allowed = [t for t in tools if t.name in WEB_SEARCH_ALLOWED_TOOL_SET]
    skipped = sorted(t.name for t in tools if t.name not in WEB_SEARCH_ALLOWED_TOOL_SET)
    if skipped:
        logger.info("已屏蔽 MCP 网络搜索工具（不绑定给模型）：%s", skipped)
    if not allowed:
        logger.warning(
            "open-webSearch 未提供白名单内的任何工具 %s，跳过联网搜索能力",
            sorted(WEB_SEARCH_ALLOWED_TOOL_SET),
        )
        return []

    logger.info("MCP 网络搜索工具已加载：%s", [t.name for t in allowed])
    return allowed


async def _load_mindmap_tools() -> list:
    """连接 markmap-mcp-server，返回把 Markdown 画成思维导图的工具。

    return: list —— 就绪时返回白名单内的工具（默认只有 markdown_to_mindmap）；
            未就绪返回 []（调用方直接 += 即可）

    与 _load_web_search_tools 同属可选增量能力：连不上只记警告、不让启动失败。
    只摘 markdown_to_mindmap 一个：这个包另外还带 list/get/cleanup 三个管理工具
    （给命令行用户看的），模型不需要翻旧图、更不该有删导图的入口。

    子进程环境变量（见 vendor/mcp-mindmap 的 README）：
      MARKMAP_DIR         导图 HTML 落盘目录（前端经 /mindmaps/<名字> 访问，见 main.py）
      MARKMAP_OPEN=never  不调系统浏览器——服务端弹窗没人看得到，还会挂住进程
      MARKMAP_RETURN_MODE=path  只回路径 JSON，不回整份 HTML（整份会灌爆工具结果）
      MARKMAP_OFFLINE=true  把 d3/markmap 资源内联进 HTML，断网也打得开
    """
    project_root = Path(__file__).resolve().parent.parent
    Path(MINDMAP_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    try:
        client = MultiServerMCPClient(
            {
                "mindmap": {
                    # 同 web-search：必须 node 可执行文件 + 绝对路径 index.js，
                    # Windows 上不能走 npx/.CMD。
                    "command": MINDMAP_NODE_BIN,
                    "args": [MINDMAP_SERVER_ENTRY],
                    "cwd": str(project_root),
                    "transport": "stdio",
                    "env": {
                        "MARKMAP_DIR": MINDMAP_OUTPUT_DIR,
                        "MARKMAP_OPEN": "never",
                        "MARKMAP_RETURN_MODE": "path",
                        "MARKMAP_OFFLINE": "true",
                        "PYTHONUNBUFFERED": "1",
                    },
                }
            },
            handle_tool_errors=False,
        )
        tools = await client.get_tools()
    except Exception:
        logger.warning(
            "markmap-mcp-server 未就绪，本次不提供思维导图能力。请先安装依赖："
            "npm install --prefix vendor/mcp-mindmap --omit=dev；"
            "或设 MCP_MINDMAP_ENABLED=0 显式关闭。",
            exc_info=True,
        )
        return []

    allowed = [t for t in tools if t.name in MINDMAP_ALLOWED_TOOL_SET]
    skipped = sorted(t.name for t in tools if t.name not in MINDMAP_ALLOWED_TOOL_SET)
    if skipped:
        logger.info("已屏蔽 MCP 思维导图工具（不绑定给模型）：%s", skipped)
    if not allowed:
        logger.warning(
            "markmap-mcp-server 未提供白名单内的任何工具 %s，跳过思维导图能力",
            sorted(MINDMAP_ALLOWED_TOOL_SET),
        )
        return []

    logger.info("MCP 思维导图工具已加载：%s", [t.name for t in allowed])
    return allowed


async def _load_official_tools() -> list:
    """连接 vendor/mcp-servers 下的官方参考服务器，返回可交给模型的工具。

    与 _load_web_search_tools 同属可选增量能力：连不上只记警告、不让启动失败。
    每个 server 单独一个 client——get_tools() 内部是 asyncio.gather(...) 且没有
    return_exceptions=True，混在一个 connections 里会让一个 server 挂掉拖走全部工具。

    官方仓库的 filesystem **不能**照这样加进来：它有 read_file / write_file 两个与现有
    工具同名的工具，而 ToolNode 按工具名索引，同名会被覆盖——write_file 可能落到那个没有
    沙箱的服务器上，绕掉 file_tools._resolve_write_target 在主进程强制的写入目录限制。
    """
    servers = {
        "time": {
            "module": "mcp_server_time",
            "args": ["--local-timezone", MCP_TIME_LOCAL_TIMEZONE],
            "allowed": {"get_current_time", "convert_time"},
        },
        "fetch": {"module": "mcp_server_fetch", "args": [], "allowed": {"fetch"}},
    }
    project_root = Path(__file__).resolve().parent.parent
    tools: list = []
    for name, spec in servers.items():
        src = MCP_SERVERS_DIR / name / "src"
        if not src.is_dir():
            logger.warning("官方参考服务器 %s 的源码不存在：%s（跳过）", name, src)
            continue
        try:
            client = MultiServerMCPClient(
                {
                    name: {
                        # 用当前解释器，保证子进程与主进程共用同一套 .venv 依赖
                        "command": sys.executable,
                        "args": ["-m", spec["module"], *spec["args"]],
                        "cwd": str(project_root),
                        "transport": "stdio",
                        # 这两个 server 是 src/ 布局的包、包里没有 console_scripts 入口，
                        # 靠 python -m 启动，所以要把 <dir>/src 挂进 PYTHONPATH（追加而非覆盖）。
                        # 另两个变量沿用文件读取服务器的约定：stdout 是 MCP 协议通道，
                        # 必须无缓冲 + UTF-8，否则中文正文会乱码或分帧错位。
                        "env": {
                            "PYTHONUNBUFFERED": "1",
                            "PYTHONIOENCODING": "utf-8",
                            "PYTHONPATH": os.pathsep.join(
                                p for p in (str(src), os.environ.get("PYTHONPATH")) if p
                            ),
                        },
                    }
                }
            )
            found = await client.get_tools()
        except Exception:
            logger.warning(
                "官方参考服务器 %s 未就绪，跳过它（缺依赖见 config.MCP_OFFICIAL_SERVERS_ENABLED 注释）",
                name,
                exc_info=True,
            )
            continue
        tools += [t for t in found if t.name in spec["allowed"]]
    return tools


def _build_sub_graph(sub_tools: list):
    """编译子 agent 的图：与父图同构，只有两处不同——工具表，和 head。

    **不挂 checkpointer**（`compile()` 不带参）。子图里没有 interrupt()——唯一会用它的
    delete_file 已被排除——所以不需要它；挂上反而会一次带来三件事：thread 与父会话的
    checkpointer 命名空间纠缠、MemorySaver 里多留一份永远不清理的执行记录、
    以及嵌套 checkpoint 的还原语义。不挂，这三件事一并绕开。

    head 用 functools.partial 把 role 冻在节点上，而**不是**塞进 state：
    role 产生自装配期，不是运行期数据，进 state 只会多一个需要处处维护的字段，
    还给了「某处忘了设」的机会（那正是模块级全局时代的老毛病）。
    用 partial 而非 lambda：LangGraph 要靠签名推断怎么传 state/config。
    """
    think_node, tools_node = make_nodes(ToolNode(sub_tools), llm.bind_tools(sub_tools), "sub")

    graph = StateGraph(ChatState)
    graph.add_node("prepare_context", functools.partial(prepare_context, role="sub"))
    graph.add_node("think_node", think_node)
    graph.add_node("tools_node", tools_node)
    # 子图的落库是**尽力而为**：子 agent 的结论经 state 直接回给父，落库只服务前端折叠块。
    # 用 partial 把开关冻在节点上，与上一行的 role="sub" 同一手法、同一理由——这是装配期
    # 决定的事，不是运行期数据，进 state 只会多一个「某处忘了设」的机会。
    graph.add_node("store_context", functools.partial(store_context, best_effort=True))
    graph.add_node("check_compression", check_compression)

    graph.set_entry_point("prepare_context")
    graph.add_edge("prepare_context", "think_node")
    graph.add_conditional_edges(
        "think_node",
        route_after_think,
        {"tools": "tools_node", "store": "store_context"},
    )
    graph.add_edge("tools_node", "think_node")
    graph.add_edge("store_context", "check_compression")
    graph.add_edge("check_compression", END)
    return graph.compile()


_BOUND_TOOLS: tuple = ()


def get_bound_tools() -> tuple:
    """主图当前绑定的工具实例，供心跳执行层复用。

    必须是**同一批对象**而不是重新构造：MCP 工具的 coroutine 内部绑着启动时连上的
    stdio 会话与写入门控，再造一份等于试图开第二个连接；而这些函数本身无状态，
    两张图同时用同一批 StructuredTool 是安全的。
    必须在 build_workflow() 之后调用——lifespan 里心跳是在它编译完之后才启动的。
    """
    return _BOUND_TOOLS


async def build_workflow():
    """组装并编译 LangGraph 工作流（需在异步启动阶段调用一次）。

    在此连接 MCP 文件服务器，把 retrieve_memory 与 MCP 工具合并成统一的绑定模型
    （_llm_with_tools）与工具节点（_tool_node），供各节点复用。

    失败策略**按能力分三种**（有意为之，不是不一致）：
      - file-reader：按需求约定，连接失败直接把异常抛出，令应用启动失败，不静默降级。
        读路径坏掉会让一个已宣传的核心功能静默失效，硬失败是对的。
      - markdown-writer：可选增量能力，失败只记警告并跳过绑定 write_file（见 _load_write_tools）。
        写路径坏掉只是少一个附加工具，硬失败会让任何没跑过 go build 的机器都起不来。
      - web-search：同上，可选增量能力，失败只记警告并跳过联网搜索工具（见 _load_web_search_tools）。
        搜索坏掉不影响任何已有功能，而它依赖 Node 与 vendor 里未入库的 node_modules。
      - official-servers：同上，可选增量能力，失败只记警告并跳过该服务器的工具
        （见 _load_official_tools）。它依赖 .venv 里额外装的包，同为按需能力。
      - web-fetch（网页渲染抓取）：进程内工具而非 MCP，故没有「连接」这一步，
        只需按 WEB_FETCH_ENABLED 判断；它依赖外部 CLI agent-browser，
        二进制探测放在首次调用时做（见 web_tools），装没装都不影响启动。
    """
    tools = [retrieve_memory]
    if MCP_FILE_READER_ENABLED:
        tools += await _load_mcp_tools()  # 失败即抛出，启动报错
        # 读文件工具是两步式的，解码都走隐藏的 MCP 工具，且都不入库：
        #   read_file_preview → 开头预览（廉价探针，判断该文件是否相关）
        #   read_file_full    → 完整正文，原样整段注入上下文（模型据此直接引用细节）
        # 旧的 read_file（500 字摘要 + 向量化索引）与 search_file_content（片段检索）
        # 代码完整保留在 file_tools.py，仅不加入绑定列表；回切把它们加回 tools 即可
        # （tools_node 里 name == "read_file" 的摘要/索引分支一直保留可用）。
        tools += [read_file_preview, read_file_full]
    else:
        logger.info("MCP 文件读取已关闭（MCP_FILE_READER_ENABLED=0），仅保留检索工具")

    # 列目录工具：纯本地枚举（只 stat，不读正文），不依赖任何 MCP，故特意放在上面那个
    # if 之外——MCP 关了它也该在。它是「看清一个目录里有什么」的原语：没有它，模型只能
    # 靠 search_documents 猜关键字、再按内容反推目录内容，一个 38 文件的目录能耗掉
    # 30 多次调用（2026-10-07 那次长任务就是这么烧的）。
    tools += [list_files]

    # 跨会话回忆：QQ 与网页各开一条会话（不共用是有意的，见 session_tools），于是「别的
    # 会话里聊过什么」需要模型主动去查。数据源全在 database 里现成躺着，不需要任何 MCP，
    # 故与 list_files 一样放在这个 if 之外。
    tools += [list_conversations, recall_recent, recall_gist]

    if MCP_MARKDOWN_WRITER_ENABLED:
        # 只有隐藏写入器注入成功才绑定写工具：绑定一个必然报错的工具会白烧一轮
        # 工具调用，还容易被模型当成「已经写好了」。
        if await _load_write_tools():
            # 写盘前是否先弹一张确认卡由 TOOL_APPROVAL_ENABLED 决定（见 backend/tool_approval）。
            # 开关关着时 maybe_wrap 原样返回，绑上去的还是模块里那个实例，行为一字不变。
            # write_file 只负责新建文件；改已有文件走下面的 edit_file。
            tools += [maybe_wrap(write_file)]
    else:
        logger.info("MCP 写文件已关闭（MCP_MARKDOWN_WRITER_ENABLED=0）")

    if MCP_FILESYSTEM_EDIT_ENABLED:
        # 独立可选能力：只摘官方 filesystem server 的 edit_file（按原文片段改文件）。
        # 与上面的 markdown-writer 是两个服务器、两套工具——那边只负责新建文件，
        # 修改已有文件只能走这里。
        # 软失败：连不上返回 None，不影响已加载的任何工具。
        edit_tool = await _load_filesystem_edit_tools()
        if edit_tool is not None:
            tools += [maybe_wrap(edit_tool)]
    else:
        logger.info("MCP 文件编辑已关闭（MCP_FILESYSTEM_EDIT_ENABLED=0）")

    if MCP_WEB_SEARCH_ENABLED:
        # 软失败：未就绪返回 []，不影响上面任何已加载的工具
        tools += await _load_web_search_tools()
    else:
        logger.info("MCP 网络搜索已关闭（MCP_WEB_SEARCH_ENABLED=0）")

    if MCP_MINDMAP_ENABLED:
        # 软失败：未就绪返回 []，不影响上面任何已加载的工具
        tools += await _load_mindmap_tools()
    else:
        logger.info("MCP 思维导图已关闭（MCP_MINDMAP_ENABLED=0）")

    if MCP_OFFICIAL_SERVERS_ENABLED:
        # 软失败：逐个 server 处理，坏一个只少那一个的工具
        tools += await _load_official_tools()
    else:
        logger.info("MCP 官方参考服务器已关闭（MCP_OFFICIAL_SERVERS_ENABLED=0）")

    # 网页渲染抓取：进程内工具（非 MCP），专治静态抓取只拿到空壳的 SPA 页面。
    # 依赖外部 CLI agent-browser，属可选增量能力——没装也只是少两个工具，
    # 故这里只按开关判断，不在启动期去探测二进制（探测放在首次调用时惰性做）。
    if WEB_FETCH_ENABLED:
        tools += [fetch_rendered_preview, fetch_rendered_full]
    else:
        logger.info("网页渲染抓取已关闭（WEB_FETCH_ENABLED=0）")

    # 删文件是唯一带人工确认的工具，确认逻辑在工具内部用 interrupt() 完成（见 file_tools）。
    # 它不依赖任何 MCP 服务器，故无条件绑定；由 ToolNode 执行，interrupt() 会把整轮挂起。
    tools += [delete_file]

    # 定时任务：scheduler.md 由心跳循环读取执行，工具只负责增删查改。
    tools += [scheduler_tool]

    # 资料库：四个只读工具，翻目录、看正文、按意思搜、按原文找字。没有删、不需要确认，
    # 所以常绑；父子图都给——子 agent 干活时同样可能需要查资料。
    tools += VIKING_TOOLS

    # 写入工具单列：它真会改资料库，只给主对话（名字已进 _PARENT_ONLY_TOOL_NAMES，
    # 下面扣子工具表时会自动滤掉）。确认包装同 write_file，由开关决定。
    tools += [maybe_wrap(VIKING_WRITE_TOOL)]

    # 子工具表必须在这里、**在 todo_write 与 task 进父表之前**扣出来——此刻它天然不含
    # 这两个，不用再写一遍「扣掉谁」的名单。父专属的按名字扣（见 _PARENT_ONLY_TOOL_NAMES）。
    #
    # 开了写工具人工确认（TOOL_APPROVAL_ENABLED=1）时，write_file / edit_file 也要一起
    # 留在父手里：子图**不挂 checkpointer**（见 _build_sub_graph 的说明），里面出现
    # interrupt() 会直接报错——与 delete_file 被排除出子图是同一条硬约束，不是新机制。
    sub_parent_only = _PARENT_ONLY_TOOL_NAMES
    if TOOL_APPROVAL_ENABLED:
        sub_parent_only = sub_parent_only | {
            WRITE_FILE_TOOL_NAME,
            EDIT_FILE_TOOL_NAME,
        }
        logger.info(
            "写工具人工确认已开启（TOOL_APPROVAL_ENABLED=1）：write_file / "
            "edit_file 只绑给父 agent，子 agent 本次不持有写工具"
        )
    sub_tools = (
        [t for t in tools if t.name not in sub_parent_only]
        if SUB_AGENT_ENABLED
        else None
    )

    # 规划工具只给父 agent：叶子任务里做嵌套规划没有收益（子图那份 ANSWER_NOTE 也不提它）。
    if TODO_WRITE_ENABLED:
        tools += [todo_write]
    else:
        logger.info("规划工具已关闭（TODO_WRITE_ENABLED=0），不绑定 todo_write")

    # 子 agent：装配顺序是单向的——先有子工具表，编译出子图，再造出捕获了它的 task。
    if sub_tools is not None:
        tools += [make_task_tool(_build_sub_graph(sub_tools))]
        logger.info("子 agent 已启用，子工具表 %d 个（父 %d 个）", len(sub_tools), len(tools))
    else:
        logger.info("子 agent 已关闭（SUB_AGENT_ENABLED=0），不绑定 task")

    # 工具名唯一性是硬约束：ToolNode 按名索引（见上面 MCP 工具同名冲突的警告），
    # 重名的后果是后者静默顶掉前者——模型调 A，跑的是 B。
    names = [t.name for t in tools]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise RuntimeError(f"工具名重复，ToolNode 会静默顶掉：{duplicated}")

    think_node, tools_node = make_nodes(ToolNode(tools), llm.bind_tools(tools), "main")

    graph = StateGraph(ChatState)

    # prepare_context 不用 partial：它的默认 role 就是 "main"（子图那边才需要绑 "sub"）。
    graph.add_node("prepare_context", prepare_context)
    graph.add_node("think_node", think_node)
    graph.add_node("tools_node", tools_node)
    graph.add_node("store_context", store_context)
    graph.add_node("check_compression", check_compression)

    graph.set_entry_point("prepare_context")
    graph.add_edge("prepare_context", "think_node")
    graph.add_conditional_edges(
        "think_node",
        route_after_think,
        {"tools": "tools_node", "store": "store_context"},
    )
    graph.add_edge("tools_node", "think_node")  # 工具结果回喂后继续原生思考（到 MAX 自动作答）
    # 落库后过一道压缩判定再收尾：越阈值则扇出后台压缩任务并立即结束本轮（不等它跑完），
    # 未越阈值时该节点秒过、不调 LLM。必须排在 store_context 之后——压缩要能看到本轮。
    graph.add_edge("store_context", "check_compression")
    graph.add_edge("check_compression", END)

    # checkpointer 是 interrupt() 的硬前提：没有它 delete_file 里的 interrupt() 直接报错。
    # 用内存版（进程内、零新增依赖、单进程 uvicorn 够用）；代价是服务重启后未决审批丢失，
    # 对应地 /answer 会拿 409。thread_id 复用 session_id（见 main.run_config），
    # 每轮结束后由端点 adelete_thread 清掉，避免整个对话历史都压在内存里。
    # 心跳执行层复用同一批工具实例（见 get_bound_tools），所以要在收工前记下来。
    global _BOUND_TOOLS
    _BOUND_TOOLS = tuple(tools)
    return graph.compile(checkpointer=MemorySaver())
