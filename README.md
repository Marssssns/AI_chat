# AI 陪伴对话系统

基于 **LangGraph** 的 AI 陪伴对话系统，实现用户与 AI 之间的实时对话。前端为纯 HTML/CSS/JS 的简洁对话框（暖黄色系，参考 DeepSeek 对话框布局），后端为 **FastAPI + LangGraph** 工作流。

> 说明：仅前端视觉风格参考 DeepSeek 官网，后端采用 LangGraph 独立实现，与 DeepSeek 官方无关。

这是 **AI「朝武芳乃」** 的对话系统，后端基于 **LangGraph + FastAPI**，前端为纯 HTML/CSS/JS 单页（暖黄色系）。除短期对话记忆（MySQL `conversation_history`）外，新增 **RAG 长期记忆系统**：通过语义分块 + Chroma 向量库存储「值得长期记住的知识」，AI 在对话中通过真实函数调用自主检索并引用来源。

## 目录结构

```
project/
├── backend/
│   ├── main.py            # FastAPI 入口：/chat、/memory、/store-memory 等路由
│   ├── workflow.py        # LangGraph 工作流（带 retrieve_memory 工具调用的循环）
│   ├── database.py        # SQLAlchemy ORM 模型与数据访问（对话 + long_term_memory）
│   ├── config.py          # 配置（人格提示词、API Key、DB、RAG、模型下载端点）
│   └── rag/               # RAG 子包
│       ├── chunker.py     # SemanticChunker 语义分块器（bge-small-zh-v1.5）
│       ├── embeddings.py  # 本地嵌入器 LocalEmbedder（bge-large-zh-v1.5，Chroma 兼容）
│       ├── chroma_store.py# Chroma 持久化访问层（增/查/删、写锁）
│       └── tools.py       # retrieve_memory 工具（@tool，经 ChatOpenAI.bind_tools 绑定）
├── frontend/
│   ├── index.html         # 聊天页（单页 HTML，CSS/JS 内联）
│   └── memory.html        # 长期记忆存库页（同风格，提交 source/topic/content）
├── MCP/                   # 文件读取 MCP 服务器（FastMCP，Excel/PDF/PPT/Word）
│   ├── server.py          # python -m MCP.server 启动，@mcp.tool() 暴露 read_file 等
│   └── file_handlers.py   # 各格式解析器 + FileCache
├── vendor/
│   └── markdown-writer-mcp/  # 文件写入 MCP 服务器（Go 源码，见下）
├── bin/                   # Go 编译产物（gitignore；缺失时只降级不报错）
├── chroma_data/           # Chroma 向量库持久化目录（首次入库自动创建）
├── requirements.txt       # Python 依赖
└── README.md
```

## 后端启动

1. 安装依赖（建议使用虚拟环境）：

   ```bash
   pip install -r requirements.txt
   ```

2. 配置（可选，默认值见 `config.py`）：

   - `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `MODEL_NAME`：大模型 API（默认走 DeepSeek）
   - `MODEL_OFFLINE=1`：强制离线，只用本地缓存加载嵌入模型（避免镜像联网探测超时，首次下载后建议开启）
   - `RAG_EMBED_MODEL` / `SPLIT_EMBED_MODEL`：存储/检索与语义分块使用的 bge 模型
   - `WRITE_OUTPUT_DIR`：AI 唯一可写的目录（默认 `ai_output/`，本地 `.env` 里指到桌面）

2.5 构建文件写入服务器（**可选**，只需一次，需要 Go 1.23+）：

   ```bash
   cd vendor/markdown-writer-mcp
   go build -o ../../bin/markdown-writer-mcp.exe ./cmd/markdown-writer-mcp
   ```

   > 不构建也能正常启动：写文件是可选增量能力，缺二进制只记一条 warning 并跳过
   > `write_file` / `append_file` 的绑定，读取等其它能力不受影响（与文件**读取**服务器「连接失败即启动报错」的约定不同）。
   > 完全不想用就设 `MCP_MARKDOWN_WRITER_ENABLED=0`。

3. 需在 MySQL 建库（默认连接 `ai_memory` 库，账号密码见 `config.py` 的 `DB_*`），表由启动时自动创建。

4. 启动服务（**在项目根目录运行**，即 `D:\Ai_chat`）：

   ```bash
   # Windows（首次运行若需联网下载 bge 模型，可先配置 HF_ENDPOINT 镜像）
   .venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

   > 必须在项目根目录用 `backend.main:app` 启动（`backend.` 是包导入前缀，`cd backend` 会报 ModuleNotFoundError）。

## 前端打开

后端启动后直接访问页面（FastAPI 提供静态页面）：

- 聊天页：`http://127.0.0.1:8000/`
- 长期记忆存库页：`http://127.0.0.1:8000/memory`

前端默认请求 `http://127.0.0.1:8000`（`index.html` / `memory.html` 顶部的 `API_BASE_URL` 可改）。后端已开启 CORS。

聊天页交互：AI 回复气泡**外**的右下角有「修改 / 重新生成」两个按钮（平时淡显，悬停该轮变亮）——
修改＝就地编辑这一轮你发的那条消息，重新生成＝输入不变重答一次，两者都会把该轮及其之后的历史作废重来。
生成期间输入框右侧的**发送按钮会变成暂停按钮**：暂停＝优雅取消本轮（不落库、不可续跑）。

## 接口说明

**`POST /chat`** —— 对话

```json
{ "message": "芳乃，你还记得我存的 FastAPI 连接池笔记吗？" }
```
→ `{ "response": "……找到了。你当时记下的解决要点是这样的…" }`
AI 会按需调用 `retrieve_memory` 工具检索长期记忆并在回答中引用来源/主题。

**`POST /store-memory`** —— 手动存入长期记忆

```json
{ "content": "要记住的知识…", "source": "内容摘要", "topic": "对话场景标签" }
```
- source/topic 留空自动用默认值；空内容返回 400「内容不能为空」；超 50000 字提示分批
- 返回 `{ "status": "ok", "id": N, "chunk_count": M }`（M 为语义分块数），重复内容返回 `duplicate`

**`GET /memories`** —— 列出长期记忆记录（`?active=false` 含已废除）
**`DELETE /memories/{id}`** —— 软删除（置 is_active=0）并按 chroma_ids 物理清除 Chroma 向量

**流式对话与「修改 / 重新生成 / 暂停」** —— 前三个共用同一事件契约
（`session → thinking / tool_call / tool_result / message → done`，暂停多一个 `paused`）：

| 接口 | 作用 |
|---|---|
| `POST /chat/stream` | 流式对话（前端主通道；`/chat` 是非流式版，语义一致） |
| `POST /chat/edit` | 修改某一轮的用户输入 `{session_id, row_id, message}` |
| `POST /chat/regenerate` | 重新生成某一轮 `{session_id, row_id, message?}`（message 省略则由后端取库里原文） |
| `POST /chat/pause` | 优雅暂停该会话正在跑的工作流 `{session_id}`，返回 `paused` 或 `idle`（幂等） |

`/chat/edit` 与 `/chat/regenerate` 都是**先回退、再重跑**：按 `row_id` 把该轮及其之后的同会话轮次
`is_active` 置 0 后再入图（摘要行不动——作废它会连回退点**之前**的历史记忆一起丢掉）。
`done` 事件带回本轮的 `row_id`，前端据此把气泡外的两个按钮锚定到具体某一轮。

`/chat/pause` 只取消图任务、本轮不落库，**因此不能续跑**（真正的可续暂停需要 LangGraph
checkpointer 持久化图状态，代价远大于收益）；被暂停的一轮会推 `paused` + `done` 正常收尾，
前端不会挂到心跳超时。

## 工作流说明

LangGraph 工作流包含 3 个节点：**接收用户输入 → 调用大模型 → 存储上下文**。

1. **接收用户输入** —— 组装完整消息列表：`[system 人格提示词] + [短期历史（最近 20 轮，取自 MySQL conversation_history）] + [当前 user 消息]`；
2. **调用大模型（带工具调用循环）** —— 按 langchain 标准调用（`ChatOpenAI.bind_tools([retrieve_memory])` 后 `llm_with_tools.invoke(messages)`，工具执行是独立的图节点 `execute_tools`）；
   - AI 自行判断是否需要检索长期记忆（非每次必调，单轮最多 `MAX_TOOL_ROUNDS`=2 次工具调用）；
   - 模型返回 `tool_calls` 时：`execute_tools` 节点执行 `retrieve_memory`（去 Chroma 语义检索 Top-K），把结果以 `ToolMessage` 紧跟用户问题注入，保留【来源】【主题】标注，再带回去继续请求；
   - 超过工具轮上限后改用未绑定工具的 `llm` 强制直接作答；
3. **存储上下文** —— 将本轮对话写入 MySQL。

长期记忆中「对话原文」存于 `conversation_history`，值得长期保留的知识经语义分块后存于 Chroma（`chroma_data/`），原文溯源与软删除由 `long_term_memory` 表管理。检索到的记忆允许芳乃在回答中引用出处。

## 文件工具（MCP）

两个独立子进程 MCP 服务器，各自**单独一个 `MultiServerMCPClient`**（不能合并：`get_tools()` 内部
`asyncio.gather` 没有 `return_exceptions`，一个起不来会把另一个的工具一起丢掉）：

| 服务器 | 实现 | 模型可见的工具 | 失败策略 |
|---|---|---|---|
| `file-reader` | `MCP/server.py`（Python） | `read_file_preview` / `read_file_full` | 启动即报错 |
| `markdown-writer` | `vendor/markdown-writer-mcp`（Go） | `write_file` / `append_file` | 降级为警告 |

两者的原始 MCP 工具（`read_file` / `write`）都**不直接绑定给模型**，而是摘出来当隐藏后端
（`set_mcp_read_file_tool` / `set_mcp_write_file_tool`），模型只见主进程包装过的版本。
markdown-writer 的 `verify` / `json_read` / `json_write` / `json_query` 四个工具被全部丢弃。

**写入 / 删除类工具一律不绑定**：`workflow.MCP_DENIED_TOOLS` 把 file-reader 的 `upload_file`、
`read_uploaded_file`、`list_uploaded_files`、`delete_uploaded_file` 全部摘掉。其中 `upload_file`
是必须摘的一个——它的 `filename` 参数不做任何清洗，落点是 `temp_dir / f"{uuid}_{filename}"`，
`uuid_` 前缀只挡得住绝对路径、**挡不住 `..`**（实测 `../../../../x` 会真的写到 `temp_dir` 之外），
等于给模型一条绕过 `WRITE_OUTPUT_DIR` 沙箱、写出任意字节（base64）的通道。摘完之后模型对文件系统
只剩**只读**能力（`read_file_preview` / `read_file_full` / `get_file_info` / `list_supported_formats` /
`search_documents` / `analyze_file_content`），唯一的写入通道是沙箱内的 `write_file` / `append_file`
（前者整篇覆盖，后者只往末尾追写）。

**写入沙箱**：markdown-writer 自身**没有任何沙箱**（路径校验只有一句「不含 `..`」，绝对路径原样接受、
后缀不校验），所以目录限制由主进程在 `backend/rag/file_tools._resolve_write_target` 强制——
realpath 后必须落在 `WRITE_OUTPUT_DIR` 内、后缀在 `WRITE_ALLOWED_SUFFIXES` 白名单内、且不含 `..`
（最后一条与 Go 侧校验对齐，否则会被子进程拒绝、模型只看到一句英文错误）。
单次写入超 `WRITE_MAX_CHARS` **拒绝而非截断**（截断会静默写出半份文件）。
