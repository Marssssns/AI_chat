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
│   ├── database.py        # SQLAlchemy ORM 模型与数据访问（对话历史 + 会话名 + 长期记忆 + 文件索引）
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

**会话管理** —— 侧边栏列表、改名、删除：

| 接口 | 作用 |
|---|---|
| `GET /sessions` | 会话列表（按最近活跃倒序）。标题 = 该会话定死的名字，还没定过的才现按首轮提问派生 |
| `PATCH /sessions/{session_id}` | 命名 `{title}`（≤60 字，空/超长返回 400），按会话 id upsert；可选 `only_if_unnamed`（已有名字就原样保留，返回 200 + `renamed:false`） |
| `DELETE /sessions/{session_id}` | 删除会话：历史行（含子 agent 子会话）`is_active` 置 0 |
| `GET /sessions/{session_id}/subscriptions` | 读这条会话当前的**通道（共享记忆）**设置：订阅了哪些来源会话 |
| `PUT /sessions/{session_id}/subscriptions` | 整体替换通道设置，`{sources: [会话 id…]}`；不检查来源是否存在（见下） |

会话名存在独立表 **`conversation_session`**（`session_id` 主键 + `title`），因为会话本身是
`conversation_history` 按 `session_id` 聚合出来的，聚合给不出「这个会话叫什么」。名字有**两条来路**：
用户手动改（`PATCH`），或**首轮落库时定名**——`store_conversation` 写完第一轮就调
`freeze_derived_title`，把该会话此刻显示的派生标题写死一行（`only_if_unnamed` 语义：已有行一律不动）。
定死之后 `GET /sessions` 就认行、不再现算，于是「重新生成首轮」把该会话最早一轮作废
（`rewind_session`）也不会让名字跟着变；微信插件报「微信」时带 `only_if_unnamed`，重启也不会覆盖
用户手动改的名。删除是**软删**：只把该会话全部历史行的 `is_active` 置 0，行留在库里可审计，
同时从上下文组装、`/history`、`/sessions` 三处一起消失。生成中不允许删除（返回 409）——否则本轮
会在此之后落库，留下一个「删了却又多出一轮」的半删状态。

**通道 / 共享记忆**存在表 **`session_subscription`**：一行 = (订阅方 `target_session_id`,
来源 `source_session_id`)，唯一约束挡住重复，所以前端那个勾选窗保存时是**整体替换**
（DELETE + 批量 INSERT 一次提交），幂等、无顺序语义，也不可能与用户看到的勾选漂移。
订阅生效的方向是**单向**的：来源会话的历史（活跃摘要 + 未被压缩的轮次）会被混排进订阅方
每轮父对话的上下文，来源那边看不见订阅方。建表**不设外键**——会话本身是
`conversation_history` 聚合出来的、删除又是软删，物理上没有可引用的「会话」行；悬空行是
有意的：来源被软删后读出来是空的、自动失效，恢复回来又立刻生效。来源的**标签**在拼上下文
时从该会话**当前**的显示名现取（改名后标记跟着变，不存快照）。
**这一版起微信不再自动注入**：以前来源写死在环境变量名单里，现在**只有这张表说了算**，
每条会话（包括所有老会话）都要在会话行的「⇄」里手动勾一次才共享，清空勾选就是真的
什么都不共享。订阅允许指向一个还没写过任何东西的会话 id（比如微信插件还没跑过），
`PUT` 因此**不校验来源是否存在**——这是接口契约，不是漏改。

被订阅的来源会话会在**共享的那一刻**被按天压缩一次（当天已压过就跳过，只调一次 LLM）：
超出最近 `RECENT_ROUNDS_KEEP` 轮的轮次 + 旧摘要压成一条新摘要，且压缩输入**只取用户可见
正文、不带工具结论**；混排回本会话时轮次也只还原成「用户正文 + AI 正文」两条纯文本消息
（不带 `tool_calls`、不带 reasoning），所以外来内容无论多大都是**有界的**——它由来源会话
自己的压缩收口，而不是靠本会话的字符阈值去逼近。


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

## 网页渲染抓取（进程内工具，不是 MCP）

`backend/web_tools.py` 提供 `fetch_rendered_preview` / `fetch_rendered_full`：用无头 Chromium
（外部 CLI `agent-browser`）真正执行页面 JS、等渲染完成后取回正文。专治一类页面——**HTTP 返回 200，
HTML 里却只有一个空的挂载点**（`<div id="root"></div>`），正文全靠前端请求接口后渲染进 DOM。
这类页面静态抓取（官方 `fetch` 服务器、`curl`）只能拿到空壳。

与 MCP 那套的分工是刻意的：MCP 用来桥接**异质运行时**（Go 二进制、Node 服务）。本工具实质就是
「一段 Python 函数，subprocess 调个 exe」，没有任何异质运行时需要桥接，套一层 stdio JSON-RPC
子进程只会白多一个进程和一层协议。故与 `delete_file` / `write_file` 一样直接做成主进程 `@tool`。

| 工具 | 行为 | 上限 |
|---|---|---|
| `fetch_rendered_preview` | 只返回正文开头一小段，廉价探针 | `WEB_FETCH_PREVIEW_CHARS`（默认 500） |
| `fetch_rendered_full` | 完整正文整段注入上下文 | `WEB_FETCH_FULL_MAX_CHARS`（默认 0 = 不限） |

与 `fetchWebContent`（open-websearch，静态抓取为主、检测到验证码页才回退浏览器）**共存**，
后者对普通网页更快；本工具每页都真开浏览器，慢得多（实测普通页单次约 8 秒），由模型按工具描述自行选。

**取正文有三条路径**，按优先级依次尝试：

| 路径 | 触发 | 代价（实测） |
|---|---|---|
| 站点内容接口 | URL 命中已知站点（目前只有 DeepSeek 分享页） | 约 1.6 秒，一次拿全 |
| 虚拟列表滚动 | 页面有可滚动容器且内容是懒加载的 | 约 8 秒 + 滚动耗时 |
| 普通取值 | 以上都不适用 | 约 8 秒 |

**第 2 条是必需的**，不是优化：聊天记录 / 信息流类页面普遍用**虚拟列表**——DOM 里只保留视口
附近那一窗，滚过去的节点立刻回收复用。直接 `get text body` 只拿到一小片，实测某 376 轮的
分享页只拿到 **5.5%**。滚动累积分两种：

- **按键去重**（首选）：条目带 `data-*-key` / `data-*-index` 这类宿主自己维护的稳定键
  （实测某分享页每条消息带 `data-virtual-list-item-key="81"`、`"82"`…，页头是 `-999`）。
  有键就存「键 → 文本」，最后按键排序输出——精确、不可能重复、也没法漏。
  滚动推进**按已渲染条目的最底部自适应**，因为渲染缓冲远大于视口（实测渲染区高 16654px、
  视口才 509px），按视口比例迈小步纯属空转。这一改把 60 批都没跑完的页面变成 **7 批 / 31 秒**。
- **重叠拼接**（兜底）：没有这样的键可用，只能每屏取 `innerText`、在已累积内容尾部找这一屏
  开头来定位重叠。**这条不可靠**：锚点在长文本里会认错位置，实测 44 万字时突然涨到 156 万字，
  就是锚点失配后走了"保守直接拼"、把整段重复贴了进去。有键时永远走不到这条路。

DeepSeek 分享页的接口还有个细节：分享不存在时它会明确回 `biz_code != 0`
（实测 `"share does not exist"`），这是**权威答复**，直接返回错误即可；
把它当成"接口失败"去落回浏览器，只会白等八秒、再拿回页面上那句更含糊的「你访问的链接不存在」。
所以接口的返回是「字符串 = 已有定论（好坏都用它）/ `None` = 没拿到、值得重试」。

**三个实打实的坑，改这个文件前务必先读：**

1. **不能用 `capture_output=True` / 管道**。agent-browser 是「CLI + 常驻 daemon」结构，
   daemon 由 CLI 拉起后会**继承它的 stdout/stderr 管道写端**并一直持有，`subprocess.run`
   等管道 EOF 永远等不到，直接死锁。更阴的是 Windows 上 `subprocess.run` 的超时清理路径
   自己会调 `communicate()` 去排空管道，**连 `timeout=` 都救不了**——实测 20 秒超时形同虚设，
   卡死在超时处理里。本文件改用**临时文件**接输出（`_call_cli_blocking`）绕开这一点。
2. **必须 `asyncio.to_thread(subprocess.run, ...)`**，不能用 `asyncio.create_subprocess_exec`：
   `uvicorn --reload` 在 Windows 上会把事件循环换成 `SelectorEventLoop`，asyncio 的子进程 API
   在那上面不可用（`delete_file` 对 `rm` 是同样的处理）。
3. **`eval <js> --json` 的返回形状要按实测的剥**，别照直觉猜。实际是
   `{"success":true,"data":{"origin":"<页面地址>","result":<JS 返回值>},"error":null}`——
   脚本返回值嵌在 `data.result`，**外面还套着一层 `origin`**。少剥这一层，整个 dict 会被当成
   结果字符串，后面 `json.loads` 必然失败；症状很能骗人：检测虚拟列表**永远检测不出 `NONE`**、
   滚动累积**永远报解析异常**，看起来像 DOM 判断逻辑写错了，其实是取值少剥了一层。

另有两处判据上的教训，都是被实测数字打回来才改对的：

- **"内容有没有长进"必须按绝对量判，不能按百分比**。累加器到 40 万字后，每批新进的几千字
  只占不到 1%（实测 #12 +0.8%、#13 +0.7%、#14 +0.6%），百分比阈值会把正常滚动一路判成"停滞"。
- **阈值还要跟着指标走**：按键去重时进度是"条目数"（一批多十几个），兜底路径才是"字符数"
  （一批多几千）。拿同一个数字卡两者，必然有一边永远成立。

另有几处刻意为之：只调 npm 全局目录下的**原生 exe**，不碰 `agent-browser.cmd`（批处理外套需要
`shell=True`，会引入引号转义和注入风险）；URL 只放行 `http`/`https`；每次调用用**独立**会话名
并在 `finally` 里 `close`——独立是为了让并发的工具调用不互相踩（同一轮里多个工具调用是可以并行
执行的），代价是 daemon 注册表里会留下一条已关闭会话的记录（`session list` 看得见），
那是纯登记条目、不占进程：实测跑完 `chrome.exe` 计数回到 0。`close` 也不接受删会话，无需清理。

可选增量能力——没装 `agent-browser` 只记警告、不阻止启动，设 `WEB_FETCH_ENABLED=0` 可关。
配置项见 `.env.example` 的「网页渲染抓取」段。
