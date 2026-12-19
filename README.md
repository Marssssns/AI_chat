# AI 陪伴对话系统

一个带人格、有长期记忆、能自己找事做的 AI 陪伴助手：聊天主页 + 计划管理 + 记忆收纳盒，后端是一套 LangGraph 工作流，网页 + QQ 两个入口。

A LangGraph-powered AI companion with a persistent persona, long-term memory, and a scheduled heartbeat that lets it reach out on its own initiative. Chinese-first; the codebase is documented in Chinese.

![聊天页](.github/assets/chat.png)

## 这是什么

不是「套一层 API 的聊天框」。这个项目真正在解决的是**陪伴类 AI 的四个工程问题**：

| 问题 | 这里的做法 |
|---|---|
| 聊久了会失忆 | 短期靠 MySQL 逐轮落库，长期靠 Chroma 语义检索；用户说「记住」它自己判断要不要存 |
| 会话之间互不相通 | 网页、QQ 是两条独立会话，靠 `list_conversations` / `recall_recent` 主动跨会话回忆，也可以手动订阅别的会话 |
| 上下文会撑爆 | 到阈值自动压缩成摘要，保留最近 10 轮原文；压缩是单独一次 LLM 调用，不打断当前对话 |
| 只会被动应答 | 心跳调度器定时醒来，读任务表 → 判断要不要干活 → 生成一句话主动发到 QQ |

![计划管理](.github/assets/plan.png)
![记忆收纳盒](.github/assets/memory.png)

前端是纯 HTML/CSS/JS 三个单页（无框架、无构建步骤），暖黄色系。后端 **FastAPI + LangGraph**。

> 仅前端视觉风格参考 DeepSeek 官网，后端采用 LangGraph 独立实现，与 DeepSeek 官方无关。

## 目录结构

```
AI_chat/
├── backend/
│   ├── main.py             # FastAPI 入口：路由、SSE 流、审批中断、会话管理
│   ├── workflow.py         # LangGraph 工作流：父图 + 子 agent 子图、工具装配、上下文压缩
│   ├── database.py         # SQLAlchemy ORM：对话历史、会话名、订阅关系、长期记忆、资料库卡片
│   ├── config.py           # 全部可调参数的集中出口（都可用环境变量覆盖）
│   ├── agent_tools.py      # todo_write：模型的自我规划工具
│   ├── session_tools.py    # 跨会话回忆：list_conversations / recall_recent / recall_gist
│   ├── web_tools.py        # 无头浏览器抓取：渲染后取正文、虚拟列表滚动累积
│   ├── llm_patch.py        # 给 ChatOpenAI 打的小补丁（流式 chunk 的用量统计等）
│   ├── sse.py              # SSE 事件的统一编码
│   ├── rag/                # 长期记忆：语义分块、本地嵌入、Chroma 访问、文件读写工具
│   ├── viking/             # 资料库：目录摘要 → 卡片 → 向量库，带增量写入
│   └── heartbeat/          # 心跳：调度器、执行图、投递队列、任务清单
├── frontend/
│   ├── index.html          # 聊天页（单页，CSS/JS 内联，无构建步骤）
│   ├── plan.html           # 计划管理页（日/周/月/年四档独立视图）
│   └── memory.html         # 记忆收纳盒页（手动存入长期记忆）
├── MCP/                    # 文件读取 MCP 服务器（FastMCP，Excel/PDF/PPT/Word）
├── eval/                   # 评测（本地运行，脚本未入库，见「评测」一节）
├── requirements.txt        # Python 依赖
├── .env.example            # 配置模板（真实密钥不进仓库）
└── AGENTS.md               # 本项目的开发约定

本地运行产生、不入库：vendor/（三份上游 MCP 源码）、bin/（Go 编译产物）、
chroma_data/（向量库）、viking_data/（资料库）  —— 见「需要额外准备的东西」
```

## 快速开始

前端不需要任何构建。后端三步：装依赖、配 `.env`、起服务。

```bash
# 1. 依赖（建议虚拟环境）
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. 配置：复制模板后填 API Key
copy .env.example .env

# 3. 启动（必须在项目根目录，backend. 是包导入前缀）
.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

> 首次启动会联网下载 bge 嵌入模型（约 400MB）。国内可先设 `HF_ENDPOINT=https://hf-mirror.com`；
> 下过一次之后设 `MODEL_OFFLINE=1` 就不再探测网络。

打开 `http://127.0.0.1:8000/` 即可聊天。三个页面：`/` 聊天、`/plan` 计划管理、`/memory` 记忆收纳盒。

**数据库**：需要一个 MySQL 库（默认 `ai_memory`），连接串在 `.env` 里配，表由启动时自动建。

## 需要额外准备的东西（都是可选的）

下面每一项缺了都**只降级、不阻止启动**——对应能力不绑定，其余照常工作。

| 能力 | 缺了会怎样 | 怎么补 |
|---|---|---|
| 写文件（`write_file`，只新建） | 模型没法新建文件 | 把 [markdown-writer-mcp](https://github.com/robertbagge/markdown-writer-mcp) 源码放回 `vendor/markdown-writer-mcp/`，`go build -o bin/markdown-writer-mcp.exe ./cmd/markdown-writer-mcp` |
| 文件内部编辑（`edit_file`） | 已有文件改不了，只能新建 | `npm install --prefix vendor/mcp-filesystem --omit=dev @modelcontextprotocol/server-filesystem@2.4.3`（需要 Node ≥24） |
| 思维导图（`markdown_to_mindmap`） | 模型不能把大纲画成导图 | `npm install --prefix vendor/mcp-mindmap --omit=dev @jinzcdev/markmap-mcp-server@0.2.0`（需要 Node ≥20） |
| 联网搜索（`search` / `fetchWebContent`） | 没有搜索工具 | 放回 `vendor/open-websearch/` 的 `package.json`，`npm install --prefix vendor/open-websearch --omit=dev` |
| 时间/抓 URL（官方 MCP 参考服务器） | 模型没有时间感知 | 放回 `vendor/mcp-servers/`（[官方仓库](https://github.com/modelcontextprotocol/servers)），再 `pip install tzlocal markdownify readabilipy protego` |
| 网页渲染抓取 | 抓不到全靠 JS 渲染的 SPA 页面 | `npm install -g agent-browser` |
| 心跳主动发言 | 定时任务不跑 | 默认就是开的；`.env` 里 `HEARTBEAT_ENABLED=0` 可关，详见 `HEARTBEAT_PLAN.md` |
| QQ 通道 | 只有网页一个入口 | `AstrBot/AstrBot/data/plugins/fangnai_qq/`（AstrBot 插件，轮询 `/internal/outbox`） |

从零复刻时最省事的判断是：**只想要聊天，`pip install` 之后就能跑**；其余按需要逐项补。

## 聊天页的几个操作

AI 回复气泡**外**的右下角有「修改 / 重新生成」两个按钮（平时淡显，悬停该轮变亮）——
修改＝就地编辑这一轮你发的那条消息，重新生成＝输入不变重答一次，两者都会把该轮及其之后的历史作废重来。
生成期间输入框右侧的**发送按钮会变成暂停按钮**：暂停＝优雅取消本轮（不落库、不可续跑）。

输入框左侧的 🖼 按钮可以选图片，也可以直接在输入框里按 Ctrl+V 粘贴剪贴板里的图片（可多张，
发送前在输入框上方预览、点 × 移除）。图片随消息发给模型（主模型能看图），也存进这一轮历史——
刷新后缩略图还在，下一轮追问「刚才那张图」也还认得出。图片文件存在 `IMAGE_DIR`（默认项目根目录下
的 `ai_images/`），网页经 `/images/<文件名>` 引用；纯用图片不带字也能发。

会话列表里每条会话都能点「⇄」设置**通道（共享记忆）**：勾上的来源会话，它那边聊过的内容会并进
当前会话的上下文。默认什么都不共享——这一版起外部通道不再自动注入，每条会话都要自己勾一次。

## 两个可选开关（默认都关）

下面两个功能默认关闭，开了才会出现在界面上。理由不一样，分开说。

### `TOOL_APPROVAL_ENABLED`：关键工具执行前先问你一句

默认 `0`。设为 `1` 后，模型要调 `write_file`、`edit_file`、`viking_write` 这三个
**会落盘的写工具**时，这一轮会先停下来，聊天页弹出一张确认卡（写什么、往哪写、内容预览），
你点「同意」它才真的执行，点「拒绝」或直接说不要，它会收到一句拒绝并换办法，而不是装作写成功了。

只收这三个工具是有意的：`delete_file` 本来就有自己的确认流程（它要你点「同意删除」）；
文件工具里其余的不动；心跳是无人值守的，开了这个开关后它会把这两个写文件工具从自己的工具箱里
摘掉，否则一轮心跳会停在确认卡上等到世界末日——所以**开这个开关之前先想一下心跳那边要不要停**。

还有一处连带：写工具确认靠 `interrupt()` 停在图中间等人点，而**子 agent 的图没有 checkpointer，
停了就续不回来**，所以开关打开后 `write_file` / `edit_file` 只绑在主 agent 上，
不再进子 agent 的工具箱（子 agent 想写文件，把草稿交回主 agent 写）。

### `TRACE_REPLAY_ENABLED`：把一轮历史的过程逐条重演

默认 `0`。设为 `1` 后，聊天页侧边栏底部出现「回放」，打开是一个独立页面：

1. 左边选会话、选第几轮（最近的一轮排在最上面）；
2. 点「播放」，它会把这一轮的深度思考、工具调用、工具结果、最终回答，按当时的顺序一条一条摆出来；
   单步可以手动点下一步，重置回开头；
3. 老数据如果只存了问答正文、没有过程记录，页面会直说，而不是空着让你猜。

回放只读历史，不会重新触发任何工具，也不带任何副作用。

## 接口说明

**`POST /chat`** —— 对话

```json
{ "message": "芳乃，你还记得我存的 FastAPI 连接池笔记吗？" }
```
→ `{ "response": "……找到了。你当时记下的解决要点是这样的…" }`
AI 会按需调用 `retrieve_memory` 工具检索长期记忆并在回答中引用来源/主题。

**`POST /images`** —— 上传聊天图片（multipart，字段名 `files`，可多个）

→ `{ "images": ["<随机名>.png", …] }`。把返回的文件名放进 `/chat` 或 `/chat/stream` 的
`images` 数组里随消息发送；`/history` 每行也带一个 `images`（该轮用户发的图）。图片文件存在
`IMAGE_DIR`，网页经 `GET /images/<文件名>` 取；思维导图 HTML 经 `GET /mindmaps/<文件名>` 取。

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
（`rewind_session`）也不会让名字跟着变；QQ 插件报「QQ」时带 `only_if_unnamed`，重启也不会覆盖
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
**这一版起外部通道不再自动注入**：以前来源写死在环境变量名单里，现在**只有这张表说了算**，
每条会话（包括所有老会话）都要在会话行的「⇄」里手动勾一次才共享，清空勾选就是真的
什么都不共享。订阅允许指向一个还没写过任何东西的会话 id（比如 QQ 插件还没跑过），
`PUT` 因此**不校验来源是否存在**——这是接口契约，不是漏改。

被订阅的来源会话会在**共享的那一刻**被按天压缩一次（当天已压过就跳过，只调一次 LLM）：
超出最近 `RECENT_ROUNDS_KEEP` 轮的轮次 + 旧摘要压成一条新摘要，且压缩输入**只取用户可见
正文、不带工具结论**；混排回本会话时轮次也只还原成「用户正文 + AI 正文」两条纯文本消息
（不带 `tool_calls`、不带 reasoning），所以外来内容无论多大都是**有界的**——它由来源会话
自己的压缩收口，而不是靠本会话的字符阈值去逼近。

## 工作流说明

**不是一条直线，而是「父图 + 子图」两层循环。**

父图四个节点，跑一条消息：

1. `prepare_context` —— 组装消息列表：系统人格提示词 + 短期历史（MySQL 最近若干轮）+ 订阅来的跨会话内容 + 本次用户消息；
2. `think_node` —— 绑了工具地调一次模型。模型吐 `tool_calls` 就把 tool 消息交出去，吐正文就直接结束这一轮；
3. `tools_node` —— 执行工具。`delete_file` 在这里会 `interrupt()` 把整轮挂起，等前端点「同意」；其余工具正常返回；
4. `store_context` —— 本轮落库，然后检查是否要压缩历史。

`think_node → tools_node → think_node` 这条边构成工具循环，上限 `MAX_TOOL_ROUNDS`（默认 10）。超了之后
换成不带工具的 `llm` 强制作答——避免模型在工具里无限打转。

**子 agent** 是同一套节点形状的缩水版图（`_build_sub_graph`，不挂 checkpointer）：`task` 工具被调用时
起一个子会话，跑完把结果作为工具返回值给父。子图**故意不带 checkpointer**——它没有 interrupt，
一旦父图的暂停语义漏进子图，取消上下文会跟着污染。子图和父图共享同一份工具表，差别只在
`_PARENT_ONLY_TOOL_NAMES` 里那几个（`delete_file`、`viking_write`、`todo_write`、`task`）不给子。

**上下文压缩**是独立的一次 LLM 调用，不打断当前对话：超 `CONTEXT_MAX_CHARS` 的 85% 就把超出的历史段压成一件摘要行，
保留最近 `RECENT_ROUNDS_KEEP` 轮原文。摘要行跟普通行同表，靠 `is_summary` 区分——所以「重新生成某一轮」时
作废普通行不会伤到回退点之前的摘要。

长期记忆分两套，别混：`retrieve_memory` 走 Chroma 语义检索（用户说「记住」时存的知识），
`viking_*` 是一套**本地资料库**（把一堆文档拆成目录卡 + 文件卡存进向量库，供模型自己翻）。

### 可选的「改稿」出口

主模型写完之后，可以让本机一个小模型把这段话**换种说法重写一遍**，重写后的才是最终答案——
前端看到的、库里存的都是它。默认关（`REWRITE_ENABLED=0`），关着时整条数据流一个字不变。

它只碰「答案」这一层：思考、工具调用、落库、上下文压缩全都还是主模型那一份。三条边界：

- 只认**不带工具的那一轮**。带工具的轮次不进 `ai_response`，本来就不会被改；
- 失败就当没开：连不上、超时、报错一律退回主模型原话。改稿是锦上添花，不能因为它把一轮对话搞没；
- 文本没变化就不发事件，免得前端白闪一下。

前端能看见一个 `message_reset` 帧：`message` 事件是累加语义，不先把主模型那段原文抹掉，
改稿后的文本会直接接在后面变成两段话。

## 资料库（Viking）

另一套「让模型自己翻文档」的能力，和上面的长期记忆不是一回事：

- **长期记忆**（`retrieve_memory`）存的是聊天里值得记住的**句子**，语义检索几段拿回来；
- **资料库**（`viking_*`）存的是一整个文档**树**——每个目录自动生成一段导览、每个文件生成一段摘要，
  先靠这些卡片判断「该看哪儿」，再进去读正文。

| 工具 | 作用 |
|---|---|
| `viking_ls` | 翻目录，可按名字筛，子目录后面带一句话提示 |
| `viking_read` | 读某个文件的正文；指向目录时回它的导览 |
| `viking_search` | 按意思搜，可限定在某个目录下 |
| `viking_grep` | 按原文找，回「路径:行号: 内容」 |
| `viking_write` | 写入并立刻重算这个文件与上两层目录的卡片（**只给主对话**） |

写入的三条护栏：只写 `.md`、路径不能出资料库、单次超十万字直接拒绝（不是截断）。
`viking_write` 进 `_PARENT_ONLY_TOOL_NAMES` 和心跳的 `EXCLUDED_TOOLS`——子 agent 与定时任务都拿不到。
理由很实在：它真会改库，一次写入要顺带重算三张卡（十几秒），而子 agent 只看到单轮、没人当场核对。

## 心跳（主动发言）

一个 `asyncio.Task` 挂在 uvicorn 的 lifespan 里，不开线程、不开新进程——要复用的东西
（MCP 的 stdio 流、MySQL 连接池、Chroma、编译好的图）全绑在那一个事件循环上，换个线程
首次触碰就会 `got Future attached to a different loop`，而且启动时不报、半夜才炸。

一轮心跳的样子：

1. **判断层**读任务表（默认 `WRITE_OUTPUT_DIR/scheduler.md`，由 AI 自己在对话里用 `scheduler` 工具维护），
   输出「今天没事」或一句要干什么；
2. **执行层**（受限工具表，不给 `delete_file` / `task` / `viking_write`）干活，真的干到了就往 `heartbeat_outbox` 写一条**意图**；
3. **worker** 取走意图，重新调一次主图——那句真正发出去的话是主对话带着人格和历史生成的，
   不是执行层自己憋出来的；
4. QQ 插件轮询 `/internal/outbox` 拉走并发送，回执 `/internal/outbox/ack`。这些内部接口用 `HEARTBEAT_TOKEN` 鉴权。

工具里**只入队、不生成**。在 ToolNode 里 `await` 一整轮主图会把工具调用阻塞到分钟级
（主图自己还能跑满 10 轮工具），而且主图节点靠 `configurable.emit/result` 干活，嵌进去必须伪造信箱。
深夜（`HEARTBEAT_QUIET_HOURS`）是**推迟**不是丢弃——消息留在队里，早上自然取走。

设计取舍与踩过的坑完整写在 `HEARTBEAT_PLAN.md`。

## 评测（eval/）

能力变化都有数字支撑，不是凭感觉调。仓库里只留了**能重跑的东西**——出题、判分、出报告的脚本，
跑出来的数据集和报告都留在本地（体积大、且是那次跑的快照，进仓库没意义）。

**反 AI 腔**（promptfoo）。场景覆盖日常汇报、情绪低落、被骂、短消息、技术报错这些最容易
写成套话的场合。评测不是为了给分数，是为了**看见失败长什么样**——判据是一份具体的清单：
对仗句「不是 A，是 B」、总结式收尾、「希望这有帮助」这类。

第一次跑是 18 个场景 × 2 版的提示词对照（34 条用例，68 次调用，19.6 万 token）：
不加约束 **28/34 = 82.4%**，加上 8 条反 AI 腔约束后 **33/34 = 97.1%**。
7 条失败里 6 条是同一类对仗句，改提示词比改代码有用。

用例在 `eval/promptfooconfig.yaml`，断言是三个 js 文件（`hard.js` / `soft.js` / `note.js`），
分别管硬规则、软信号、该不该记笔记；`persona_patch.txt` 是那 8 条约束的正文，`provider.py` 运行时读它。

**RAG 消融**（RAGAS，24 道全量题，逐题逐指标判分）。四指标＝忠实度 F / 答案相关性 AR / 上下文精度 CP / 上下文召回 CR：

| 组 | F | AR | CP | CR |
|---|---|---|---|---|
| 无检索（整份文件全文喂） | 0.81 | 0.77 | 0.77 | 0.99 |
| 纯稠密检索 | **0.86** | 0.76 | **0.79** | **0.91** |
| 稠密 + BM25 混合 | 0.85 | **0.77** | 0.68 | 0.86 |

结论写得很直白：**这一轮混合检索是退步的**。上下文精度掉了 0.10，逐题胜负 11 赢 / 13 输。
「无检索」那列口径不同（它喂的是整份文件、中位数 1.6 万字），只能说明「有检索比没检索强多少」，
不能拿去比检索质量。

两套检索因此分工明确、各按各的实测结论走：`retrieve_memory`（聊天记忆）用**纯稠密**，
因为它是短句、口语、意思比字面重要；`viking_search`（文档资料库）用**稠密 + BM25 + 重排**，
因为文档里专有词、工具名、日期这类字面命中很关键，语义模型经常反而抓不住。

另有一组更狠的：一套 ReAct 评测，测的不是检索准不准，而是**这个 agent 能不能自己把一件
要想几分钟的活儿干完**。被测对象是生产那份图，一个字没改（连 `todo_write` 和子 agent 都开着，
`MAX_TOOL_ROUNDS=10`）；只通过环境变量换掉它的眼睛和手（单独的中转站、单独的资料库副本、
单独的向量集合与数据库），生产数据一行不碰。判分三个维度：关键点覆盖率 ≥90%、
引用的文档真实存在 ≥95%、两者都达标才算完成（目标 70%）。判分模型与被测模型是同一个，
所以明写着「自己判自己，分数天然偏高」——当成对比基线看，别当真值。

> 上面每一个数字都是本地真跑出来的，不是估算。题集、跑分输出、报告都在本地没入库——
> 想复现就按 `eval/` 里那几个脚本的口径重跑一遍。

## 技术栈

**后端** FastAPI · uvicorn · LangGraph · langchain-openai · SQLAlchemy + MySQL · ChromaDB · sentence-transformers（bge 系列）· scikit-learn（BM25）
**前端** 纯 HTML/CSS/JS，无框架、无构建
**工具协议** MCP（stdio 子进程）· AstrBot（QQ 通道）

## 几个真正难的地方

写在这个仓库里的坑，都是被实测数字打回来才改对的：

| 坑 | 教训 |
|---|---|
| 虚拟列表滚动抓取 | 聊天/信息流页面只渲染视口附近那一窗，直接读 DOM 实测只拿到 **5.5%**；按已渲染条目底部自适应推进，把 60 批跑不完的页面变成 7 批 31 秒 |
| 进度该按什么判 | 「有没有长进」必须按**绝对量**判，不能按百分比——到 40 万字时一批几千字只占 0.8%，百分比会把正常滚动一路判成停滞 |
| 子进程输出死锁 | agent-browser 是「CLI + 常驻 daemon」，daemon 继承并持有管道写端，`subprocess.run` 等 EOF 永远等不到；连 `timeout=` 都救不了，因为 Windows 的超时清理路径自己会去排空管道。改用临时文件接输出 |
| 子图为什么要 pop result | 父的结果信箱被带进子图，`done` 事件会带上**子会话**的 `row_id`，前端据此锚行就会直接错位 |
| 工具名重复静默失效 | ToolNode 按名索引，重名时后者**静默顶掉**前者——模型调 A 跑的是 B。启动期做了一次强制重名检查，重名直接抛 |
| 无引用 `interrupt()` 的下场 | `delete_file` 内部 `interrupt()` 需要 checkpointer + 前端确认。无人值守场景（心跳）带 checkpointer 会永久挂起、不带直接抛错——所以它不进心跳的工具表 |

## 附：实现细节

下面两节是实现层面的细节与踩过的坑，是前面「难点」一节的展开。

### 文件工具（MCP 子进程）

三个独立子进程 MCP 服务器，各自**单独一个 `MultiServerMCPClient`**（不能合并：`get_tools()` 内部
`asyncio.gather` 没有 `return_exceptions`，一个起不来会把另一个的工具一起丢掉）：

| 服务器 | 实现 | 模型可见的工具 | 失败策略 |
|---|---|---|---|
| `file-reader` | `MCP/server.py`（Python） | `read_file_preview` / `read_file_full` | 启动即报错 |
| `markdown-writer` | `vendor/markdown-writer-mcp`（Go） | `write_file`（只新建） | 降级为警告 |
| `filesystem-edit` | 官方 `@modelcontextprotocol/server-filesystem`（Node） | `edit_file` | 降级为警告 |

三者的原始 MCP 工具（`read_file` / `write` / `edit_file`）都**不直接绑定给模型**，而是摘出来当
隐藏后端（`set_mcp_read_file_tool` / `set_mcp_write_file_tool` / `set_mcp_edit_file_tool`），
模型只见主进程包装过的版本。markdown-writer 的 `verify` / `json_read` / `json_write` / `json_query`
四个工具被全部丢弃；filesystem-edit 服务器自己的 `write_file` / `read_file` / `move_file` 等也一样
——它们与本项目现有工具同名、且没有 `WRITE_OUTPUT_DIR` 沙箱，**只摘 `edit_file` 一个**。
`edit_file` 用原文片段 `oldText` 当锚点、`newText` 当替换内容（多几行即插入、留空即删除），
一次可传多处，全部匹配才落盘；`dryRun=true` 只回 diff 不写盘。

**写入 / 删除类工具一律不绑定**：`workflow.MCP_DENIED_TOOLS` 把 file-reader 的 `upload_file`、
`read_uploaded_file`、`list_uploaded_files`、`delete_uploaded_file` 全部摘掉。其中 `upload_file`
是必须摘的一个——它的 `filename` 参数不做任何清洗，落点是 `temp_dir / f"{uuid}_{filename}"`，
`uuid_` 前缀只挡得住绝对路径、**挡不住 `..`**（实测 `../../../../x` 会真的写到 `temp_dir` 之外），
等于给模型一条绕过 `WRITE_OUTPUT_DIR` 沙箱、写出任意字节（base64）的通道。摘完之后模型对文件系统
只剩**只读**能力（`read_file_preview` / `read_file_full` / `get_file_info` / `list_supported_formats` /
`search_documents` / `analyze_file_content`），唯一的写入通道是沙箱内的 `write_file` /
`edit_file`（只新建 / 按片段改）。

**写入沙箱**：markdown-writer 与官方 filesystem 服务器自身都**没有本项目这套沙箱**（前者路径校验
只有一句「不含 `..`」，后者只把允许目录写进启动参数、不校验后缀），所以目录与后缀限制都由主进程在
`backend/rag/file_tools._resolve_write_target` 强制——realpath 后必须落在 `WRITE_OUTPUT_DIR` 内、
后缀在 `WRITE_ALLOWED_SUFFIXES` 白名单内、且不含 `..`（最后一条与 Go 侧校验对齐，否则会被子进程
拒绝、模型只看到一句英文错误）。`edit_file` 走的是同一个门：模型给相对文件名时，主进程先解析成
绝对路径再交给 Node 子进程，两道门落在同一个目录上。
单次写入超 `WRITE_MAX_CHARS` **拒绝而非截断**（截断会静默写出半份文件）。

### 思维导图（MCP 子进程）

`@jinzcdev/markmap-mcp-server`（Node，MIT）把 Markdown 大纲转成交互式 HTML。单独一个
`MultiServerMCPClient`（理由同文件工具那套），只摘 `markdown_to_mindmap` 一个工具；同包的
`list_mindmaps` / `get_mindmap` / `cleanup_mindmaps` 不给模型。启动时给子进程传三个环境变量：
`MARKMAP_OPEN=never`（服务端弹浏览器没人看得见）、`MARKMAP_RETURN_MODE=path`（只回路径 JSON，
不回整份 HTML）、`MARKMAP_OFFLINE=true`（把 d3 / markmap 资源内联进 HTML，断网也能打开）。
导图写到 `MINDMAP_OUTPUT_DIR`（默认项目根下的 `ai_mindmaps/`），网页经 `/mindmaps/<文件名>` 提供。
工具结果里带 `htmlFilePath`；聊天页在工具卡下按这个文件名嵌一块 `.mindmap-frame` 的 iframe
（实时的 `tool_result` 与历史重放两处都过 `attachMindmap`，同一张卡只嵌一次）。缺依赖只记警告、
不阻止启动（同其它可选 MCP 能力）。

### 网页渲染抓取（进程内工具，不是 MCP）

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

## 授权

个人项目，未附开源许可。代码可供阅读参考。

## 致谢

这个项目里到处是别人写的东西的价值：MCP 协议与[官方参考服务器](https://github.com/modelcontextprotocol/servers)、
[markdown-writer-mcp](https://github.com/robertbagge/markdown-writer-mcp)、
[open-webSearch](https://github.com/Aas-ee/open-webSearch)、
[AstrBot](https://github.com/AstrBotDevs/AstrBot) 与 NapCat 提供的 QQ 接入、
[LangGraph](https://github.com/langchain-ai/langgraph) 与 LangChain 的整套图/工具抽象、
[Chroma](https://github.com/chroma-core/chroma)、bge 系列嵌入与重排模型、
以及 [agent-browser](https://github.com/vercel-labs/agent-browser) 提供的无头浏览器 CLI。
