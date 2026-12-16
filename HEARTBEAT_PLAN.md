# 心跳（Heartbeat）模块落地计划

> **历史说明（2026-11-09）**：本文件描述的是旧链路。自 2026-11-09 起 scheduler v2 已用
> `scheduler.md` + `scheduler` 工具替换 `judge` / `organize` / `提醒.md`，以下内容仅供追溯。

后台自主检查：定时醒来 → 看清单 → 判断有没有事 → 有事就干活 → **发微信**。

**定位**：一个跑在 FastAPI 事件循环里的 `asyncio.Task`，与主聊天工作流完全隔离，不共享任何上下文。

> **状态（2026-10-24）**：P0–P4 代码**已全部落地**，详见 §9「实现记录」。
> 未完成：本地模型正在下载（Qwen3.5-9B Q4_K_M，6.55 GB）、端到端联调未跑。

---

## 0. 一句话架构

```
                    ┌─ 判断层（本地 Qwen3.5-9B，无工具）──┐
asyncio.Task ──────▶│  读 HEARTBEAT.md → HEARTBEAT_OK?   │
  每 30 min         └────────────────────────────────────┘
                              │ 有事
                              ▼
                    ┌─ 执行层（远端 deepseek-v4-flash）──┐
                    │  独立空上下文 + 受限工具表          │
                    │  只产出"意图"，不产出最终文案        │
                    └────────────────────────────────────┘
                              │
                ┌─────────────┴─────────────┐
                ▼                           ▼
        写文件 / 落待办               heartbeat_notify
        （不发任何消息）                    │
                                          ▼
                                 heartbeat_outbox（pending）
                                          │
                                          ▼
                               ┌─ worker（ToolNode 之外）─┐
                               │ 重新 ainvoke 一次主图      │
                               │ → 芳乃生成，自动进上下文    │
                               └──────────────────────────┘
                                          │
                                          ▼  只走微信，唯一出口
                                  微信插件短轮询
                                  context.send_message
```

**主动发送只有一条路：微信。** 网页端不做任何改动。文案**永远由主图生成**，不是执行层写死的系统通知（见 §2.4）。

---

## 1. 边界（先划死，后面不跑偏）

**做**
- 定时判断 + 有条件执行
- 主动发送**只投递到微信**（`session_id="wechat"`）
- 每次跑一行运行记录，可查、可去重、可限流

**不做**
- ❌ 独立进程 / 独立线程（复用不了图、MCP、Chroma）
- ❌ 判断层 / 执行层读主对话历史 —— 隔离。只有 §2.4 的 worker 让主图生成文案那一轮自带上下文，那是它自己的一轮对话
- ❌ **执行层**调 `store_context`（不落对话史、不投 `result` 信箱）。worker 走主图时由主图自己正常落库，不是"额外调"
- ❌ `delete_file`、`task`（见 §6 坑表）
- ❌ 前端常驻 SSE（`/events`）—— 没有这个需求了
- ❌ QQ / 网页 / 其他渠道

---

## 2. 数据表

沿用 `backend/database.py` 的写法：`Base = declarative_base()`、`SessionLocal` **同步** session、启动时在 `init_db()` 里 `create_all` + 手工 `ALTER TABLE` 补列（**这个项目不用 alembic**，见 `_ensure_*_column()` 系列）。

### 2.1 `heartbeat_runs` — 运行记录

```sql
CREATE TABLE heartbeat_runs (
  id            BIGINT AUTO_INCREMENT PRIMARY KEY,
  started_at    DATETIME NOT NULL,
  finished_at   DATETIME NULL,
  phase         VARCHAR(16) NOT NULL,   -- judging / running / delivering / done / error
  verdict       VARCHAR(16) NULL,       -- ok / action
  plan          TEXT NULL,              -- 判断层给出的动作描述
  actions       TEXT NULL,              -- 执行层实际调过的工具（JSON 数组）
  files_written TEXT NULL,              -- 写出的文件路径（JSON 数组）
  delivered     INT NOT NULL DEFAULT 0, -- 投递了几条
  error         TEXT NULL,
  elapsed_ms    INT NULL,
  tokens_in     INT NULL,
  tokens_out    INT NULL,
  INDEX idx_started (started_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

**去重锚点**：5 分钟内不重复开跑（`SELECT ... WHERE started_at > NOW() - INTERVAL 5 MINUTE`）。

### 2.2 `heartbeat_outbox` — 投递队列

```sql
CREATE TABLE heartbeat_outbox (
  id          BIGINT AUTO_INCREMENT PRIMARY KEY,
  created_at  DATETIME NOT NULL,
  session_id  VARCHAR(64) NOT NULL DEFAULT 'wechat',   -- 目前只有微信
  payload     TEXT NOT NULL,                            -- JSON：{"intent": "...", "text": null}
                                       -- intent = 执行层给的意图（"提醒他 plan.md 那条今天截止"）
                                       -- text   = 主图生成的实际文案，发送前回填（见 §2.4）
  status      VARCHAR(16) NOT NULL DEFAULT 'pending',
                                       -- pending  → 已入队，等 worker 生成文案
                                       -- claimed  → worker 正在生成
                                       -- ready    → 文案已生成，等微信插件拉取（插件只拉这个）
                                       -- sent / failed / skipped
  tries       INT NOT NULL DEFAULT 0,
  claimed_at  DATETIME NULL,
  sent_at     DATETIME NULL,
  error       TEXT NULL,
  run_id      BIGINT NULL,
  INDEX idx_claim (status, id),
  INDEX idx_run (run_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

`session_id` 现在恒为 `wechat`，但列留着——加渠道那天不用改表。

### 2.3 心跳发的话进不进 `conversation_history`？

**进。** 加 `CHANNEL_HEARTBEAT = "heartbeat"`（挨着 `workflow.py:306` 的 `CHANNEL_WEB`/`CHANNEL_WECHAT`）。

微信会话本来就跟网页共用同一个库（`session_id="wechat"` 在网页的会话列表里是可见的那条「微信」）。所以心跳发的这句自然就出现在「微信」这条会话的历史里，**前端一行代码都不用改**。

"进上下文"是**自动的**：那句回复由主图生成、走主图的 `store_context`（`workflow.py:1843`），落库 = 下一轮 `prepare_context` 一定读得到。不需要额外做任何事。

**唯一要改的一处**：`store_context` 写的是 `store_conversation(state["user_message"], ai_response, ...)`（`workflow.py:1871`），所以心跳轮的 `user_message` 也会作为"用户说的话"入库。为了让历史干净，`store_context` 里加一个分支：`channel == CHANNEL_HEARTBEAT` 时，`user_message` 存成固定标记 `[心跳]` 而不是完整意图（意图可能长、可能带路径）。

```python
# workflow.py store_context 内，写库前
user_text = state["user_message"]
if _get_channel(config) == CHANNEL_HEARTBEAT:
    user_text = "[心跳]"
```

### 2.4 主动发消息的完整链路（这是整个模块最绕的一节）

**核心问题**：发到微信的那句话，**谁来写？**

不能是执行层写的。执行层跑的是 `deepseek-v4-flash` + 空上下文 + 受限工具表——它不知道自己是芳乃、不知道你们昨天聊了什么，写出来的话像系统通知。发到微信上会非常出戏。

**所以：执行层只产出"意图"，文案由主图生成。**

```
① 判断层（本地 Qwen3.5-9B，无工具）
     读 HEARTBEAT.md + plan.md → HEARTBEAT_OK 或不 OK
                    │
② 执行层（远端 flash，空上下文，受限工具表，全新 session）
     干活：读文件 / 写文件 / todo_write
     最后调 notify(intent="提醒他 plan.md 里那条今天 18:00 截止")
                    │
③ deliver.notify  →  写 heartbeat_outbox（payload={"intent":..., "text":null}）→ 立刻返回"已排队"
                    │  ← 工具在这里结束，绝不 await 主图
                    ▼
④ worker（在 ToolNode 外面，独立的 asyncio.Task）
     claim 一行 pending
                    │
⑤ 主图重新跑一轮（thread_id="wechat"）
     ainvoke({"user_message": intent, "session_id": "wechat"}, config=...)
     → 芳乃带着人格 + 微信会话的历史 + 全套工具，生成一句话
     → 这一轮自动 store_context 落库（= 进上下文，§2.3）
                    │
⑥ 把生成的 text 回填 outbox、`status='ready'` → 微信插件轮询拉走 → send_message → ack
```

**⑤ 的具体调用：照抄 `/chat`，那几行已经在做同一件事。**

```python
# main.py:249-260 —— 现成的模板：非流式、一次拿结果、清 thread
result = await request.app.state.workflow.ainvoke(
    initial_state, config={"configurable": {"thread_id": session_id}}
)
await _purge_thread(request, session_id)

if result.get("__interrupt__"):
    return {"response": "（这个请求需要你人工确认后才能继续，请到网页端跟我说一声）"}
return {"response": result.get("ai_response", "")}
```

worker 版本只多三样：

```python
async def generate(intent: str) -> str | None:
    if "wechat" in _RUNNING:                         # ① 他正在微信上聊 → 推迟
        return None
    try:
        result = await asyncio.wait_for(             # ② 超时，别把 worker 永久占住
            wf.ainvoke(
                {"user_message": intent, "session_id": "wechat"},
                config={"configurable": {"thread_id": "wechat",
                                         "channel": CHANNEL_HEARTBEAT}},    # ③ 冒充微信
            ),
            timeout=120,
        )
    finally:
        await saver.adelete_thread("wechat")         # = _purge_thread，但 worker 没有 Request
    if result.get("__interrupt__"):
        logger.warning("[heartbeat] 生成轮命中审批中断，放弃本轮")
        return None
    return (result.get("ai_response") or "").strip() or None
```

三处比 `/chat` 多出来的，各有理由：

| 多出来的 | 为什么 |
|---|---|
| `_RUNNING` 检查（`main.py:266`） | `/chat` 是同步 HTTP，前端自己防并发；worker 是后台的，没人防。他正在微信上聊时插进去，两轮会挤同一个 thread |
| `wait_for` + `finally` 清 thread | `/chat` 用 `_purge_thread` 无条件清，worker 拿不到 `Request` 就直接用 `app.state.checkpointer`；放 `finally` 是因为**超时也要清**，否则那条 thread 悬着，下次真实对话一头撞进去 |
| `channel=CHANNEL_HEARTBEAT` | 不传就是 web → 生成 Markdown → 发到微信满屏星号（§2.5） |

**返回值的形状**：`ainvoke` 返回**最终 state**。`ai_response` 是 `workflow.py:515` 声明的字段，两条出口都归到它——有 `tool_calls` 就先回工具（`workflow.py:1513-1517`），直到某一轮不再调工具，才把清洗后的 content 写进 `ai_response`（`workflow.py:1521-1530`）。撞上 `MAX_TOOL_ROUNDS` 时模型换成无工具版（`:1454`），所以也会有值。

**为什么不能在 `notify` 工具里调**：ToolNode 内 await 会把执行层卡在工具循环里；`thread_id` 跟正在跑的那轮撞车；执行层自己的轮次配额也会被吃掉。入队 + worker 出队，就是为了把"生成"挪到 ToolNode 外面。

**成本**：⑤ 是一整个主图轮次，比"直接发一句话"贵两三个数量级、也慢几十秒。所以限流（§4 P3）不是可选项。

### 2.5 复用主图的前提：代码不用改结构，但**渠道要冒充微信**

主图（`app.state.workflow`）**直接复用**，不需要另编一张图。理由：SSE 不在图里，它在 `_stream_workflow`（`main.py:291`）那一层——建 Queue、`emit` 塞事件、`StreamingResponse` 消费。worker 直接 `await graph.ainvoke(...)` 拿返回值，队列/断流/保活全都不涉及。

而且图里**自带非流式通道**：

```python
# workflow.py:1452-1471  think_node 内
emit = _get_emitter(config)
if emit is _noop:
    resp = await model.ainvoke(model_messages)      # ← 一次拿完整结果（原为 /chat 兼容）
else:
    async for chunk in model.astream(model_messages):  # 流式，逐 chunk emit
```

不传 `emit` → `_get_emitter` 返回 `_noop`（`workflow.py:336-339`）→ 自动走第一条。这条路径是给小鲸鱼以外任何"只要结果不要过程"的调用方留的，worker 正好是这一类。

**真正不能直接用的是"渠道"**——`channel` 在图里只有两个作用点，且都只认 `CHANNEL_WECHAT`：

| 位置 | 现状 | heartbeat 会落到 |
|---|---|---|
| `workflow.py:360` `_channel_block` | `if channel != CHANNEL_WECHAT: return ""` | 返回空串 → 按网页基准处理，不加"手机微信、要短、别用 Markdown" |
| `workflow.py:1457` `think_node` 挑 Note | `note_wechat if _get_channel(config) == CHANNEL_WECHAT else note_default` | 拿 `note_default`（网页 Markdown 版 + 规划段） |

结果是生成出来的话带 `**bold**`、`###`、列表符号，发到微信满屏星号。所以 worker 那轮必须**冒充微信**：两处判断各加一个 `CHANNEL_HEARTBEAT`。

**对现有代码的全部改动就这三处，总共不到 6 行**：

```python
# workflow.py:306 附近
CHANNEL_HEARTBEAT = "heartbeat"

# workflow.py:360
if channel not in (CHANNEL_WECHAT, CHANNEL_HEARTBEAT):
    return ""

# workflow.py:1457
note=note_wechat if _get_channel(config) in (CHANNEL_WECHAT, CHANNEL_HEARTBEAT) else note_default

# workflow.py:1871 store_context 内（§2.3）
user_text = "[心跳]" if _get_channel(config) == CHANNEL_HEARTBEAT else state["user_message"]
```

`make_nodes` 的 `role` 仍是 `"main"`——worker 用的就是主图，不需要子图那套 `SUB_ANSWER_NOTE`。

---

## 3. 文件清单

```
backend/heartbeat/
  __init__.py
  config.py        # 心跳专属配置，与项目 .env 对齐
  schema.py        # HeartbeatRun / HeartbeatOutbox 两个 ORM 模型
  store.py         # DB 读写：开跑、收尾、入队、claim、ack
  judge.py         # 判断层：读清单 → 本地模型 → ok / action（无工具）
  execute.py       # 执行层：独立空上下文 + 受限工具表
  deliver.py       # 投递：notify 入队 + worker 取 → 调主图生成 → 发送（§2.4）
  scheduler.py     # 主循环 + 状态机
  HEARTBEAT.md     # 检查清单（可空 = 零成本跳过）
```

`backend/main.py` 新增：
- `GET /internal/outbox` — 微信插件拉取（鉴权）
- `POST /internal/outbox/ack` — 微信插件回执（鉴权）
- lifespan 里启动 / 停止心跳 task

`AstrBot/AstrBot/data/plugins/fangnai_wechat/main.py` 新增：轮询协程 + umo 缓存 + `terminate()` 取消。

**清单要检查的计划文件**：`D:\Ai_chat\ai_output\plan.md`（已建好，含格式说明）。

---

## 4. 阶段

### P0 — 骨架（"能跑但什么都不做"）

1. `schema.py`：两个 ORM 模型；`init_db()` 里建表。
2. `scheduler.py`：状态机 + 主循环。
   - 状态：`idle → judging → running → delivering → idle`
   - 每阶段更新 `heartbeat_runs.phase`（**卡住时能一眼看到它在哪**，这是它比并发模型更值钱的地方）
   - `stop()` 唤醒主循环
   - 整块 `try/except Exception`，**不要 `BaseException`**（会吞 `CancelledError`，Ctrl-C 停不掉）
3. `main.py` lifespan：
   ```python
   hb_task = asyncio.create_task(heartbeat_scheduler.run())
   try:
       yield
   finally:
       heartbeat_scheduler.stop()
       hb_task.cancel()          # 必须，否则热重载堆 task
       with contextlib.suppress(asyncio.CancelledError):
           await hb_task
   ```
   ⚠️ `uvicorn --reload` 会把 lifespan 整个重跑一遍（`main.py:94-96` 的注释已经为这个坑加过单实例锁），所以取消必须写在 `finally`。

**验收**：启动日志能看到"心跳已启动"；`heartbeat_runs` 每 30 分钟多一行 `phase=done`；停服务时进程干净退出、不报 `Task was destroyed but it is pending`。

### P1 — 判断层（接本地模型）

1. LM Studio：`lms get qwen/qwen3.5-9b@q4_k_m` → `lms load` → `lms server start`
   - 服务已在 `http://127.0.0.1:1234`，但**当前只有 embedding 模型**，现在指过去会 404
   - 用 OpenAI 兼容接口（`/v1/chat/completions`），跟 `config.py` 的 `BASE_URL` 同构，只换 base
2. `judge.py`：
   - 清单为空 → **直接返回 ok，一次模型都不调**（"零成本"的全部含义）
   - 空清单判据要写对：只有 `#` 标题、`- [ ]` 空待办、`（）` 注释才算空。**不能**用"每行都以这些开头"当判据——那样任何写了 `- [ ] 检查X` 的清单都会被误判成空（初版方案里的死循环 bug）
   - `temperature=0.1`，`max_tokens` 给小
   - 输出契约：只能回 `HEARTBEAT_OK` 或一句动作描述，超过 200 字判失败
3. 模型不可用时**跳过本轮**（记 `error`），**不要 fallback 到远端**。判断层高频调用，fallback 会悄悄烧钱。
4. 清单第一条（读 `ai_output/plan.md` 找逾期任务）作为首个真实验证项。

**验收**：清单为空时 24 小时零 token 消耗；`plan.md` 里塞一条已逾期的，日志里能看到模型把它挑出来。

### P2 — 执行层

1. 独立空上下文：`{"messages": [...], "trace": [], "session_id": None}`，**不读任何历史**
2. 工具表（复用现有 `@tool` 对象，不重写）：

   | 给 | 不给 |
   |---|---|
   | `todo_write` | `delete_file` |
   | `write_file`（新建）、`edit_file`（改已有） | `task` |
   | `list_files`、`read_file_preview`、`read_file_full` | |
   | `list_conversations`、`recall_recent`、`recall_gist`、`retrieve_memory` | |
   | `fetch_rendered_preview`、`fetch_rendered_full` | |
   | `heartbeat_notify`（本轮新增） | |

   组装方式照抄 `workflow.py:2534-2621`，但**独立组装**：不能复用 `build_workflow()`，那个函数把 `delete_file`（`:2593`）和 `task`（`:2611`）硬绑死了。

3. `write_file` / `edit_file` 三条护栏：
   - 路径必须落在 `WRITE_OUTPUT_DIR`（`config.py:293`）之内
   - 单次心跳最多写 3 个文件（多出来的让模型合并）
   - 每个文件写一行进 `heartbeat_runs.files_written`

4. `heartbeat_notify` —— **只入队，不发**，且是唯一出口。注意参数是 **`intent`（意图），不是 `text`（文案）**：
   ```python
   @tool
   def heartbeat_notify(intent: str) -> str:
       """把你"想对他说的内容"写成一句意图，不用琢磨措辞。
       真正发出去的那句话由主对话另起一轮生成，用她自己的口吻。
       返回"已排队"，不代表已送达。"""
       # INSERT INTO heartbeat_outbox (session_id='wechat', payload=json) status='pending'
       return f"已排队（outbox#{row_id}）"
   ```
   - 工具里**绝不能** `await graph.ainvoke(...)`：ToolNode 内 await 会把执行层卡死在工具循环里，而主图一轮能跑几分钟，超时保护先把自己打死（§2.4 末尾）
   - 没有 `channel` 参数：只有微信一个出口，让模型选渠道是没必要的自由度
   - **为什么给意图不给整句**：执行层是个空上下文的小模型，让它写"发给用户的话"只会产出系统通知腔。措辞是主图该干的活

5. 执行层不调 `store_context`。

**验收**：清单放一条"读 X 文件总结 3 行写到 output/" → 目录里出现文件、`heartbeat_runs` 记下了路径、**主对话上下文里看不到任何痕迹**。

### P3 — 投递（只有微信）

1. `deliver.py` 的 worker，一轮三件事：**取 → 生成 → 置 ready**（§2.4 的 ④⑤⑥）
   - 消费 `pending`，**原子 claim**：`UPDATE ... SET status='claimed' WHERE id=? AND status='pending'`，`rowcount==0` 就跳过（防多 worker / 重入）
   - **生成**：调 §2.4 那个 `generate(intent)`，拿到文本回填 `payload.text`
   - 成功 → `status='ready'`，等插件拉。**注意不是回 `pending`**：`pending` 的含义是"还没生成"，插件只拉 `ready`，两个轮询靠状态值分开
   - 生成返回 `None`（`_RUNNING` 占用 / 命中中断 / 超时）→ 回 `pending` + `tries+1`，下轮再试；`tries>=3` → `failed`
   - 生成出来是空串 → `skipped`，别把空消息发到微信
   - 超时回收：`claimed` 超过 5 分钟没动 → 回 `pending`，`tries+1`
   - 限流：一小时最多 6 条，超了直接 `skipped`（微信主动推送比回复敏感得多，这条不是可选项）
   - **深夜 23:00–08:00 不生成也不发，也不丢**：`status` 保持 `pending`，到早上 8 点后自然被 worker 取走
   - 同时只跑一个生成任务（一轮主图几十秒，并发没有意义还会撞 thread）
2. 微信插件侧接入（见 §5.2）

**验收**：心跳调一次 `notify(intent="...")` → outbox 多一行 `pending` → worker 生成后变 `ready` → 微信收到一句**芳乃口吻**的话（不是系统通知）→ 那行变 `sent` → 在网页的「微信」会话里能翻到这一轮的记录。

### P4 — 触发接口

```
POST /internal/heartbeat/trigger   →  {"ok": true}
```
`trigger_now()` 只是 `self._wakeup_event.set()`，主循环立刻从 sleep 醒来。

用途：以后让 AI 说"半小时后叫我"，或者你手动点一下"现在就检查一次"。**内部接口，不加到前端。**

---

## 5. 接口契约

### 5.1 `GET /internal/outbox` — 微信插件拉取

```
GET /internal/outbox?after_id=0&limit=20
X-Internal-Token: <HEARTBEAT_TOKEN>
→ {"items": [{"id": 12, "text": "..."}], "next_after_id": 12}
```

- token 从 `.env` 读（`HEARTBEAT_TOKEN`）。虽然是 127.0.0.1，但 uvicorn 绑 `0.0.0.0` 时这东西是暴露的
- `after_id` 做游标，配合 `id > after_id AND status='ready'`，天然幂等。**只拉 `ready`**——`pending` 还在等 worker 生成，`text` 是空的

```
POST /internal/outbox/ack   {"id": 12, "status": "sent" | "failed", "error": null}
```

### 5.2 微信插件侧

```python
# on_message 第一行（在任何 await 之前）
self._umo = event.unified_msg_origin

async def _poll_loop(self):
    after_id = await self._kv_get("outbox_cursor", 0)
    while True:
        await asyncio.sleep(2)
        if not self._umo:            # 还没人说过话 = 没有投递对象
            continue
        ... GET /internal/outbox ...
        for item in items:
            ok = await self.context.send_message(
                self._umo, MessageChain([Plain(item["text"])])
            )
            await self._ack(item["id"], "sent" if ok else "failed")
            after_id = max(after_id, item["id"])

async def terminate(self):           # 插件被禁用 / 重载时调用
    self._poll_task.cancel()
```

**三个必须记住的细节**：

1. `context.send_message` 的签名是 `(session: str | MessageSesion, message_chain)`（`context.py:427`）。
   - **传字符串**，别传对象——类名 `MessageSesion` 是历史遗留的拼写错误（`context.py:445` 注释自己承认了）
   - 找不到平台返回 `False`、**不抛异常**，是静默失败，必须查返回值
2. `umo` 只能从活着的消息事件上拿（`event.unified_msg_origin`，格式 `platform_name:message_type:session_id`）。轮询 task 里没有 event，所以必须在收到消息那一刻存下来。
   - AstrBot 官方 cron 就是这么干的：创建时存 `payload["session"]`（`cron/manager.py:236`），触发时 `MessageSession.from_str(...)` 还原（`:282-285`）
   - 存 KV store（`Star` 继承链里有 `PluginKVStoreMixin`），重启不丢
3. `terminate()` 里不 cancel → 每次改插件留一个野 task → 几条之后同一条消息发三遍。

### 5.3 微信主动推送的真实风险

`weixin_oc` 是第三方微信协议。**主动推送比回复消息更容易触发风控**——这类协议通常对"收到消息后 N 秒内回复"最宽容，对"无缘无故主动发"最敏感。所以频率必须压住（§4 P3 的限流），深夜不发，内容别像营销。这不是代码能解决的。

---

## 6. 已知坑对照表（每条都有出处，别再踩）

| 坑 | 后果 | 出处 / 对策 |
|---|---|---|
| 独立进程 `Popen` | 拿不到 `app.state.workflow`、MCP、Chroma；import 可能直接失败 | 改成同 loop 的 `asyncio.Task` |
| 新线程 `asyncio.run()` | `got Future attached to a different loop`，启动不报、半夜才炸 | 同上 |
| `delete_file` | 内部 `interrupt()`，要 checkpointer + 前端确认。无人值守时带 checkpointer 永久挂起、不带直接报错 | **不绑定** |
| `task` | `_TASK_LOCK` 是模块级全局锁（`workflow.py:1702`），心跳拿住会卡住用户正常对话 | **不绑定** |
| 工具里 `ainvoke` 主图 | ToolNode 内阻塞；`emit`/`result` 信箱被伪造；`thread_id` 撞车 | 只入队，worker 在 ToolNode 外跑（§2.4） |
| worker 调主图撞 thread | 他正在微信上聊天，两轮同时进 `thread_id="wechat"`，MemorySaver 里交错 | 生成前查 `_RUNNING`（`main.py:266`），占用就推迟 |
| 主图在心跳轮调 `delete_file` | 内部 `interrupt()` 挂起，没人答 → thread 永久悬空 → 下次真实对话一头撞进去 | 检测 `result.get("__interrupt__")`，立刻 `adelete_thread` 清掉 |
| `user_message` 污染历史 | 心跳的意图以"用户说的话"入库，微信历史里出现一长串系统指令 | `store_context` 里 heartbeat 分支存成 `[心跳]`（§2.3） |
| `store_context` 被额外调用 | 往主表写 + 往 `result` 信箱投 `stored_id`，前端按钮会锚错行 | 执行层不调；worker 那轮不传 `result`，主图自己的落库不投信箱 |
| 空清单判据写成 `startswith(("#","- [ ]","（"))` | 任何写了 `- [ ] 检查X` 的清单都被判空，**永远不调模型** | 判据见 §4 P1.2 |
| 同步 DB 调用 | `database.py` 是同步 `create_engine`，async 里直接调会阻塞事件循环 | `await asyncio.to_thread(...)` |
| lifespan 重跑 | `uvicorn --reload` 会整个重跑，task 堆积 | `finally` 里 `cancel()` + `await` |
| `terminate` 不 cancel | 插件重载留野 task，消息重复发 | 见 §5.2 |
| 微信风控 | 主动推送太频繁可能被限制 | 限流 + 深夜免打扰，见 §5.3 |

---

## 7. 配置项（`.env`）

实际生效的变量（已写进 `.env`，这里是完整清单）：

```ini
# 总开关与节奏
HEARTBEAT_ENABLED=1
HEARTBEAT_INTERVAL_SEC=1800                # 醒来周期，30 分钟
HEARTBEAT_QUIET_HOURS=0-7                  # 免打扰，支持跨零点；空串 = 关闭

# 输入
HEARTBEAT_CHECKLIST_PATH=backend/heartbeat/HEARTBEAT.md
HEARTBEAT_PLAN_PATH=C:\Users\35227\Desktop\output\提醒.md

# 判断层 / 整理层（本机 LM Studio，不通就跳过，不退远端）
HEARTBEAT_LOCAL_BASE_URL=http://127.0.0.1:1234/v1
HEARTBEAT_LOCAL_MODEL=qwen3.5-9b
HEARTBEAT_LOCAL_API_KEY=lm-studio
HEARTBEAT_JUDGE_TIMEOUT_SEC=90

# 执行层
HEARTBEAT_EXEC_TIMEOUT_SEC=420
HEARTBEAT_EXEC_MAX_ROUNDS=6

# 投递
HEARTBEAT_DELIVER_INTERVAL_SEC=30
HEARTBEAT_DELIVER_TIMEOUT_SEC=120
HEARTBEAT_WECHAT_SESSION_ID=wechat

# 内部接口鉴权（留空 = 只允许本机回环）
HEARTBEAT_TOKEN=
```

**`HEARTBEAT_PLAN_PATH` 必须落在 `WRITE_OUTPUT_DIR` 里面**——那个文件的条目是 AI 自己在对话里
写进去的（`write_file` / `edit_file`），心跳只负责读。指到 AI 写不了的地方，这条链断在第一步：
AI 写得进去别处，心跳永远读到空文件。默认值就是 `WRITE_OUTPUT_DIR/提醒.md`。

---

## 8. 已定 / 未决

**已定**：

1. 深夜免打扰（23:00–08:00）→ **推迟**，不丢弃。`status` 留 `pending`，早上自然取走（§4 P3）。
2. 心跳发的话**进上下文**。方式不是"额外加一条"，而是让 worker 调主图生成——那一轮走主图的 `store_context`，天然入库（§2.3）。
3. 文案由**主图生成**，执行层只给意图（§2.4）。
4. 唯一渠道**微信**，`/events` 常驻 SSE 不做。

**未决**：

1. 限流 6 条/小时是个拍脑袋的数，等真跑起来看微信风控反应再调（§5.3）。
2. 执行层要不要也走本地模型省 token？现在定的是远端 flash，因为小模型多轮 tool calling 不稳（掉工具、参数写错、循环）。跑稳了再说。
3. `heartbeat_runs` 的保留期（要不要定期清老记录）。

---

## 9. 实现记录（2026-10-24）

### 9.1 新建文件（`backend/heartbeat/`，9 个）

| 文件 | 内容 |
| --- | --- |
| `__init__.py` | 只有 docstring。**刻意不做任何 re-export**——一旦在这里 import 子模块，`from backend.heartbeat import config` 会顺带拉起整棵树，踩循环导入（`store` 依赖 `database`，`deliver` 依赖 `main`）。 |
| `config.py` | 全部配置从环境变量读，含 `quiet_hours_range()` / `in_quiet_hours()`（跨零点已验证）。 |
| `schema.py` | `HeartbeatRun` / `HeartbeatOutbox`，继承 `backend.database.Base`。 |
| `store.py` | 全同步 DAO。`claim_next_pending()` 用 `UPDATE ... WHERE status='pending'` + 检查 affected 行数来防并发重复领取。 |
| `judge.py` | 两条路径分开：plan 截止时间由**代码**算（已逾期/24h 内直接判 action，不问模型）；清单模糊项才给本地模型。 |
| `execute.py` | `EXCLUDED_TOOLS = {"delete_file", "task"}`；`heartbeat_notify(intent)` 只入队。 |
| `deliver.py` | 出队 → 照抄 `/chat` 调一次主图 → `mark_ready`。 |
| `scheduler.py` | 显式状态机 `idle → judging → running`，模块级单例 `scheduler`。 |
| `HEARTBEAT.md` | 检查清单。**只有 `- [ ]` 开头的行算待办**。 |

### 9.2 对现有文件的改动

**`backend/workflow.py`**

- `CHANNEL_HEARTBEAT = "heartbeat"` 常量
- `_channel_block(channel)`：加 heartbeat 分支（渠道说明，明确"你主动开口、不是在回消息、不要复述任务"）
- `think_node`：`note_wechat if _get_channel(config) in (CHANNEL_WECHAT, CHANNEL_HEARTBEAT)`
- `prepare_context`：heartbeat 时把 `state["user_message"]` 包成内部提示再 append，**不让模型以为主人刚说了这句话**
- `store_context`：heartbeat 轮落库时给 user 侧加 `【心跳】` 前缀
- 新增 `get_bound_tools()`（`build_workflow` 末尾把 `tools` 存进模块级 `_BOUND_TOOLS`），供 execute 层复用同一套工具，避免两边各建一遍

**`backend/main.py`**

- lifespan：`heartbeat_scheduler.start(app.state.workflow, app.state.checkpointer)`；`yield` 包 `try/finally` 里 `await heartbeat_scheduler.stop()`
- 新增 `_require_internal()` 鉴权 + 四个路由：`GET /internal/outbox`、`POST /internal/outbox/ack`、`POST /internal/heartbeat/trigger`、`GET /internal/heartbeat/status`

**`AstrBot\AstrBot\data\plugins\fangnai_wechat\main.py`**

- `initialize()` / `terminate()` 管理轮询 task（重载插件不会堆任务）
- `on_message` 里把 `event.unified_msg_origin` 存进 `self._umo` —— 主动发送时手里没有 event，只能靠这个
- `_heartbeat_loop()` 每 `heartbeat_poll_sec` 拉一次 `/internal/outbox`，`split_reply` 切段后 `context.send_message(self._umo, …)`

### 9.3 验证结果

- 全部模块 `py_compile` 通过
- 免打扰跨零点 8 个用例通过（`0-7` / `23-8`）
- `checklist_items` 对"正常清单被判为空"的回归用例通过
- `scan_plan` 24h 边界通过（正好 24h 不命中、25h 不命中、只有日期按当天 23:59）
- 建表成功：`heartbeat_runs`、`heartbeat_outbox`（`ai_memory` 库）
- outbox 状态机端到端通过：`pending → claimed → ready → sent`，`requeue` 回 `pending`
- `import backend.main` 成功，四个 `/internal/*` 路由已注册

### 9.4 还没做

1. **本地模型在下**。LM Studio 里目前只有 `text-embedding-nomic-embed-text-v1.5`，`qwen3.5-9b` 指过去会 404。判断层和整理层现在**只连本地**，调不通就记 error 跳过，不再退回远端。
   装：`C:\Users\35227\.lmstudio\bin\lms.exe` → `lms get qwen/qwen3.5-9b@q4_k_m --gguf -y`
2. **端到端没跑过**。需要起一次服务，看 `judge → execute → deliver → 插件拉取 → 微信收到` 这条链。
3. 限流阈值、`heartbeat_runs` 保留期仍是拍脑袋的数。

### 9.5 提醒文件的闭环（谁写、谁读、谁去重）

原来的设计里 `plan.md` 是人工维护的，实际跑不起来——得有人往里写。改成 AI 自己维护：

```
用户在对话里说「周三提醒我交周报」
  → 芳乃调 edit_file 往 提醒.md 加一行（锚在最后一行）：- [ ] 交周报（截止 2026-10-28 18:00）
  → 心跳每 30 分钟读 提醒.md，到点前 24h 内 / 已逾期就判 action
  → execute 层干活 → heartbeat_notify 入队
  → deliver 调主图，用芳乃的口吻发给微信
  → 办完了她把 - [ ] 改成 - [x]
```

三处配套改动：

1. **`PERSONA_PROMPT` 加了第六节**（`backend/config.py`）：告诉芳乃这个文件存在、格式是什么、
   什么时候该写、办完要勾掉、`edit_file` 怎么按原文片段改（加行 / 勾掉）/ `write_file` 只新建的区别。
2. **路径改到 `WRITE_OUTPUT_DIR` 里**：`HEARTBEAT_PLAN_PATH` 默认值改为
   `WRITE_OUTPUT_DIR/提醒.md`。指到 AI 写不了的地方，整条链第一步就断。
3. ~~重复提醒的闸~~ —— **已删除**。这条是没讨论过就加的，而且它把一条从没送出去过的提醒
   静音了 12 小时（decision='action' 不等于真的发出去了）。现在 judge() 不做任何去重，
   命中就是命中。
