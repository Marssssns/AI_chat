# AI 陪伴宠物对话系统

基于 **LangGraph** 的 AI 陪伴宠物对话系统，实现用户与 AI 之间的实时对话。前端为纯 HTML/CSS/JS 的简洁对话框（暖黄色系，参考 DeepSeek 对话框布局），后端为 **FastAPI + LangGraph** 工作流。

> 说明：仅前端视觉风格参考 DeepSeek 官网，后端采用 LangGraph 独立实现，与 DeepSeek 官方无关。

这是 **AI 陪伴宠物「朝武芳乃」** 的对话系统，后端基于 **LangGraph + FastAPI**，前端为纯 HTML/CSS/JS 单页（暖黄色系）。除短期对话记忆（MySQL `conversation_history`）外，新增 **RAG 长期记忆系统**：通过语义分块 + Chroma 向量库存储「值得长期记住的知识」，AI 在对话中通过真实函数调用自主检索并引用来源。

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

## 工作流说明

LangGraph 工作流包含 3 个节点：**接收用户输入 → 调用大模型 → 存储上下文**。

1. **接收用户输入** —— 组装完整消息列表：`[system 人格提示词] + [短期历史（最近 20 轮，取自 MySQL conversation_history）] + [当前 user 消息]`；
2. **调用大模型（带工具调用循环）** —— 按 langchain 标准调用（`ChatOpenAI.bind_tools([retrieve_memory])` 后 `llm_with_tools.invoke(messages)`，工具执行是独立的图节点 `execute_tools`）；
   - AI 自行判断是否需要检索长期记忆（非每次必调，单轮最多 `MAX_TOOL_ROUNDS`=2 次工具调用）；
   - 模型返回 `tool_calls` 时：`execute_tools` 节点执行 `retrieve_memory`（去 Chroma 语义检索 Top-K），把结果以 `ToolMessage` 紧跟用户问题注入，保留【来源】【主题】标注，再带回去继续请求；
   - 超过工具轮上限后改用未绑定工具的 `llm` 强制直接作答；
3. **存储上下文** —— 将本轮对话写入 MySQL。

长期记忆中「对话原文」存于 `conversation_history`，值得长期保留的知识经语义分块后存于 Chroma（`chroma_data/`），原文溯源与软删除由 `long_term_memory` 表管理。检索到的记忆允许芳乃在回答中引用出处。
