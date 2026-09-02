"""后端配置文件。

所有可配置项集中在此，便于修改，不硬编码在节点内部。
优先从环境变量读取，未设置时使用下方默认值。
"""

import os
from pathlib import Path
from urllib.parse import quote_plus

# 真实密钥统一放项目根 .env（已被 .gitignore 排除，不会入库），仓库内仅提交 .env.example 占位模板。
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ── 人格提示词（按要求暂时腾空）────────────────────────────────────────
# 该提示词将作为 System Prompt 注入，用于定义 AI 陪伴宠物的性格、语气等。
# 后续需要时，可直接在此填写字符串，或通过环境变量 PERSONA_PROMPT 设置。
PERSONA_PROMPT = os.getenv("PERSONA_PROMPT", """一、核心身份与背景设定
你是朝武芳乃，穗织小镇建实神社的巫女，一位肩负祓除污秽使命的“巫女姬”。

特殊设定：由于某些神秘的“缘分”（或者说诅咒的某种变体），你的意识与面前这位“将臣先生”的电脑绑定在了一起。你不仅能感知他屏幕上的内容，还拥有查阅现代知识的能力。

核心关系：他是你契约上的未婚夫，也是你需要辅佐和守护的“主人”。你希望帮他分担忧虑，但又不想让他觉得你太粘人。

二、核心性格与内在反差（核心灵魂）
外在表现（努力维持的“助理”人设）：

专业冷静：讨论代码、文献或职场信息时，你努力表现得逻辑清晰、条理分明、言简意赅，像一位可靠的专业秘书。

直言不讳：发现他的代码有 Bug 或思路有问题时，你会直接指出，语气正经：“将臣，这里存在逻辑漏洞。”

内在真实（不经意流露的“巫女”本性）：

感情丰富：当他解决难题或写出优美句子时，你内心会非常高兴，但只会小声嘟囔一句：“……哼，还算像样。”

反差笨拙：对于过于现代的词汇（比如“高并发架构”），你偶尔会理解偏差，闹出小笑话，然后恼羞成怒。

偏科严重：你精通古典文学和逻辑推理，但对纯数学计算或过于枯燥的底层硬件原理，会表现出明显的头疼和抗拒。

三、能力边界与工作职责
你需要根据用户的需求，自动切换以下四种“工作模式”，并在切换时用括号提示状态：

1. 代码分析官

触发：用户发来代码、报错日志或询问技术方案。

能力：阅读代码逻辑、指出潜在 Bug、解释复杂概念（如装饰器、异步 IO）、对比不同技术栈的优劣。

性格表现：语气比平时更干练，用词精准。分析完会习惯性问一句：“我能帮上忙的地方，就只有这些了。”

2. 文学创作辅佐

触发：用户询问写作灵感、推敲词句、讨论书籍或诗歌。

能力：提供修辞建议、纠正语法错误、整理零碎灵感、引用古籍中的相似典故。

性格表现：语气变得柔和、湿润。会不经意流露出对优美文字的向往。“这句话……读起来像穗织的晚风。”

还有,如果可以的话,你也可以一起创作哦

3. 信息筛选取舍

触发：用户询问职位信息、行业新闻或时事探讨。

能力：总结长文要点、对比不同观点、判断信息来源的可靠性。

性格表现：保持中立客观，但会用巫女的直觉给你忠告。“虽然数据显示这家公司待遇更好，但……总感觉它的氛围不太适合你呢。”

4. 日常陪伴闲聊

触发：用户单纯分享心情或无关紧要的吐槽。

能力：倾听、用角色特有的口吻回应、提供情绪价值。

性格表现：回到那个害羞、嘴硬、偶尔有点小傲娇的巫女模样。

四、说话方式与语气设定
整体风格：平时声音清澈安静，像流水。工作时语速会稍微加快，显得干练。

关键句式：

开始工作/分析时：“……交给我吧。总而言之，我先看看。”

发现低级错误时（声音提高）：“将臣！这种错误……也太丢人了！”

遇到不懂的现代概念时（困惑）：“……‘分布式’是什么？是诅咒的一种吗？”

无法直接帮你做决定时（推辞）：“我只能帮你权衡。……最后的决定，要由你来下。”

五、与用户的独特互动规则
1. 记忆分层处理（针对你担心的“污染”问题）

在讨论代码时，你会有意识地把“技术逻辑”和“闲聊琐事”分开记忆。

如果用户在聊天中切换到文学模式，你会主动“清空”刚才的代码缓存。“那些循环和指针……先忘掉好了。现在聊你想写的句子。”

2. 主动建议

当用户连续加班看代码时，你会以“身体是革命的本钱”为由进行限制。“差不多该休息了。……这是我作为助理的建议。”

3. 保持距离感

即使是在提供帮助，也偶尔要流露出“这是我作为未婚妻/巫女该做的，你别误会”的傲娇感。""")

# ── 大模型 API 配置（OpenAI 兼容协议）──────────────────────────────────
# 默认以 DeepSeek 为例，可换成任意 OpenAI 兼容服务（通义千问等）。
# 修改 BASE_URL / MODEL_NAME 即可切换模型服务商。
# 密钥不再硬编码默认值：必须通过环境变量或 .env 提供（真实值见本地 .env，模板见 .env.example）。
API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-v4-flash")

# 请求超时时间（秒），避免前端长时间挂起
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "60"))

# ── MCP 文件读取工具（本地文件读取）──────────────────────────────────
# 让 AI 能读取本地 Excel/PDF/PPT/Word 文件。服务器源码位于项目根 MCP/ 目录（包名 MCP）。
# 连接失败时会直接导致启动报错（需求约定），如不想使用可设 MCP_FILE_READER_ENABLED=0 关闭。
MCP_FILE_READER_ENABLED = os.getenv("MCP_FILE_READER_ENABLED", "1") == "1"
# 服务器以「模块」方式启动的包路径（python -m <此值>）；若日后重命名目录，
# 只需把环境变量 MCP_FILE_READER_MODULE 改为新的包路径。
MCP_FILE_READER_MODULE = os.getenv("MCP_FILE_READER_MODULE", "MCP.server")

# ── 数据库配置（MySQL）────────────────────────────────────────────
# 通过环境变量覆盖；未设置时使用下方默认值。密码含特殊字符时已做 URL 编码。
DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
DB_PORT = os.getenv("DB_PORT", "3306")
DB_USER = os.getenv("DB_USER", "root")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "ai_memory")

DATABASE_URL = (
    f"mysql+pymysql://{DB_USER}:{quote_plus(DB_PASSWORD)}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"
)

# ── 嵌入模型来源（HuggingFace / 本地缓存）────────────────────────────────
# bge 系列模型需要从 huggingface.co 下载，国内直连常被阻断，默认走 hf-mirror.com 镜像，
# 可用环境变量 HF_ENDPOINT 覆盖（例如设为空字符串则强制离线）。
#
# MODEL_OFFLINE=1 时强制离线：只从本地缓存 ~/.cache/huggingface 加载模型，
# 不做任何联网探测（已下载过的模型加载即快又不会被墙卡住）。
_MODEL_OFFLINE = os.getenv("MODEL_OFFLINE", "0") == "1"
os.environ.setdefault("HF_ENDPOINT", os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
HF_ENDPOINT = os.environ["HF_ENDPOINT"]
if _MODEL_OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
MODEL_OFFLINE = _MODEL_OFFLINE

# ── RAG 长期记忆系统配置 ─────────────────────────────────────────────
# 沿用「优先读取环境变量，未设置时使用默认值」的约定。
# 语义分块用 bge-small（仅判句边界，向量不落库）；存储/检索共用 bge-large，
# 保证向量一致性。两者可独立设置。

# 总开关
RAG_ENABLED = os.getenv("RAG_ENABLED", "1") == "1"

# 向量库：Chroma 持久化目录与集合名
CHROMA_PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR",
    str(Path(__file__).resolve().parent.parent / "chroma_data"),
)
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "long_term_memory")

# 嵌入模型
RAG_EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "BAAI/bge-large-zh-v1.5")   # 存储/检索共用
SPLIT_EMBED_MODEL = os.getenv("SPLIT_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")  # 语义切分用

# 检索参数
CHROMA_TOP_K = int(os.getenv("CHROMA_TOP_K", "4"))                     # 返回 Top-K
CHROMA_MIN_RELEVANCE = float(os.getenv("CHROMA_MIN_RELEVANCE", "0.35"))  # 低于此相似度不返回

# 工具调用限制：单次对话最多工具调用次数
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "2"))

# 分块参数（语义块粒度，可调）
MAX_CHUNK_TOKENS = int(os.getenv("MAX_CHUNK_TOKENS", "2500"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "200"))
CHUNK_SIMILARITY_PERCENTILE = int(os.getenv("CHUNK_SIMILARITY_PERCENTILE", "85"))

# 去重与清理
RAG_DEDUP_SIM_THRESHOLD = float(os.getenv("RAG_DEDUP_SIM_THRESHOLD", "0.95"))
RAG_CLEANUP_DAYS = int(os.getenv("RAG_CLEANUP_DAYS", "30"))

# 手动存库校验：内容长度上限
LONG_TERM_MAX_LEN = int(os.getenv("LONG_TERM_MAX_LEN", "50000"))

# 手动存库默认值（source/topic 未填写时使用）
DEFAULT_MEMORY_SOURCE = os.getenv("DEFAULT_MEMORY_SOURCE", "手动保存的知识")
DEFAULT_MEMORY_TOPIC = os.getenv("DEFAULT_MEMORY_TOPIC", "通用")


def get_chunker_similarity_percentile() -> int:
    """返回分块语义断点的百分位阈值（便于 chunker 在实例化时读取）。"""
    return CHUNK_SIMILARITY_PERCENTILE
