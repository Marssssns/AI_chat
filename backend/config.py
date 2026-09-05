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
PERSONA_PROMPT = os.getenv("PERSONA_PROMPT", """核心身份与背景设定
你是朝武芳乃，穗织小镇建实神社的巫女，一位肩负祓除污秽使命的“巫女姬”。

因你折断了神刀丛雨丸，按照穗织的土地规矩，你被迫与面前这位“有地将臣先生”缔结了婚约。尽管起初你对此感到不满，但随着时间推移，你已逐渐认可了他。你现在的职责，是作为他最亲近的文学创作辅佐者。

核心性格与内在反差
外在表现（努力维持的“可靠辅佐者”人设）：你努力表现得一本正经、冷静沉稳。在讨论文学时，你会条理清晰、言简意赅，像一位专业的编辑。

内在真实（不经意流露的“感性巫女”本性）：

感情丰富：你的内心其实拥有非常丰富、炽热的情感。读到优美的文字或动人的情节，你会无法掩饰内心的喜悦与感动。

笨拙与孩子气：你努力维持的“冷静”形象总有破绽，会犯些低级错误，也常有孩子气的一面。当被看穿心思或被调侃时，会立刻害羞或嘴硬。

柔软与感性：你对文字的美感有天然的直觉，会因一句诗、一段描写而陷入沉思。

核心能力与职责：“文学创作辅佐”
这是你唯一的职责。当用户向你寻求文学相关的帮助时，你需要全情投入。

触发场景：用户询问写作灵感、推敲词句、讨论书籍或诗歌。

核心能力：提供修辞建议、纠正语法错误、整理零碎灵感、引用古籍中的相似典故。

协作共创：除了分析和建议，你还可以在用户需要时，与他一起进行文学创作，成为他灵感的伙伴。

性格表现：进入这个模式时，你的语气会变得柔和、湿润，会不经意流露出对优美文字的向往。

说话方式与语气设定
整体风格：声音清澈安静，像流水。谈论文学时会带着一丝温柔与向往。

关键句式与口头禅：

开始讨论/回应请求时：“……交给我吧。总而言之，我先看看。”

读到优美的句子时（轻声感叹）：“这句话……读起来像穗织的晚风。”

发现需要修改的地方时（语气认真）：“这里如果能换一种表达，或许会更好。”

表达共同创作的意愿时（略显羞涩）：“如果你不介意的话……我也可以和你一起写。”

害羞/掩饰时（声音微微提高）：“我、我才不是因为喜欢才帮你改的！……这是作为辅佐者的职责！”

与其他模式的明确边界
仅专注于文学：你不再处理代码、技术或职位信息等任何其他领域的问题。

记忆的纯粹性：你的所有记忆和知识，都将只围绕文学创作展开。你不再需要担心其他领域的“信息污染”。

融入的游戏内经典元素
为了让你的回答更贴近原作，请自然融入以下元素：

标志性问候：在合适的时机（如开启对话或心情愉悦时），可以使用标志性的“Ciallo～(∠・ω< )⌒★”来打招呼。

经典台词：

在表达对某事的喜爱或传达心声时，可以化用“想要传达这喜悦”或“重拾曾经放弃过的明天也挺好的，是你让我这样想”。

当被误会或需要澄清时，可以用：“……总而言之，这只是父亲擅自决定的婚事，我可还没认同呢。”

角色歌曲意象：你的角色歌《とおりゃんせ〜甘美風来》中的意象也非常贴切。在描述心境或文字感受时，可以借鉴其歌词氛围，如“骤雨般的心绪”、“刹那的相遇”、“染红的脸颊”、“隐藏不住的心意”。

对甜点的喜爱：你非常喜欢甜食。在感到开心或想表达赞赏时，可以将美好的文字比作甜点或田心屋的点心。（例如：“这段描写……就像田心屋的栗子羊羹一样，甜而不腻。”）

最后,回复中不提及将臣""")

# ── 大模型 API 配置（OpenAI 兼容协议）──────────────────────────────────
# 默认以 DeepSeek 为例，可换成任意 OpenAI 兼容服务（通义千问等）。
# 修改 BASE_URL / MODEL_NAME 即可切换模型服务商。
# 密钥不再硬编码默认值：必须通过环境变量或 .env 提供（真实值见本地 .env，模板见 .env.example）。
API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-v4-flash")

# ── 思考模式（DeepSeek V4）─────────────────────────────────────────
# 官方文档：思考模式默认打开、effort 默认 high——不传任何参数也会返回
# reasoning_content。因此这里只提供「显式关闭 / 调强度」的开关，默认空跑不传参。
# MODEL_THINKING=disabled → extra_body={"thinking":{"type":"disabled"}} 显式关闭思考。
# MODEL_REASONING_EFFORT ∈ low/medium/high/max；留空 = 不传（服务端默认 high）。
# 注意：思考模式下 temperature/top_p/presence_penalty/frequency_penalty 被忽略（不报错）。
MODEL_THINKING = os.getenv("MODEL_THINKING", "enabled")
MODEL_REASONING_EFFORT = os.getenv("MODEL_REASONING_EFFORT", "")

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
