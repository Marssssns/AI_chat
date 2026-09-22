"""检索工具：暴露给 LLM 的 retrieve_memory 工具。

- 真实函数调用：@tool 定义，AI 按需自主调用（非每次必调）。
- 返回按相关度排序的文本块，并保留来源(source)与主题(topic)，
  方便朝武芳乃在回答中引用出处。
- 工具结果展示前缀从 Chroma 返回的 metadata（字典）读出 source/topic 拼接，
  与语义分块器的字典 metadata 设计一致。

框架约定（见「标准」文件）：
    工具直接以 @tool 对象交给 ChatOpenAI.bind_tools 绑定，由 langchain 负责转换
    为 OpenAI 函数 schema，不再手工拼装 {"type": "function", ...}。
"""

import logging

from langchain_core.tools import tool

from backend.config import CHROMA_TOP_K
from backend.rag.chroma_store import SOURCE_TYPE_USER_MEMORY, get_chroma_store

logger = logging.getLogger(__name__)


# 使用 LangChain 的 @tool 装饰器，将普通函数包装成一个可被 Agent 调用的工具
# 工具可以被大模型识别并通过 tool_calls 触发，此处用于检索长期记忆
@tool
def retrieve_memory(query: str) -> str:
    """
    param: query - 字符串，要检索的主题或关键词
    做什么的: 检索长期记忆库（Chroma 向量库），返回与查询最相关的记忆块列表（文本形式）
    大致流程与解释:
        1. 获取全局 Chroma 向量存储单例
        2. 调用 store.search 进行语义检索，返回按相关度排序的块列表
        3. 如果检索过程异常，记录错误并返回降级提示，不让异常中断对话
        4. 如果没有找到任何块，返回无结果提示
        5. 遍历检索到的块，格式化输出（来源、主题、相关度、内容）
    return: 字符串，包含检索结果的格式化文本，每条记忆用换行分隔
    """
    # 尝试执行检索，捕获所有异常以保证工具调用不阻断主流程
    try:
        # 获取全局 Chroma 存储单例（懒加载，首次调用会初始化）
        store = get_chroma_store()
        # 调用搜索方法：只检索用户长期记忆（source_type="user_memory"），
        # 与文件内容（tool_result）在同一个 collection 内按元数据隔离。
        # 注意：改版前写入的旧块无 source_type 元数据，会被此过滤排除（单用户开发期可接受）。
        blocks = store.search(query, k=CHROMA_TOP_K, where={"source_type": SOURCE_TYPE_USER_MEMORY})
        # store.search 返回: List[dict]，每个元素包含 page_content, source, topic, similarity 等字段
    except Exception as exc:  # 检索失败不阻断对话
        # 记录错误日志，附带上异常堆栈信息便于排查
        logger.error("检索长期记忆失败: %s", exc, exc_info=True)
        # 返回一个友好提示，表示记忆库暂不可用，避免影响对话
        return "长期记忆库暂时不可用，这次先不检索了。"

    # 如果检索结果为空列表，说明没有相关内容
    if not blocks:
        # 直接返回无结果的提示
        return "长期记忆库中没有检索到相关内容。"

    # 初始化用于存放格式化文本行的列表
    lines = []
    # 遍历每个检索到的记忆块
    for b in blocks:
        # 从元数据中提取来源字段，若不存在则为 None
        src = b.get("source")
        # 提取主题字段
        topic = b.get("topic")
        # 将当前记忆块格式化为一行字符串，包含来源、主题、相关度和正文
        # 相关度保留两位小数，如果缺失则用 0.0 兜底
        lines.append(f"【来源：{src}】【主题：{topic}】（相关度 {b.get('similarity', 0.0):.2f}）\n{b.get('page_content')}")
    # 将所有记忆块文本用双换行连接，作为最终返回的检索结果
    return "\n\n".join(lines)
