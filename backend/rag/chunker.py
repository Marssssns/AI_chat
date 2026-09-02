"""语义分块器（Semantic Chunker）。

基于 BAAI/bge-small-zh-v1.5 实现中文语义感知的智能文本分块。

用法：
    from backend.rag.chunker import SemanticChunker

    chunker = SemanticChunker()
    chunks = chunker.chunk(text="你的长文本...", source="来源名称", topic="主题名称")
    docs = chunker.chunk_documents(text="你的长文本...", source="来源名称", topic="主题名称")

说明（相对原始代码的三处改造）：
    1. _add_metadata 由「字符串拼接头部」改为「返回字典格式元数据」（LangChain
       Document.metadata 本身即为字典）。
    2. chunk() 不再往正文头部拼【来源…】【主题…】，分块正文保持纯文本；新增
       chunk_documents() 返回 Document 对象列表（page_content + dict metadata）。
    3. 模型加载的 print() 改用 logging；单例 get_chunker() 加线程锁防并发重复加载；
       可调参数从 backend.config 读取。
"""

import logging
import re
from datetime import datetime
from threading import Lock
from typing import List, Optional

# 先导入 backend.config：它负责加载 .env 并设置 HF_HUB_OFFLINE=1（离线模式）。
# 必须早于 torch / sentence_transformers / huggingface_hub 导入——huggingface_hub
# 在 import 时缓存离线开关常量，顺序颠倒则仍会联网探测镜像（hf-mirror 超时刷屏）。
from backend.config import (
    CHUNK_OVERLAP_TOKENS,
    MAX_CHUNK_TOKENS,
    SPLIT_EMBED_MODEL,
    get_chunker_similarity_percentile,
)

import numpy as np
import torch
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class SemanticChunker:
    """语义分块器。

    核心原理：
        1. 将文本按句子分割
        2. 计算相邻句子的语义相似度
        3. 在相似度低于阈值的位置切分（语义断点）
        4. 施加最大块大小限制 + 块重叠，避免上下文溢出和边界截断
    """

    def __init__(
        self,
        model_name: str = SPLIT_EMBED_MODEL,
        max_chunk_tokens: int = MAX_CHUNK_TOKENS,
        chunk_overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
        similarity_percentile: int = None,
        device: Optional[str] = None,
    ):
        """初始化分块器。

        Args:
            model_name: 嵌入模型名称，默认 BAAI/bge-small-zh-v1.5（免费、中文优化）
            max_chunk_tokens: 单块最大 token 数（估算），默认 2500
            chunk_overlap_tokens: 块间重叠 token 数，默认 200（10% 重叠）
            similarity_percentile: 语义断点百分位阈值，默认 85
            device: 运行设备，None 则自动检测（cuda/cpu）
        """
        if similarity_percentile is None:
            similarity_percentile = get_chunker_similarity_percentile()

        self.max_chunk_tokens = max_chunk_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.similarity_percentile = similarity_percentile

        # 自动检测设备
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # 加载嵌入模型（首次运行会自动下载对应模型）
        logger.info("加载嵌入模型: %s (设备: %s)", model_name, self.device)
        self.embed_model = SentenceTransformer(model_name, device=self.device)

    def _count_tokens(self, text: str) -> int:
        """估算文本 token 数（中英混合）。"""
        # 中文字符占比高，系数 1.3
        return int(len(text) * 1.3)

    def _split_sentences(self, text: str) -> List[str]:
        """分割中文句子。"""
        # 在中文/英文句号、问号、感叹号后分割
        sentences = re.split(r"(?<=[。！？.!?])", text)
        # 过滤空行
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences

    def _compute_similarities(self, sentences: List[str]) -> List[float]:
        """计算相邻句子的余弦相似度。"""
        if len(sentences) <= 1:
            return []

        embeddings = self.embed_model.encode(
            sentences,
            device=self.device,
            batch_size=32,
            normalize_embeddings=True,
        )

        similarities = []
        for i in range(len(embeddings) - 1):
            sim = cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0]
            similarities.append(sim)

        return similarities

    def _find_break_indices(self, similarities: List[float]) -> List[int]:
        """找出语义断点索引。"""
        if not similarities:
            return []
        threshold = np.percentile(similarities, self.similarity_percentile)
        return [i for i, sim in enumerate(similarities) if sim < threshold]

    def _split_by_breaks(self, sentences: List[str], break_indices: List[int]) -> List[str]:
        """按断点分块，带大小限制和重叠。"""
        chunks = []
        current_sentences = []
        current_tokens = 0

        for i, sentence in enumerate(sentences):
            sent_tokens = self._count_tokens(sentence)

            # 如果当前块会超限，先保存
            if current_tokens + sent_tokens > self.max_chunk_tokens and current_sentences:
                chunks.append(" ".join(current_sentences))

                # 计算重叠部分
                overlap_sentences = []
                overlap_tokens = 0
                for s in reversed(current_sentences):
                    s_tokens = self._count_tokens(s)
                    if overlap_tokens + s_tokens <= self.chunk_overlap_tokens:
                        overlap_sentences.insert(0, s)
                        overlap_tokens += s_tokens
                    else:
                        break

                current_sentences = overlap_sentences
                current_tokens = overlap_tokens

            current_sentences.append(sentence)
            current_tokens += sent_tokens

            # 遇到断点则保存
            if i in break_indices and current_sentences:
                chunks.append(" ".join(current_sentences))
                current_sentences = []
                current_tokens = 0

        if current_sentences:
            chunks.append(" ".join(current_sentences))

        return chunks

    # ── 改造 1：元数据用字典而非字符串拼接 ────────────────────────────
    def _add_metadata(self, source: str, topic: str) -> dict:
        """返回字典格式元数据（LangChain Document.metadata 即为字典）。"""
        return {
            "source": source,
            "topic": topic,
            "created_at": datetime.now().isoformat(),
        }

    def chunk(
        self,
        text: str,
        source: str = "未知来源",
        topic: str = "未分类",
    ) -> List[str]:
        """对文本进行语义分块，返回纯正文块列表（不含元数据头）。

        Args:
            text: 输入文本
            source: 数据来源（元数据用）
            topic: 主题名称（元数据用）

        Returns:
            分块后的纯正文文本列表
        """
        if not text or not text.strip():
            return []

        sentences = self._split_sentences(text)

        if len(sentences) <= 1:
            return [text]

        similarities = self._compute_similarities(sentences)
        break_indices = self._find_break_indices(similarities)
        return self._split_by_breaks(sentences, break_indices)

    # ── 改造 2：新增返回 Document 列表的方法 ───────────────────────────
    def chunk_documents(
        self,
        text: str,
        source: str = "未知来源",
        topic: str = "未分类",
    ) -> List[Document]:
        """分块并包装为 Document 对象列表（page_content + 字典 metadata）。

        每块的 metadata = {source, topic, created_at, chunk_index, chunk_total}。

        Args:
            text: 输入文本
            source: 来源内容摘要
            topic: 对话场景标签

        Returns:
            LangChain Document 列表，供 Chroma 入库。
        """
        chunks = self.chunk(text, source, topic)
        base = self._add_metadata(source, topic)
        return [
            Document(
                page_content=chunk,
                metadata={**base, "chunk_index": i, "chunk_total": len(chunks)},
            )
            for i, chunk in enumerate(chunks)
        ]

    def chunk_batch(
        self,
        texts: List[str],
        sources: Optional[List[str]] = None,
        topics: Optional[List[str]] = None,
    ) -> List[List[str]]:
        """批量分块。"""
        if sources is None:
            sources = ["未知来源"] * len(texts)
        if topics is None:
            topics = ["未分类"] * len(texts)

        results = []
        for text, source, topic in zip(texts, sources, topics):
            results.append(self.chunk(text, source, topic))
        return results


# ==================== 快捷使用 ====================

# 全局单例（懒加载）
_chunker: Optional[SemanticChunker] = None
_chunker_lock = Lock()


def get_chunker() -> SemanticChunker:
    """获取全局分块器单例（避免重复加载模型）。"""
    global _chunker
    if _chunker is None:
        with _chunker_lock:
            if _chunker is None:
                _chunker = SemanticChunker()
    return _chunker


def semantic_chunk(text: str, source: str = "未知来源", topic: str = "未分类") -> List[str]:
    """快捷函数：对单段文本进行语义分块。"""
    return get_chunker().chunk(text, source, topic)


# ==================== 测试入口 ====================
if __name__ == "__main__":
    test_text = """今天写了一个 FastAPI 后端，遇到了一个异步数据库连接的问题。
    问题表现为：在高并发场景下，连接池会耗尽，导致请求超时。
    解决方案是使用 asyncpg 替代 psycopg2，并设置合理的连接池大小。
    此外，还需要配置连接超时和重试机制。
    具体来说，我设置了最小连接数为 10，最大为 50。
    经过压测，QPS 从 200 提升到了 800。
    但还有一个遗留问题：在数据库重启时，连接不会自动重连。
    需要添加一个健康检查，定期探测连接有效性。
    这个可以用 FastAPI 的 startup 事件来做。
    另外，我还想加一个 Redis 缓存层来减少数据库压力。
    缓存策略是：读多写少的场景采用 Cache-Aside 模式。
    缓存过期时间设为 5 分钟，避免数据不一致。
    目前这个方案已经上线运行了一周，表现稳定。
    总的来说，这次重构解决了性能瓶颈，代码也更加清晰了。
    """

    print("=" * 70)
    print("语义分块器测试")
    print("=" * 70)

    chunks = semantic_chunk(test_text, source="技术笔记", topic="FastAPI优化")

    print(f"原始文本长度: {len(test_text)} 字符")
    print(f"生成 {len(chunks)} 个块\n")

    for i, chunk in enumerate(chunks):
        print(f"--- 块 {i+1} (约 {len(chunk)} 字符) ---")
        print(chunk[:200] + "..." if len(chunk) > 200 else chunk)
        print()

    print("=" * 70)