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
    4. 分句只认中文终止符与成句的 ASCII ! ?（ASCII 句点不切）；断点收块要求当前块
       已攒够 min_chunk_tokens，否则继续攒——这是碎片块的直接来源。
    5. 每块附带原文行号 line_start / line_end（1 基），供检索结果归因。
"""

import logging
import re
from datetime import datetime
from threading import Lock
from typing import Dict, List, Optional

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

# 断点收块的最小块长（估 token）：当前块攒够这么多才允许在语义断点收块。
# 低于它的断点一律忽略，继续往后攒——碎片的直接来源就是「一命中断点就收」。
MIN_CHUNK_TOKENS = 100

# 分句：中文终止符照切；ASCII 的 ! ? 只在后面紧跟空白/结尾/非字母数字时才算句末。
# ASCII 句点**一律不切**：全库以 ASCII 句点结尾的片段里 52% 是列表序号（`2.`）、
# 35% 是文件名/扩展名（`skill.` `md`）、12% 是小数（`1.5`），真英文句只有 1 处。
_SENTENCE_SPLIT = re.compile(
    r"(?<=[。！？])|(?<=[!?])(?=\s|$|[^a-zA-Z0-9])"
)

# 「这句里有没有文字」的判据：\w 在 Unicode 模式下覆盖中文字、字母与数字，
# 而 `！` `？` `，` 这类标点都不算——用来识别只剩标点的碎片句。
_WORD_RE = re.compile(r"\w")


class SemanticChunker:
    """语义分块器。

    核心原理：
        1. 将文本按句子分割
        2. 计算相邻句子的语义相似度
        3. 在相似度最低的若干百分位处切分（语义断点）
        4. 施加最大块大小限制 + 块重叠，避免上下文溢出和边界截断
    """

    def __init__(
        self,
        model_name: str = SPLIT_EMBED_MODEL,
        max_chunk_tokens: int = MAX_CHUNK_TOKENS,
        chunk_overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
        similarity_percentile: int = None,
        device: Optional[str] = None,
        min_chunk_tokens: int = MIN_CHUNK_TOKENS,
    ):
        """初始化分块器。

        Args:
            model_name: 嵌入模型名称，默认 BAAI/bge-small-zh-v1.5（免费、中文优化）
            max_chunk_tokens: 单块最大 token 数（估算），默认 2500
            chunk_overlap_tokens: 块间重叠 token 数，默认 200（10% 重叠）
            similarity_percentile: 语义断点百分位阈值，默认 85。
                含义是“保留相似度最高的 85% 边界”，只在最低的 15% 处切分。
            device: 运行设备，None 则自动检测（cuda/cpu）
            min_chunk_tokens: 断点收块的最小块长，默认 100。未攒够时忽略断点继续攒。
        """
        if similarity_percentile is None:
            similarity_percentile = get_chunker_similarity_percentile()

        self.max_chunk_tokens = max_chunk_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.similarity_percentile = similarity_percentile
        self.min_chunk_tokens = min_chunk_tokens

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

    def _split_sentences(self, text: str) -> List[tuple]:
        """按句末标点切句，返回 [(句子, 起始偏移, 结束偏移), …]。

        偏移是句子在原文中的字符区间（去掉了首尾空白，落在句子的第一个/最后一个
        有效字符上）。re.split 各片拼接后与原文逐字节相等，所以偏移就是长度累加，
        不需要 find——重叠句也因此天然取到它在原文里的首次出现位置。
        """
        sentences = []
        pos = 0
        for piece in _SENTENCE_SPLIT.split(text):
            raw_start, raw_end = pos, pos + len(piece)
            pos = raw_end
            body = piece.strip()
            if not body:
                continue
            # 去掉首尾空白后重新算区间，避免 line_start 指到前一句末尾的空行上。
            lead = len(piece) - len(piece.lstrip())
            start = raw_start + lead
            end = start + len(body)
            # 连着两个终止符（`！！` / `？！`）会让第二片只剩一个标点。它不含任何文字，
            # 单独成句既污染相邻句相似度，又会被当成一个「重复句」。并回上一句。
            if not _WORD_RE.search(body):
                if sentences:
                    prev_body, prev_start, _ = sentences[-1]
                    sentences[-1] = (prev_body + body, prev_start, end)
                continue
            sentences.append((body, start, end))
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
        # similarity_percentile=85 表示“保留相似度最高的 85% 边界”，
        # 只在最低的 15% 处切；因此阈值取 (100 - 85) 分位。
        threshold = np.percentile(similarities, 100 - self.similarity_percentile)
        return [i for i, sim in enumerate(similarities) if sim < threshold]

    def _pack_groups(self, sent_tokens: List[int], break_indices: List[int]) -> List[List[int]]:
        """把句子下标打包成块下标组，带最小块长、超限硬切与重叠。

        - 断点只在当前块已攒够 min_chunk_tokens 时才生效（否则碎片满天飞）；
        - 单块超 max_chunk_tokens 时无条件硬切，尾部按 overlap 预算带到下一块；
        - 断点收块是清空、不带重叠，所以只有硬切边界会产生重复句；
        - 末块不足 min_chunk_tokens 时并入前一块（前提是合并后不超上限）。
        """
        breaks = set(break_indices)
        groups: List[List[int]] = []
        current: List[int] = []
        current_tokens = 0

        for i, tok in enumerate(sent_tokens):
            # 超限：先收块，再按 overlap 预算把尾部句子带到下一块
            if current_tokens + tok > self.max_chunk_tokens and current:
                groups.append(current)

                overlap: List[int] = []
                overlap_tokens = 0
                for j in reversed(current):
                    if overlap_tokens + sent_tokens[j] <= self.chunk_overlap_tokens:
                        overlap.insert(0, j)
                        overlap_tokens += sent_tokens[j]
                    else:
                        break

                current = overlap
                current_tokens = overlap_tokens

            current.append(i)
            current_tokens += tok

            # 命中语义断点且已够长则收块（断点收块不带重叠）
            if i in breaks and current_tokens >= self.min_chunk_tokens:
                groups.append(current)
                current = []
                current_tokens = 0

        if current:
            if groups and current_tokens < self.min_chunk_tokens:
                # 末块过小 → 并入前一块。但要先扣掉「硬切时已带过去的重叠句」：
                # current 若是硬切后只剩重叠尾巴，整块并回去会让那些句子在同一块里出现两次。
                prev = groups[-1]
                prev_set = set(prev)
                extra = [j for j in current if j not in prev_set]
                if not extra:
                    # 整块都是已带过的重叠句：并回去等于重复，直接丢（内容不丢，在 prev 里）。
                    return groups
                if (
                    sum(sent_tokens[j] for j in prev) + sum(sent_tokens[j] for j in extra)
                    <= self.max_chunk_tokens
                ):
                    groups[-1] = prev + extra
                else:
                    # 合起来超上限：去掉重叠句，只把新句子单独成块（宁可有个小块，也不能丢正文）。
                    groups.append(extra)
                return groups
            groups.append(current)

        return groups

    # ── 改造 1：元数据用字典而非字符串拼接 ────────────────────────────
    def _add_metadata(self, source: str, topic: str) -> dict:
        """返回字典格式元数据（LangChain Document.metadata 即为字典）。"""
        return {
            "source": source,
            "topic": topic,
            "created_at": datetime.now().isoformat(),
        }

    def chunk_with_spans(self, text: str) -> List[Dict]:
        """分块并附带原文行号，返回 [{"text", "line_start", "line_end"}, …]。

        line_start / line_end 为 1 基行号，取自该块首句/末句在原文的字符偏移。
        重叠句在原文位置唯一，所以上下块的区间可能交叠（这是重叠的语义，不是 bug）。
        """
        if not text or not text.strip():
            return []

        sentences = self._split_sentences(text)

        if len(sentences) <= 1:
            return [
                {
                    "text": text,
                    "line_start": 1,
                    "line_end": max(1, text.count("\n") + 1),
                }
            ]

        bodies = [s[0] for s in sentences]
        similarities = self._compute_similarities(bodies)
        break_indices = self._find_break_indices(similarities)
        sent_tokens = [self._count_tokens(s) for s in bodies]
        groups = self._pack_groups(sent_tokens, break_indices)

        chunks = []
        for group in groups:
            body = " ".join(bodies[i] for i in group)
            start_off = sentences[group[0]][1]
            end_off = sentences[group[-1]][2]
            # 行号取首句第一个字符 / 末句最后一个字符所在行（end_off 是开区间）。
            chunks.append(
                {
                    "text": body,
                    "line_start": text.count("\n", 0, start_off) + 1,
                    "line_end": text.count("\n", 0, end_off - 1) + 1,
                }
            )
        return chunks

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
        return [c["text"] for c in self.chunk_with_spans(text)]

    # ── 改造 2：新增返回 Document 列表的方法 ───────────────────────────
    def chunk_documents(
        self,
        text: str,
        source: str = "未知来源",
        topic: str = "未分类",
    ) -> List[Document]:
        """分块并包装为 Document 对象列表（page_content + 字典 metadata）。

        每块的 metadata = {source, topic, created_at, chunk_index, chunk_total,
        line_start, line_end}。

        Args:
            text: 输入文本
            source: 来源内容摘要
            topic: 对话场景标签

        Returns:
            LangChain Document 列表，供 Chroma 入库。
        """
        chunks = self.chunk_with_spans(text)
        base = self._add_metadata(source, topic)
        return [
            Document(
                page_content=c["text"],
                metadata={
                    **base,
                    "chunk_index": i,
                    "chunk_total": len(chunks),
                    "line_start": c["line_start"],
                    "line_end": c["line_end"],
                },
            )
            for i, c in enumerate(chunks)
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