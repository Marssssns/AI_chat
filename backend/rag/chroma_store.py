# Chroma 向量库访问层：持久化集合的增 / 查 / 删。
# 使用 PersistentClient 落盘到 CHROMA_PERSIST_DIR（Windows 下通过 pathlib 处理路径）。
# 集合使用 hnsw:space=cosine + 归一化向量，因此 similarity = 1 - distance 即为余弦相似度。
# 懒加载单例 + 写锁：uvicorn 线程池可能并发访问（chat 检索 / store 入库），写操作加锁。
# 存储与检索必须共用同一嵌入模型（RAG_EMBED_MODEL），否则向量不可比；
# 切换模型会导致旧向量失效，需清空 CHROMA_PERSIST_DIR。

# 导入 logging 模块，用于记录日志
import logging
# 导入 threading 模块，提供线程锁等并发控制工具
import threading
# 从 typing 导入 List 和 Optional 类型，用于类型注解
from typing import List, Optional
# 从 uuid 导入 uuid4 函数，用于生成唯一 ID
from uuid import uuid4

# 导入 chromadb 库，提供向量数据库功能
import chromadb

# 从项目配置中导入 Chroma 相关常量
from backend.config import (
    CHROMA_COLLECTION_NAME,       # 集合名称
    CHROMA_MIN_RELEVANCE,         # 最低相似度阈值
    CHROMA_PERSIST_DIR,           # 持久化目录路径
    CHROMA_TOP_K,                 # 默认返回结果数量
)
# 导入获取嵌入器单例的函数
from backend.rag.embeddings import get_embedder

# 创建当前模块的日志记录器
logger = logging.getLogger(__name__)


# 同一集合内按数据类别隔离用的 source_type 元数据标记。
# 检索工具用 where 过滤到自己的类别，避免文件内容污染长期记忆、反之亦然。
SOURCE_TYPE_USER_MEMORY = "user_memory"  # 长期记忆（/store-memory 写入、retrieve_memory 检索）
SOURCE_TYPE_TOOL_RESULT = "tool_result"  # 文件读取结果（read_file 索引、search_file_content 检索）


# 定义 ChromaStore 类，封装 Chroma 持久化集合操作
class ChromaStore:
    """Chroma 持久化集合封装。"""

    def __init__(self, persist_dir: str, collection_name: str, embedding_function=None):
        """
        param: persist_dir - Chroma 持久化数据保存的目录路径
        param: collection_name - 集合名称
        param: embedding_function - 自定义嵌入函数，默认使用全局嵌入器
        做什么的: 初始化 Chroma 客户端，创建或获取集合，并设置线程锁
        大致流程与解释:
            1. 确保 persist_dir 目录存在（Windows 下需要显式创建）
            2. 创建 PersistentClient 实例，连接持久化存储
            3. 使用 get_or_create_collection 获取或创建指定名称的集合，
               并设置余弦相似度空间和嵌入函数
            4. 创建线程锁，用于后续写操作互斥
        return: 无
        """
        # 导入 os 和 pathlib 的 Path，用于处理目录创建（局部导入避免污染全局）
        import os
        from pathlib import Path

        # 创建持久化目录，parents=True 保证多级目录，exist_ok=True 避免已存在时报错
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        # 创建 Chroma 持久化客户端，数据保存在指定目录
        self._client = chromadb.PersistentClient(path=persist_dir)
        # 获取或创建集合(集合就是关系数据库里面的表)，指定嵌入函数（若未提供则使用全局单例）和余弦距离元数据
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_function or get_embedder(),
            metadata={"hnsw:space": "cosine"},
        )
        # 创建线程锁，保护写操作（add/delete）避免并发冲突
        self._lock = threading.Lock()

    # ── 写入 ─────────────────────────────────────────────
    def add_documents(self, docs: List) -> List[str]:
        """
        param: docs - Document 对象列表，每个对象包含 page_content 和 metadata
        做什么的: 将一批文档写入 Chroma 集合，返回对应的 Chroma ID 列表
        大致流程与解释:
            1. 如果文档列表为空，直接返回空列表
            2. 为每个文档生成一个唯一的十六进制 ID
            3. 提取每个文档的文本内容和元数据
            4. 在线程锁保护下调用集合的 add 方法写入
            5. 返回生成的 ID 列表，供后续删除或更新使用
        return: List[str] - 写入的文档对应的 ID 列表
        """
        # 空列表直接返回，避免不必要的操作
        if not docs:
            return []

        # 为每个文档生成 UUID 十六进制字符串作为 ID
        ids = [uuid4().hex for _ in docs]
        # 提取所有文档的 page_content 文本
        documents = [d.page_content for d in docs]
        # 提取元数据，如果为 None 则替换为空字典
        metadatas = [d.metadata or {} for d in docs]

        # 加锁确保写操作线程安全
        with self._lock:
            # 调用集合的 add 方法批量写入,_collection就是要修改的表
            self._collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
        # 返回 ID 列表
        return ids

    # ── 查询 ─────────────────────────────────────────────
    def search(self, query: str, k: int = CHROMA_TOP_K, where: Optional[dict] = None) -> List[dict]:
        """
        param: query - 查询文本
        param: k - 最大返回结果数量，默认使用配置的 CHROMA_TOP_K
        param: where - 可选元数据过滤条件（Chroma where 语法，如
              {"source_type": "user_memory"}），用于集合内按类别隔离
        做什么的: 在集合中执行语义检索，返回按相似度降序排列的块列表
        大致流程与解释:
            1. 计算实际查询数量 n = min(k, 集合中向量总数)
            2. 如果 n <= 0，说明集合为空，直接返回空列表
            3. 调用集合的 query 方法，传入查询文本、n_results 与 where
            4. 从结果中提取 documents、metadatas、distances 三个列表
            5. 遍历每个结果，计算相似度 (1 - distance)，过滤掉低于阈值的项
            6. 将每个结果打包成字典，包含内容、来源、主题、块索引、相似度，
               并顺带带出 file_path/file_name（文件块用；记忆块为空 → 调用方忽略）
        return: List[dict] - 检索到的文档块列表，每个元素为字典
        """
        # 确定实际查询数量，不能超过集合中的向量总数
        n = min(k, self.count())
        # 如果没有可用向量，直接返回空列表
        if n <= 0:
            return []

        # 调用 Chroma 集合的 query 方法进行语义检索，传入查询文本、结果数量与 where 过滤
        result = self._collection.query(query_texts=[query], n_results=n, where=where)
        # self._collection.query 返回: 字典，包含 'ids','documents','metadatas','distances' 等键，每个键对应的值是一个二维列表（每个查询对应一个子列表）

        # 从结果字典中安全地取出 'documents' 字段，若该字段不存在或为 None，则使用 [[]] 作为默认值，然后取第一个子列表（因为只传入了一个 query，所以结果只有一组）
        documents = (result.get("documents") or [[]])[0]
        # documents 现在是一个列表，包含检索到的文档文本内容

        # 同样安全地取出 'metadatas' 字段，并取得第一个查询对应的元数据列表
        metadatas = (result.get("metadatas") or [[]])[0]
        # metadatas 是一个列表，每个元素是对应文档的元数据字典

        # 同样安全地取出 'distances' 字段，并取得第一个查询对应的距离列表
        distances = (result.get("distances") or [[]])[0]
        # distances 是一个列表，每个元素是查询与对应文档之间的距离（在余弦空间中，距离 = 1 - 余弦相似度）

        # 初始化结果列表
        blocks = []
        # 同时遍历文档、元数据和距离
        for doc, meta, dist in zip(documents, metadatas, distances):
            # 余弦相似度 = 1 - 距离（因为使用余弦空间，距离为 1 - cosine）
            similarity = 1.0 - dist
            # 如果相似度低于最小阈值，跳过该结果
            if similarity < CHROMA_MIN_RELEVANCE:
                continue
            # 确保 meta 为字典
            meta = meta or {}
            # 将结果添加到列表中
            blocks.append(
                {
                    "page_content": doc,
                    "source": meta.get("source", "未知来源"),
                    "topic": meta.get("topic", "未分类"),
                    "chunk_index": meta.get("chunk_index", ""),
                    "similarity": round(similarity, 4),
                    "file_path": meta.get("file_path"),
                    "file_name": meta.get("file_name"),
                }
            )
        # 返回过滤后的结果列表
        return blocks

    def similar_relevance(self, text: str) -> float:
        """
        param: text - 要查询相似度的文本
        做什么的: 查询文本与库内最相似块的余弦相似度，用于去重判断
        大致流程与解释:
            1. 检查集合中是否有数据，若无则返回 0.0
            2. 调用集合的 query 方法，只取一个结果（n_results=1）
            3. 提取距离值，若不存在则返回 0.0
            4. 计算并返回相似度，四舍五入到小数点后 4 位
        return: float - 余弦相似度值，范围 [0, 1]
        """
        # 如果集合为空，返回 0.0
        if self.count() <= 0:
            return 0.0
        # 查询最相似的一个块
        result = self._collection.query(query_texts=[text], n_results=1)
        # self._collection.query 返回: dict，包含 distances 等
        # 提取距离列表，若不存在则用空列表
        distances = (result.get("distances") or [[]])[0]
        # 如果距离列表为空，返回 0.0
        if not distances:
            return 0.0
        # 返回相似度（1 - 距离），并四舍五入
        return round(1.0 - distances[0], 4)

    # ── 删除 / 统计 ─────────────────────────────────────────
    def delete_by_ids(self, ids: List[str]) -> None:
        """
        param: ids - 要删除的 Chroma 文档 ID 列表
        做什么的: 按 ID 物理删除向量，如果 ID 列表为空则直接返回
        大致流程与解释:
            1. 如果 ids 为空列表，直接返回
            2. 加锁后调用集合的 delete 方法删除指定 ID 的向量
        return: 无
        """
        # 空列表无需操作
        if not ids:
            return
        # 加锁执行删除操作
        with self._lock:
            # 调用集合的 delete 方法，按 ID 删除
            self._collection.delete(ids=ids)

    def delete_by_where(self, where: dict) -> None:
        """
        param: where - Chroma 元数据过滤条件（如 {"file_path": "/abs/path.docx"}）
        做什么的: 按元数据 where 条件物理删除一批向量（文件变更重索引/清理用）
        大致流程与解释:
            1. 空 where 直接返回，避免误删全库
            2. 加锁后调用集合的 delete(where=where) 删除匹配的向量
        return: 无
        """
        # 空过滤条件会删除所有向量，属危险操作，直接拒绝
        if not where:
            return
        # 加锁执行删除操作
        with self._lock:
            # 调用集合的 delete 方法，按元数据条件删除
            self._collection.delete(where=where)

    def count(self) -> int:
        """
        param: 无
        做什么的: 返回当前集合中的向量总数
        大致流程与解释: 直接调用集合的 count 方法获取数量
        return: int - 向量数量
        """
        # 返回集合中的文档数量
        return self._collection.count()


# ── 懒加载单例 ─────────────────────────────────────────────
# 全局变量保存 ChromaStore 单例实例
_store: Optional[ChromaStore] = None
# 线程锁，用于单例初始化的线程安全
_store_lock = threading.Lock()


def get_chroma_store() -> ChromaStore:
    """
    param: 无
    做什么的: 获取全局唯一的 ChromaStore 实例（首次调用时创建集合 / 下载嵌入模型）
    大致流程与解释:
        1. 检查全局变量 _store 是否为 None
        2. 如果为 None，加锁后再检查一次（双重检查锁定），避免多线程同时创建多个实例
        3. 创建 ChromaStore 实例，使用配置中的持久化目录和集合名称
        4. 记录日志，输出就绪信息
        5. 返回实例
    return: ChromaStore - 全局单例对象
    """
    # 声明要修改全局变量 _store
    global _store
    # 第一次检查，避免不必要的加锁
    if _store is None:
        # 加锁，保证线程安全
        with _store_lock:
            # 再次检查，防止其他线程已经创建了实例
            if _store is None:
                # 创建 ChromaStore 实例
                _store = ChromaStore(
                    persist_dir=CHROMA_PERSIST_DIR,
                    collection_name=CHROMA_COLLECTION_NAME,
                )
                # 记录就绪日志
                logger.info(
                    "Chroma 就绪: 目录=%s 集合=%s 现有向量=%s",
                    CHROMA_PERSIST_DIR,
                    CHROMA_COLLECTION_NAME,
                    _store.count(),
                )
    # 返回单例实例
    return _store