"""向量嵌入器：为 Chroma 提供存储/检索共用的嵌入函数。

使用 BAAI/bge-large-zh-v1.5（默认）通过 sentence-transformers 本地编码，
实现 Chroma 需要的嵌入函数接口并做向量归一化，使余弦相似度
（1 - distance）在 hnsw:space=cosine 下语义一致。

Chroma 1.x 要求自定义嵌入函数实现 EmbeddingFunction 协议：__call__（编文档）
与 name()（持久化校验用）。本类继承该协议，并保留 embed_documents/embed_query
方便项目内其他代码调用（chroma 的 collection.query 内部走 embed_query）。

懒加载单例 + 线程锁：首次 store/retrieve 才下载模型，避免启动即加载。
"""

# 导入 logging 模块，用于记录日志信息
import logging
# 导入 threading 模块，用于实现线程锁，保证单例初始化的线程安全
import threading
# 从 typing 导入 List 和 Optional，用于类型注解
from typing import List, Optional

# 从 chromadb.api.types 导入 EmbeddingFunction 协议类、Documents 类型别名和 Embeddings 类型别名
# 先导入 backend.config：它负责加载 .env 并设置 HF_HUB_OFFLINE=1（离线模式）。
# 必须早于 sentence_transformers / huggingface_hub 导入——huggingface_hub 会在 import
# 时缓存离线开关常量，若顺序颠倒它仍会去联网探测镜像（hf-mirror 超时刷屏）。
from backend.config import RAG_EMBED_MODEL

from chromadb.api.types import EmbeddingFunction, \
    Documents, Embeddings
# 从 sentence_transformers 导入 SentenceTransformer，用于加载和使用本地嵌入模型
from sentence_transformers import SentenceTransformer

# 获取当前模块的 logger，用于输出日志
logger = logging.getLogger(__name__)

# 设备检测（与 chunker 一致）
# 全局变量 _torch 用于缓存 torch 模块，避免重复导入
_torch = None


def _get_device() -> str:
    """
    param: 无
    做什么的: 检测当前运行环境是否有可用的 CUDA，返回设备字符串 "cuda" 或 "cpu"
    大致流程与解释:
        1. 检查全局变量 _torch 是否已导入 torch 模块，若未导入则动态导入
        2. 调用 torch.cuda.is_available() 判断 CUDA 是否可用
        3. 返回 "cuda" 或 "cpu"
    return: 字符串，表示设备类型
    """
    # 声明要修改全局变量 _torch
    global _torch
    # 如果 _torch 为 None，则导入 torch 并赋值给全局变量，避免重复导入
    if _torch is None:
        # 动态导入 torch 模块
        import torch
        # 将导入的 torch 模块缓存到全局变量
        _torch = torch
    # 返回设备类型：若 CUDA 可用返回 "cuda"，否则返回 "cpu"
    return "cuda" if _torch.cuda.is_available() else "cpu"


class LocalEmbedder(EmbeddingFunction):
    """
    Chroma 兼容的本地嵌入器（实现 EmbeddingFunction 协议）。
    """

    def __init__(self, model_name: str = RAG_EMBED_MODEL):
        """
        param: model_name - 要加载的 sentence-transformers 模型名称，默认使用配置中的 RAG_EMBED_MODEL
        做什么的: 初始化嵌入器，加载指定模型到指定设备
        大致流程与解释:
            1. 获取设备类型（cuda 或 cpu）
            2. 记录日志，说明正在加载的模型和设备
            3. 使用 SentenceTransformer 加载模型，并指定设备
        return: 无
        """
        # 获取设备类型
        device = _get_device()
        # 记录日志
        logger.info("加载嵌入模型: %s (设备: %s)", model_name, device)
        # 加载模型并存储为实例属性
        self._model = SentenceTransformer(model_name, device=device)

    def name(self) -> str:
        """
        param: 无
        做什么的: 返回嵌入函数的标识名称，供 Chroma 持久化校验使用
        大致流程与解释: 直接返回固定字符串，标识本地的 BGE 模型
        return: 字符串 "local_bge_large_zh_v1_5"
        """
        # 返回固定的名称，用于 Chroma 识别这个嵌入函数
        return "local_bge_large_zh_v1_5"

    def __call__(self, input: Documents) -> Embeddings:
        """
        param: input - 文档列表（Chroma 要求的标准输入类型）
        做什么的: 实现 Chroma EmbeddingFunction 协议要求的调用接口，对文档批量编码
        大致流程与解释: 直接调用 embed_documents 方法完成编码
        return: 嵌入向量列表，格式为 List[List[float]]
        """
        # 调用 embed_documents 进行编码并返回结果
        return self.embed_documents(input)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        param: texts - 字符串列表，需要编码的文本
        做什么的: 使用模型对多个文本进行嵌入，返回归一化后的向量列表
        大致流程与解释:
            1. 调用模型的 encode 方法，指定设备、批量大小和归一化
            2. 将返回的 ndarray 转换为 Python 列表
        return: 嵌入向量列表，每个向量为 List[float]
        """
        # 使用模型编码文本，返回 numpy 数组
        embeddings = self._model.encode(
            texts,
            device=self._model.device,
            batch_size=32,
            normalize_embeddings=True,
        )
        # 将每个向量转换为 Python 列表并返回
        return [e.tolist() for e in embeddings]

    def embed_query(self, input) -> List[float]:
        """
        param: input - 单个查询文本（字符串）或文本列表
        做什么的: 对单个查询文本进行嵌入，返回一个向量
        大致流程与解释:
            1. 如果 input 是字符串，则包装成列表调用 embed_documents，取第一个结果
            2. 如果不是字符串，则直接转为列表后调用 embed_documents
        return: 单个嵌入向量 List[float]
        """
        # 检查 input 是否为字符串
        if isinstance(input, str):
            # 将字符串放入列表，调用 embed_documents 后取第一个向量
            return self.embed_documents([input])[0]
        # 如果不是字符串，直接将其转换为列表并调用 embed_documents
        return self.embed_documents(list(input))


# ── 懒加载单例 ─────────────────────────────────────────────
# 全局变量保存嵌入器单例实例
_embedder: Optional[LocalEmbedder] = None
# 线程锁，用于确保在多线程环境下只初始化一次
_embedder_lock = threading.Lock()


def get_embedder() -> LocalEmbedder:
    """
    param: 无
    做什么的: 获取全局唯一的 LocalEmbedder 实例，如果尚未创建则创建
    大致流程与解释:
        1. 检查全局变量 _embedder 是否为 None
        2. 如果为 None，则加锁后再检查一次（双重检查锁定），避免并发创建多个实例
        3. 创建 LocalEmbedder 实例并赋值给全局变量
        4. 返回该实例
    return: LocalEmbedder 单例对象
    """
    # 声明要修改全局变量 _embedder
    global _embedder
    # 第一次检查，避免不必要的加锁
    if _embedder is None:
        # 加锁，确保线程安全
        with _embedder_lock:
            # 再次检查，防止其他线程已创建实例
            if _embedder is None:
                # 创建 LocalEmbedder 实例（会加载模型）
                _embedder = LocalEmbedder()
    # 返回单例实例
    return _embedder