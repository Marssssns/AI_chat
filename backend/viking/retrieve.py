"""检索：给一句问题，找出最该看的几张卡。

两条路各找各的，再合起来：
    稠密路  Chroma 余弦相似度，管「意思相近」
    稀疏路  BM25 关键词，管「字面命中」——项目名、工具名、日期这类专有词，
            语义模型经常反而抓不住
两路各取前 20，按名次融合（不看原始分：两边的分数量纲不同，硬加权只会
让分高那一路压死另一路），去重，交 bge-reranker 重排，过线取前 3。
"""

import logging
import re
import threading
from typing import Optional

# 先导入 backend.config：它负责加载 .env 并把 HF_HUB_OFFLINE=1 设进环境变量。
# 必须排在 sentence_transformers 前面——那个包一被导入就会立刻读取这些开关，
# 晚一步设就再也改不回来，模型加载时会去 huggingface.co 逐个文件探测，
# 每个文件重试五次、几十秒，整条检索链路能卡上十几分钟。
from backend.config import (
    CHROMA_PERSIST_DIR,
    VIKING_COLLECTION_NAME,
    VIKING_DENSE_K,
    VIKING_RERANK_CANDIDATES,
    VIKING_RERANK_MIN_SCORE,
    VIKING_RERANK_MODEL_DIR,
    VIKING_RERANK_TEXT_CHARS,
    VIKING_RERANK_THREADS,
    VIKING_SPARSE_K,
    VIKING_TOP_K,
)

import chromadb  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

from backend.rag.embeddings import get_embedder  # noqa: E402

logger = logging.getLogger(__name__)

# 中文分词用 jieba；英文/数字按原样保留。BM25 在中文上必须分词，
# 否则整句被当成一个词，一个都命中不了。
import jieba  # noqa: E402  （放在 config 之后，与项目其它模块一致）

# 融合常数。RRF 的经典取值，作用是压平名次差距：第 1 名和第 2 名不会因为
# 原始分差一点就拉开巨大差距，让两路都有机会进重排。
RRF_K = 60

# 只保留中日韩字符、字母、数字；标点全去掉，免得「？」「，」变成词
_TOKEN = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """把文本切成 BM25 用的词。

    param: text - 原始文本
    做什么的: jieba 分词 → 只留实词片段 → 英文转小写
    大致流程与解释:
        1. 先用正则粗切，去掉标点；中文片段交给 jieba，英文数字原样保留
        2. 英文统一小写：查询里写 `Nginx`、文件里写 `nginx`，不统一就漏
        3. 单字符丢弃：中文单字噪声太大（「的」「了」），BM25 会把它们当高频词
    return: 词列表
    """
    words: list[str] = []
    for chunk in _TOKEN.findall(text):
        if chunk.isascii():
            words.append(chunk.lower())
        else:
            words.extend(word for word in jieba.cut(chunk) if len(word) > 1)
    return words


# ── 懒加载单例 ─────────────────────────────────────────────
# 重排模型两 GB，启动就加载会让首屏慢十几秒，所以第一次检索才建
_reranker: Optional[CrossEncoder] = None
_reranker_lock = threading.Lock()

# BM25 索引与它的语料一起缓存：卡片不重建就不用重算
_bm25: Optional[BM25Okapi] = None
_bm25_docs: list[dict] = []
_bm25_lock = threading.Lock()


def get_reranker() -> CrossEncoder:
    """取重排模型单例。

    param: 无
    做什么的: 从 VIKING_RERANK_MODEL_DIR 加载 bge-reranker-v2-m3
    大致流程与解释:
        1. 双重检查加锁，与项目里其它单例一致
        2. max_length 截到 512：卡片只有一两百字，不需要更长的上下文，
           截短能显著加快重排
    return: CrossEncoder 实例
    """
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                logger.info("加载重排模型: %s", VIKING_RERANK_MODEL_DIR)
                # 限线程：torch 默认拿满所有物理核（本机 20 线程），多个会话同时
                # 检索时线程互相抢核，整体反而比限制后更慢。
                if VIKING_RERANK_THREADS > 0:
                    try:
                        import torch

                        torch.set_num_threads(VIKING_RERANK_THREADS)
                    except Exception:   # torch 不在 / 已初始化线程池时改不动，不影响检索
                        logger.warning("设置重排线程数失败，沿用 torch 默认值", exc_info=True)
                _reranker = CrossEncoder(
                    VIKING_RERANK_MODEL_DIR,
                    max_length=512,
                )
    return _reranker


def get_collection():
    """取卡片集合。

    param: 无
    做什么的: 连同一个 Chroma 目录，按集合名拿到 viking_nodes
    return: chromadb 集合对象
    """
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.get_or_create_collection(
        name=VIKING_COLLECTION_NAME,
        embedding_function=get_embedder(),
        metadata={"hnsw:space": "cosine"},
    )


def load_corpus() -> list[dict]:
    """把整个集合读进内存，供 BM25 用。

    param: 无
    做什么的: 取全部卡片的 id、正文、元数据，缓存起来
    大致流程与解释:
        1. 集合只有几百条，一次全读比每次查询都拉一遍快得多
        2. 缓存不设过期：库重建后重启服务即可，卡片不会在运行中变化
    return: [{"id","uri","kind","title","text"}]
    """
    global _bm25, _bm25_docs
    with _bm25_lock:
        if _bm25_docs:
            return _bm25_docs
        collection = get_collection()
        total = collection.count()
        if total == 0:
            logger.warning("集合 %s 是空的，先跑 store", VIKING_COLLECTION_NAME)
            return []
        raw = collection.get(include=["documents", "metadatas"])
        docs: list[dict] = []
        for doc_id, text, meta in zip(
            raw.get("ids") or [],
            raw.get("documents") or [],
            raw.get("metadatas") or [],
        ):
            meta = meta or {}
            docs.append(
                {
                    "id": doc_id,
                    "uri": meta.get("uri", ""),
                    "kind": meta.get("kind", "file"),
                    "title": meta.get("title", ""),
                    "text": text or "",
                }
            )
        _bm25_docs = docs
        _bm25 = BM25Okapi([tokenize(doc["text"]) for doc in docs])
        logger.info("BM25 语料就绪：%d 条", len(docs))
        return _bm25_docs


def invalidate_corpus() -> None:
    """丢掉内存里的 BM25 语料，下次检索重新从库里读。

    param: 无
    做什么的: 让「刚写进库的新卡片」能被立刻搜到
    大致流程与解释:
        1. load_corpus 的缓存默认不过期（理由写在它自己的注释里：卡片不会在
           运行中变化）。会话里用 viking_write 改库这件事打破了那个前提，
           所以写完之后必须显式作废一次
        2. 只清引用不清重排模型：重排模型是两 G 的权重，跟语料无关
        3. 两个变量必须一起清：只清 _bm25 而留着 _bm25_docs，sparse_search
           会拿旧语料配新索引，分数全乱
    return: 无
    """
    global _bm25, _bm25_docs
    with _bm25_lock:
        _bm25 = None
        _bm25_docs = []
    logger.info("BM25 语料已作废，下次检索重新加载")


def dense_search(query: str, k: int = VIKING_DENSE_K) -> list[dict]:
    """稠密路检索。

    param: query - 查询文本
           k - 取多少条
    做什么的: 走 Chroma 余弦检索，返回带相似度的卡片
    大致流程与解释:
        1. n_results 不能超过集合总数，否则 Chroma 直接报错
        2. 相似度 = 1 - 距离（集合是 cosine 空间）
        3. 不过相似度阈值：这一路的分数只用来排名，真正的把关交给重排
    return: [{"id","uri","kind","title","text","score"}]
    """
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []
    n = min(k, total)
    result = collection.query(query_texts=[query], n_results=n)
    ids = (result.get("ids") or [[]])[0]
    texts = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    hits: list[dict] = []
    for doc_id, text, meta, distance in zip(ids, texts, metas, distances):
        meta = meta or {}
        hits.append(
            {
                "id": doc_id,
                "uri": meta.get("uri", ""),
                "kind": meta.get("kind", "file"),
                "title": meta.get("title", ""),
                "text": text or "",
                "score": round(1.0 - distance, 4),
            }
        )
    return hits


def sparse_search(query: str, k: int = VIKING_SPARSE_K) -> list[dict]:
    """稀疏路检索。

    param: query - 查询文本
           k - 取多少条
    做什么的: 用 BM25 给每张卡打分，取前 k
    大致流程与解释:
        1. 查询也走同一套分词，保证两边词表一致
        2. 查询一个词都没切出来时直接返回空，别让 BM25 拿空列表乱跑
        3. 分数为 0 的丢掉：BM25 给 0 意味着一个词都没命中，留着只是噪声
    return: [{"id","uri","kind","title","text","score"}]
    """
    docs = load_corpus()
    if not docs or _bm25 is None:
        return []
    words = tokenize(query)
    if not words:
        return []
    scores = _bm25.get_scores(words)
    ranked = sorted(range(len(docs)), key=lambda index: scores[index], reverse=True)
    hits: list[dict] = []
    for index in ranked[:k]:
        if scores[index] <= 0:
            break
        doc = docs[index]
        hits.append(
            {
                "id": doc["id"],
                "uri": doc["uri"],
                "kind": doc["kind"],
                "title": doc["title"],
                "text": doc["text"],
                "score": round(float(scores[index]), 4),
            }
        )
    return hits


def fuse(dense: list[dict], sparse: list[dict]) -> list[dict]:
    """按名次融合两路结果。

    param: dense - 稠密路结果（已按相似度降序）
           sparse - 稀疏路结果（已按 BM25 分降序）
    做什么的: 用 RRF 打分合并，同一张卡在两路都出现就加分
    大致流程与解释:
        1. RRF 分 = Σ 1/(K + 名次)。名次从 1 起
        2. 用 id 做键：目录短卡与长卡 id 不同（kind 前缀不同），不会被误合
        3. 原始分完全不参与：稠密是余弦 0~1、BM25 是无上界，硬加会让一边压死另一边
    return: 融合后的卡片列表，按融合分降序
    """
    merged: dict[str, dict] = {}
    for hits in (dense, sparse):
        for rank, hit in enumerate(hits, start=1):
            entry = merged.setdefault(hit["id"], {**hit, "rrf": 0.0})
            entry["rrf"] += 1.0 / (RRF_K + rank)
    return sorted(merged.values(), key=lambda item: item["rrf"], reverse=True)


def dedupe(hits: list[dict]) -> list[dict]:
    """去掉指向同一位置的重复卡。

    param: hits - 融合后的列表（已按分降序）
    做什么的: 同一 URI 只留分最高的那一张
    大致流程与解释:
        1. 只按 URI 去重：同一份文件只有一张卡，但一个目录有短卡和长卡，
           它们 URI 相同——同一目录不该占两个名额
        2. 保留先出现的（分数更高）。短卡在前就留短卡，长卡在前就留长卡，
           不做「短卡优先」这类硬规则，让分数决定
        3. 目录卡和它下面的文件卡 URI 不同，不算重复，两者可以同时出现
    return: 去重后的列表
    """
    seen: set[str] = set()
    unique: list[dict] = []
    for hit in hits:
        if hit["uri"] in seen:
            continue
        seen.add(hit["uri"])
        unique.append(hit)
    return unique


def collapse(hits: list[dict]) -> list[dict]:
    """文件夹卡与它下面的文件卡同时出现时，只留排名靠前的那个。

    param: hits - 已按分数降序排好的卡片列表
    做什么的: 一个目录和它里面的文件不该各占一个名额
    大致流程与解释:
        1. 按顺序扫。遇到一张卡，先看它是不是已经被前面某张卡盖掉了：
           要么它的上层目录卡已经在前面出现，要么它自己是目录、而它下面的
           某个文件卡已经在前面出现
        2. 没被盖掉的留下，同时把自己登记成「已出现」——目录卡登记自己的
           URI，文件卡登记自己所在的所有上层目录
        3. 谁排名靠前谁赢，不做「目录优先」或「文件优先」的硬规则
        4. 只处理真正的上下级：`a/b.md` 与目录 `a` 是上下级，`ab.md` 与
           目录 `a` 不是，所以比较时补一个斜杠
    return: 折叠后的列表，顺序不变
    """
    kept: list[dict] = []
    covered_dirs: set[str] = set()
    seen_files: list[str] = []
    for hit in hits:
        uri = hit["uri"]
        if hit["kind"] == "file":
            # 文件卡：上层某个目录卡已经出现，就跳过
            if any(uri.startswith(folder + "/") for folder in covered_dirs):
                continue
            seen_files.append(uri)
            kept.append(hit)
        else:
            # 目录卡：它下面已经有文件卡出现，就跳过
            if any(path.startswith(uri + "/") for path in seen_files):
                continue
            covered_dirs.add(uri)
            kept.append(hit)
    return kept


def rerank(query: str, hits: list[dict], top_k: int = VIKING_TOP_K) -> list[dict]:
    """用交叉编码器重排，过线取前几名。

    param: query - 查询文本
           hits - 候选卡片
           top_k - 最终取几条
    做什么的: 逐对打分（查询, 卡片摘要），sigmoid 后按分排序，砍掉低分的
    大致流程与解释:
        1. 候选为空时直接返回，不加载模型
        2. CrossEncoder 输出的是 logits，sigmoid 之后才是 0~1 的相关概率
        3. 低于 VIKING_RERANK_MIN_SCORE 的丢掉：实测无关对落在 0.00002 上下、
           相关对到 0.95，中间几乎是空的，阈值放在空白区里只砍噪声
        4. 只排序，不折叠也不截断：折叠目录卡与文件卡的重叠要放在截前 top_k 之前做，
            但那是 search 那层的事，重排只管把分数排对
    return: 按重排分降序的卡片列表，带 rerank 字段
    """
    if not hits:
        return []
    # 候选上限：融合分已经把明显不相关的排在后面，只精排前 N 条即可。
    # 2026-12-09 实测 39 条砍到 16 条，Top-3 完全一致，耗时 8.15s → 3.80s。
    if VIKING_RERANK_CANDIDATES > 0:
        hits = hits[:VIKING_RERANK_CANDIDATES]
    model = get_reranker()
    # 文本截断：重排会把一批补齐到同一长度，一张两千字的卡就能拖慢整批。
    cap = VIKING_RERANK_TEXT_CHARS
    pairs = [
        (query, hit["text"][:cap] if cap > 0 else hit["text"])
        for hit in hits
    ]
    logits = model.predict(pairs, batch_size=16)
    scored: list[dict] = []
    for hit, logit in zip(hits, logits):
        probability = 1.0 / (1.0 + pow(2.718281828, -float(logit)))
        if probability < VIKING_RERANK_MIN_SCORE:
            continue
        scored.append({**hit, "rerank": round(probability, 4)})
    scored.sort(key=lambda item: item["rerank"], reverse=True)
    return scored


def _in_scope(uri: str, scope: str) -> bool:
    """判断一张卡是否落在限定的目录里。

    param: uri - 卡片指向的路径
           scope - 限定目录的相对路径，空串表示不限
    做什么的: 前缀比较，但要求「目录」后面紧跟斜杠
    大致流程与解释:
        1. 不补斜杠的话 `a/b.md` 会被 `a` 的限定误收进来——`ab.md` 也是同理，
           所以必须比到分隔符为止
        2. 目录自己的卡（uri 恰好等于 scope）也算在范围内：问「这个目录讲了什么」
           时，目录本身的导览卡正该被搜出来
    return: 命中返回 True
    """
    if not scope:
        return True
    return uri == scope or uri.startswith(f"{scope}/")


def search(
    query: str,
    top_k: int = VIKING_TOP_K,
    scope: str = "",
) -> list[dict]:
    """完整检索：两路召回 → 融合 → 去重 → 重排 → 折叠 → 取前几名。

    param: query - 用户问题
           top_k - 最终返回几条
           scope - 只在某个目录范围内找，空串表示全库
    做什么的: 串起整条链路
    大致流程与解释:
        1. 查询去空白后为空直接返回，省掉一次模型调用
        2. 两路各自检索，互不依赖，谁空了都不影响另一路
        3. 带了 scope 就先按全库召回、再按前缀筛：只召回前 20 条再筛的话，
           一个只有三份文件的小目录几乎永远筛不出东西——它挤不进全库前 20
        4. 融合后去重，再交重排。重排是唯一把关的地方
        5. 折叠必须放在截断之前：先截三个再折叠，被重复项挤掉的那个名额补不回来
    return: 卡片列表，每项含 uri/kind/title/text/rerank
    """
    text = (query or "").strip()
    if not text:
        return []
    folder = (scope or "").strip().replace("\\", "/").strip("/")
    if folder:
        # 限定范围时把召回量放到全库大小：筛完还剩多少算多少，不靠运气
        total = get_collection().count()
        corpus = len(load_corpus())
        dense = dense_search(text, k=total or 1)
        sparse = sparse_search(text, k=corpus or 1)
        dense = [hit for hit in dense if _in_scope(hit["uri"], folder)]
        sparse = [hit for hit in sparse if _in_scope(hit["uri"], folder)]
    else:
        dense = dense_search(text)
        sparse = sparse_search(text)
    fused = fuse(dense, sparse)
    unique = dedupe(fused)
    scored = rerank(text, unique, top_k=len(unique))
    return collapse(scored)[:top_k]


def main() -> None:
    """命令行入口：给一句问题，打印检索结果，用于人工抽查。"""
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    question = " ".join(sys.argv[1:]) or "维护项目为什么坚持不下去"
    for hit in search(question):
        print("=" * 70)
        print(f"{hit['rerank']:.4f}  [{hit['kind']}] {hit['uri']}")
        print(hit["text"][:200])


if __name__ == "__main__":
    main()
