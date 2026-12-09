# 混合检索（稠密向量 + BM25 稀疏）—— 评测专用，不接生产。
# 三个部件：
#   1. tokenize          中文分词（jieba 为主，字符二元组兜底）
#   2. BM25Index         倒排索引 + BM25 打分（纯 Python，无第三方依赖）
#   3. rrf_fuse          倒数排名融合（Reciprocal Rank Fusion），按名次合并两路结果
# 设计前提：本地 Chroma（PersistentClient）不支持原生混合检索
#   （Collection.search 会抛 NotImplementedError），所以 BM25 索引自己维护一份内存副本。
# 检索只按名次截断，不按分数阈值 —— 余弦相似度和 BM25 分数量纲不同，合并后没有共同门槛。

# 导入 re，用于把一串字符切成「中文段 / 非中文段」
import re
# 导入 math，用于 BM25 的对数计算
import math
# 导入 logging，用于记录建索引的规模信息
import logging
# 导入 typing，用于类型注解
from typing import Optional

# 导入 jieba 中文分词
import jieba

# 当前模块日志记录器
logger = logging.getLogger("eval.hybrid_retrieval")


# ── 一、分词 ─────────────────────────────────────────────
# 中文连续段（CJK 统一表意文字 + 常用扩展区）
_RE_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
# 非中文连续段（字母、数字，以及编号里常见的 _ - . + #）
_RE_ASCII_RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.+#]*")

# BM25 的两个超参：k1 控制词频饱和速度，b 控制文档长度归一化强度
# 1.5 / 0.75 是 Robertson 等人在 TREC 上的经验值，也是绝大多数实现（含参考仓库）沿用的默认值
BM25_K1 = 1.5
BM25_B = 0.75


def _ascii_tokens(run: str) -> list[str]:
    """
    param: run - 一段连续的英文/数字（已由正则切出）
    做什么的: 把英文/编号片段切成检索用的词
    大致流程与解释:
        1. 整段小写作一个小写词（保住 `XR-7003`、`Contextual-Retrieval` 这种连写编号）
        2. 再按 `_ - .` 拆开，各段也单独收一个词
           —— 这样「记忆库」和「记忆-库」、`ai-agent-book` 和 `agent` 都能对上
        3. 长度 1 的丢弃（单个字母/数字区分度太低，只会制造噪声）
    return: 词列表（可能重复，重复由调用方做词频统计）
    """
    # 去掉首尾可能残留的分隔符
    base = run.strip("_-.#+")
    # 整段太短就没有检索价值
    if len(base) < 2:
        return []

    tokens = [base.lower()]
    # 按连接符拆成子片段，各子片段单独成词
    for part in re.split(r"[_\-\.+#]+", base):
        piece = part.strip()
        if len(piece) >= 2:
            tokens.append(piece.lower())
    # 去重但保持顺序：否则整段词和子片段词各记一次词频，tf 会被虚增
    return list(dict.fromkeys(tokens))


def _cjk_tokens(run: str) -> list[str]:
    """
    param: run - 一段连续的中文
    做什么的: 中文分词：jieba 切词为主，字符二元组兜底
    大致流程与解释:
        1. jieba 精确模式切词，长度 >= 2 的收为词（单字区分度低，只在兜底里出现）
        2. 二元组兜底：把整段按相邻两字滑窗，全部收进来
           —— jieba 把「记忆库」切成「记忆/库」而查询里写的是「记库」时，词对不上，
           但二元组一定能对上；这是中文检索里最稳的一道保险
        3. 二元组也覆盖 jieba 词典里没有的自造词（项目名、术语）
    代价: 索引体积约翻一倍，5728 块的规模下仍是几十 MB，毫秒级查询，可接受
    return: 词列表
    """
    tokens: list[str] = []
    # jieba 精确模式；HMM 打开，让未登录词也能被拼出来
    for word in jieba.cut(run, cut_all=False, HMM=True):
        word = word.strip()
        # 长度 >= 2 的中文词才有检索价值，单字交给下面的二元组
        if len(word) >= 2:
            tokens.append(word)

    # 二元组兜底：相邻两字滑窗
    for i in range(len(run) - 1):
        tokens.append(run[i : i + 2])
    # 去重但保持顺序：jieba 的「切块」和二元组的「切块」是同一个词，
    # 不去重会让 tf 记成 2，等于人为抬高这个词的权重
    return list(dict.fromkeys(tokens))


def tokenize(text: str) -> list[str]:
    """
    param: text - 任意文本（块正文、用户问题）
    做什么的: 把文本切成 BM25 用的词表
    大致流程与解释:
        1. 用两个正则交替扫过全文，把中文段和非中文段分开
        2. 中文段走 _cjk_tokens，非中文段走 _ascii_tokens
        3. 依出现顺序拼起来（顺序对 BM25 不重要，但保留便于调试）
    为什么要分段: 参考仓库那份 tokenizer 全是 `\\b[a-zA-Z]+\\b` 这类正则，
        而 `\\b` 在中文与中文之间不成立 —— 整段中文会被切成空。
        中文必须单独走一条路，这是移植时最容易被忽略的一处。
    return: 词列表
    """
    tokens: list[str] = []
    pos = 0
    length = len(text)
    # 逐段取「下一个中文段」和「下一个非中文段」，谁先出现就先处理谁
    while pos < length:
        cjk = _RE_CJK_RUN.search(text, pos)
        ascii_ = _RE_ASCII_RUN.search(text, pos)
        candidates = [m for m in (cjk, ascii_) if m is not None]
        if not candidates:
            break
        match = min(candidates, key=lambda m: m.start())
        # 中间跳过的标点、空白直接丢弃，它们不进索引
        if match.re is _RE_CJK_RUN:
            tokens.extend(_cjk_tokens(match.group(0)))
        else:
            tokens.extend(_ascii_tokens(match.group(0)))
        pos = match.end()
    return tokens


# ── 二、BM25 ─────────────────────────────────────────────
class BM25Index:
    """内存倒排索引 + BM25 打分。"""

    def __init__(self, k1: float = BM25_K1, b: float = BM25_B):
        """
        param: k1 - 词频饱和参数，越大越不容易饱和
        param: b - 文档长度归一化强度，0 = 完全不归一，1 = 完全归一
        做什么的: 建一个空索引，等 add_documents 填入数据
        """
        self.k1 = k1
        self.b = b
        # 倒排表：词 -> {文档 key: 该词在该文档里的词频}
        self._postings: dict[str, dict[str, int]] = {}
        # 每篇文档的长度（词数）
        self._doc_len: dict[str, int] = {}
        # 文档 key -> 原文（调试与返回时用）
        self._doc_text: dict[str, str] = {}
        # 平均文档长度，算 BM25 分母要用
        self._avgdl: float = 0.0
        # 语料总篇数
        self._n: int = 0

    def add_documents(self, docs: list[tuple[str, str]]) -> None:
        """
        param: docs - [(文档 key, 文档正文)] 列表
        做什么的: 把一批文档灌进索引（重复 key 会覆盖旧词频）
        大致流程与解释:
            1. 逐篇分词，统计词频
            2. 词频写进倒排表，同时记录该篇长度
            3. 全部写完再算 avgdl（要等总长度确定）
        return: 无
        """
        total_len = 0
        for key, text in docs:
            tokens = tokenize(text)
            # 空文档也要记录长度，否则 avgdl 的样本数对不上
            self._doc_len[key] = len(tokens)
            self._doc_text[key] = text
            total_len += len(tokens)
            # 统计本篇词频
            freq: dict[str, int] = {}
            for tok in tokens:
                freq[tok] = freq.get(tok, 0) + 1
            # 写进倒排表：词 -> 这篇文档的词频
            for tok, tf in freq.items():
                self._postings.setdefault(tok, {})[key] = tf

        # 语料规模变了，重算平均长度
        self._n = len(self._doc_len)
        self._avgdl = (total_len / self._n) if self._n else 0.0
        logger.info(
            "BM25 索引就绪: 文档=%d 词表=%d 平均长度=%.1f",
            self._n,
            len(self._postings),
            self._avgdl,
        )

    def idf(self, term: str) -> float:
        """
        param: term - 一个词
        做什么的: 算这个词的 IDF（逆文档频率）
        大致流程与解释:
            df = 含这个词的文档数。
            用 log(1 + (N - df + 0.5) / (df + 0.5)) 这个变体：
              · 外层加 1 保证结果恒为正 —— 参考仓库用的 log((N-df+0.5)/(df+0.5))
                在词出现在超过一半文档里时会变负，然后被 max(raw, 1e-6) 一刀砍平，
                等于把「很常见但仍有意义」的词全部当成噪声
              · df 越大，IDF 越小，出现频率高的词权重自然下降
        return: float
        """
        if self._n == 0:
            return 0.0
        df = len(self._postings.get(term, {}))
        if df == 0:
            return 0.0
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def score(self, query: str, key: str) -> float:
        """
        param: query - 查询文本
        param: key - 文档 key
        做什么的: 算某个文档对这条查询的 BM25 分数
        大致流程与解释:
            对查询里每个词累加：
                idf(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
            · 分子 tf*(k1+1) 是「词频越高分越高」
            · 分母里 k1*(...) 是「饱和项」：同一个词出现 20 次不会比出现 5 次分高 4 倍
            · b 项把长文档往下压，否则长文档天然容易命中更多词
        return: float，越大越相关
        """
        dl = self._doc_len.get(key, 0)
        if dl == 0 or self._avgdl <= 0:
            return 0.0
        total = 0.0
        # 查询词去重：同一个词问两次不应该算两倍
        for term in set(tokenize(query)):
            posting = self._postings.get(term)
            if not posting:
                continue
            tf = posting.get(key, 0)
            if tf == 0:
                continue
            idf = self.idf(term)
            denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
            total += idf * (tf * (self.k1 + 1.0)) / denom
        return total

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """
        param: query - 查询文本
        param: top_k - 返回条数（按分数截断）
        做什么的: 召回 BM25 得分最高的 top_k 个文档
        大致流程与解释:
            1. 只在「查询词出现过」的文档里累加分数（倒排表天然只给这些候选）
               —— 不做全库扫描，这是倒排索引存在的意义
            2. 按分数降序，取前 top_k
            3. 名次从 1 开始，1 = 最相关（融合阶段要用）
        return: [(文档 key, 分数)]，已按分数降序
        """
        scores: dict[str, float] = {}
        for term in set(tokenize(query)):
            posting = self._postings.get(term)
            if not posting:
                continue
            idf = self.idf(term)
            for key, tf in posting.items():
                dl = self._doc_len.get(key, 0)
                if dl == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[key] = scores.get(key, 0.0) + idf * (tf * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]

    def text_of(self, key: str) -> str:
        """返回某篇文档的原文（调试用）。"""
        return self._doc_text.get(key, "")

    def __len__(self) -> int:
        """返回语料篇数。"""
        return self._n


# ── 三、融合 ─────────────────────────────────────────────
# RRF 的平滑常数。60 出自 Cormack 等人 2009 年的原论文，作用是压平头部名次的差距：
# 第 1 名和第 2 名的贡献分别是 1/61 和 1/62，差距 1.6%，而不是 2 倍。
RRF_K = 60


def rrf_fuse(
    ranked_lists: dict[str, list[str]],
    k: int = RRF_K,
    weights: Optional[dict[str, float]] = None,
) -> list[tuple[str, float]]:
    """
    param: ranked_lists - {路名: [文档 key 按名次排列]}，key 顺序即名次
    param: k - 平滑常数，默认 RRF_K
    param: weights - 可选 {路名: 权重}，缺省每路等权
    做什么的: 把多路召回结果按名次融合成一个有序列表
    大致流程与解释:
        对每一路，第 rank 名（从 1 数）贡献 weight * 1/(k + rank)。
        同一条结果在多路都出现，分数相加 —— 这是 RRF 的全部机制。
        某一路没召回它，那一路贡献 0，不会因此丢分，只是分数偏低。
    为什么不直接加原始分: 余弦相似度在 [0,1]，BM25 分数量纲不定（取决于语料和 k1/b），
        两者相加等于拿米加斤。只比名次就绕开了量纲问题。
    return: [(文档 key, 融合分数)]，按分数降序
    """
    fused: dict[str, float] = {}
    for route, ranked in ranked_lists.items():
        weight = (weights or {}).get(route, 1.0)
        for rank, key in enumerate(ranked, start=1):
            fused[key] = fused.get(key, 0.0) + weight * (1.0 / (k + rank))
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


# ── 四、两路召回 ─────────────────────────────────────────
def _body_of(page_content: str) -> str:
    """
    param: page_content - 块正文，可能是「【语境】…\\n【正文】…」两段式
    做什么的: 只取正文部分，给 BM25 建索引用
    为什么: 语境是给稠密嵌入用的说明文字，里面会出现块以外的词（文档标题、
        别的章节名），混进 BM25 会把不相关的查询词带进来，造成假命中。
    大致流程与解释:
        长度里有「【语境】」开头且能找到「\\n【正文】」，就切到标记之后；
        否则整段都是正文（旧格式块、没补语境的块）
    return: 正文
    """
    if not page_content.startswith("【语境】"):
        return page_content
    mark = "\n【正文】"
    idx = page_content.find(mark)
    if idx < 0:
        return page_content
    return page_content[idx + len(mark) :]


def _doc_key(file_name: str, chunk_index) -> str:
    """文档 key 的构造规则：`文件名#块序号`。稠密和稀疏两路必须用同一套 key，融合才对得上。"""
    return f"{file_name}#{chunk_index}"


def load_corpus(
    store,
    source_type: str,
) -> list[dict]:
    """
    param: store - ChromaStore 实例
    param: source_type - 集合内按类别隔离用的 metadata 值（评测库固定 eval_output_files）
    做什么的: 从已有的 Chroma 集合里读出全部块（正文 + 元数据），不重新嵌入
    为什么: 稠密索引已经建好了（5728 块，嵌入花了很久），BM25 只需要同一批文本，
        重新读一遍就能建索引，不必再跑一次嵌入
    大致流程与解释:
        走集合底层的 get(where=..., include=["documents","metadatas"])，
        一次拉全量；5728 块约十几 MB，读进内存比逐条查快得多
    return: [{page_content, file_name, chunk_index, ...}] 列表
    """
    collection = getattr(store, "_collection", None)
    if collection is None:
        raise RuntimeError("[hybrid] ChromaStore 没有 _collection，无法直接读取全量块")

    result = collection.get(
        where={"source_type": source_type},
        include=["documents", "metadatas"],
    )
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    corpus: list[dict] = []
    for doc, meta in zip(documents, metadatas):
        meta = meta or {}
        corpus.append(
            {
                "page_content": doc,
                "file_name": meta.get("file_name") or meta.get("source") or "",
                "chunk_index": meta.get("chunk_index"),
                "metadata": meta,
            }
        )
    logger.info("从 Chroma 读出 %d 块，准备建 BM25 索引", len(corpus))
    return corpus


def dense_search(
    store,
    question: str,
    top_k: int,
    source_type: str,
) -> list[tuple[str, float]]:
    """
    param: store - ChromaStore 实例
    param: question - 查询文本
    param: top_k - 返回条数
    param: source_type - 元数据过滤值
    做什么的: 直接调 Chroma 的 query，拿到余弦相似度排序的 top_k 块
    为什么不走 store.search():
        store.search 里有一句 `if similarity < CHROMA_MIN_RELEVANCE: continue`，
        那是给生产环境「一条都不想给低分结果」用的。评测要的是干净的名次，
        事先被阈值砍掉的结果会让两路召回不对等，融合出来的名次也不可解释。
        这里绕开阈值，拿到完整的前 top_k 名。
    return: [(文档 key, 余弦相似度)]，按相似度降序
    """
    collection = getattr(store, "_collection", None)
    if collection is None:
        raise RuntimeError("[hybrid] ChromaStore 没有 _collection")

    total = collection.count()
    n = min(top_k, total)
    if n <= 0:
        return []
    result = collection.query(
        query_texts=[question],
        n_results=n,
        where={"source_type": source_type},
    )
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    ranked: list[tuple[str, float]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        meta = meta or {}
        key = _doc_key(meta.get("file_name") or meta.get("source") or "", meta.get("chunk_index"))
        # 余弦空间的 distance = 1 - cosine similarity
        ranked.append((key, 1.0 - dist))
    # Chroma 已经按距离升序返回，这里再排一次只为不依赖它的内部行为
    ranked.sort(key=lambda kv: kv[1], reverse=True)
    return ranked


# ── 五、混合检索器 ───────────────────────────────────────
class HybridRetriever:
    """把稠密召回、稀疏召回、名次融合串成一个入口。"""

    def __init__(self, store, source_type: str, rrf_k: int = RRF_K):
        """
        param: store - ChromaStore 实例（评测库）
        param: source_type - metadata 过滤值
        param: rrf_k - RRF 平滑常数
        做什么的: 读全量块 → 建 BM25 索引 → 记住 key 到块的映射
        """
        self.store = store
        self.source_type = source_type
        self.rrf_k = rrf_k
        # 全量块，key -> 块（融合之后要按 key 把正文/元数据还回去）
        self._by_key: dict[str, dict] = {}

        corpus = load_corpus(store, source_type)
        pairs: list[tuple[str, str]] = []
        for item in corpus:
            key = _doc_key(item["file_name"], item["chunk_index"])
            self._by_key[key] = item
            # 只拿正文建索引，语境前缀不进 BM25
            pairs.append((key, _body_of(item["page_content"])))
        self.bm25 = BM25Index()
        self.bm25.add_documents(pairs)

    def _block(self, key: str, **extra) -> dict:
        """
        param: key - 文档 key
        param: extra - 额外要挂到结果上的字段（similarity / rank / 各路名次）
        做什么的: 把 key 还原成「块字典」，字段形状与 store.search 的返回保持一致，
            这样上层的父子块回查逻辑不用改
        return: dict
        """
        item = self._by_key.get(key, {})
        meta = item.get("metadata") or {}
        block = {
            "page_content": item.get("page_content", ""),
            "source": meta.get("source", "") or meta.get("file_name", ""),
            "topic": meta.get("topic", ""),
            "chunk_index": meta.get("chunk_index"),
            "file_path": meta.get("file_path"),
            "file_name": meta.get("file_name") or meta.get("source"),
            "doc_key": key,
        }
        block.update(extra)
        return block

    def search(
        self,
        question: str,
        mode: str = "hybrid",
        top_k: int = 10,
        dense_k: int = 20,
        sparse_k: int = 20,
    ) -> list[dict]:
        """
        param: question - 查询文本
        param: mode - "dense" 只走向量 / "bm25" 只走倒排 / "hybrid" 两路融合
        param: top_k - 最终返回条数（按名次截断）
        param: dense_k - 稠密路各自召回多少条
        param: sparse_k - 稀疏路各自召回多少条
        做什么的: 跑检索，返回排好序的块列表
        大致流程与解释:
            1. dense  : 只取稠密名次，按相似度排
            2. bm25   : 只取稀疏名次，按 BM25 分排
            3. hybrid : 两路各取 dense_k / sparse_k 个候选 → rrf_fuse → 按融合分排
            4. 一律按名次切前 top_k 条，不设分数门槛
        每一路在多路模式下的返回都带 dense_rank / sparse_rank（未命中记 None），
            便于事后看「这条到底是谁召回来的」。
        return: 块字典列表
        """
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"未知检索模式: {mode}")

        dense_ranked: list[str] = []
        sparse_ranked: list[str] = []
        dense_scores: dict[str, float] = {}
        sparse_scores: dict[str, float] = {}

        # 稠密路
        if mode in ("dense", "hybrid"):
            for key, sim in dense_search(self.store, question, dense_k, self.source_type):
                dense_ranked.append(key)
                dense_scores[key] = sim
        # 稀疏路
        if mode in ("bm25", "hybrid"):
            for key, score in self.bm25.search(question, sparse_k):
                sparse_ranked.append(key)
                sparse_scores[key] = score

        # 名次表：key -> 1 起的位次
        dense_pos = {key: i for i, key in enumerate(dense_ranked, start=1)}
        sparse_pos = {key: i for i, key in enumerate(sparse_ranked, start=1)}

        # 组装最终名次
        if mode == "dense":
            final = [(key, dense_scores.get(key, 0.0)) for key in dense_ranked]
        elif mode == "bm25":
            final = [(key, sparse_scores.get(key, 0.0)) for key in sparse_ranked]
        else:
            final = rrf_fuse(
                {"dense": dense_ranked, "sparse": sparse_ranked},
                k=self.rrf_k,
            )

        blocks: list[dict] = []
        for rank, (key, fused_score) in enumerate(final[:top_k], start=1):
            blocks.append(
                self._block(
                    key,
                    rank=rank,
                    score=fused_score,
                    # 父子块回查要用 similarity 挑「哪个 child 分最高」，稠密分缺失时用 0
                    similarity=dense_scores.get(key, 0.0),
                    dense_rank=dense_pos.get(key),
                    sparse_rank=sparse_pos.get(key),
                    dense_score=dense_scores.get(key),
                    bm25_score=sparse_scores.get(key),
                )
            )
        return blocks
