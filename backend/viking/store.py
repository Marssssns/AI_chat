"""把 summarize 生成的卡片写进向量库。

卡片存在 Chroma 的 viking_nodes 集合里，与老库 long_term_memory 完全隔离：
两个集合在同一个持久化目录下，靠集合名分开，互不可见。
"""

import json
import logging
from pathlib import Path

import chromadb

from backend.config import CHROMA_PERSIST_DIR, VIKING_COLLECTION_NAME, VIKING_DOCS_DIR
from backend.rag.embeddings import get_embedder

logger = logging.getLogger(__name__)

# 卡片中间产物：summarize 写完落这里，store 读它入库
CARDS_PATH = Path(VIKING_DOCS_DIR).parent / "cards.jsonl"

# 一批写多少条。嵌入模型一次编码太多会吃满显存，467 条分 64 一批既快又不炸。
BATCH_SIZE = 64


def get_collection():
    """取（或建）viking_nodes 集合。

    param: 无
    做什么的: 连 Chroma 持久化目录，按集合名拿到卡片集合
    大致流程与解释:
        1. 用同一个 CHROMA_PERSIST_DIR：新集合和老库同目录，不另开一份数据库
        2. 嵌入函数用全局单例 get_embedder()：必须与检索时同一个模型，
           否则向量不可比
        3. hnsw:space=cosine：与老库一致，相似度就是 1 - 距离
    return: chromadb 集合对象
    """
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.get_or_create_collection(
        name=VIKING_COLLECTION_NAME,
        embedding_function=get_embedder(),
        metadata={"hnsw:space": "cosine"},
    )


def load_cards(path: Path | None = None) -> list[dict]:
    """读 summarize 落下的卡片。

    param: path - 卡片文件路径，默认 viking_data/cards.jsonl
    做什么的: 逐行解析 JSONL，返回卡片字典列表
    大致流程与解释:
        1. 空行跳过——最后一行容易留一个空行
        2. 坏行记日志跳过，不让一份坏数据挡住整库重建
    return: 卡片列表
    """
    target = path or CARDS_PATH
    cards: list[dict] = []
    with target.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                cards.append(json.loads(text))
            except json.JSONDecodeError:
                logger.warning("第 %d 行不是合法 JSON，跳过", number)
    return cards


def card_id(card: dict) -> str:
    """给一张卡算稳定的 ID。

    param: card - 卡片字典
    做什么的: 用「类别:URI」当 ID，重建时同一条卡覆盖同一个位置
    大致流程与解释:
        1. 目录的短卡和长卡 URI 相同，必须靠类别区分，否则互相顶掉
        2. 用 URI 而不是随机 ID：重建库时不会留下上一版的孤儿向量
    return: 形如 `file:03-经验方法/经验册.md` 的字符串
    """
    return f"{card.get('kind', 'file')}:{card['uri']}"


def index_cards(cards: list[dict] | None = None) -> int:
    """清空集合后把卡片全量写进去。

    param: cards - 卡片列表，默认从 CARDS_PATH 读
    做什么的: 重建整个 viking_nodes 集合
    大致流程与解释:
        1. 先删集合再建：全量重建比逐条 upsert 简单，也不会留下已删除文件的旧卡
        2. 分批 add，每批 64 条
        3. 元数据只留检索要用的字段：uri、kind、title。正文就是摘要本身
    return: 写入的卡片数
    """
    items = cards if cards is not None else load_cards()
    if not items:
        logger.warning("没有卡片可写，先跑 backend.viking.summarize")
        return 0

    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    try:
        client.delete_collection(VIKING_COLLECTION_NAME)
        logger.info("已删除旧的 %s 集合", VIKING_COLLECTION_NAME)
    except Exception:
        logger.info("集合 %s 还不存在，直接新建", VIKING_COLLECTION_NAME)

    collection = client.get_or_create_collection(
        name=VIKING_COLLECTION_NAME,
        embedding_function=get_embedder(),
        metadata={"hnsw:space": "cosine"},
    )

    written = 0
    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start : start + BATCH_SIZE]
        collection.add(
            ids=[card_id(card) for card in batch],
            documents=[card["summary"] for card in batch],
            metadatas=[
                {
                    "uri": card["uri"],
                    "kind": card.get("kind", "file"),
                    "title": card.get("title", ""),
                }
                for card in batch
            ],
        )
        written += len(batch)
        logger.info("入库 %d/%d", written, len(items))
    return written


def main() -> None:
    """命令行入口：读卡片、重建集合、报数。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    total = index_cards()
    logger.info("完成：%d 张卡写入 %s", total, VIKING_COLLECTION_NAME)


if __name__ == "__main__":
    main()
