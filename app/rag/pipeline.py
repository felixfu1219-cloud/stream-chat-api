"""D25: RAG 编排层 —— 把 D21-D24 串成"问题 → 带编号资料块"。

职责边界：
    - pipeline 只产出「带 [1][2] 编号的参考资料」与命中列表，不碰 LLM、不碰 SSE
    - Prompt 注入由 app/prompts.py 负责，SSE 事件由 app/main.py 负责
    - 索引目前常驻内存；D27 会加 save()/load() 持久化与增量更新

为什么召回时 top_k = len(store)，再重排到 3？
    D24 实测「怎么登录」真正正确的 api_guide.md#0 向量召回只排第 12；
    若召回阶段就截断到 Top-3，重排再强也捞不回来。
    这就是"高召回 → 精重排"两阶段架构的意义。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.logging_config import get_logger
from app.rag.chunker import chunk_documents
from app.rag.embedding import EmbeddingProvider, get_provider
from app.rag.loader import load_documents
from app.rag.reranker import rerank
from app.rag.retriever import RetrievalHit, Retriever
from app.rag.vectorstore import VectorStore

logger = get_logger("app.rag.pipeline")

# 索引文件是运行产物（已加入 .gitignore），不进版本库
INDEX_PATH = Path(__file__).resolve().parents[2] / "data" / "index" / "store.json"
DEFAULT_MAX_CONTEXT_CHARS = 700


@dataclass(frozen=True)
class RAGContext:
    """一次检索的结果：带编号的上下文文本 + 命中明细。"""

    text: str
    hits: list[RetrievalHit]


def build_rag_index() -> tuple[VectorStore, EmbeddingProvider]:
    """从 data/docs/ 构建内存索引（D21 → D22 → D23）。"""
    chunks = chunk_documents(load_documents(), chunk_size=120, overlap=30)
    provider = get_provider("hash")
    store = VectorStore()
    store.add(chunks, provider)
    return store, provider


# 模块级懒加载缓存：服务启动后首次请求构建/加载，后续复用
_INDEX: tuple[VectorStore, EmbeddingProvider] | None = None


def get_index(force_rebuild: bool = False) -> tuple[VectorStore, EmbeddingProvider]:
    """优先复用缓存 → 读磁盘索引 → 失败才重建并落盘（D27）。

    换 Embedding 实现时 check_compatible 会拒绝旧索引，自动触发重建，
    避免拿着 128 维向量去比 512 维查询向量。
    """
    global _INDEX
    if _INDEX is not None and not force_rebuild:
        return _INDEX

    provider = get_provider("hash")
    if not force_rebuild and INDEX_PATH.exists():
        try:
            store = VectorStore.load(INDEX_PATH)
            store.check_compatible(provider)
            _INDEX = (store, provider)
            logger.info("加载磁盘索引：%s（%d 条）", INDEX_PATH, len(store))
            return _INDEX
        except (ValueError, KeyError, OSError, NotImplementedError) as exc:
            logger.warning("磁盘索引不可用，准备重建：%s", exc)

    _INDEX = build_rag_index()
    try:
        _INDEX[0].save(INDEX_PATH)
        logger.info("已保存索引：%s（%d 条）", INDEX_PATH, len(_INDEX[0]))
    except (OSError, ValueError, NotImplementedError) as exc:
        logger.warning("索引落盘跳过（内存索引仍可用）：%s", exc)
    return _INDEX


def rebuild_index() -> tuple[VectorStore, EmbeddingProvider]:
    """文档变更后强制重建并覆盖磁盘索引。"""
    return get_index(force_rebuild=True)


def format_context(hits: list[RetrievalHit]) -> str:
    """把命中列表拼成带 [1][2] 编号的资料块，供 Prompt 引用。"""
    blocks: list[str] = []
    for hit in hits:
        blocks.append(
            f"[{hit.rank}]（来源：{hit.chunk.source}，标题：{hit.chunk.title}）\n"
            f"{hit.chunk.text}"
        )
    return "\n\n".join(blocks)


def budget_hits(
    hits: list[RetrievalHit],
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> list[RetrievalHit]:
    """按正文总字数预算裁剪命中列表，并重编 rank=1..N（D27）。

    为什么按"整块"裁剪而不是从中间截断？
        半截资料块会丢掉条件或结论，模型更容易编造；而且重编 rank 后，
        Prompt 里的 [1][2] 与 [META] 的 rag_hits 严格对应，不会出现引用空号。
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须为正整数")

    kept: list[RetrievalHit] = []
    used = 0
    for hit in hits:
        size = len(hit.chunk.text)
        if kept and used + size > max_chars:
            break
        kept.append(hit)
        used += size

    return [
        RetrievalHit(chunk=h.chunk, score=h.score, rank=i + 1)
        for i, h in enumerate(kept)
    ]


def retrieve_context(
    query: str,
    store: VectorStore,
    provider: EmbeddingProvider,
    top_k: int = 3,
    min_score: float = 0.0,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> RAGContext:
    """高召回 → 启发式重排 → 字数预算 → 拼编号资料块。"""
    if not query.strip() or len(store) == 0:
        return RAGContext(text="", hits=[])

    all_hits = Retriever(
        store, provider, top_k=len(store), min_score=min_score
    ).retrieve(query)
    ranked = rerank(query, all_hits, top_k=top_k)
    hits = budget_hits(ranked, max_chars=max_chars)
    return RAGContext(text=format_context(hits), hits=hits)
