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

from app.rag.chunker import chunk_documents
from app.rag.embedding import EmbeddingProvider, get_provider
from app.rag.loader import load_documents
from app.rag.reranker import rerank
from app.rag.retriever import RetrievalHit, Retriever
from app.rag.vectorstore import VectorStore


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


# 模块级懒加载缓存：服务启动后首次请求构建，后续复用
_INDEX: tuple[VectorStore, EmbeddingProvider] | None = None


def get_index() -> tuple[VectorStore, EmbeddingProvider]:
    global _INDEX
    if _INDEX is None:
        _INDEX = build_rag_index()
    return _INDEX


def format_context(hits: list[RetrievalHit]) -> str:
    """把命中列表拼成带 [1][2] 编号的资料块，供 Prompt 引用。"""
    blocks: list[str] = []
    for hit in hits:
        blocks.append(
            f"[{hit.rank}]（来源：{hit.chunk.source}，标题：{hit.chunk.title}）\n"
            f"{hit.chunk.text}"
        )
    return "\n\n".join(blocks)


def retrieve_context(
    query: str,
    store: VectorStore,
    provider: EmbeddingProvider,
    top_k: int = 3,
    min_score: float = 0.0,
) -> RAGContext:
    """高召回 → 启发式重排 → 拼编号资料块。"""
    if not query.strip() or len(store) == 0:
        return RAGContext(text="", hits=[])

    all_hits = Retriever(
        store, provider, top_k=len(store), min_score=min_score
    ).retrieve(query)
    hits = rerank(query, all_hits, top_k=top_k)
    return RAGContext(text=format_context(hits), hits=hits)
