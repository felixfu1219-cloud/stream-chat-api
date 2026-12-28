"""D23: 检索器 —— 问题向量化、矩阵余弦打分、过滤与 Top-K 排序。

为什么用矩阵乘法而不是逐条 cosine_similarity？
    D22 的 Embedding 都做了 L2 归一化，此时 cosine(a, b) == dot(a, b)。
    归一化矩阵 @ 查询向量 一次算出全部 N 个分数，比 Python 循环快得多，
    也是真实向量库（FAISS / Milvus）的基本思路。

本日只做"粗排召回"；D24 会在此基础上加启发式重排（reranker.py）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.rag.chunker import Chunk
from app.rag.embedding import EmbeddingProvider
from app.rag.vectorstore import VectorStore


@dataclass(frozen=True)
class RetrievalHit:
    """一条召回命中。rank 从 1 开始，D25 的 [1][2] 引用直接取它。"""

    chunk: Chunk
    score: float
    rank: int


class Retriever:
    """把用户问题映射成有序的 RetrievalHit 列表。"""

    def __init__(
        self,
        store: VectorStore,
        provider: EmbeddingProvider,
        top_k: int = 3,
        min_score: float = 0.0,
    ):
        if top_k < 1:
            raise ValueError("top_k 必须 >= 1")
        self.store = store
        self.provider = provider
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(self, query: str, source: str | None = None) -> list[RetrievalHit]:
        """检索与 query 最相关的 top_k 个 chunk（可选只查指定来源）。"""
        if not query.strip() or len(self.store) == 0:
            return []
        self.store.check_compatible(self.provider)

        q_vec = self.provider.embed([query.strip()])[0]
        scores = self.store.as_matrix() @ np.asarray(q_vec, dtype=np.float64)
        chunks = self.store.chunks
        candidates = [
            (float(scores[i]), chunks[i])
            for i in range(len(chunks))
            if scores[i] >= self.min_score
            and (source is None or chunks[i].source == source)
        ]
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievalHit(chunk=chunk, score=score, rank=rank)
            for rank, (score, chunk) in enumerate(candidates[: self.top_k], start=1)
        ]
