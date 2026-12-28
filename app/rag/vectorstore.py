"""D23: 向量库 —— 保存 chunk 元数据与对应的向量矩阵。

设计边界（见 D23 逻辑框架）：
    - 存储层只管"存/取向量"，不负责打分与排序（那是 retriever.py 的事）
    - 记录 model_name / dim，换 Embedding 实现时必须拒绝混用，避免拿 128 维向量
      和 512 维查询做点积这种隐蔽错误
    - 本日只做内存实现；D27 再加 save()/load() 持久化
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.rag.chunker import Chunk
from app.rag.embedding import EmbeddingProvider


@dataclass(frozen=True)
class StoredVector:
    """一条已入库的片段：原始 Chunk + 归一化向量。"""

    chunk: Chunk
    embedding: list[float]


class VectorStore:
    """内存向量库。首次 add() 时锁定 model_name 与 dim。"""

    def __init__(self, model_name: str = "", dim: int = 0):
        self.model_name = model_name
        self.dim = dim
        self._items: list[StoredVector] = []

    def __len__(self) -> int:
        return len(self._items)

    @property
    def chunks(self) -> list[Chunk]:
        return [item.chunk for item in self._items]

    def check_compatible(self, provider: EmbeddingProvider) -> None:
        """校验 provider 与当前索引是否同一向量空间；空库直接放行。"""
        if not self._items:
            return
        if provider.model_name != self.model_name or provider.dim != self.dim:
            raise ValueError(
                f"索引由 {self.model_name}(dim={self.dim}) 生成，"
                f"与 {provider.model_name}(dim={provider.dim}) 不兼容，请重建索引"
            )

    def add(self, chunks: list[Chunk], provider: EmbeddingProvider) -> None:
        """批量向量化并入库。"""
        if not chunks:
            return
        self.check_compatible(provider)

        if not self.model_name:
            self.model_name = provider.model_name
            self.dim = provider.dim

        vecs = provider.embed([c.text for c in chunks])
        if len(vecs) != len(chunks):
            raise ValueError(f"向量条数与 chunk 数不匹配：{len(vecs)} != {len(chunks)}")
        for v in vecs:
            if len(v) != self.dim:
                raise ValueError(f"向量维度不匹配：{len(v)} != {self.dim}")

        for chunk, v in zip(chunks, vecs):
            self._items.append(StoredVector(chunk=chunk, embedding=v))

    def as_matrix(self) -> np.ndarray:
        """返回 N × dim 的 float64 矩阵；空库返回 (0, dim)。"""
        if not self._items:
            return np.empty((0, self.dim), dtype=np.float64)
        return np.asarray([item.embedding for item in self._items], dtype=np.float64)
