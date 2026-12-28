"""D23/D27: 向量库 —— 保存 chunk 元数据与对应的向量矩阵，并支持落盘持久化。

设计边界（见 D23 逻辑框架）：
    - 存储层只管"存/取向量"，不负责打分与排序（那是 retriever.py 的事）
    - 记录 model_name / dim，换 Embedding 实现时必须拒绝混用，避免拿 128 维向量
      和 512 维查询做点积这种隐蔽错误
    - D27 增加 save()/load()：索引存到 data/index/，服务重启直接加载，不必重建
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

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

    # -----------------------------------------------------------------------
    # D27: 索引持久化
    # 落盘格式（JSON，版本号便于将来演进）：
    #   {"version": 1, "model_name": "...", "dim": 128,
    #    "items": [{"chunk": {"text", "source", "title", "chunk_id"},
    #               "embedding": [0.01, ...]}, ...]}
    # -----------------------------------------------------------------------
    INDEX_VERSION = 1

    def save(self, path: str | Path) -> Path:
        """把当前索引原子写入 path（先写 .tmp 再 replace，避免半截文件）。"""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.INDEX_VERSION,
            "model_name": self.model_name,
            "dim": self.dim,
            "items": [
                {"chunk": asdict(item.chunk), "embedding": item.embedding}
                for item in self._items
            ],
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(dest)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        """从 path 还原索引；文件损坏、版本不符或维度不匹配时抛 ValueError。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != cls.INDEX_VERSION:
            raise ValueError(
                f"索引版本不兼容：{data.get('version')} != {cls.INDEX_VERSION}，请重建索引"
            )
        store = cls(model_name=data["model_name"], dim=int(data["dim"]))
        for item in data["items"]:
            vec = [float(x) for x in item["embedding"]]
            if len(vec) != store.dim:
                raise ValueError(f"向量维度不匹配：{len(vec)} != {store.dim}")
            store._items.append(
                StoredVector(chunk=Chunk(**item["chunk"]), embedding=vec)
            )
        return store
