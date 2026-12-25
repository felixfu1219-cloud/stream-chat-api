"""D22: Embedding 抽象与三档实现 —— 把文本变成可比较的向量。

为什么先做 HashEmbedding？
    DeepSeek 官方不提供 /embeddings（404）。为了不让"申请 key / 下载模型"卡住链路，
    先用零依赖的字符 n-gram 哈希向量把 loader → chunker → embedding → 召回 的管道跑通，
    再按需切到真实语义向量：
      - hash  : 零依赖、可复现，字面/n-gram 相似度（本日主线）
      - local : fastembed + BAAI/bge-small-zh-v1.5，本地中文语义（需 pip install fastembed）
      - api   : OpenAI 兼容 /embeddings（如 SiliconFlow，需 EMBEDDING_API_KEY）

接口统一为 EmbeddingProvider.embed(texts) -> list[list[float]]，
调用方只认这个接口，换实现不改上游代码（D23 的 vectorstore 直接受益）。

注意：换 Embedding 实现 = 向量空间变了，索引必须重建（D27 会用 model_name/dim 校验）。
"""

from __future__ import annotations

import hashlib
import os
import re
from abc import ABC, abstractmethod

import numpy as np


class EmbeddingProvider(ABC):
    """所有向量化实现的共同契约。"""

    dim: int
    model_name: str

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """把一批文本编码成等长向量，返回顺序与输入一一对应。"""


def normalize(vec: list[float] | np.ndarray) -> list[float]:
    """L2 归一化：让向量模长为 1，余弦相似度可简化为点积。零向量原样返回。"""
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr.tolist()
    return (arr / norm).tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """计算两个向量的余弦相似度，范围 [-1, 1]；任一为零向量时返回 0.0。"""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a_arr))
    nb = float(np.linalg.norm(b_arr))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / (na * nb))


class HashEmbedding(EmbeddingProvider):
    """零依赖向量化：字符 unigram + bigram 哈希到固定维度桶，再 L2 归一化。

    为什么用 hashlib.md5 而不是内置 hash()？
        Python 的 hash() 对字符串有随机盐，进程重启后结果会变，索引就失效了；
        md5 跨进程、跨平台稳定，适合做教学用确定性向量。

    局限：它衡量的是"字面重合度"，不是语义相似度（「买」和「购」不会被认为相近）。
    这正是 D22 之后要切 local / api 档的动机。
    """

    dim = 128
    model_name = "hash-char-ngram-128"

    def _tokenize(self, text: str) -> list[str]:
        """去空白、转小写，拆成单字 + 相邻双字（中文无需分词器也能覆盖）。"""
        s = re.sub(r"\s+", "", text.lower())
        return [s[i] for i in range(len(s))] + [s[i : i + 2] for i in range(len(s) - 1)]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """逐条文本投到 dim 个桶里，出现一次加 1，最后归一化。"""
        out: list[list[float]] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float64)
            for tok in self._tokenize(text):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                vec[h % self.dim] += 1.0
            out.append(normalize(vec))
        return out


class LocalEmbedding(EmbeddingProvider):
    """本地语义向量：fastembed + BAAI/bge-small-zh-v1.5（可选档，首次运行会下载模型）。

    启用：pip install fastembed
    注意：bge-small-zh-v1.5 输出 512 维，与 HashEmbedding 的 128 维不兼容，必须重建索引。
    """

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "本地语义向量需先安装：pip install fastembed（首次调用会下载模型）"
            ) from exc
        self.model_name = model_name
        self.dim = 512
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [normalize(list(map(float, v))) for v in self._model.embed(texts)]


class ApiEmbedding(EmbeddingProvider):
    """OpenAI 兼容 Embedding API（如 SiliconFlow，可选档）。

    需要的环境变量：EMBEDDING_API_KEY、EMBEDDING_BASE_URL、EMBEDDING_MODEL
    dim 在首次 embed 后由返回向量长度确定。
    """

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        api_key = api_key or os.environ.get("EMBEDDING_API_KEY")
        if not api_key:
            raise RuntimeError("API 向量需配置 EMBEDDING_API_KEY（OpenAI 兼容服务）")
        from openai import OpenAI

        self.model_name = model_name or os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
        self.base_url = base_url or os.environ.get("EMBEDDING_BASE_URL")
        self.dim = 0
        self._client = OpenAI(api_key=api_key, base_url=self.base_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(model=self.model_name, input=texts)
        out = [normalize(list(item.embedding)) for item in resp.data]
        self.dim = len(out[0])
        return out


PROVIDERS: dict[str, type[EmbeddingProvider]] = {
    "hash": HashEmbedding,
    "local": LocalEmbedding,
    "api": ApiEmbedding,
}


def get_provider(name: str = "hash") -> EmbeddingProvider:
    """工厂：按名字取实现，未知名抛 ValueError，None/空串回退 hash。"""
    key = (name or "hash").lower()
    if key not in PROVIDERS:
        raise ValueError(f"未知 Embedding 实现：{name}，可选：{', '.join(PROVIDERS)}")
    return PROVIDERS[key]()
