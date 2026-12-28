"""D24: 启发式重排 —— 修正纯向量召回的字面偏差。

为什么需要重排？
    D23 实测：「怎么登录」时真正讲 /login 鉴权的 api_guide.md#0 只排第 12，
    因为 HashEmbedding 按字符 n-gram 字面重合打分，而"登录"与"/login"没有共同汉字。
    真实 RAG 系统通常分两阶段：
      召回（recall，快、高召回率）→ 重排（rerank，慢一点、高精度）
    本日用零模型依赖的启发式规则：关键词命中 + 领域同义词 + 精确 API 路径
    + 标题/位置加权，把正确答案顶上来；D26 会用 Evals 量化收益。

重排不改变检索层的接口：输入 list[RetrievalHit]，输出重新编号的 list[RetrievalHit]，
D25 接入主服务时只需在 Retriever.retrieve() 后面多调一个 rerank()。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.chunker import Chunk
from app.rag.retriever import RetrievalHit

# 疑问词/语气词：只去掉这些，不去掉"查询""订单"这类业务词
STOPWORDS: set[str] = {
    "怎么", "如何", "请问", "什么", "吗", "呢", "啊", "的", "了", "是",
    "我", "要", "能", "可以", "帮", "一下", "？", "?",
}

# 领域同义词：把用户口语与文档里的 API/术语连起来（真实项目可由业务词表维护）
SYNONYMS: dict[str, list[str]] = {
    "登录": ["/login", "login", "鉴权"],
    "退货": ["退款", "退换货"],
    "退款": ["退货", "退换货"],
    "订单": ["A1001", "A1002", "A1003", "get_order_status"],
}


@dataclass(frozen=True)
class RerankWeights:
    """各项加权系数；全设为 0 时重排退化为原始召回顺序。"""

    keyword: float = 0.45     # 关键词或同义词命中正文
    exact: float = 0.30       # 命中精确 API 路径（以 / 开头）
    title: float = 0.25       # 标题命中领域同义别名（章节主题信号）
    position: float = 0.20    # 精确 API 路径出现在正文前 60 字（位置先验）


def extract_keywords(query: str) -> list[str]:
    """去掉疑问词，提取中文词块与英文/斜杠 token。"""
    text = query.strip()
    for word in sorted(STOPWORDS, key=len, reverse=True):
        text = text.replace(word, " ")
    return re.findall(r"/[A-Za-z0-9_-]+|[A-Za-z0-9_-]+|[\u4e00-\u9fff]+", text)


def aliases_for(keyword: str) -> list[str]:
    """把关键词与领域同义词合并去重，供后续匹配。"""
    return list(dict.fromkeys([keyword] + SYNONYMS.get(keyword, [])))


def headings_of(text: str) -> str:
    """抽出所有 Markdown 标题行（# / ##），用于标题命中加权。"""
    return "\n".join(line for line in text.splitlines() if line.lstrip().startswith("#"))


def rerank(
    query: str,
    hits: list[RetrievalHit],
    top_k: int = 3,
    weights: RerankWeights = RerankWeights(),
) -> list[RetrievalHit]:
    """在召回候选上做启发式重排，返回重新编号 rank=1..N 的 Top-K。"""
    if not hits or not query.strip():
        return []

    keywords = extract_keywords(query)
    aliases = [a for k in keywords for a in aliases_for(k)]
    synonym_aliases = [a for k in keywords for a in SYNONYMS.get(k, [])]
    exact_aliases = [a for a in aliases if a.startswith("/")]

    scored: list[tuple[float, Chunk]] = []
    for hit in hits:
        text = hit.chunk.text
        headings = headings_of(text)
        score = hit.score
        if any(a in text for a in aliases):
            score += weights.keyword
        if any(a in text for a in exact_aliases):
            score += weights.exact
        if any(a in headings for a in synonym_aliases):
            score += weights.title
        if any(a in text[:60] for a in exact_aliases):
            score += weights.position
        scored.append((score, hit.chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        RetrievalHit(chunk=chunk, score=score, rank=rank)
        for rank, (score, chunk) in enumerate(scored[:top_k], start=1)
    ]
