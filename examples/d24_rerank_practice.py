"""D24 验收：启发式重排。

先补齐 app/rag/reranker.py 的 TODO ① 和 TODO ②，再跑：
    .venv/Scripts/python.exe examples/d24_rerank_practice.py

纯本地、不花 token。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.chunker import chunk_documents  # noqa: E402
from app.rag.embedding import get_provider  # noqa: E402
from app.rag.loader import load_documents  # noqa: E402
from app.rag.reranker import (  # noqa: E402
    RerankWeights,
    aliases_for,
    extract_keywords,
    headings_of,
    rerank,
)
from app.rag.retriever import RetrievalHit, Retriever  # noqa: E402
from app.rag.vectorstore import VectorStore  # noqa: E402

PASS = "✓"


def recall(query: str, top_k: int = 14) -> list[RetrievalHit]:
    """召回候选：宁可多召回，让重排阶段能把正确 chunk 捞上来。"""
    chunks = chunk_documents(load_documents(), chunk_size=120, overlap=30)
    provider = get_provider("hash")
    store = VectorStore()
    store.add(chunks, provider)
    return Retriever(store, provider, top_k=top_k, min_score=0.0).retrieve(query)


def test_extract_keywords():
    """TODO ①：去停用词、提取中英检索词、领域同义词。"""
    print("=== 1. 关键词提取 ===")
    assert extract_keywords("怎么登录") == ["登录"]
    assert extract_keywords("订单 A1001 到哪了") == ["订单", "A1001", "到哪"]
    assert extract_keywords("  请问如何申请退货退款？ ") == ["申请退货退款"]
    assert extract_keywords("???") == []
    assert "/login" in aliases_for("登录")
    print(f"  {PASS} 疑问词去除、中英混排提取、同义词扩展均正确")


def test_rerank_signals():
    """加权信号：精确 API 路径 / 标题 / 位置各自能把分数顶上去。"""
    print("\n=== 2. 加权信号 ===")
    hits = recall("怎么登录", top_k=14)
    api_hit = next(h for h in hits if h.chunk.chunk_id == "api_guide.md#0")
    assert "/login" in api_hit.chunk.text
    assert "鉴权" in headings_of(api_hit.chunk.text)

    zero = rerank("怎么登录", hits, top_k=14, weights=RerankWeights(0, 0, 0, 0))
    boosted = rerank("怎么登录", hits, top_k=14)
    z = next(h for h in zero if h.chunk.chunk_id == "api_guide.md#0")
    b = next(h for h in boosted if h.chunk.chunk_id == "api_guide.md#0")
    assert b.score > z.score + 0.5, f"精确路径与标题加权应显著提分：{z.score} → {b.score}"
    print(f"      api_guide.md#0 召回分={z.score:.4f} → 重排分={b.score:.4f}")
    print(f"  {PASS} keyword/exact/title/position 加权生效")


def test_core_goal():
    """TODO ②：核心目标 —— 把排第 12 的 api_guide.md#0 提到 Top-1。"""
    print("\n=== 3. 核心目标：怎么登录 ===")
    hits = recall("怎么登录", top_k=14)
    full_before = [h.chunk.chunk_id for h in hits]
    before = full_before[:3]
    after = rerank("怎么登录", hits, top_k=3)
    assert len(after) == 3
    assert [h.rank for h in after] == [1, 2, 3]
    assert [h.score for h in after] == sorted([h.score for h in after], reverse=True)
    assert after[0].chunk.chunk_id == "api_guide.md#0", f"Top-1 应为 /login 鉴权文档，实际 {after[0].chunk.chunk_id}"
    print("      重排前 Top-3：" + " | ".join(f"{i+1}.{cid}" for i, cid in enumerate(before)))
    print("      重排后 Top-3：" + " | ".join(f"[{h.rank}] {h.score:.4f} {h.chunk.chunk_id}" for h in after))
    print(f"  {PASS} api_guide.md#0 从第 {full_before.index('api_guide.md#0') + 1} 名升至 Top-1")


def test_invariants():
    """不变量：零权重退化、截断、空输入安全。"""
    print("\n=== 4. 重排不变量 ===")
    hits = recall("怎么登录", top_k=14)
    zero = rerank("怎么登录", hits, top_k=14, weights=RerankWeights(0, 0, 0, 0))
    assert [h.chunk.chunk_id for h in zero] == [h.chunk.chunk_id for h in hits], "零权重应保持原顺序"
    assert all(abs(a.score - b.score) < 1e-9 for a, b in zip(zero, hits))
    assert len(rerank("怎么登录", hits, top_k=2)) == 2
    assert rerank("", hits) == [] and rerank("怎么登录", []) == []
    print(f"  {PASS} 零权重退化、top_k 截断、空查询/空候选均安全")


def test_no_regression():
    """不破坏原本已正确的查询结果。"""
    print("\n=== 5. 其他查询回归 ===")
    for query, expected in [
        ("如何申请退货退款", "product_policy.md#0"),
        ("订单 A1001 到哪了", None),
    ]:
        hits = recall(query, top_k=14)
        after = rerank(query, hits, top_k=3)
        assert after and [h.rank for h in after] == [1, 2, 3]
        if expected:
            assert after[0].chunk.chunk_id == expected, f"{query} Top-1 不应变差：{after[0].chunk.chunk_id}"
        else:
            assert "A1001" in after[0].chunk.text, "订单查询 Top-1 应含 A1001"
        print(f"      {query} → [{after[0].rank}] {after[0].score:.4f} {after[0].chunk.chunk_id}")
    print(f"  {PASS} 重排只纠偏，不破坏原本正确的 Top-1")


def main():
    test_extract_keywords()
    test_rerank_signals()
    test_core_goal()
    test_invariants()
    test_no_regression()
    print("\nD24 全部验收通过 ✓")


if __name__ == "__main__":
    main()
