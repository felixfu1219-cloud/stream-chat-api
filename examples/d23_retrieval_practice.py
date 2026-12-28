"""D23 验收：向量库与 Top-K 召回。

先补齐 app/rag/vectorstore.py 的 TODO ① 和 app/rag/retriever.py 的 TODO ②，再跑：
    .venv/Scripts/python.exe examples/d23_retrieval_practice.py

纯本地、不花 token。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.chunker import chunk_documents  # noqa: E402
from app.rag.embedding import EmbeddingProvider, HashEmbedding, get_provider  # noqa: E402
from app.rag.loader import load_documents  # noqa: E402
from app.rag.retriever import RetrievalHit, Retriever  # noqa: E402
from app.rag.vectorstore import StoredVector, VectorStore  # noqa: E402

PASS = "✓"


def build_store() -> tuple[VectorStore, EmbeddingProvider, list]:
    """D21 → D22 → D23 离线建索引。"""
    chunks = chunk_documents(load_documents(), chunk_size=120, overlap=30)
    provider = get_provider("hash")
    store = VectorStore()
    store.add(chunks, provider)
    return store, provider, chunks


def test_store_add():
    """TODO ①：入库、维度锁定、空输入与换模型保护。"""
    print("=== 1. VectorStore.add ===")
    store, provider, chunks = build_store()
    assert len(store) == len(chunks) == 14
    assert store.model_name == provider.model_name == "hash-char-ngram-128"
    assert store.dim == provider.dim == 128
    assert store.chunks == chunks
    assert store.as_matrix().shape == (14, 128)
    assert store.as_matrix().dtype == np.float64

    # 空输入不改变状态
    store.add([], provider)
    assert len(store) == 14

    # 换一个不同 model_name 的 provider 必须被拒绝
    class OtherEmbedding(HashEmbedding):
        model_name = "other-embedding"

    try:
        store.add(chunks[:1], OtherEmbedding())
        assert False, "不同 model_name 应拒绝混用"
    except ValueError as exc:
        assert "不兼容" in str(exc)

    # 返回的向量长度不对也必须拒绝
    class BadDimEmbedding(HashEmbedding):
        def embed(self, texts):
            return [[0.0] * 4 for _ in texts]

    empty_store = VectorStore()
    try:
        empty_store.add(chunks[:1], BadDimEmbedding())
        assert False, "向量维度与 provider.dim 不符应抛 ValueError"
    except ValueError:
        pass
    print(f"  {PASS} 14 条入库、model_name/dim 锁定、空输入/换模型/坏维度均受保护")


def test_store_empty():
    """空库矩阵形状与安全边界。"""
    print("\n=== 2. 空库行为 ===")
    store = VectorStore()
    assert len(store) == 0 and store.chunks == []
    assert store.as_matrix().shape == (0, 0)
    store.check_compatible(get_provider("hash"))
    sample = StoredVector(chunk_documents(load_documents())[0], [0.0])
    assert sample.chunk.chunk_id and sample.embedding == [0.0]
    print(f"  {PASS} 空库返回 (0, 0) 矩阵，check_compatible 放行，StoredVector 字段正确")


def test_retrieve_topk():
    """TODO ②：Top-K 有序、rank 从 1 开始、source 与阈值过滤。"""
    print("\n=== 3. Top-K 召回与过滤 ===")
    store, provider, _ = build_store()
    retriever = Retriever(store, provider, top_k=3, min_score=0.0)
    hits = retriever.retrieve("订单 A1001 到哪了")
    assert len(hits) == 3
    assert all(isinstance(h, RetrievalHit) for h in hits)
    assert [h.rank for h in hits] == [1, 2, 3]
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True), "分数应降序"
    assert any("A1001" in h.chunk.text for h in hits), "Top-3 应命中含 A1001 的片段"
    print("      Top-3：" + " | ".join(f"[{h.rank}] {h.score:.4f} {h.chunk.chunk_id}" for h in hits))

    # source 过滤
    only_faq = retriever.retrieve("订单 A1001 到哪了", source="faq.md")
    assert only_faq and all(h.chunk.source == "faq.md" for h in only_faq)
    assert len(only_faq) <= 3

    # 阈值过滤：设一个高到不可能达到的阈值
    strict = Retriever(store, provider, top_k=3, min_score=5.0)
    assert strict.retrieve("订单 A1001 到哪了") == []
    print(f"  {PASS} 分数降序、rank=1..3、source 过滤、min_score 阈值均生效")


def test_retriever_edges():
    """空查询、空库、非法 top_k 与接口可替换性。"""
    print("\n=== 4. 检索边界与接口抽象 ===")
    store, provider, _ = build_store()
    r = Retriever(store, provider)
    assert r.retrieve("") == [] and r.retrieve("   ") == []
    assert Retriever(VectorStore(), provider).retrieve("hi") == []
    try:
        Retriever(store, provider, top_k=0)
        assert False, "top_k < 1 应抛 ValueError"
    except ValueError:
        pass

    class DummyEmbedding(EmbeddingProvider):
        dim = 2
        model_name = "dummy"

        def embed(self, texts):
            return [[float(len(t)), 1.0] for t in texts]

    dummy_store = VectorStore()
    dummy_store.add([c for c in store.chunks[:2]], DummyEmbedding())
    hits = Retriever(dummy_store, DummyEmbedding(), top_k=1).retrieve("longest")
    assert len(hits) == 1 and hits[0].rank == 1
    print(f"  {PASS} 空查询/空库/非法参数安全，换 provider 不改调用方")


def test_end_to_end_and_limitation():
    """端到端全链路 + 观察 Hash 版字面相似度的真实局限。"""
    print("\n=== 5. 端到端与局限观察 ===")
    store, provider, chunks = build_store()
    r = Retriever(store, provider, top_k=3, min_score=0.0)
    hits = r.retrieve("怎么登录")
    assert hits and [h.rank for h in hits] == [1, 2, 3]
    print("      「怎么登录」Top-3：" + " | ".join(f"[{h.rank}] {h.score:.4f} {h.chunk.chunk_id}" for h in hits))
    # 找出真正讲 /login 鉴权的文档排第几（Hash 版按字面重合，常排不到前列）
    qv = np.asarray(provider.embed(["怎么登录"])[0])
    scores = store.as_matrix() @ qv
    guide_idx = next(i for i, c in enumerate(chunks) if c.chunk_id == "api_guide.md#0")
    rank = int((scores > scores[guide_idx]).sum()) + 1
    print(f"      真正讲 /login 的 api_guide.md#0 当前排名：第 {rank} 名（分数 {scores[guide_idx]:.4f}）")
    print("      → 这正是 D24 重排 / 切真实语义向量的动机：字面重合 ≠ 语义相关")
    print(f"  {PASS} D21→D22→D23 全链路跑通，局限已定位")


def main():
    test_store_add()
    test_store_empty()
    test_retrieve_topk()
    test_retriever_edges()
    test_end_to_end_and_limitation()
    print("\nD23 全部验收通过 ✓")


if __name__ == "__main__":
    main()
