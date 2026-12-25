"""D22 验收：Embedding 抽象与 HashEmbedding（零依赖打通链路）。

先补齐 app/rag/embedding.py 的 TODO ① 和 TODO ②，再跑：
    .venv/Scripts/python.exe examples/d22_embedding_practice.py

不依赖网络、不花 token。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.embedding import (  # noqa: E402
    PROVIDERS,
    EmbeddingProvider,
    HashEmbedding,
    cosine_similarity,
    get_provider,
    normalize,
)

PASS = "✓"


def test_cosine_similarity():
    """TODO ①：余弦相似度的数学语义与零向量保护。"""
    print("=== 1. 余弦相似度 ===")
    assert abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-9
    assert abs(cosine_similarity([1.0, 0.0], [0.0, 1.0]) - 0.0) < 1e-9
    assert abs(cosine_similarity([1.0, 0.0], [-1.0, 0.0]) + 1.0) < 1e-9
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0, "零向量应返回 0.0"
    assert abs(cosine_similarity([3.0, 4.0], [6.0, 8.0]) - 1.0) < 1e-9
    print(f"  {PASS} 同向=1、正交=0、反向=-1、缩放不变、零向量安全")


def test_hash_basics():
    """TODO ②：HashEmbedding 维度、确定性、归一化、批量与空输入。"""
    print("\n=== 2. HashEmbedding 基本性质 ===")
    emb = get_provider("hash")
    assert isinstance(emb, HashEmbedding)
    assert emb.dim == 128 and emb.model_name == "hash-char-ngram-128"

    assert emb.embed([]) == [], "空列表应返回 []"
    vecs = emb.embed(["如何申请退货退款？", "订单 A1001 到哪了？", ""])
    assert len(vecs) == 3 and all(len(v) == emb.dim for v in vecs)
    assert all(abs(sum(x * x for x in v) - 1.0) < 1e-9 for v in vecs[:2]), "非常量文本应已 L2 归一化"
    assert all(x == 0.0 for x in vecs[2]), "空文本应为零向量"

    # 确定性：同样输入两次、甚至新实例，向量必须完全一致（md5 而非 hash()）
    assert vecs == HashEmbedding().embed(["如何申请退货退款？", "订单 A1001 到哪了？", ""])
    assert abs(normalize([3.0, 4.0])[0] - 0.6) < 1e-9
    print(f"  {PASS} dim=128、跨实例可复现、L2 归一化、空文本/空列表安全")


def test_hash_discrimination():
    """Hash 版衡量的是字面重合度：同句≈1，相近句 > 无关句。"""
    print("\n=== 3. 字面区分度 ===")
    emb = get_provider("hash")
    q = "如何申请退货退款？"
    similar = "退货退款怎么办理？"
    unrelated = "服务器监听 8000 端口"
    v_q, v_s, v_u = emb.embed([q, similar, unrelated])
    sim_same = cosine_similarity(v_q, v_q)
    sim_similar = cosine_similarity(v_q, v_s)
    sim_unrelated = cosine_similarity(v_q, v_u)
    print(f"      同句={sim_same:.4f}  相近句={sim_similar:.4f}  无关句={sim_unrelated:.4f}")
    assert abs(sim_same - 1.0) < 1e-9
    assert sim_similar > sim_unrelated + 0.10, "相近句应明显比无关句更接近"
    print(f"  {PASS} 相近句显著高于无关句（Hash 版只反映字面重合，不是语义）")


def test_interface_abstraction():
    """面向接口：换实现不改调用方，可注入任意 EmbeddingProvider。"""
    print("\n=== 4. 面向接口编程 ===")
    assert set(PROVIDERS) == {"hash", "local", "api"}

    class DummyEmbedding(EmbeddingProvider):
        """假实现：证明上游只依赖 embed() 契约。"""

        dim = 2
        model_name = "dummy"

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[float(len(t)), 1.0] for t in texts]

    def search(provider: EmbeddingProvider, query: str, docs: list[str]) -> int:
        q, *ds = provider.embed([query] + docs)
        return max(range(len(ds)), key=lambda i: cosine_similarity(q, ds[i]))

    assert search(DummyEmbedding(), "longer", ["a", "longer"]) == 1
    assert search(get_provider("hash"), "退货退款", ["登录接口说明", "退货退款流程"]) == 1
    print(f"  {PASS} 三档注册表齐全；自定义实现可直接替换，调用方零改动")


def test_optional_providers():
    """可选档的清晰报错与未知名称保护。"""
    print("\n=== 5. 可选档与工厂保护 ===")
    try:
        get_provider("unknown")
        assert False, "未知实现应抛 ValueError"
    except ValueError:
        pass
    assert isinstance(get_provider(None), HashEmbedding), "None 应回退 hash"

    # 未安装 / 未配置时，给出可读的错误而不是晦涩的 ImportError
    try:
        get_provider("local")
        print("      local 档可用（fastembed 已安装）")
    except RuntimeError as exc:
        assert "fastembed" in str(exc)
        print("      local 档未安装 → 清晰提示：pip install fastembed")
    try:
        get_provider("api")
        print("      api 档可用（EMBEDDING_API_KEY 已配置）")
    except RuntimeError as exc:
        assert "EMBEDDING_API_KEY" in str(exc)
        print("      api 档未配置 → 清晰提示：EMBEDDING_API_KEY")
    print(f"  {PASS} 工厂回退与可选档提示均正确")


def main():
    test_cosine_similarity()
    test_hash_basics()
    test_hash_discrimination()
    test_interface_abstraction()
    test_optional_providers()
    print("\nD22 全部验收通过 ✓")


if __name__ == "__main__":
    main()
