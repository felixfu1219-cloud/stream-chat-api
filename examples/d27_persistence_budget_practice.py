"""D27 验收：索引持久化（重启不重建）+ 注入资料字数预算（控 token）。

先补齐 app/rag/vectorstore.py 的 TODO ①② 与 app/rag/pipeline.py 的 TODO ③，再跑：
    .venv/Scripts/python.exe examples/d27_persistence_budget_practice.py

默认全部本地跑（不花 token）；若已配置 DEEPSEEK_API_KEY，第 5 项会做真实成本对照。
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app import llm_client  # noqa: E402
from app.main import app  # noqa: E402
from app.rag import pipeline  # noqa: E402
from app.rag.chunker import Chunk  # noqa: E402
from app.rag.pipeline import budget_hits, get_index, rebuild_index, retrieve_context  # noqa: E402
from app.ratelimit import rate_limit_dependency  # noqa: E402
from app.rag.retriever import RetrievalHit  # noqa: E402
from app.rag.vectorstore import VectorStore  # noqa: E402

PASS = "✓"


def auth_headers(**extra: str) -> dict[str, str]:
    client = TestClient(app)
    tok = client.post("/login", json={"username": "alice", "password": "alice123"}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}", **extra}


def test_save(tmp: Path):
    """TODO ①：原子落盘与 JSON 结构。"""
    print("=== 1. VectorStore.save 落盘 ===")
    store, _ = get_index()
    dest = tmp / "nested" / "store.json"
    returned = store.save(dest)
    assert returned == dest and dest.exists(), "save 应返回路径并创建父目录"
    assert not dest.with_suffix(".json.tmp").exists(), "原子写不应残留 .tmp 文件"
    data = json.loads(dest.read_text(encoding="utf-8"))
    assert data["version"] == VectorStore.INDEX_VERSION
    assert data["model_name"] == store.model_name and data["dim"] == store.dim
    assert len(data["items"]) == len(store)
    assert set(data["items"][0]["chunk"]) == {"text", "source", "title", "chunk_id"}
    assert len(data["items"][0]["embedding"]) == store.dim
    print(f"  {PASS} 落盘 {len(data['items'])} 条，version={data['version']}，无 .tmp 残留")


def test_load(tmp: Path):
    """TODO ②：round-trip 还原与损坏/版本/维度校验。"""
    print("\n=== 2. VectorStore.load 还原与校验 ===")
    store, _ = get_index()
    dest = tmp / "roundtrip.json"
    store.save(dest)
    loaded = VectorStore.load(dest)
    assert loaded.model_name == store.model_name and loaded.dim == store.dim
    assert loaded.chunks == store.chunks, "Chunk 元数据应完全一致"
    assert loaded.as_matrix().tolist() == store.as_matrix().tolist(), "向量矩阵应完全一致"

    bad = tmp / "broken.json"
    bad.write_text("{not json", encoding="utf-8")
    try:
        VectorStore.load(bad)
        raise AssertionError("损坏 JSON 应抛 ValueError")
    except ValueError:
        pass

    data = json.loads(dest.read_text(encoding="utf-8"))
    data["version"] = 999
    (tmp / "bad_version.json").write_text(json.dumps(data), encoding="utf-8")
    try:
        VectorStore.load(tmp / "bad_version.json")
        raise AssertionError("版本不符应抛 ValueError")
    except ValueError:
        pass

    data["version"] = VectorStore.INDEX_VERSION
    data["items"][0]["embedding"] = data["items"][0]["embedding"][:-1]
    (tmp / "bad_dim.json").write_text(json.dumps(data), encoding="utf-8")
    try:
        VectorStore.load(tmp / "bad_dim.json")
        raise AssertionError("维度不匹配应抛 ValueError")
    except ValueError:
        pass
    print(f"  {PASS} round-trip 全一致，损坏/版本/维度三类坏文件均被拒绝")


def test_cache_and_rebuild(monkeypatch):
    """缓存复用与强制重建：服务重启读盘，文档更新才重建。"""
    print("\n=== 3. 缓存复用与强制重建 ===")
    get_index()  # 确保已落盘到 data/index/store.json
    assert pipeline.INDEX_PATH.exists(), "get_index 应自动落盘"
    assert not any(pipeline.INDEX_PATH.parent.glob("*.tmp")), "索引目录不应有 .tmp 残留"

    calls = {"n": 0}
    orig_build = pipeline.build_rag_index

    def counting_build():
        calls["n"] += 1
        return orig_build()

    monkeypatch.setattr(pipeline, "build_rag_index", counting_build)
    pipeline._INDEX = None  # 模拟服务重启：内存缓存清空
    store, provider = get_index()
    assert calls["n"] == 0, f"已有磁盘索引时不应重建，实际重建 {calls['n']} 次"
    assert len(store) == 14 and store.model_name == provider.model_name

    rebuild_index()
    assert calls["n"] == 1, f"rebuild_index 应强制重建 1 次，实际 {calls['n']}"
    print(f"  {PASS} 重启读盘 0 次重建，rebuild_index 强制重建 1 次（{len(store)} 条）")


def test_budget():
    """TODO ③：字数预算、重编 rank 与 SSE 接线。"""
    print("\n=== 4. 字数预算与 SSE 接线 ===")
    hits = [
        RetrievalHit(
            chunk=Chunk(text="字" * 40, source="a.md", title="A", chunk_id=f"a.md#{i}"),
            score=0.9 - i * 0.1,
            rank=i + 1,
        )
        for i in range(3)
    ]
    kept = budget_hits(hits, max_chars=90)
    assert len(kept) == 2 and [h.rank for h in kept] == [1, 2], "预算 90 应保留 2 条并重编 rank"
    assert [h.chunk.chunk_id for h in kept] == ["a.md#0", "a.md#1"]
    assert len(budget_hits(hits, max_chars=10)) == 1, "超预算也应至少保留第 1 条"
    assert len(budget_hits([], max_chars=90)) == 0
    try:
        budget_hits(hits, max_chars=0)
        raise AssertionError("max_chars <= 0 应抛 ValueError")
    except ValueError:
        pass

    store, provider = get_index()
    narrow = retrieve_context("怎么登录", store, provider, top_k=3, max_chars=150)
    wide = retrieve_context("怎么登录", store, provider, top_k=3, max_chars=700)
    assert len(narrow.hits) == 1 and [h.rank for h in narrow.hits] == [1]
    assert len(wide.hits) == 3 and [h.rank for h in wide.hits] == [1, 2, 3]
    assert sum(len(h.chunk.text) for h in narrow.hits) <= 150
    assert sum(len(h.chunk.text) for h in wide.hits) <= 700
    assert "[1]" in narrow.text and "[2]" not in narrow.text

    app.dependency_overrides[rate_limit_dependency] = lambda: None
    orig = llm_client.has_api_key
    llm_client.has_api_key = lambda: False
    try:
        client = TestClient(app)
        r = client.post(
            "/chat/stream",
            json={"message": "怎么登录？", "use_rag": True, "max_context_chars": 150},
            headers=auth_headers(**{"X-Forwarded-For": "198.51.100.31"}),
        )
        assert r.status_code == 200
        assert "rag_hits=1" in r.text, r.text.splitlines()[0]
        assert client.post(
            "/chat/stream",
            json={"message": "怎么登录？", "use_rag": True, "max_context_chars": 50},
            headers=auth_headers(**{"X-Forwarded-For": "198.51.100.31"}),
        ).status_code == 422
    finally:
        llm_client.has_api_key = orig
        app.dependency_overrides.pop(rate_limit_dependency, None)
    print(f"  {PASS} 预算 150→1 块、700→3 块，rank 重编连续，[META] rag_hits 同步，非法预算 422")


def test_cost_contrast_if_key():
    """有 key 时真实对照：预算调小应让 [USAGE].prompt 明显下降。"""
    print("\n=== 5. 真实成本对照 ===")
    if not llm_client.has_api_key():
        print("  - 未配置 DEEPSEEK_API_KEY，跳过真实调用（不花 token）")
        return
    app.dependency_overrides[rate_limit_dependency] = lambda: None
    try:
        client = TestClient(app)
        headers = auth_headers(**{"X-Forwarded-For": "198.51.100.32"})
        results = {}
        for budget in (150, 1200):
            r = client.post(
                "/chat/stream",
                json={"message": "怎么登录？", "use_rag": True, "max_context_chars": budget},
                headers=headers,
            )
            assert r.status_code == 200
            meta = next(line for line in r.text.splitlines() if line.startswith("data: [META] "))
            usage = next(
                (line for line in r.text.splitlines() if line.startswith("data: [USAGE] ")),
                "",
            )
            results[budget] = (meta, usage)
            print(f"      budget={budget:4d} | {meta[6:]}")
            print(f"                     | {usage[6:]}")
        assert results[150][0] != results[1200][0], "不同预算应命中不同资料块数"
        print(f"  {PASS} 预算参数真实控制注入量（具体 prompt/cost 见上）")
    finally:
        app.dependency_overrides.pop(rate_limit_dependency, None)


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_save(tmp)
        test_load(tmp)
    # 用 unittest.mock 风格的轻量 monkeypatch（无需 pytest）
    class Monkeypatch:
        def __init__(self):
            self._saved = {}

        def setattr(self, obj, name, value):
            self._saved[(obj, name)] = getattr(obj, name)
            setattr(obj, name, value)

        def undo(self):
            for (obj, name), value in self._saved.items():
                setattr(obj, name, value)

    mp = Monkeypatch()
    try:
        test_cache_and_rebuild(mp)
    finally:
        mp.undo()
    test_budget()
    test_cost_contrast_if_key()
    print("\nD27 全部验收通过 ✓")


if __name__ == "__main__":
    main()
