"""D28 阶段 2 综合验收：D21~D27 RAG 全链路 + 阶段 0/1 回归保护。

运行：
    .venv/Scripts/python.exe examples/test_d28_stage2.py

设计原则（与 examples/test_d20_stage1.py 一致）：
    - 核心契约全部本地验证（假流 / 磁盘索引 / 离线 Evals），不依赖网络、不花 token、可重复跑
    - 检测到 DEEPSEEK_API_KEY 时，最后真跑一轮「有依据带引用 + 无依据拒答」综合场景
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import app.llm_client as llm_client  # noqa: E402
import app.main as main_mod  # noqa: E402
from app.main import app, event_stream  # noqa: E402
from app.prompts import PROMPTS, build_messages  # noqa: E402
from app.rag import pipeline  # noqa: E402
from app.rag.chunker import chunk_documents  # noqa: E402
from app.rag.embedding import cosine_similarity  # noqa: E402
from app.rag.loader import load_documents  # noqa: E402
from app.rag.eval import evaluate_retrieval, format_report, load_eval_questions  # noqa: E402
from app.rag.pipeline import budget_hits, get_index, rebuild_index, retrieve_context  # noqa: E402
from app.rag.reranker import rerank  # noqa: E402
from app.rag.retriever import Retriever  # noqa: E402
from app.rag.vectorstore import VectorStore  # noqa: E402
from app.ratelimit import limiter, rate_limit_dependency  # noqa: E402
from app.session import SESSIONS, get_history  # noqa: E402
from app.tools import execute_tool  # noqa: E402

app.dependency_overrides[rate_limit_dependency] = lambda: None

PASS = "✓"
QUESTIONS = Path(__file__).resolve().parent / "eval_questions.json"
TOKEN = None


def login_token() -> str:
    global TOKEN
    if TOKEN is None:
        client = TestClient(app)
        r = client.post("/login", json={"username": "alice", "password": "alice123"})
        assert r.status_code == 200
        TOKEN = r.json()["access_token"]
    return TOKEN


def auth_headers(**extra) -> dict:
    return {"Authorization": f"Bearer {login_token()}", **extra}


def sse_body(text: str, strip_events: tuple[str, ...] = ("[META]", "[USAGE]", "[ERROR]", "[DONE]")) -> str:
    """SSE 正文一行一个 token，必须无分隔符拼接（D25 踩过 "\\n".join 拆断 [1] 的坑）。"""
    return "".join(
        line[6:]
        for line in text.splitlines()
        if line.startswith("data: ") and not line.startswith(tuple(f"data: {e}" for e in strip_events))
    )


def test_docs_and_chunks():
    """D21：文档加载 + 滑动窗口切分。"""
    print("=== 1. 知识库与切分（D21）===")
    docs = load_documents()
    assert {d["source"] for d in docs} == {
        "api_guide.md", "product_policy.md", "faq.md"
    }, f"知识库文档异常：{[d['source'] for d in docs]}"
    assert all(d["title"] and d["text"].strip() for d in docs), "标题或正文缺失"

    chunks = chunk_documents(docs, chunk_size=120, overlap=30)
    assert len(chunks) == 14, f"期望 14 块，实际 {len(chunks)}"
    assert len({c.chunk_id for c in chunks}) == len(chunks), "chunk_id 不唯一"
    assert all(c.source and c.title and c.text.strip() for c in chunks), "Chunk 元数据不完整"
    # overlap 验证：同一文档相邻两块存在重叠片段
    api_chunks = [c.text for c in chunks if c.source == "api_guide.md"]
    assert any(api_chunks[i][-15:] in api_chunks[i + 1] for i in range(len(api_chunks) - 1)), (
        "相邻块应存在 overlap"
    )
    print(f"  {PASS} 3 篇文档 → {len(chunks)} 个 chunk，chunk_id 唯一、overlap=30 生效")


def test_embedding_store_persistence(tmp: Path):
    """D22 / D23 / D27：向量化、兼容校验、索引落盘与重启复用。"""
    print("\n=== 2. 向量化、向量库与持久化（D22/D23/D27）===")
    store, provider = get_index()
    assert provider.model_name == "hash-char-ngram-128" and provider.dim == 128
    assert len(store) == 14 and store.model_name == provider.model_name
    assert store.as_matrix().shape == (14, 128)
    # 归一化自检：同向量余弦=1，单位向量模长≈1
    one = provider.embed(["怎么登录"])[0]
    assert abs(sum(x * x for x in one) ** 0.5 - 1.0) < 1e-6
    assert abs(cosine_similarity(one, one) - 1.0) < 1e-6
    # 维度/模型不兼容必须被拒绝
    from types import SimpleNamespace

    try:
        store.check_compatible(SimpleNamespace(model_name="other-embed", dim=512))
        raise AssertionError("不同 Embedding 实现应拒绝混用")
    except ValueError:
        pass

    dest = tmp / "nested" / "store.json"
    assert store.save(dest) == dest and dest.exists()
    assert not dest.with_suffix(".json.tmp").exists(), "原子写不应残留 .tmp"
    loaded = VectorStore.load(dest)
    assert loaded.chunks == store.chunks
    assert loaded.as_matrix().tolist() == store.as_matrix().tolist()
    data = json.loads(dest.read_text(encoding="utf-8"))
    assert data["version"] == VectorStore.INDEX_VERSION and len(data["items"]) == 14

    for name, mutate in (
        ("broken", lambda d: None),
        ("bad_version", lambda d: d.update(version=999)),
        ("bad_dim", lambda d: d["items"][0]["embedding"].pop()),
    ):
        bad = tmp / f"{name}.json"
        payload = "{not json" if name == "broken" else json.loads(json.dumps(data))
        if name != "broken":
            mutate(payload)
        bad.write_text(payload if name == "broken" else json.dumps(payload), encoding="utf-8")
        try:
            VectorStore.load(bad)
            raise AssertionError(f"{name} 应被 load 拒绝")
        except (ValueError, json.JSONDecodeError):
            pass

    # 服务重启语义：清空内存缓存后应直接读盘，不重新构建索引
    assert pipeline.INDEX_PATH.exists(), "get_index 应自动把索引落盘"
    assert not any(pipeline.INDEX_PATH.parent.glob("*.tmp")), "索引目录不应有 .tmp 残留"
    calls = {"n": 0}
    orig_build = pipeline.build_rag_index

    def counting_build():
        calls["n"] += 1
        return orig_build()

    pipeline.build_rag_index = counting_build
    pipeline._INDEX = None
    try:
        store2, _ = get_index()
        assert calls["n"] == 0, f"已有磁盘索引时不应重建，实际 {calls['n']} 次"
        assert len(store2) == 14
        rebuild_index()
        assert calls["n"] == 1, f"rebuild_index 应强制重建 1 次，实际 {calls['n']} 次"
    finally:
        pipeline.build_rag_index = orig_build
    print(f"  {PASS} 128 维归一化、坏文件三类拒绝、重启读盘 0 重建、强制重建 1 次")


def test_retrieve_rerank_budget():
    """D23 / D24 / D27：高召回 → 重排 → 字数预算。"""
    print("\n=== 3. 召回、重排与字数预算（D23/D24/D27）===")
    store, provider = get_index()
    all_hits = Retriever(store, provider, top_k=len(store)).retrieve("怎么登录")
    assert len(all_hits) == 14 and all(h.rank == i + 1 for i, h in enumerate(all_hits))
    ranked = rerank("怎么登录", all_hits, top_k=3)
    assert ranked[0].chunk.chunk_id == "api_guide.md#0", f"重排 Top-1 异常：{ranked[0].chunk.chunk_id}"
    assert all(h.rank == i + 1 for i, h in enumerate(ranked)), "rank 应从 1 连续编号"

    kept = budget_hits(ranked, max_chars=150)
    assert len(kept) == 1 and [h.rank for h in kept] == [1], "预算 150 应只保留第 1 块"
    assert len(budget_hits(ranked, max_chars=10)) == 1, "超预算至少保留第 1 块"
    try:
        budget_hits(ranked, max_chars=0)
        raise AssertionError("max_chars <= 0 应抛 ValueError")
    except ValueError:
        pass

    narrow = retrieve_context("怎么登录", store, provider, top_k=3, max_chars=150)
    wide = retrieve_context("怎么登录", store, provider, top_k=3, max_chars=700)
    assert len(narrow.hits) == 1 and len(wide.hits) == 3
    assert sum(len(h.chunk.text) for h in narrow.hits) <= 150
    assert sum(len(h.chunk.text) for h in wide.hits) <= 700
    assert "[1]" in narrow.text and "[2]" not in narrow.text
    assert retrieve_context("", store, provider) == pipeline.RAGContext(text="", hits=[])
    print(f"  {PASS} 全库 14 条召回 → Top-1={ranked[0].chunk.chunk_id}，预算 150→1 块 / 700→3 块")


def test_offline_evals():
    """D26：离线检索评估与重排 A/B 量化。"""
    print("\n=== 4. 离线 Evals 与重排 A/B（D26）===")
    cases = load_eval_questions(QUESTIONS)
    assert sum(c.answerable for c in cases) == 10
    assert sum(not c.answerable for c in cases) == 3
    store, provider = get_index()
    raw = evaluate_retrieval(cases, store, provider, top_k=3, mode="raw")
    rr = evaluate_retrieval(cases, store, provider, top_k=3, mode="rerank")
    print("      " + format_report(rr).splitlines()[0])
    assert abs(raw.metrics.recall_at_k - rr.metrics.recall_at_k) < 1e-9
    assert rr.metrics.recall_at_k == 1.0 and rr.metrics.hit_rate == 1.0
    assert rr.metrics.top1_accuracy >= 0.8 and rr.metrics.mrr >= 0.9
    assert rr.metrics.top1_accuracy > raw.metrics.top1_accuracy, "重排应提升 Top-1"
    assert rr.metrics.mrr > raw.metrics.mrr, "重排应提升 MRR"
    assert len(rr.per_case) == 13 and len(rr.unanswerable_max_scores) == 3
    print(
        f"  {PASS} recall@3=1.000；"
        f"Top-1 {raw.metrics.top1_accuracy:.3f}→{rr.metrics.top1_accuracy:.3f}，"
        f"MRR {raw.metrics.mrr:.3f}→{rr.metrics.mrr:.3f}"
    )


async def test_sse_end_to_end():
    """D25 / D27：Prompt 注入、SSE 接线、context 透传与向后兼容。"""
    print("\n=== 5. RAG Prompt 注入与 SSE 端到端（D25/D27）===")
    assert "rag" in PROMPTS
    sys_msg = PROMPTS["rag"].system
    assert all(k in sys_msg for k in ("角色", "任务", "约束", "格式", "知识库"))
    base = build_messages("怎么登录", persona="rag")
    ctx_msg = build_messages("怎么登录", persona="rag", context="[1] 登录资料")
    assert [m["role"] for m in base] == ["system", "user"]
    assert [m["role"] for m in ctx_msg] == ["system", "system", "user"]
    assert "[1] 登录资料" in ctx_msg[1]["content"] and ctx_msg[-1] == base[-1]
    assert build_messages("hi", context="  ") == build_messages("hi")

    # 用假 stream_chat 捕获 event_stream 真正传给 LLM 的参数，不花 token
    captured: dict = {}
    orig_chat_fn = main_mod.stream_chat
    orig_has_key = llm_client.has_api_key

    async def fake_stream_chat(message, temperature, **kwargs):
        captured.update(kwargs)
        captured["message"] = message
        yield "带引用的回答"

    main_mod.stream_chat = fake_stream_chat
    llm_client.has_api_key = lambda: True
    try:
        events = [
            e.strip()
            async for e in event_stream("怎么登录？", 0.7, "alice", use_rag=True, max_context_chars=150)
        ]
        assert events[0].startswith("data: [META] ")
        for field in ("persona=rag", "use_rag=1", "rag_hits=1"):
            assert field in events[0], f"[META] 缺 {field}：{events[0]}"
        assert events[-1] == "data: [DONE]"
        assert sse_body("\n".join(events)) == "带引用的回答"
        assert captured.get("persona") == "rag"
        assert captured.get("context", "").startswith("[1]（来源：")
        assert "[2]" not in captured.get("context", ""), "预算 150 后不应注入第 2 块"

        # 关闭 RAG：零检索开销、不传 context、保持默认 persona
        captured.clear()
        SESSIONS.clear()
        events2 = [e.strip() async for e in event_stream("你好", 0.7, "alice", use_rag=False)]
        assert "use_rag=0" in events2[0] and "rag_hits=0" in events2[0]
        assert "persona=default" in events2[0]
        assert "context" not in captured
        sid = events2[0].split("session_id=")[1].split()[0]
        assert len(get_history(sid)) == 2, "单轮问答应写回会话历史"
    finally:
        main_mod.stream_chat = orig_chat_fn
        llm_client.has_api_key = orig_has_key
    print(f"  {PASS} [META] 回显 rag_hits/persona，context 到达 LLM，关闭 RAG 零注入")


async def test_stage01_regression():
    """阶段 0/1 回归保护：鉴权、限流、参数校验、错误信封、工具、模型别名。"""
    print("\n=== 6. 阶段 0/1 回归保护 ===")
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok", "version": "0.1.0"}
    r = client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 401 and r.headers.get("www-authenticate") == "Bearer"
    assert "request_id" in r.json()
    assert client.post("/login", json={"username": "alice", "password": "wrong"}).status_code == 401

    orig_has_key = llm_client.has_api_key
    llm_client.has_api_key = lambda: False
    try:
        r = client.post(
            "/chat/stream",
            json={"message": "hi", "top_k": 0},
            headers=auth_headers(**{"X-Forwarded-For": "198.51.100.61"}),
        )
        assert r.status_code == 422 and r.json()["code"] == "VALIDATION_ERROR"
        assert client.post(
            "/chat/stream",
            json={"message": "hi", "max_context_chars": 50},
            headers=auth_headers(**{"X-Forwarded-For": "198.51.100.61"}),
        ).status_code == 422

        # 放开限流 override，验证每 IP 每分钟 5 次
        app.dependency_overrides.pop(rate_limit_dependency, None)
        limiter.reset()
        try:
            headers = auth_headers(**{"X-Forwarded-For": "203.0.113.199"})
            codes = [client.post("/chat/stream", json={"message": "hi"}, headers=headers).status_code
                     for _ in range(6)]
            assert codes == [200] * 5 + [429], f"限流未按预期生效：{codes}"
            assert "Retry-After" in client.post(
                "/chat/stream", json={"message": "hi"}, headers=headers
            ).headers
        finally:
            limiter.reset()
            app.dependency_overrides[rate_limit_dependency] = lambda: None

        # 流内错误仍以 [ERROR] + [DONE] 收尾，不污染会话历史
        orig_stream_chat = main_mod.stream_chat

        async def failing_stream(*args, **kwargs):
            yield "半截内容"
            raise llm_client.LLMError("模拟上游失败", retryable=False)

        main_mod.stream_chat = failing_stream
        try:
            SESSIONS.clear()
            events = [e.strip() async for e in event_stream("你好", 0.7, "alice")]
            assert any("[ERROR] code=LLM_ERROR" in e for e in events)
            assert events[-1] == "data: [DONE]"
            sid = events[0].split("session_id=")[1].split()[0]
            assert get_history(sid) == []
        finally:
            main_mod.stream_chat = orig_stream_chat
    finally:
        llm_client.has_api_key = orig_has_key
    assert json.loads(execute_tool("get_order_status", '{"order_id":"a1002"}'))["status"] == "待付款"
    print(f"  {PASS} 401/422/429、request_id、[ERROR] 兜底、订单工具均正常")


def test_real_rag_conversation():
    """有 key 时真实 DeepSeek 综合场景：带引用回答 + 无依据拒答 + [USAGE]。"""
    if not llm_client.has_api_key():
        print("\n=== 7. 真实 DeepSeek RAG 综合场景：跳过（未设 key）===")
        return
    print("\n=== 7. 真实 DeepSeek RAG 综合场景 ===")
    client = TestClient(app)
    headers = auth_headers(**{"X-Forwarded-For": "198.51.100.77"})

    def ask(message: str) -> tuple[str, str, str, str]:
        r = client.post("/chat/stream", json={"message": message, "use_rag": True}, headers=headers)
        assert r.status_code == 200, f"HTTP {r.status_code}"
        assert "[ERROR]" not in r.text, f"流内报错：{r.text}"
        lines = [x.strip() for x in r.text.splitlines() if x.strip()]
        assert lines[0].startswith("data: [META] ")
        assert lines[-1] == "data: [DONE]"
        assert lines[-2].startswith("data: [USAGE] "), "缺少 [USAGE]"
        return lines[0], sse_body(r.text), lines[-2], r.headers.get("content-type", "")

    meta1, body1, usage1, ctype = ask("签收后多久可以申请无理由退货？")
    assert "text/event-stream" in ctype
    assert "rag_hits=3" in meta1 and "persona=rag" in meta1
    assert "[1]" in body1 or "[2]" in body1 or "[3]" in body1, f"回答缺引用：{body1}"
    assert "7" in body1, f"回答未覆盖核心事实：{body1}"

    meta2, body2, usage2, _ = ask("公司年会什么时候举办？")
    assert any(k in body2 for k in ("知识库", "资料", "未找到", "没有相关", "未提及")), (
        f"知识库外问题应拒答：{body2}"
    )
    print(f"      有依据：{body1[:140]}\n      {usage1[6:]}")
    print(f"      无依据：{body2[:140]}\n      {usage2[6:]}")
    print(f"  {PASS} 引用回答 + 无依据拒答 + [USAGE] 全链路通过")


async def main():
    with tempfile.TemporaryDirectory() as td:
        test_docs_and_chunks()
        test_embedding_store_persistence(Path(td))
    test_retrieve_rerank_budget()
    test_offline_evals()
    await test_sse_end_to_end()
    await test_stage01_regression()
    test_real_rag_conversation()
    print("\n阶段 2 综合验收全部通过 ✓")


if __name__ == "__main__":
    asyncio.run(main())
