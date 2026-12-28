"""D26 验收：建立可复现的 RAG 评估体系（检索层 + 生成层）。

先补齐 app/rag/eval.py 的 TODO ①②，再跑：
    .venv/Scripts/python.exe examples/d26_eval_practice.py

默认全部本地跑（不花 token）；若已配置 DEEPSEEK_API_KEY，第 5 项会抽样做真实生成评估。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm_client  # noqa: E402
from app.rag.chunker import Chunk  # noqa: E402
from app.rag.eval import (  # noqa: E402
    evaluate_generation,
    evaluate_retrieval,
    format_report,
    load_eval_questions,
    recall_at_k,
)
from app.rag.pipeline import get_index  # noqa: E402
from app.rag.retriever import RetrievalHit  # noqa: E402

PASS = "✓"
QUESTIONS = Path(__file__).resolve().parent / "eval_questions.json"


def fake_hits() -> list[RetrievalHit]:
    """构造可控的假命中，用来验证 recall_at_k 的数学语义。"""
    specs = [
        ("a.md", 1, 0.9),
        ("b.md", 2, 0.8),
        ("a.md", 3, 0.7),
        ("c.md", 4, 0.6),
    ]
    return [
        RetrievalHit(
            chunk=Chunk(text="x", source=src, title="t", chunk_id=f"{src}#{rank}"),
            score=score,
            rank=rank,
        )
        for src, rank, score in specs
    ]


def test_question_set():
    """题库完整性与结构校验。"""
    print("=== 1. 评测题库 ===")
    cases = load_eval_questions(QUESTIONS)
    answerable = [c for c in cases if c.answerable]
    unanswerable = [c for c in cases if not c.answerable]
    assert len(answerable) == 10 and len(unanswerable) == 3, "应为 10 道有依据 + 3 道无依据"
    store, _ = get_index()
    known_sources = {c.source for c in store.chunks}
    for c in cases:
        assert c.id and c.question, f"题目字段缺失：{c}"
        assert set(c.expected_sources) <= known_sources, f"{c.id} 期望来源不在知识库中"
    print(f"  {PASS} 共 {len(cases)} 题（有依据 10 / 无依据 3），期望来源均真实存在")


def test_recall_at_k():
    """TODO ①：recall@k / hit@k / first_hit_rank 数学语义。"""
    print("\n=== 2. recall_at_k 数学语义 ===")
    hits = fake_hits()
    r, hit, rank = recall_at_k(hits, ("a.md", "b.md"), k=2)
    assert r == 1.0 and hit is True and rank == 1, (r, hit, rank)

    r, hit, rank = recall_at_k(hits, ("a.md", "c.md"), k=3)
    assert r == 0.5 and hit is True and rank == 1, (r, hit, rank)

    r, hit, rank = recall_at_k(hits, ("c.md",), k=3)
    assert r == 0.0 and hit is False and rank is None, (r, hit, rank)

    assert recall_at_k(hits, ("a.md",), k=0) == (0.0, False, None)
    assert recall_at_k([], ("a.md",), k=3) == (0.0, False, None)
    assert recall_at_k(hits, (), k=3) == (0.0, False, None)
    print(f"  {PASS} 全命中=1.0、部分命中=0.5、未命中=0.0，k=0/空输入安全")


def test_retrieval_eval():
    """TODO ②：全量离线评估 + 失败样例定位。"""
    print("\n=== 3. 全量检索评估（rerank 模式）===")
    cases = load_eval_questions(QUESTIONS)
    store, provider = get_index()
    report = evaluate_retrieval(cases, store, provider, top_k=3, mode="rerank")
    print(format_report(report))
    m = report.metrics
    assert m.answered == 10 and m.unanswerable == 3
    assert m.recall_at_k == 1.0 and m.hit_rate == 1.0, "Hash 版在 source 粒度应全部召回"
    assert m.top1_accuracy >= 0.8 and m.mrr >= 0.9, (m.top1_accuracy, m.mrr)
    assert len(report.per_case) == len(cases)
    assert len(report.unanswerable_max_scores) == 3
    print(f"  {PASS} 指标与逐题明细完整，失败样例 {len(report.failures)} 条")


def test_ab_rerank_value():
    """A/B 对比：量化 D24 重排带来的 Top-1 / MRR 提升。"""
    print("\n=== 4. A/B 对比：纯向量召回 vs 重排 ===")
    cases = load_eval_questions(QUESTIONS)
    store, provider = get_index()
    raw = evaluate_retrieval(cases, store, provider, top_k=3, mode="raw")
    rr = evaluate_retrieval(cases, store, provider, top_k=3, mode="rerank")
    assert abs(raw.metrics.recall_at_k - rr.metrics.recall_at_k) < 1e-9, "高召回阶段结果应一致"
    assert rr.metrics.top1_accuracy > raw.metrics.top1_accuracy, "重排应提升 Top-1"
    assert rr.metrics.mrr > raw.metrics.mrr, "重排应提升 MRR"
    print(
        f"      纯召回 Top-1={raw.metrics.top1_accuracy:.3f} MRR={raw.metrics.mrr:.3f} → "
        f"重排 Top-1={rr.metrics.top1_accuracy:.3f} MRR={rr.metrics.mrr:.3f}"
    )
    print(f"  {PASS} 重排价值被客观指标量化（不是靠肉眼感觉）")


def test_generation_if_key():
    """有 key 时抽样做真实生成评估（引用率 / 拒答率 / 成本）。"""
    print("\n=== 5. 真实生成层抽样评估 ===")
    if not llm_client.has_api_key():
        print("  - 未配置 DEEPSEEK_API_KEY，跳过真实调用（不花 token）")
        return
    cases = load_eval_questions(QUESTIONS)
    sample_ids = {"Q01", "Q06", "Q09", "N01", "N02"}
    sample = [c for c in cases if c.id in sample_ids]
    result = evaluate_generation(sample, top_k=3)
    assert result["citation_rate"] == 1.0, f"有依据题应全部带引用：{result['details']}"
    assert result["refusal_rate"] == 1.0, f"无依据题应全部拒答：{result['details']}"
    print(
        f"      引用率={result['citation_rate']:.1%}  拒答率={result['refusal_rate']:.1%}  "
        f"抽样成本=¥{result['total_cost']:.6f}"
    )
    for d in result["details"]:
        print(f"      {d['id']} {'OK' if d['ok'] else 'MISS'} ¥{d['cost']:.6f} | {d['answer'][:70]}")
    print(f"  {PASS} 引用率与拒答率均达标")


def main():
    test_question_set()
    test_recall_at_k()
    test_retrieval_eval()
    test_ab_rerank_value()
    test_generation_if_key()
    print("\nD26 全部验收通过 ✓")


if __name__ == "__main__":
    main()
