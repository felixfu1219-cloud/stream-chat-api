"""D26: RAG 评估体系 —— 用可复现的指标代替"感觉回答得还行"。

评估分两层，职责分明：
    1. 检索层（离线、零 token）：recall@k / hit@k / Top-1 / MRR
       回答"正确答案有没有被检索到、排得够不够靠前"。
    2. 生成层（可选、需 key）：引用率 / 无依据题拒答率 / 成本
       回答"模型有没有照着资料答、有没有编造"。

为什么两层都要测？
    D23-D24 证明了"召回得分排第 12 的正确答案，重排后能到 Top-1"；
    D25 证明了"即使检索给了相关资料，知识库外的问题仍要靠 Prompt 约束拒答"。
    只测其中一层，都看不到另一层的问题。

指标定义（以 expected_sources 为判定依据，source 级）：
    recall@k  = |期望来源集合 ∩ Top-K 命中的来源集合| / |期望来源集合|
    hit@k     = Top-K 中至少命中一个期望来源（0/1）
    Top-1     = 第 1 条命中即正确（0/1，对重排质量最敏感）
    MRR       = 第一个命中排名 r 的倒数 1/r，全未命中记 0，取全题平均
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from app.rag.embedding import EmbeddingProvider
from app.rag.pipeline import retrieve_context
from app.rag.reranker import rerank
from app.rag.retriever import RetrievalHit, Retriever
from app.rag.vectorstore import VectorStore

REFUSAL_KEYWORDS = ("知识库", "资料", "未找到", "没有相关", "未提及")
CITATION_PATTERN = re.compile(r"\[\d+\]")
# SSE 控制事件前缀：只有这些行不算正文。
# 不能笼统地用 "data: [" 判断——模型可能把引用 "[1]" 的 "[" 单独流成一个 token。
SSE_EVENT_PREFIXES = ("data: [META]", "data: [USAGE]", "data: [ERROR]", "data: [DONE]")


@dataclass(frozen=True)
class EvalCase:
    """一道评测题：有依据题给 expected_sources，无依据题给空列表。"""

    id: str
    question: str
    answerable: bool
    expected_sources: tuple[str, ...]
    expected_keywords: tuple[str, ...] = ()
    reference: str = ""


@dataclass(frozen=True)
class RetrievalMetrics:
    """检索层汇总指标。"""

    recall_at_k: float
    hit_rate: float
    top1_accuracy: float
    mrr: float
    answered: int
    unanswerable: int


@dataclass(frozen=True)
class EvalReport:
    """一次检索评估的完整结果，含每题明细与失败样例。"""

    metrics: RetrievalMetrics
    top_k: int
    mode: str
    per_case: list[dict]
    failures: list[str]
    unanswerable_max_scores: list[float]


def load_eval_questions(path: str | Path) -> list[EvalCase]:
    """从 JSON 文件加载题库，校验字段合法性。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cases: list[EvalCase] = []
    for item in raw:
        answerable = bool(item["answerable"])
        sources = tuple(item.get("expected_sources") or ())
        if answerable and not sources:
            raise ValueError(f"{item['id']}: 有依据题必须声明 expected_sources")
        if not answerable and sources:
            raise ValueError(f"{item['id']}: 无依据题的 expected_sources 应为空")
        cases.append(
            EvalCase(
                id=item["id"],
                question=item["question"],
                answerable=answerable,
                expected_sources=sources,
                expected_keywords=tuple(item.get("expected_keywords") or ()),
                reference=item.get("reference", ""),
            )
        )
    return cases


def recall_at_k(
    hits: list[RetrievalHit],
    expected_sources: tuple[str, ...],
    k: int,
) -> tuple[float, bool, int | None]:
    """计算单题的 (recall@k, hit@k, first_hit_rank)。"""
    expected = set(expected_sources)
    if not expected or k <= 0:
        return 0.0, False, None

    top = hits[:k]
    matched = expected & {h.chunk.source for h in top}
    first_rank: int | None = None
    for hit in top:
        if hit.chunk.source in expected:
            first_rank = hit.rank
            break
    return len(matched) / len(expected), bool(matched), first_rank


def evaluate_retrieval(
    cases: list[EvalCase],
    store: VectorStore,
    provider: EmbeddingProvider,
    top_k: int = 3,
    mode: str = "rerank",
) -> EvalReport:
    """逐题检索并汇总指标；mode 取 'rerank' 或 'raw'（用于 A/B 对比）。"""
    if mode not in ("rerank", "raw"):
        raise ValueError(f"未知 mode：{mode}（可选 rerank / raw）")
    if top_k <= 0:
        raise ValueError("top_k 必须为正整数")

    recall_sum = 0.0
    hit_count = 0
    top1_count = 0
    mrr_sum = 0.0
    answered = 0
    unanswerable = 0
    per_case: list[dict] = []
    failures: list[str] = []
    unanswerable_max_scores: list[float] = []

    for case in cases:
        # 高召回：先取全库，再按需重排（和 D25 的 pipeline 保持一致）
        all_hits = Retriever(store, provider, top_k=len(store)).retrieve(case.question)
        hits = rerank(case.question, all_hits, top_k=top_k) if mode == "rerank" else all_hits[:top_k]

        if not case.answerable:
            unanswerable += 1
            max_score = all_hits[0].score if all_hits else 0.0
            unanswerable_max_scores.append(round(max_score, 4))
            per_case.append(
                {
                    "id": case.id,
                    "question": case.question,
                    "answerable": False,
                    "top": [h.chunk.chunk_id for h in hits],
                    "max_score": max_score,
                }
            )
            continue

        answered += 1
        recall, hit, first_rank = recall_at_k(hits, case.expected_sources, top_k)
        recall_sum += recall
        if hit:
            hit_count += 1
        if first_rank == 1:
            top1_count += 1
        if first_rank is not None:
            mrr_sum += 1.0 / first_rank

        per_case.append(
            {
                "id": case.id,
                "question": case.question,
                "answerable": True,
                "top": [h.chunk.chunk_id for h in hits],
                "recall": round(recall, 4),
                "first_rank": first_rank,
            }
        )
        if not hit:
            failures.append(
                f"{case.id}「{case.question}」Top-{top_k} 未命中 {list(case.expected_sources)}"
            )
        elif first_rank and first_rank > 1:
            failures.append(
                f"{case.id}「{case.question}」排第 {first_rank} 位（命中但非 Top-1）"
            )

    n = max(answered, 1)
    metrics = RetrievalMetrics(
        recall_at_k=recall_sum / n,
        hit_rate=hit_count / n,
        top1_accuracy=top1_count / n,
        mrr=mrr_sum / n,
        answered=answered,
        unanswerable=unanswerable,
    )
    return EvalReport(
        metrics=metrics,
        top_k=top_k,
        mode=mode,
        per_case=per_case,
        failures=failures,
        unanswerable_max_scores=unanswerable_max_scores,
    )


def format_report(report: EvalReport) -> str:
    """把评估报告格式化成适合打印的文本。"""
    m = report.metrics
    lines = [
        f"[mode={report.mode} top_k={report.top_k}] "
        f"recall@{report.top_k}={m.recall_at_k:.3f}  "
        f"hit@{report.top_k}={m.hit_rate:.3f}  "
        f"Top-1={m.top1_accuracy:.3f}  MRR={m.mrr:.3f}  "
        f"(有依据 {m.answered} / 无依据 {m.unanswerable})"
    ]
    for row in report.per_case:
        if row["answerable"]:
            lines.append(
                f"  {row['id']} hit_rank={row['first_rank']} "
                f"recall={row['recall']:.2f}  {row['question']} → {row['top'][0]}"
            )
        else:
            lines.append(
                f"  {row['id']} [无依据] max={row['max_score']:.4f}  "
                f"{row['question']} → {row['top'][0]}"
            )
    if report.failures:
        lines.append("  失败/待改进样例：" + "；".join(report.failures))
    if report.unanswerable_max_scores:
        lo, hi = min(report.unanswerable_max_scores), max(report.unanswerable_max_scores)
        lines.append(f"  无依据题最高相似度区间：{lo:.4f} ~ {hi:.4f}（仅作分布观察，不能单靠阈值拒答）")
    return "\n".join(lines)


def evaluate_generation(
    cases: list[EvalCase],
    *,
    top_k: int = 3,
) -> dict:
    """生成层评估（需 DEEPSEEK_API_KEY，会真实花 token）。

    通过 /chat/stream 发真实请求，统计：
        - 有依据题的引用率（回答含 [n]）
        - 无依据题的拒答率（回答含拒答关键词）
        - 累计 [USAGE] 成本
    """
    from fastapi.testclient import TestClient

    from app import llm_client
    from app.main import app
    from app.ratelimit import rate_limit_dependency

    app.dependency_overrides[rate_limit_dependency] = lambda: None
    try:
        client = TestClient(app)
        tok = client.post(
            "/login", json={"username": "alice", "password": "alice123"}
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}", "X-Forwarded-For": "198.51.100.77"}
        cited = 0
        refused = 0
        total_cost = 0.0
        details: list[dict] = []
        for case in cases:
            r = client.post(
                "/chat/stream",
                json={"message": case.question, "use_rag": True, "top_k": top_k},
                headers=headers,
            )
            assert r.status_code == 200, f"{case.id} 请求失败：{r.status_code}"
            # SSE 正文一行一个 token，必须无分隔符拼接（D25 踩过的坑）
            body = "".join(
                line[6:]
                for line in r.text.splitlines()
                if line.startswith("data: ") and not line.startswith(SSE_EVENT_PREFIXES)
            )
            usage_line = next(
                (line[6:] for line in r.text.splitlines() if line.startswith("data: [USAGE] ")),
                "",
            )
            cost_match = re.search(r"cost=([0-9.]+)", usage_line)
            cost = float(cost_match.group(1)) if cost_match else 0.0
            total_cost += cost

            if case.answerable:
                ok = bool(CITATION_PATTERN.search(body))
                cited += int(ok)
            else:
                ok = any(kw in body for kw in REFUSAL_KEYWORDS)
                refused += int(ok)
            details.append(
                {"id": case.id, "ok": ok, "cost": cost, "answer": body[:120]}
            )
        answered = sum(1 for c in cases if c.answerable)
        unanswerable = len(cases) - answered
        return {
            "citation_rate": cited / max(answered, 1),
            "refusal_rate": refused / max(unanswerable, 1),
            "total_cost": total_cost,
            "details": details,
        }
    finally:
        app.dependency_overrides.pop(rate_limit_dependency, None)
