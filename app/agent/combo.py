"""D32: 组合工具实战 —— 把阶段 2 的 RAG 检索封装成 Agent 工具，与订单工具协同。

典型问题：「订单 A1001 能退吗？」
    单靠订单工具只能知道「已发货」；单靠知识库只能知道「签收后 7 天内无理由退货」。
    正确答案需要两条事实拼起来：先查订单状态，再查售后政策，最后综合判断。

架构选择：
    - 不改默认 REGISTRY（阶段 1/2/3 既有验收里的工具清单契约保持原样，
      也避免真实模型在旧用例里改调新工具导致断言抖动）
    - 新增 SUPPORT_REGISTRY = 订单工具(ORDER_TOOL_SPEC) + search_knowledge(知识库工具)
    - search_knowledge 复用 app.rag.pipeline 的 get_index() / retrieve_context()：
      同一份索引、同一套「高召回 → 启发式重排 → 字数预算」，不重复造轮子
    - 工具返回结构化 JSON（rank/source/title/chunk_id/score/text + count），
      模型拿到的是「带出处的原文块」，便于在最终答复里标注依据
    - 无命中时返回 count=0 与 note，而不是抛错——让模型明确知道「知识库没有」，
      这也是阶段 2 拒答能力的工具化版本
"""

from __future__ import annotations

from typing import Any

from app.agent.registry import ToolRegistry, ToolSpec
from app.rag.pipeline import DEFAULT_MAX_CONTEXT_CHARS, get_index, retrieve_context
from app.tools import ORDER_TOOL_SPEC

DEFAULT_TOP_K = 3
MAX_TOP_K = 5
KNOWLEDGE_TOOL_NAME = "search_knowledge"


def search_knowledge(
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> dict[str, Any]:
    """检索售后/产品知识库（阶段 2 RAG 管线），返回结构化命中结果。

    - top_k 会被钳制在 [1, MAX_TOP_K]，防止模型传超大值把上下文撑爆
    - score 保留 4 位小数，text 为知识库原文块（供模型引用，不改写）
    """
    k = max(1, min(int(top_k), MAX_TOP_K))
    store, provider = get_index()
    ctx = retrieve_context(query, store, provider, top_k=k, max_chars=max_chars)
    hits: list[dict[str, Any]] = [
        {
            "rank": h.rank,
            "source": h.chunk.source,
            "title": h.chunk.title,
            "chunk_id": h.chunk.chunk_id,
            "score": round(float(h.score), 4),
            "text": h.chunk.text,
        }
        for h in ctx.hits
    ]
    result: dict[str, Any] = {"query": query, "count": len(hits), "hits": hits}
    if not hits:
        result["note"] = "知识库中未找到与查询相关的内容"
    return result


def _handle_search_knowledge(args: dict[str, Any]) -> dict[str, Any]:
    """ToolSpec handler：从已校验的参数里取 query / top_k。"""
    query = str(args.get("query", "")).strip()
    top_k = int(args.get("top_k", DEFAULT_TOP_K) or DEFAULT_TOP_K)
    return search_knowledge(query, top_k=top_k)


KNOWLEDGE_TOOL_SPEC = ToolSpec(
    name=KNOWLEDGE_TOOL_NAME,
    description=(
        "检索电商售后与配送政策知识库（退换货时限、退款到账、运费配送等）。"
        "涉及规则/政策问题时调用；返回带来源与原文的依据块"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "检索问题或关键词，如「签收后多久可以无理由退货」",
                "minLength": 2,
                "maxLength": 200,
            },
            "top_k": {
                "type": "integer",
                "description": f"返回条数，默认 {DEFAULT_TOP_K}，范围 1-{MAX_TOP_K}",
                "minimum": 1,
                "maximum": MAX_TOP_K,
            },
        },
        "required": ["query"],
    },
    handler=_handle_search_knowledge,
    timeout=3.0,  # 检索 + 重排是本地计算，但首次可能触发索引构建/落盘，略放宽
    side_effect=False,
)


def build_support_registry() -> ToolRegistry:
    """组合注册中心：订单状态查询 + 知识库检索（售后 Agent 的两件套）。"""
    registry = ToolRegistry()
    registry.register(ORDER_TOOL_SPEC)
    registry.register(KNOWLEDGE_TOOL_SPEC)
    return registry


# 模块级复用实例：注册信息不可变，供 D32 验收与后续 D33/D34 直接取用
SUPPORT_REGISTRY = build_support_registry()

__all__ = [
    "KNOWLEDGE_TOOL_NAME",
    "KNOWLEDGE_TOOL_SPEC",
    "SUPPORT_REGISTRY",
    "build_support_registry",
    "search_knowledge",
]
