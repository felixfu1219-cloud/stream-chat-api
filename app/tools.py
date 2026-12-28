"""D20-3 / D29: 客服工具集 —— 收编到 Agent 工具注册中心。

模型自己不能查数据库，它只会"提出请求"（tool_calls），
由我们的代码真正执行函数，再把结果以 role="tool" 消息回填给模型。

D29 改动：把工具定义与分发迁移到 app/agent/registry.py 的 ToolRegistry，
新增 REGISTRY / ToolSpec 注册语义；ORDERS / TOOLS / execute_tool 三个
阶段 1 的公开接口签名与返回值完全不变，历史回归零改动。
"""

import json

from app.agent.registry import ToolError, ToolRegistry, ToolSpec

# 模拟订单库：真实项目里这里是 DB 查询或内部 RPC
ORDERS: dict[str, dict] = {
    "A1001": {"item": "无线降噪耳机", "status": "已发货", "eta": "2026-12-27", "amount": 399},
    "A1002": {"item": "机械键盘", "status": "待付款", "eta": None, "amount": 299},
    "A1003": {"item": "保温杯", "status": "已签收", "eta": "2026-12-20", "amount": 89},
}


def _get_order_status(args: dict) -> dict:
    """查询模拟订单库，参数已由 ToolRegistry 校验。"""
    order_id = str(args.get("order_id", "")).strip().upper()
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": f"未找到订单 {order_id}，请核对订单号"}
    return {"order_id": order_id, **order}


# D29: 订单工具定义独立成常量，供 D32 组合注册中心（订单 + 知识库）复用
ORDER_TOOL_SPEC = ToolSpec(
    name="get_order_status",
    description="按订单号查询订单状态、商品名称、预计送达时间与金额",
    parameters={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "订单号，形如 A1001",
            },
        },
        "required": ["order_id"],
    },
    handler=_get_order_status,
    side_effect=False,
)

# 默认注册中心：D30 起 Agent 从这里取 schemas() 与 safe_call()
REGISTRY = ToolRegistry()
REGISTRY.register(ORDER_TOOL_SPEC)

# 兼容阶段 1 的常量与分发器
TOOLS: list[dict] = REGISTRY.schemas()


def execute_tool(name: str, arguments: str) -> str:
    """执行模型请求的工具，返回字符串（role=tool 消息的 content 必须是 str）。

    注意：真实工具可能有写操作/副作用，所以工具执行不能被盲目重试；
    这也是 D16 的"只对建连阶段重试"策略在工具场景下的延伸。
    """
    try:
        return REGISTRY.call_raw(name, arguments)
    except ToolError as exc:
        return json.dumps({"error": exc.message}, ensure_ascii=False)
