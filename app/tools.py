"""D20-3: 客服工具集 —— 把 D18 的 Function Calling 沉淀成可复用模块。

模型自己不能查数据库，它只会"提出请求"（tool_calls），
由我们的代码真正执行函数，再把结果以 role="tool" 消息回填给模型。

本模块提供：
    ORDERS        教学用 mock 订单库（真实项目应接数据库/订单服务）
    TOOLS         JSON Schema 工具定义，告诉模型有哪些工具、参数长什么样
    execute_tool  分发器：按工具名执行并返回字符串结果
"""

import json

# 模拟订单库：真实项目里这里是 DB 查询或内部 RPC
ORDERS: dict[str, dict] = {
    "A1001": {"item": "无线降噪耳机", "status": "已发货", "eta": "2026-12-27", "amount": 399},
    "A1002": {"item": "机械键盘", "status": "待付款", "eta": None, "amount": 299},
    "A1003": {"item": "保温杯", "status": "已签收", "eta": "2026-12-20", "amount": 89},
}

# JSON Schema：name 必须和 execute_tool 支持的名字一致
TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "按订单号查询订单状态、商品名称、预计送达时间与金额",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "订单号，形如 A1001",
                    },
                },
                "required": ["order_id"],
            },
        },
    }
]


def execute_tool(name: str, arguments: str) -> str:
    """执行模型请求的工具，返回字符串（role=tool 消息的 content 必须是 str）。

    注意：真实工具可能有写操作/副作用，所以工具执行不能被盲目重试；
    这也是 D16 的"只对建连阶段重试"策略在工具场景下的延伸。
    """
    args = json.loads(arguments)  # 模型给的是 JSON 字符串
    if name == "get_order_status":
        order_id = str(args.get("order_id", "")).strip().upper()
        order = ORDERS.get(order_id)
        if order is None:
            return json.dumps({"error": f"未找到订单 {order_id}，请核对订单号"}, ensure_ascii=False)
        return json.dumps({"order_id": order_id, **order}, ensure_ascii=False)
    return json.dumps({"error": f"未知工具：{name}"}, ensure_ascii=False)
