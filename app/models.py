"""D20-1: 模型注册表 —— 把"模型名"从代码里抽出来，前端只认别名。

为什么用别名而不是直接暴露模型名？
    1. 模型会升级/下架（今天 deepseek-flash，明天可能换新版），换映射不改接口
    2. 把"快速档 / 高档"的业务语义和具体供应商解耦，后续可接入其他厂商
    3. 未知别名回退到 fast，非法输入不会导致 500

当前账号实测可用模型（D20-1 通过 /models 查得）：
    deepseek-flash / deepseek-v4-pro
"""

# 别名 → 真实模型名（来自 D20-1 通过 /models 查得的账号可用列表）
MODEL_ALIASES: dict[str, str] = {
    "fast": "deepseek-flash",
    "pro": "deepseek-v4-pro",
}


def get_model(alias: str | None) -> str:
    """别名 → 真实模型名；未知/空别名一律回退到 fast。"""
    alias = alias or "fast"
    return MODEL_ALIASES.get(alias, MODEL_ALIASES["fast"])


def list_model_aliases() -> list[str]:
    """列出所有可用别名，供 /docs 和验收脚本使用。"""
    return list(MODEL_ALIASES.keys())
