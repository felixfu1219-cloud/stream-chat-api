"""D29 起：Agent 基础组件包（工具注册中心、执行循环、轨迹与护栏）。

注意：不要在包 __init__ 里导入 app.agent.loop —— 它会反向依赖 app.llm_client
→ app.tools，而 app.tools 又依赖本包，会形成循环导入。loop 由调用方按需直引。
"""

from app.agent.registry import ToolError, ToolRegistry, ToolSpec

__all__ = ["ToolError", "ToolRegistry", "ToolSpec"]
