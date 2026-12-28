"""D29: 工具注册中心 —— 把"函数定义 + 参数校验 + 执行 + 错误封装"收拢到一处。

阶段 1 的 app/tools.py 是一段 if/elif 分发；到阶段 3 的 Agent 会有多个工具、
模型可能传错参数或编造工具名，必须有一层统一契约：

    ToolSpec      单个工具的元数据与 handler（含 JSON Schema）
    ToolRegistry  注册、查询、schema 导出、参数校验、超时执行
    ToolError     结构化错误（UNKNOWN_TOOL / INVALID_ARGUMENTS / TIMEOUT / EXECUTION_ERROR）

两种调用语义刻意区分：
    call_raw()   返回 handler 结果的裸 JSON 字符串，错误抛 ToolError
                 —— 供阶段 1 的 execute_tool 委托，保持历史契约零改动
    safe_call()  永不抛 ToolError，统一返回 {"ok": bool, "tool", "data"/"error", "message"}
                 —— 供 Agent 回填 role="tool" 消息，让模型看见错误并自我修正

超时实现说明：
    教学用 handler 都是同步函数，这里用 ThreadPoolExecutor + shutdown(wait=False)
    让调用方按时返回，不阻塞 SSE 流。生产环境对不可中断的外部写操作应做进程隔离
    或改异步工具 + asyncio.wait_for。
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_TOOL_TIMEOUT = 2.0

_TYPE_CHECKERS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
}


class ToolError(Exception):
    """工具执行过程中的结构化错误。"""

    def __init__(self, code: str, message: str, tool: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.tool = tool

    def to_dict(self) -> dict[str, str]:
        return {"ok": False, "tool": self.tool, "error": self.code, "message": self.message}


@dataclass(frozen=True)
class ToolSpec:
    """一个可注册工具：名字、给模型看的 Schema、真正执行的 handler。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]
    timeout: float = DEFAULT_TOOL_TIMEOUT
    side_effect: bool = False  # D39 权限边界预留：写操作工具需额外授权

    def as_openai_schema(self) -> dict[str, Any]:
        """转成 OpenAI Function Calling 要求的工具定义格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate(self, arguments: dict[str, Any]) -> None:
        """校验 JSON Schema 的常用子集；不合规抛 ToolError(INVALID_ARGUMENTS)。"""
        schema = self.parameters or {}
        if schema.get("type", "object") != "object":
            raise ToolError("INVALID_ARGUMENTS", "工具参数 schema 必须是 object", self.name)
        props: dict[str, dict] = schema.get("properties", {})
        required: list[str] = schema.get("required", [])

        for key in required:
            if key not in arguments:
                raise ToolError("INVALID_ARGUMENTS", f"缺少必填参数：{key}", self.name)

        for key, value in arguments.items():
            rule = props.get(key)
            if rule is None:
                continue  # 允许额外字段透传，由 handler 自行决定
            expected = rule.get("type")
            checker = _TYPE_CHECKERS.get(expected)
            if checker and not checker(value):
                raise ToolError(
                    "INVALID_ARGUMENTS",
                    f"参数 {key} 应为 {expected}，实际为 {type(value).__name__}",
                    self.name,
                )
            if "enum" in rule and value not in rule["enum"]:
                raise ToolError("INVALID_ARGUMENTS", f"参数 {key} 不在允许取值内", self.name)
            if isinstance(value, str):
                if "minLength" in rule and len(value) < rule["minLength"]:
                    raise ToolError("INVALID_ARGUMENTS", f"参数 {key} 长度过短", self.name)
                if "maxLength" in rule and len(value) > rule["maxLength"]:
                    raise ToolError("INVALID_ARGUMENTS", f"参数 {key} 长度过长", self.name)


class ToolRegistry:
    """工具注册表：按名字管理工具定义与执行。"""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if not spec.name or not spec.name.strip():
            raise ValueError("工具名不能为空")
        if spec.name in self._specs:
            raise ValueError(f"工具重复注册：{spec.name}")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return list(self._specs)

    def schemas(self) -> list[dict[str, Any]]:
        return [spec.as_openai_schema() for spec in self._specs.values()]

    @staticmethod
    def _parse_arguments(arguments: str | dict[str, Any], tool: str) -> dict[str, Any]:
        if isinstance(arguments, dict):
            return arguments
        try:
            parsed = json.loads(arguments)
        except (TypeError, ValueError) as exc:
            raise ToolError("INVALID_ARGUMENTS", f"工具参数不是合法 JSON：{exc}", tool) from exc
        if not isinstance(parsed, dict):
            raise ToolError("INVALID_ARGUMENTS", "工具参数必须是 JSON 对象", tool)
        return parsed

    def call_raw(
        self,
        name: str,
        arguments: str | dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> str:
        """执行工具并返回裸 JSON 字符串；任何失败都抛 ToolError。"""
        spec = self._specs.get(name)
        if spec is None:
            raise ToolError("UNKNOWN_TOOL", f"未知工具：{name}", name)
        args = self._parse_arguments(arguments, name)
        spec.validate(args)

        limit = timeout if timeout is not None else spec.timeout
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(spec.handler, args)
            try:
                result = future.result(timeout=limit)
            except FuturesTimeoutError as exc:
                future.cancel()
                raise ToolError("TIMEOUT", f"工具 {name} 执行超过 {limit}s", name) from exc
        except ToolError:
            raise
        except Exception as exc:  # handler 内部异常统一封装，绝不裸抛给 SSE 流
            raise ToolError("EXECUTION_ERROR", f"工具 {name} 执行失败：{exc}", name) from exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False)

    def safe_call(
        self,
        name: str,
        arguments: str | dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> str:
        """Agent 专用：把成功/失败都转成可回填给模型的 JSON 信封，永不抛异常。"""
        try:
            raw = self.call_raw(name, arguments, timeout=timeout)
            try:
                data = json.loads(raw)
            except ValueError:
                data = raw
            return json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False)
        except ToolError as exc:
            return json.dumps(exc.to_dict(), ensure_ascii=False)
