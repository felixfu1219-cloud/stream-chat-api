"""D18 动手练习：Function Calling（填空版）—— 你来写，你来跑！

场景：让模型帮忙算数学题。模型自己不会算，它会"提出请求"要调用计算器工具，
      你的程序真正执行计算，把结果回填给模型，模型再给出自然语言回答。

你的任务：完成下面 4 个 TODO（搜索 "TODO" 定位），然后运行本脚本。

运行方式（需已配置 DEEPSEEK_API_KEY）：
    .venv/Scripts/python.exe examples/d18_practice.py

验收标准：
    - 问"3 加 5 等于多少" → 模型能正确调用 add(3,5) 并回答 8
    - 问"4 乘以 7 呢"     → 模型能调用 multiply(4,7) 并回答 28
    - 终端能打印出 tool_calls 的结构（让你看清模型到底"想"调什么）

提示都写在 TODO 旁边的注释里。卡住了别急，先自己试，实在不行再来问我。
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import AsyncOpenAI  # noqa: E402

from app.logging_config import get_logger  # noqa: E402

logger = get_logger("app.d18")

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"


# ===========================================================================
# TODO 1：实现两个真正的工具函数（约 6 行）
#   要求：
#     - add(a: int, b: int) -> int        返回 a + b
#     - multiply(a: int, b: int) -> int   返回 a * b
#   提示：就是普通 Python 函数，不用任何 SDK。
# ===========================================================================
def add(a: int, b: int) -> int:
    """两数相加。"""
    # TODO 1a: 把下面这行替换成真正的实现
    return a + b


def multiply(a: int, b: int) -> int:
    """两数相乘。"""
    # TODO 1b: 把下面这行替换成真正的实现
    return a * b


# ===========================================================================
# TODO 2：写出工具的 JSON Schema 定义（约 30 行）
#   要求：一个 tools 列表，含两个 function（add / multiply）。
#   每个 function 的结构（参考 DeepSeek 官方文档）：
#     {
#       "type": "function",
#       "function": {
#         "name": "工具名（必须和 Python 函数名一致）",
#         "description": "给模型看的说明，说清这个工具干什么",
#         "parameters": {
#           "type": "object",
#           "properties": {
#             "参数名": {"type": "integer", "description": "参数说明"}
#           },
#           "required": ["必填参数名"]
#         }
#       }
#     }
#   提示：a 和 b 都是 integer 类型；description 写清楚能让模型更准地选工具。
# ===========================================================================
TOOLS = [
    # TODO 2: 在这里写出 add 和 multiply 两个工具的 schema
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "计算两个整数相加的结果",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "第一个加数"},
                    "b": {"type": "integer", "description": "第二个加数"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "计算两个整数相乘的结果",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "被乘数"},
                    "b": {"type": "integer", "description": "乘数"},
                },
                "required": ["a", "b"],
            },
        },
    },
]


# ===========================================================================
# TODO 3：实现"工具分发器"（约 8 行）
#   要求：给定一个工具名和参数字典，调用对应的 Python 函数。
#   提示：
#     - name 是字符串，比如 "add"
#     - arguments 是模型生成的 JSON 字符串，要先 json.loads 转成 dict
#     - 用 if/elif 判断 name，然后 **arguments 展开传参
#     - 未知工具名要抛 ValueError
# ===========================================================================
def execute_tool(name: str, arguments: str):
    """根据工具名和 JSON 参数，执行对应的函数。"""
    # TODO 3: 在这里实现分发逻辑
    args = json.loads(arguments)  # 模型给的是 JSON 字符串，先解析成 dict
    if name == "add":
        return add(**args)        # **args 把 {"a":3,"b":5} 展开成 a=3, b=5
    if name == "multiply":
        return multiply(**args)
    raise ValueError(f"未知工具：{name}")


# ===========================================================================
# TODO 4：实现两阶段调用（约 25 行）—— 这是核心！
#   要求：完成 run() 函数里的两轮 API 调用。
#   流程（对照之前那张图）：
#     第 1 轮：把 [用户问题] + tools 发给模型
#       → 检查 message.tool_calls
#       → 如果有，打印出 tool_calls 结构（验收要看），然后执行工具
#     第 2 轮：把 [用户问题, 模型message, tool结果消息] 再发给模型
#       → 得到最终自然语言回答
#   提示：
#     - 用 AsyncOpenAI(api_key=..., base_url=BASE_URL)
#     - create 时传 tools=TOOLS, extra_body={"thinking": {"type": "disabled"}}
#     - tool 结果消息格式：{"role": "tool", "tool_call_id": tc.id, "content": str(结果)}
#     - message 要 append 回 messages（用 model_dump() 转 dict，或直接 append 对象）
#     - ⚠️ 坑：第 2 轮 create 也要传 thinking: disabled！否则报 400
#       "The reasoning_content in the thinking mode must be passed back"
#       （第 1 轮 assistant 消息带 reasoning_content，第 2 轮被当思考模式就冲突）
#       这个坑我替你踩过了，答案文件里有详细解释 —— 但你先自己试试能不能想到
# ===========================================================================
async def run(question: str) -> str:
    client = AsyncOpenAI(
        api_key=__import__("os").environ["DEEPSEEK_API_KEY"],
        base_url=BASE_URL,
    )
    messages = [{"role": "user", "content": question}]

    # ---- 第 1 轮：问模型（带工具定义）----
    response1 = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,                                      # TODO 2 的成果
        extra_body={"thinking": {"type": "disabled"}},
    )
    message = response1.choices[0].message

    # ---- 检查模型是否想调用工具 ----
    if message.tool_calls:
        print(f"\n  [模型请求调用 {len(message.tool_calls)} 个工具]")
        for tc in message.tool_calls:
            # 打印结构，让你看清模型到底"想"调什么（验收点）
            print(f"    name={tc.function.name}  arguments={tc.function.arguments}  id={tc.id[:12]}...")

            # TODO 4a: 执行工具，拿到结果
            result = execute_tool(tc.function.name, tc.function.arguments)  # TODO 4a: 调用 execute_tool(tc.function.name, tc.function.arguments)

            # TODO 4b: 把工具结果回填成 tool 消息
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.id,       # 必须对应 tool_call 的 id
                "content": str(result),      # tool 消息内容必须是字符串
            }  # TODO 4b: 构造 {"role": "tool", ...} 消息

            # 把模型的请求消息和工具结果都加进对话历史
            messages.append(message.model_dump())
            messages.append(tool_msg)

        # ---- 第 2 轮：把工具结果交给模型，让它生成最终回答 ----
        response2 = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            # TODO 4c: 第 2 轮要不要再传 tools？想想看，然后决定传不传
	    extra_body={"thinking": {"type": "disabled"}},
        )
        final = response2.choices[0].message.content
        return final or ""

    # 模型没调工具，直接返回文字回答
    return message.content or ""


async def main() -> None:
    import os
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("请先设置 DEEPSEEK_API_KEY 环境变量！")
        print("Git Bash: export DEEPSEEK_API_KEY=\"sk-你的key\"")
        print("PowerShell: $env:DEEPSEEK_API_KEY=\"sk-你的key\"")
        return

    print("=" * 60)
    print("D18 Function Calling 练习")
    print("=" * 60)
    for question in ("3 加 5 等于多少？", "4 乘以 7 呢？"):
        print(f"\n用户：{question}")
        answer = await run(question)
        print(f"模型：{answer}")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
