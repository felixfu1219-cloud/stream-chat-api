"""D18 参考答案 —— 自己先写完 d18_practice.py，实在卡住再来看这里。

对照时重点理解"为什么"，不是抄代码。每个 TODO 的答案旁都写了思路。
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import AsyncOpenAI  # noqa: E402

BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"


# TODO 1 答案：普通函数，就是这么简单
def add(a: int, b: int) -> int:
    return a + b


def multiply(a: int, b: int) -> int:
    return a * b


# TODO 2 答案：两个工具的 JSON Schema
# 关键点：name 必须和 Python 函数名一致；parameters 用 JSON Schema 语法
TOOLS = [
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


# TODO 3 答案：分发器
def execute_tool(name: str, arguments: str):
    args = json.loads(arguments)  # 模型给的是 JSON 字符串，先解析成 dict
    if name == "add":
        return add(**args)        # **args 把 {"a":3,"b":5} 展开成 a=3, b=5
    if name == "multiply":
        return multiply(**args)
    raise ValueError(f"未知工具：{name}")


# TODO 4 答案：两阶段调用
async def run(question: str) -> str:
    client = AsyncOpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=BASE_URL)
    messages = [{"role": "user", "content": question}]

    response1 = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        extra_body={"thinking": {"type": "disabled"}},
    )
    message = response1.choices[0].message

    if message.tool_calls:
        print(f"\n  [模型请求调用 {len(message.tool_calls)} 个工具]")
        for tc in message.tool_calls:
            print(f"    name={tc.function.name}  arguments={tc.function.arguments}  id={tc.id[:12]}...")
            result = execute_tool(tc.function.name, tc.function.arguments)
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.id,       # 必须对应 tool_call 的 id
                "content": str(result),      # tool 消息内容必须是字符串
            }
            messages.append(message.model_dump())
            messages.append(tool_msg)

        # TODO 4c 的答案：第 2 轮通常不再传 tools —— 模型已经拿到结果，只需生成回答。
        # （传了也无妨，但模型可能又想调工具，形成循环；不传更干净。）
        #
        # 【真实的坑】第 2 轮必须同样传 thinking: disabled！
        # 否则 DeepSeek 把第 2 轮当思考模式，而 messages 里的 assistant 消息
        # 带着 reasoning_content 字段，就会报 400：
        #   "The reasoning_content in the thinking mode must be passed back"
        # 这个坑只有真跑才会遇到 —— 这就是自己动手的价值。
        response2 = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            extra_body={"thinking": {"type": "disabled"}},
        )
        return response2.choices[0].message.content or ""

    return message.content or ""


async def main() -> None:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("请先设置 DEEPSEEK_API_KEY 环境变量！")
        return
    print("=" * 60)
    print("D18 参考答案运行结果")
    print("=" * 60)
    for question in ("3 加 5 等于多少？", "4 乘以 7 呢？"):
        print(f"\n用户：{question}")
        answer = await run(question)
        print(f"模型：{answer}")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
