"""D17 教学演示：Prompt 模板与 messages 组装（纯本地，不调 API、不花 token）。

运行：
    .venv/Scripts/python.exe examples/d17_prompt_demo.py

看四件事：
    1. 同一个问题，不同 persona 的 system 提示词长什么样
    2. few-shot 模板怎么把"样例对"插进 messages
    3. 多轮对话历史怎么拼进去（模型因此有了"记忆"）
    4. messages 的最终顺序：system → few-shot → history → user
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.prompts import PROMPTS, build_messages, get_template, list_personas  # noqa: E402

QUESTION = "Python 里的装饰器是什么？"


def show_messages(title: str, messages: list[dict[str, str]]) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    for i, m in enumerate(messages, 1):
        content = m["content"]
        # 长内容截断显示，保持输出整洁
        preview = content if len(content) <= 60 else content[:57] + "..."
        print(f"  [{i}] {m['role']:<10} {preview}")


print("=" * 60)
print("1. 可用的 Prompt 模板（persona 参数的所有合法值）")
print("=" * 60)
for name in list_personas():
    t = get_template(name)
    print(f"  {name:<12} {t.description}")

print("\n" + "=" * 60)
print("2. 同一个问题，不同模板的 system 提示词对比")
print("=" * 60)
for name in list_personas():
    t = get_template(name)
    print(f"\n  --- {name} ---")
    print(f"  {t.system}")

# 3. 默认模板：只有 system + user 两条（D15/D16 的原始行为）
show_messages("3. default 模板的 messages（2 条）", build_messages(QUESTION, persona="default"))

# 4. teacher 模板：仍是 system + user，但 system 按四要素写、要求分三段输出
show_messages("4. teacher 模板的 messages（2 条，但 system 更精细）", build_messages(QUESTION, persona="teacher"))

# 5. classifier 模板：system + 3 对 few-shot 样例 + user = 8 条
show_messages(
    "5. classifier 模板的 messages（8 条：1 system + 6 few-shot + 1 user）",
    build_messages("这破软件真难用", persona="classifier"),
)

# 6. 多轮对话历史：模拟"问过名字 → 现在追问"
history = [
    {"role": "user", "content": "我叫小明"},
    {"role": "assistant", "content": "你好，小明！有什么可以帮你？"},
]
show_messages(
    "6. 带历史对话的 messages（新用户能看到'小明'这个上下文）",
    build_messages("你还记得我叫什么吗？", persona="default", history=history),
)

print("\n" + "=" * 60)
print("关键结论")
print("=" * 60)
print("  · messages 顺序固定：system → few-shot → history → user")
print("  · 本轮 user 永远最后一条 —— 模型对它最敏感")
print("  · few-shot 用 user/assistant 样例对，教模型模仿输出格式")
print("  · 历史对话让模型有'记忆'，这是 D20 多轮客服机器人的基础")
print(f"\n  注册表里共 {len(PROMPTS)} 个模板，改名/加模板只需改 app/prompts.py")
