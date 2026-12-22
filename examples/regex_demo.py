"""正则表达式入门演示。

正则（regex）= 用一种特殊语法描述"文本模式"，用来查找/校验/提取/替换文本。
运行：.venv/Scripts/python.exe examples/regex_demo.py
"""

import re


def section(title: str) -> None:
    print(f"\n{'=' * 50}\n{title}\n{'=' * 50}")


# ---------------------------------------------------------------------------
section("1. 最基础：字面匹配")
# re.search(模式, 文本) → 找到返回 Match 对象，找不到返回 None
text = "我的手机号是 13812345678，请记住"
m = re.search(r"13812345678", text)
print("文本:", text)
print("查找 '13812345678':", "找到 → " + m.group() if m else "没找到")

# ---------------------------------------------------------------------------
section(r"2. 字符类：\d \w \s 与 [ ]")
# \d = 数字  \w = 字母数字下划线  \s = 空白  . = 任意字符
samples = {
    r"\d": "匹配一个数字，如 7",
    r"\w": "匹配字母/数字/下划线，如 a、9、_",
    r"\s": "匹配空白（空格、Tab、换行）",
    r"[abc]": "匹配 a 或 b 或 c 中的任意一个",
    r"[0-9]": r"匹配 0-9 任意一个数字（等价于 \d）",
}
for pattern, desc in samples.items():
    hit = "a7 _ [abc]"  # 各种测试字符
    found = re.findall(pattern, hit)
    print(f"  {pattern:10} {desc:35} → 找到 {found}")

# ---------------------------------------------------------------------------
section("3. 量词：控制出现次数")
# + = 1次以上  * = 0次以上  ? = 0或1次  {n} = 恰好n次  {n,m} = n到m次
for pattern in [r"\d+", r"\d*", r"\d?", r"\d{3}", r"\d{2,4}"]:
    found = re.findall(pattern, "a1 22 333 4444 55555")
    print(f"  {pattern:10} → {found}")

# ---------------------------------------------------------------------------
section("4. 锚点：^ 开头  $ 结尾")
# 这就是你 D8 里 pattern=r"^你好" 用到的
for pattern, text in [
    (r"^你好", "你好世界"),
    (r"^你好", "世界你好"),
    (r"结束$", "一切结束"),
    (r"结束$", "结束之后"),
]:
    matched = bool(re.search(pattern, text))
    print(f"  re.search({pattern:8}, {text:8}) → {matched}")

# ---------------------------------------------------------------------------
section("5. 实战：校验手机号")
# 中国手机号：1 开头，第二位 3-9，后面 9 位数字，共 11 位
phone_pattern = r"^1[3-9]\d{9}$"
for phone in ["13812345678", "12345678901", "1381234567", "23812345678"]:
    ok = bool(re.fullmatch(phone_pattern, phone))
    print(f"  {phone:12} → {'合法 ✓' if ok else '非法 ✗'}")

# ---------------------------------------------------------------------------
section("6. 实战：提取文本里的所有数字")
text = "订单 A001 金额 299 元，订单 A002 金额 58 元"
amounts = re.findall(r"\d+", text)
print("文本:", text)
print("提取所有数字:", amounts)

print("\n演示结束")
