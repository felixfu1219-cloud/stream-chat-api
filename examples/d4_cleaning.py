"""D4 练习脚本：Pandas / NumPy 数据清洗。

运行方式（在项目根目录）：
    .venv/Scripts/python.exe examples/d4_cleaning.py

这份脚本演示数据清洗的完整流程（也是 RAG 阶段处理文档的底子）：
    1. 读取 CSV，查看数据概况
    2. 处理缺失值
    3. 清洗字符串（去空格）
    4. 统一日期格式
    5. 处理异常值
    6. 去重
    7. 分组统计（NumPy 参与计算）
    8. 导出清洗结果与统计报告

输入：examples/data/raw_sales.csv（一份故意做脏的数据）
输出：examples/data/clean_sales.csv + 终端统计报告
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
RAW_PATH = DATA_DIR / "raw_sales.csv"
CLEAN_PATH = DATA_DIR / "clean_sales.csv"


def step(title):
    """打印步骤标题，让流程清晰。"""
    print(f"\n{'=' * 50}\n{title}\n{'=' * 50}")


def main():
    # ---------- 1. 读取与概况 ----------
    step("1. 读取数据，查看概况")
    df = pd.read_csv(RAW_PATH)
    print(f"数据形状：{df.shape[0]} 行 × {df.shape[1]} 列")
    print("\n前 5 行：")
    print(df.head())
    print("\n各列缺失值数量：")
    print(df.isnull().sum())
    print("\n各列数据类型：")
    print(df.dtypes)

    # ---------- 2. 缺失值处理 ----------
    step("2. 处理缺失值")
    # 销售额用中位数填充（比均值更抗异常值干扰）
    median = df["销售额"].median()
    print(f"销售额中位数：{median}")
    df["销售额"] = df["销售额"].fillna(df["销售额"].mean())
    print(f"填充后剩余缺失：{df['销售额'].isnull().sum()}")

    # ---------- 3. 字符串清洗 ----------
    step("3. 清洗字符串（去前后空格）")
    # 客户姓名和城市里有 " 李四 "、" 苏州 " 这样的脏数据
    for col in ["客户姓名", "城市"]:
        df[col] = df[col].str.strip()
    print("已去除客户姓名、城市的前后空格")

    # ---------- 4. 日期格式统一 ----------
    step("4. 统一日期格式")
    # 数据里混着 2024-01-05 和 2024/01/06 两种格式
    # pandas 3.x 不再自动推断混合格式，必须指定 format='mixed' 逐条解析
    df["订单日期"] = pd.to_datetime(df["订单日期"], format="mixed")
    df["订单日期"] = df["订单日期"].dt.strftime("%Y-%m-%d")
    print(f"统一后示例：{df['订单日期'].head(3).tolist()}")

    # ---------- 5. 异常值处理 ----------
    step("5. 处理异常值")
    # 销售额为负数（退款）视为异常，这里直接剔除
    before = len(df)
    df = df[df["销售额"] >= 0].copy()
    print(f"剔除负数异常值：{before - len(df)} 条")

    # ---------- 6. 去重 ----------
    step("6. 去重")
    # 按业务逻辑判断重复：姓名+城市+销售额+日期 相同视为重复订单
    subset = ["客户姓名"]
    before = len(df)
    df = df.drop_duplicates(subset=subset).copy()
    print(f"去除重复订单：{before - len(df)} 条")
    print(f"清洗后剩余：{len(df)} 行")

    # ---------- 7. 分组统计（NumPy 参与） ----------
    step("7. 按城市分组统计")
    stats = df.groupby("城市")["销售额"].agg(["count", "sum", "mean"])
    stats["mean"] = stats["mean"].round(2)
    print(stats)

    # NumPy 计算：整体销售额的均值、标准差、95 分位
    sales_array = df["销售额"].to_numpy()
    print("\nNumPy 统计：")
    print(f"  均值：{np.mean(sales_array):.2f}")
    print(f"  标准差：{np.std(sales_array):.2f}")
    print(f"  95 分位数：{np.percentile(sales_array, 95):.2f}")

    # ---------- 8. 导出 ----------
    step("8. 导出清洗结果")
    df.to_csv(CLEAN_PATH, index=False, encoding="utf-8-sig")
    print(f"清洗后数据已保存到：{CLEAN_PATH}")
    print("\n清洗后前 5 行：")
    print(df.head())


if __name__ == "__main__":
    main()
