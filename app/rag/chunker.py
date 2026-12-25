"""D21: 文本切分 —— 把长文档切成适合检索的小块（chunk）。

为什么不能整篇文档塞进 Prompt？
    1. 检索粒度太粗：整篇里只有一句相关，也会把全文都带进上下文，浪费 token
    2. 上下文窗口有限：即使 deepseek-flash 有 1M 上下文，成本和噪声也随长度增长

固定窗口 + overlap 是最容易理解、也最容易验证正确性的切分策略：
    chunk 0: [0, 300)
    chunk 1: [250, 550)     ← 与前一块重叠 50 字
    chunk 2: [500, 800)
    ...
重叠（overlap）的作用是防止"条件在前一块末尾、结论在后一块开头"被切开。

D27 会进一步做字数预算控制；D21 先掌握最核心的窗口切分。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """一个可检索片段。frozen=True 保证切分结果全局共享时不被误改。"""

    text: str
    source: str       # 来源文件名，如 product_policy.md
    title: str        # 文档标题，如 电商售后与配送政策
    chunk_id: str     # 唯一标识，如 product_policy.md#0


def split_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """按字符窗口切分，相邻块重叠 overlap 个字符。

    约定：
    - 空白文本返回 []
    - chunk_size <= overlap 时抛 ValueError（否则死循环）
    - 最后一块可能短于 chunk_size，但不会重复追加空块
    """
    text = text.strip()
    if not text:
        return []
    if chunk_size <= overlap or overlap < 0:
        raise ValueError("需要 chunk_size > overlap >= 0")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def chunk_documents(
    docs: list[dict[str, str]],
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[Chunk]:
    """把加载器产出的文档列表切成 Chunk 列表，并生成唯一 chunk_id。"""
    chunks: list[Chunk] = []
    for doc in docs:
        for idx, piece in enumerate(split_text(doc["text"], chunk_size, overlap)):
            chunks.append(
                Chunk(
                    text=piece,
                    source=doc["source"],
                    title=doc["title"],
                    chunk_id=f"{doc['source']}#{idx}",
                )
            )
    return chunks
