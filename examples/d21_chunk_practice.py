"""D21 验收：文档加载与切分。

先补齐 app/rag/loader.py 的 TODO ① 和 app/rag/chunker.py 的 TODO ②，再跑：
    .venv/Scripts/python.exe examples/d21_chunk_practice.py

不依赖网络、不花 token。
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.chunker import chunk_documents, split_text  # noqa: E402
from app.rag.loader import DOC_DIR, load_documents  # noqa: E402

PASS = "✓"


def test_load_real_docs():
    """TODO ①：加载 data/docs/ 下的真实知识库。"""
    print("=== 1. 加载示例知识库 ===")
    docs = load_documents()
    sources = {d["source"] for d in docs}
    assert sources == {"product_policy.md", "api_guide.md", "faq.md"}, f"文档不全：{sources}"
    for d in docs:
        assert set(d) == {"text", "source", "title"}, f"字段不全：{d.keys()}"
        assert d["text"] and d["title"] and d["source"]
    by_source = {d["source"]: d for d in docs}
    assert by_source["product_policy.md"]["title"] == "电商售后与配送政策"
    assert by_source["api_guide.md"]["title"] == "Stream Chat API 使用指南"
    print(f"  {PASS} 加载 {len(docs)} 篇：" + ", ".join(f"{d['source']}({len(d['text'])}字)" for d in docs))


def test_loader_edge_cases():
    """加载器边界：空文件跳过、无标题行用文件名、空目录、不存在目录。"""
    print("\n=== 2. 加载器边界 ===")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "empty.md").write_text("   \n", encoding="utf-8")
        (root / "no_title.txt").write_text("没有标题行的正文。", encoding="utf-8")
        docs = load_documents(root)
        assert len(docs) == 1, f"空文件应跳过，实际 {len(docs)} 篇"
        assert docs[0]["title"] == "no_title" and docs[0]["source"] == "no_title.txt"
        (root / "empty.md").unlink()
        (root / "no_title.txt").unlink()
        assert load_documents(root) == [], "空目录应返回 []"
    try:
        load_documents(DOC_DIR / "not-exist")
        assert False, "不存在的目录应抛 FileNotFoundError"
    except FileNotFoundError:
        pass
    print(f"  {PASS} 空文件跳过、无标题回退文件名、空目录与不存在目录处理正确")


def test_split_window():
    """TODO ②：固定窗口 + overlap 的精确语义。"""
    print("\n=== 3. 滑动窗口切分 ===")
    assert split_text("hi") == ["hi"], "短文本不应被切"
    text = "".join(chr(ord("a") + i % 26) for i in range(100))
    chunks = split_text(text, chunk_size=30, overlap=10)
    assert len(chunks) == 5, f"100 字 / 步长 20 应切 5 块，实际 {len(chunks)}"
    assert chunks[0] == text[0:30]
    assert chunks[1] == text[20:50], f"第 2 块错位：{chunks[1]}"
    assert chunks[0][-10:] == chunks[1][:10], "overlap 未生效"
    assert chunks[-1] == text[80:100], "末块应正好到结尾"
    assert max(len(c) for c in chunks) <= 30
    print(f"  {PASS} 5 块，步长=20，相邻重叠 10 字，末块正好收尾")


def test_split_edges():
    """切分边界：空文本、参数非法。"""
    print("\n=== 4. 切分边界 ===")
    assert split_text("") == [] and split_text("   \n") == []
    try:
        split_text("abc", chunk_size=20, overlap=20)
        assert False, "chunk_size <= overlap 应抛 ValueError"
    except ValueError:
        pass
    print(f"  {PASS} 空文本与非法参数均安全")


def test_chunk_documents():
    """端到端：文档 → Chunk 列表，元数据与唯一 ID。"""
    print("\n=== 5. 文档 → Chunk 汇总 ===")
    docs = load_documents()
    chunks = chunk_documents(docs, chunk_size=120, overlap=30)
    assert chunks, "没有产出 chunk"
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_id 不唯一"
    assert all(c.text.strip() and c.source and c.title for c in chunks)
    assert all(c.chunk_id.startswith(c.source + "#") for c in chunks)
    # 每篇文档的首块必须包含原文开头
    for doc in docs:
        first = next(c for c in chunks if c.source == doc["source"])
        assert first.text.startswith(doc["text"][:30]), f"{doc['source']} 首块丢失开头"
    print(f"  {PASS} 共 {len(chunks)} 个 chunk（size=120, overlap=30）")
    for source in sorted({c.source for c in chunks}):
        n = sum(1 for c in chunks if c.source == source)
        print(f"      {source}: {n} 块")


def main():
    test_load_real_docs()
    test_loader_edge_cases()
    test_split_window()
    test_split_edges()
    test_chunk_documents()
    print("\nD21 全部验收通过 ✓")


if __name__ == "__main__":
    main()
