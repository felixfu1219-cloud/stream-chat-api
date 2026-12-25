"""D21: 文档加载器 —— 把知识库文件变成带元数据的纯文本记录。

为什么保留 source / title？
    RAG 回答需要"可追溯"：检索到某个 chunk 后，前端要能显示它出自哪篇文档，
    D25 的 [1][2] 引用和 D26 的评估都依赖这些元数据。

当前只支持本地 .md / .txt（教学用）。真实项目可扩展 PDF / HTML / 数据库 / 爬虫。
"""

from pathlib import Path

# app/rag/loader.py → parents[2] 是项目根目录
DOC_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"


def load_documents(doc_dir: Path | None = None) -> list[dict[str, str]]:
    """加载目录下所有 .md / .txt，返回 [{"text", "source", "title"}, ...]。"""
    root = Path(doc_dir) if doc_dir is not None else DOC_DIR
    if not root.exists():
        raise FileNotFoundError(f"知识库目录不存在：{root}")

    docs: list[dict[str, str]] = []
    paths = sorted(list(root.glob("*.md")) + list(root.glob("*.txt")))
    for path in paths:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = path.stem
        for line in text.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        docs.append({"text": text, "source": path.name, "title": title})
    return docs
