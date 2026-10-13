"""文本分块模块。

MinerU Loader 已经按内容块（含表格块）产出 Document，
这里用 LangChain 的 RecursiveCharacterTextSplitter 对较大的文本块进一步切分；
表格块（block_type="table"）保持完整不拆分。
"""
from typing import List, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 中英文混合场景的分隔符优先级：段落 > 换行 > 句号 > 分号 > 逗号 > 空格 > 字符
DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "；", "，", " ", ""]


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    separators: List[str] | None = None,
) -> List[Document]:
    """对文档分块，返回新的 Document 列表（继承原元数据）。

    表格块直接透传，不做切分，保证表格语义完整。
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators or DEFAULT_SEPARATORS,
    )

    chunks: List[Document] = []
    for doc in documents:
        # 表格块整体保留，不参与切分
        if doc.metadata.get("block_type") == "table":
            chunks.append(doc)
            continue
        for chunk in text_splitter.split_text(doc.page_content):
            chunks.append(
                Document(page_content=chunk, metadata=dict(doc.metadata))
            )
    return chunks
