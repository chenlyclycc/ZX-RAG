"""混合检索封装：BM25 关键词检索 + Chroma 语义检索 的 EnsembleRetriever 融合。

注意：langchain 1.x 已移除 langchain.retrievers，混合检索组件迁移到
langchain-classic 包（随 langchain 1.x 自动安装），故从 langchain_classic 导入。
"""
from typing import List

import jieba
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


def _zh_preprocess(text: str) -> List[str]:
    """中文分词函数（jieba 搜索引擎模式），供 BM25 使用。

    rank_bm25 默认按空白分词，中文文本无空格会把整句当成一个 token，
    导致 BM25 检索失效；改用 jieba 分词后关键词（公司名/术语/数字）才能正确命中。
    """
    return [t for t in jieba.cut_for_search(text) if t.strip()]


def build_hybrid_retriever(
    vectorstore,
    documents: List[Document],
    k: int = 30,
    bm25_weight: float = 0.3,
    chroma_weight: float = 0.7,
) -> EnsembleRetriever:
    """构建混合检索器。

    - BM25：命中公司名、股票代码、精确术语等关键词（jieba 中文分词）；
    - Chroma：语义相近的泛化表达；
    - 权重 0.3/0.7（实测调优）：MinerU 内容块碎片化严重（大量 4~30 字
      短块），BM25 对短文本打分虚高，压低 BM25 权重、以 Chroma 语义路为主，
      长内容块（含财务数字的完整段落）才能进入重排候选。
    """
    bm25_retriever = BM25Retriever.from_documents(
        documents, k=k, preprocess_func=_zh_preprocess
    )
    chroma_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(
        retrievers=[bm25_retriever, chroma_retriever],
        weights=[bm25_weight, chroma_weight],
    )
