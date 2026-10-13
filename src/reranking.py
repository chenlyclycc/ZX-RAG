"""重排封装：ContextualCompressionRetriever + 阿里云百炼 qwen3.7-text-rerank API 重排。

调用百炼 TextReRank API（模型 qwen3.7-text-rerank）对「查询-文档」成对打分，
按相关性降序取 top_n。走在线 API，无需本地权重、不占本地算力。

注意：langchain 1.x 已移除 langchain.retrievers，重排组件迁移到
langchain-classic 包（随 langchain 1.x 自动安装），故从 langchain_classic 导入。
"""
import os
from collections.abc import Sequence

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import ConfigDict

# 阿里云百炼在线重排模型（qwen3.7-text-rerank，无需本地权重，通过 DASHSCOPE_API_KEY 调用）
DEFAULT_DASHSCOPE_RERANKER = "qwen3.7-text-rerank"


class DashScopeQwenRerank(BaseDocumentCompressor):
    """基于阿里云百炼 TextReRank API 的重排器（模型 qwen3.7-text-rerank）。

    调用 dashscope.TextReRank.call 对「查询-候选文档」打分，按相关性降序取前 top_n。
    保留原 Document 的元数据（source/page 等），并附上 relevance_score。
    相比本地交叉编码重排器：无需加载权重、不占本地算力，走在线 API。
    """

    model: str = DEFAULT_DASHSCOPE_RERANKER
    """百炼重排模型名。"""

    top_n: int = 5
    """重排后保留的文档数。"""

    dashscope_api_key: str | None = None
    """百炼 API Key；缺省时由 dashscope SDK 从环境变量 DASHSCOPE_API_KEY 读取。"""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        """调用百炼重排接口，按相关性降序返回前 top_n 个文档。"""
        import dashscope

        docs = list(documents)
        if not docs:
            return []
        resp = dashscope.TextReRank.call(
            model=self.model,
            query=query,
            documents=[doc.page_content for doc in docs],
            top_n=self.top_n,
            return_documents=False,
            api_key=self.dashscope_api_key or os.getenv("DASHSCOPE_API_KEY", ""),
        )
        if getattr(resp, "status_code", 200) != 200:
            raise RuntimeError(
                f"百炼重排调用失败：status_code={getattr(resp, 'status_code', None)}，"
                f"message={getattr(resp, 'message', None)}"
            )
        reranked = []
        for item in resp.output.results:
            doc = docs[item["index"]]
            metadata = dict(doc.metadata)
            metadata["relevance_score"] = item["relevance_score"]
            reranked.append(Document(page_content=doc.page_content, metadata=metadata))
        return reranked


def build_reranker(
    base_retriever,
    top_n: int = 5,
    model_name: str = DEFAULT_DASHSCOPE_RERANKER,
):
    """在混合检索结果之上做 qwen3.7-text-rerank API 重排，取最相关的 top_n 送入生成。"""
    compressor = DashScopeQwenRerank(
        model=model_name,
        top_n=top_n,
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
    )
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )
