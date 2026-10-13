"""Embedding 封装：阿里云 DashScope 向量模型。

- get_embeddings()：纯文本向量（Qwen text-embedding-v3，原文本链路保留）；
- MultimodalEmbeddings：多模态向量（qwen3-vl-embedding），文本与图片映射到同一
  语义空间，实现「文字提问 -> 命中图片/图表」的跨模态检索。
"""
import base64
import os
from pathlib import Path
from typing import List

import dashscope
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings

from src.loaders.mineru_loader import IMAGE_PREFIX

# 多模态向量模型与输出维度（qwen3-vl-embedding 支持 2560/2048/1536/1024/768/512/256）
MULTIMODAL_EMBEDDING_MODEL = "qwen3-vl-embedding"
MULTIMODAL_EMBEDDING_DIM = 1024


def get_embeddings(model: str = "text-embedding-v3") -> DashScopeEmbeddings:
    """返回 Qwen Embedding 实例（从环境变量读取 DASHSCOPE_API_KEY）。"""
    return DashScopeEmbeddings(
        model=model,
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
    )


def _image_to_data_uri(image_path: str) -> str:
    """把本地图片读成 base64 data URI（多模态向量模型要求的图片输入格式）。"""
    suffix = Path(image_path).suffix.lower().lstrip(".")
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp", "bmp": "bmp"}.get(
        suffix, "jpeg"
    )
    data = Path(image_path).read_bytes()
    return f"data:image/{mime};base64,{base64.b64encode(data).decode('utf-8')}"


class MultimodalEmbeddings(Embeddings):
    """多模态向量封装：文本与图片统一映射到 qwen3-vl-embedding 的向量空间。

    文本块按纯文本向量化；图片块（page_content 以 "IMAGE:" 前缀标记路径）按图片向量化。
    embed_query 总是文本（用户提问），embed_documents 根据内容类型分流。
    """

    def __init__(
        self,
        model: str = MULTIMODAL_EMBEDDING_MODEL,
        dimension: int = MULTIMODAL_EMBEDDING_DIM,
        api_key: str | None = None,
    ):
        self.model = model
        self.dimension = dimension
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")

    def _call_multimodal(self, contents: List[dict]) -> List[float]:
        """调用 DashScope 多模态向量接口，返回单个向量。"""
        resp = dashscope.MultiModalEmbedding.call(
            model=self.model,
            input=contents,
            api_key=self.api_key,
            dimension=self.dimension,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"多模态向量化失败: {getattr(resp, 'code', '')} {getattr(resp, 'message', '')}"
            )
        # 输出结构：{"output": {"embeddings": [{"embedding": [...]}]}}
        emb_list = resp.output.get("embeddings") or resp.output.get("embedding")
        if not emb_list:
            raise RuntimeError("多模态向量化失败: 响应中缺少 embeddings 字段")
        first = emb_list[0]
        if isinstance(first, dict):
            return list(first["embedding"])
        return list(first)

    def embed_query(self, text: str) -> List[float]:
        """查询文本向量化（用户问题总是文本）。"""
        return self._call_multimodal([{"factor": 1, "text": text}])

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """对一批内容向量化：IMAGE: 前缀走图片输入，其余走文本输入。"""
        vectors = []
        for text in texts:
            if text.startswith(IMAGE_PREFIX):
                image_path = text[len(IMAGE_PREFIX):]
                contents = [{"factor": 1, "image": _image_to_data_uri(image_path)}]
            else:
                contents = [{"factor": 1, "text": text}]
            vectors.append(self._call_multimodal(contents))
        return vectors


def get_multimodal_embeddings(
    model: str = MULTIMODAL_EMBEDDING_MODEL,
    dimension: int = MULTIMODAL_EMBEDDING_DIM,
) -> MultimodalEmbeddings:
    """返回多模态 Embedding 实例（文本+图片统一向量空间）。"""
    return MultimodalEmbeddings(model=model, dimension=dimension)
