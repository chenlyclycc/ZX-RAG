"""向量库封装：Chroma 建库、持久化、加载。

与原 FAISS 方案相比，Chroma 是正式的本地向量数据库：
- 支持 collection 管理、元数据过滤、增量增删改；
- 通过 persist_directory 持久化到磁盘，LangChain 原生集成（as_retriever 接口兼容）。
"""
import pickle
from pathlib import Path
from typing import List, Tuple

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

# 持久化文件名
_DOCUMENTS_FILE = "documents.pkl"
# Chroma collection 名称（本项目统一使用）
COLLECTION_NAME = "zx_rag"


def _reset_collection(db_dir: Path) -> None:
    """删除已存在的同名 collection，保证重新建库时不产生重复数据。"""
    client = chromadb.PersistentClient(path=str(db_dir))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        # collection 不存在时无需处理
        pass


def build_index(
    documents: List[Document],
    embeddings,
    db_dir: str | Path,
) -> Chroma:
    """将分块后的文档向量化并保存到 Chroma 本地索引。

    同时把原始分块文档序列化保存，供 BM25 检索器重建与引用展示使用。
    """
    db_dir = Path(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    # 重新建库前先清空旧 collection，避免重复 ingest 产生重复数据
    _reset_collection(db_dir)
    vectorstore = Chroma.from_documents(
        documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(db_dir),
    )
    with open(db_dir / _DOCUMENTS_FILE, "wb") as f:
        pickle.dump(documents, f)
    return vectorstore


def load_index(db_dir: str | Path, embeddings) -> Tuple[Chroma, List[Document]]:
    """从本地加载 Chroma 索引与原始分块文档。"""
    db_dir = Path(db_dir)
    if not (db_dir / "chroma.sqlite3").exists():
        raise FileNotFoundError(
            f"未找到索引文件 {db_dir}，请先运行 scripts/ingest.py 建库"
        )
    vectorstore = Chroma(
        persist_directory=str(db_dir),
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    with open(db_dir / _DOCUMENTS_FILE, "rb") as f:
        documents = pickle.load(f)
    return vectorstore, documents
