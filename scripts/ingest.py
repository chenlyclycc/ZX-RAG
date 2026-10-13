"""CLI：解析 data/reports/ 下全部 PDF -> 分块 -> 建 Chroma 向量库并持久化。

用法：
    python scripts/ingest.py [--reports-dir data/reports] [--db-dir data/db]
"""
import argparse
import os
import sys
from pathlib import Path

# 允许直接从 scripts/ 目录运行脚本时导入 src 包
sys.path.append(str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

from src.chunking import split_documents
from src.embeddings import get_multimodal_embeddings
from src.loaders.mineru_loader import MinerULoader
from src.vectorstore import build_index

# 环境变量占位符前缀（未替换真实 Key 时给出提示）
PLACEHOLDER_PREFIX = "your-"


def _check_mineru_key() -> str:
    """检查 MinerU Token 是否已配置，未配置则给出提示后退出。"""
    api_key = os.getenv("MINERU_API_KEY", "")
    if not api_key or api_key.startswith(PLACEHOLDER_PREFIX):
        print("错误：未配置 MINERU_API_KEY，请在 .env 中填写 MinerU 精准解析 API Token")
        print("提示：复制 .env.example 为 .env 后替换占位符")
        sys.exit(1)
    return api_key


def main() -> None:
    parser = argparse.ArgumentParser(description="企业年报 RAG 建库")
    parser.add_argument("--reports-dir", default="data/reports", help="年报 PDF 目录")
    parser.add_argument("--db-dir", default="data/db", help="索引持久化目录")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    pdf_files = sorted(reports_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"错误：{reports_dir} 下没有找到 PDF 文件，请先放入公司年报")
        sys.exit(1)

    api_key = _check_mineru_key()
    print(f"共发现 {len(pdf_files)} 个 PDF，开始解析...")

    loader = MinerULoader(
        file_paths=pdf_files,
        api_key=api_key,
        model_version="vlm",
        is_ocr=False,
        enable_formula=False,
        enable_table=True,
    )
    # 解析并统计文档数
    docs = list(tqdm(loader.lazy_load(), desc="MinerU 解析", unit="块"))
    print(f"解析完成，共 {len(docs)} 个内容块")

    # 分块
    chunks = split_documents(docs)
    print(f"分块完成，共 {len(chunks)} 个分块")

    # 建库并持久化（多模态向量：文本+图片统一空间，图文可互相检索）
    vectorstore = build_index(chunks, get_multimodal_embeddings(), args.db_dir)
    print(f"建库完成，索引已保存到 {args.db_dir}")

    # 简要统计各文件的分块数，便于核对
    from collections import Counter

    counter = Counter(c.metadata.get("source") for c in chunks)
    for source, count in counter.items():
        print(f"  - {source}: {count} 块")


if __name__ == "__main__":
    main()
