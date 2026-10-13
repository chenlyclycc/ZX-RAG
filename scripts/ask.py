"""CLI：加载索引，命令行问答（混合检索 + qwen3.7-text-rerank 重排 + 带引用回答）。

用法：
    python scripts/ask.py "中芯国际2024年营业收入是多少？"
    python scripts/ask.py                # 进入交互式问答
"""
import argparse
import os
import sys
from pathlib import Path

# 允许直接从 scripts/ 目录运行脚本时导入 src 包
sys.path.append(str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.embeddings import get_multimodal_embeddings
from src.llm import get_vlm
from src.prompts import qa_prompt
from src.qa_chain import build_qa_chain
from src.reranking import build_reranker
from src.retrieval import build_hybrid_retriever
from src.vectorstore import load_index


def _check_keys() -> None:
    """检查 DashScope Key 是否已配置，未配置则给出提示后退出。

    重排已改为百炼 qwen3.7-text-rerank API，与向量化、生成共用 DashScope Key，故只校验 DashScope。
    """
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "")
    if dashscope_key.startswith("your-") or not dashscope_key:
        print("错误：未配置 DASHSCOPE_API_KEY，请在 .env 中填写")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="企业年报 RAG 命令行问答")
    parser.add_argument("question", nargs="?", default=None, help="要问的问题（缺省则进入交互模式）")
    parser.add_argument("--db-dir", default="data/db", help="索引持久化目录")
    parser.add_argument("--top-k", type=int, default=30, help="混合检索召回数量")
    parser.add_argument("--top-n", type=int, default=5, help="重排后保留数量")
    args = parser.parse_args()

    _check_keys()

    # 加载索引与原始分块文档（多模态向量：文本+图片统一空间）
    vectorstore, documents = load_index(args.db_dir, get_multimodal_embeddings())
    print(f"已加载索引：{len(documents)} 个分块")

    # 组装检索 -> 重排 -> 生成链路
    # 重排用百炼 qwen3.7-text-rerank API（在线相关性打分）；回答生成用多模态 qwen-vl（能看图）
    vlm = get_vlm()
    hybrid_retriever = build_hybrid_retriever(vectorstore, documents, k=args.top_k)
    reranker = build_reranker(hybrid_retriever, top_n=args.top_n)
    # 传入原始检索器：重排会把图片块挤出 top-n，由问答链从检索结果补充图片块供模型看图
    chain = build_qa_chain(reranker, vlm, qa_prompt, retriever=hybrid_retriever)

    def run_question(question: str) -> None:
        print(f"\n问题：{question}\n")
        result = chain.invoke(question)
        print("回答：")
        print(result["answer"])
        print("\n引用来源：")
        for c in result["citations"]:
            page_txt = f"第{c['page']}页" if c["page"] is not None else "页码未知"
            print(f"  - {c['source']} {page_txt}")

    if args.question:
        run_question(args.question)
        return

    # 交互模式
    print("进入交互问答模式，输入 exit 或 quit 退出。")
    while True:
        try:
            question = input("\n请输入问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break
        run_question(question)


if __name__ == "__main__":
    main()
