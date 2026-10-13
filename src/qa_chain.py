"""LCEL 问答链组装（多模态）。

流程：reranker 检索并重排 -> 分离文本块与图片块 -> 构造图文混合消息 ->
多模态 LLM（qwen-vl）生成回答。
一次检索，同时产出回答文本与引用来源列表（文件名+页码取自检索结果的元数据）。

图片块（page_content 以 "IMAGE:" 前缀标记本地路径）作为图片输入与文本一起
送入多模态模型，使回答能参考图表/图片中的信息。
"""
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

from src.loaders.mineru_loader import IMAGE_PREFIX
from src.prompts import QA_SYSTEM_PROMPT

# 每次回答最多送入的图片数量（防止候选图片过多导致上下文膨胀）
MAX_IMAGES = 3


def format_docs(docs: List) -> str:
    """把检索结果格式化为带来源标注的上下文文本。"""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "未知文件")
        page = doc.metadata.get("page")
        page_txt = f"第{page}页" if page is not None else "页码未知"
        parts.append(f"【片段{i}｜来源：{source} {page_txt}】\n{doc.page_content}")
    return "\n\n".join(parts)


def _build_citations(docs: List) -> List[dict]:
    """从检索结果的元数据生成引用来源列表（去重）。"""
    seen = set()
    citations = []
    for doc in docs:
        source = doc.metadata.get("source", "未知文件")
        page = doc.metadata.get("page")
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        citations.append({"source": source, "page": page})
    return citations


def _build_multimodal_content(docs: List, question: str) -> List[dict]:
    """构造多模态模型的 content 列表：图片块转 {"image": 路径}，文本块汇总为文本。

    图片置于文本之前，便于模型先看图再读文字资料；最多取 MAX_IMAGES 张图。
    """
    image_docs = [
        d for d in docs if d.page_content.startswith(IMAGE_PREFIX)
    ][:MAX_IMAGES]
    text_docs = [d for d in docs if not d.page_content.startswith(IMAGE_PREFIX)]

    content: List[dict] = []
    for doc in image_docs:
        image_path = doc.page_content[len(IMAGE_PREFIX):]
        content.append({"image": image_path})
    if text_docs:
        context = format_docs(text_docs)
        content.append({"text": f"资料：\n{context}\n\n问题：{question}"})
    else:
        # 检索结果全是图片时，资料段留空并提示图片位置
        content.append({"text": f"资料：\n（以下图片为相关资料）\n\n问题：{question}"})
    return content


def _extract_answer_text(content) -> str:
    """把多模态模型返回的 content 统一转成纯文本。

    qwen-vl 系列返回的 content 可能是纯字符串，也可能是 [{text: ...}] 列表，
    这里兼容两种结构，保证输出为字符串。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(content)


def build_qa_chain(reranker, llm, prompt, retriever=None):
    """组装问答链：一次检索，输出 {"answer": ..., "citations": [...]}。

    多模态链路不再用 ChatPromptTemplate 渲染（图片需混排进消息 content），
    system 提示词直接取 prompts.QA_SYSTEM_PROMPT 常量；prompt 参数保留兼容。
    retriever 用于补充图片块：文本重排会优先保留文本片段，图片块（IMAGE: 前缀）
    常被挤出 top-n，这里从原始检索结果中找回图片块一并送入多模态模型。
    """

    def _generate(inputs: dict) -> dict:
        """根据检索到的文档生成回答并附带引用来源。"""
        docs = list(inputs["docs"])
        question = inputs["question"]
        # 补充图片块：原始检索结果中被重排挤掉的图片块，追加进上下文供模型看图
        if retriever:
            seen = {id(d) for d in docs}
            extra_images = [
                d
                for d in inputs.get("retrieved") or []
                if d.page_content.startswith(IMAGE_PREFIX) and id(d) not in seen
            ][:MAX_IMAGES]
            docs.extend(extra_images)
        messages = [
            SystemMessage(content=QA_SYSTEM_PROMPT),
            HumanMessage(content=_build_multimodal_content(docs, question)),
        ]
        answer = _extract_answer_text(llm.invoke(messages).content)
        return {"answer": answer, "citations": _build_citations(docs)}

    # RunnableParallel 并行取重排结果、原始检索结果与问题原文，再进入生成步骤
    chain = (
        RunnableParallel(
            docs=reranker,
            question=RunnablePassthrough(),
            retrieved=retriever or RunnablePassthrough(),
        )
        | _generate
    )
    return chain
