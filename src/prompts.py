"""提示词定义：问答提示词（要求引用来源、禁止编造）。"""
from langchain_core.prompts import ChatPromptTemplate

# 问答系统提示词
QA_SYSTEM_PROMPT = """你是一个基于公司年报资料的问答助手。

要求：
1. 仅根据提供的资料回答问题，不要编造资料中没有的信息；
2. 若资料不足以回答，请明确说明"资料中未找到相关信息"；
3. 涉及数字、比例等信息时，尽量引用资料中的原文数据；
4. 回答使用中文，简洁准确。

资料片段格式：每个片段前标注【片段N｜来源：文件名 第X页】。"""

# 问答提示模板：context 由检索/重排结果格式化而来
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", QA_SYSTEM_PROMPT),
        ("human", "资料：\n{context}\n\n问题：{question}"),
    ]
)
