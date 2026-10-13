"""LLM 封装。

- get_vlm()：通义千问多模态模型（qwen-vl），可接收图片+文本混合输入，
  用于回答生成（当检索结果包含图片/图表时能看图作答）。
"""
import os

from langchain_community.chat_models import ChatTongyi

# 多模态问答模型（qwen-vl-max 识别精度高；对成本敏感可换 qwen-vl-plus）
VLM_MODEL = "qwen-vl-max"


def get_vlm(model: str = VLM_MODEL) -> ChatTongyi:
    """返回多模态 ChatTongyi 实例（从环境变量读取 DASHSCOPE_API_KEY）。

    支持 content=[{"image": 图片路径}, {"text": "..."}] 的图文混合输入，
    用于回答生成阶段：检索结果包含图片块时，把图片一起送入模型作答。
    """
    return ChatTongyi(
        model_name=model,
        temperature=0.0,
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
    )
