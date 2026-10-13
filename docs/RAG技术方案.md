# 企业年报 RAG 技术方案

> 基于 LangChain 框架的企业年报问答系统（RAG）技术方案
> 版本：v0.4（重排改用阿里云百炼 qwen3.7-text-rerank 在线接口，替换原本地重排器）｜日期：2026-09-24
> 历史：v0.3（阶段一增强已实测通过：多模态图片 Embedding + Chroma 向量库）

---

## 1. 项目概述

### 1.1 项目目标

利用 **LangChain 框架**构建一个面向**公司年报 PDF** 的 RAG（检索增强生成）问答系统。用户把公司年报 PDF 放入项目数据目录后，系统自动解析、建库，用户即可用自然语言提问，系统基于年报内容给出带「文件名+页码」引用的回答。解析出的**图片（表格截图等）同样进入向量库**，问答链路使用**多模态模型真正看图**作答。

### 1.2 项目范围

- **本阶段（阶段一）**：命令行问答。流程：解析 PDF（含图片提取）→ 分块 → 多模态向量化建库 → 混合检索 → 重排 → 多模态生成回答。
- **后续阶段（阶段二）**：Streamlit Web 界面（上传 PDF、网页问答、引用来源展示）。

### 1.3 输入数据

- 公司年报 PDF（用户自行收集，放入 `data/reports/`），表格多、版面复杂。
- 现有样例：《中芯国际2024年年度报告.pdf》（222 页，已放入 `data/reports/`）。

---

## 2. 技术选型对比

### 2.1 LLM：qwen3.7-text-rerank（重排）+ Qwen-VL-Max（多模态生成）

| 用途 | 选型 | 说明 |
|---|---|---|
| 重排 | 阿里云百炼 `qwen3.7-text-rerank`（`dashscope.TextReRank`） | 专用重排模型，对「查询-文档」成对打分、按相关性降序取 top_n；走在线 API，无需本地权重、不占本地算力 |
| **生成** | **`qwen-vl-max`（`ChatTongyi`）** | **多模态模型**，HumanMessage content 支持 `{"image": 图片路径}` 与 `{"text": ...}` 混排，可真正看图回答 |

> **重排与生成分离的原因**：检索到的候选块同时包含文本与图片（`IMAGE:` 前缀），生成必须用能看图片的多模态模型（qwen-vl-max）；重排只是对候选文本按相关性打分排序，用专用重排模型 `qwen3.7-text-rerank` 即可，互不冲突。

> **实施要点（实测确认）**：`qwen3.7-text-rerank` 与向量化、生成共用 `DASHSCOPE_API_KEY`；调用返回 `output.results`（每项含 `index` 与 `relevance_score`），状态码非 200 时抛错。
> qwen-vl-max 返回的 `content` 可能是纯字符串，也可能是 `[{text: ...}]` 列表，`qa_chain` 已用 `_extract_answer_text()` 统一转成纯文本。

### 2.2 Embedding：Qwen3-VL-Embedding（多模态，文本+图片统一向量空间）

| 维度 | 选型 | 说明 |
|---|---|---|
| 类 | 自定义 `MultimodalEmbeddings`（继承 `langchain_core.embeddings.Embeddings`），内部调 DashScope `MultiModalEmbedding` | 文本与图片映射到**同一语义空间**，实现「以文搜图」（用文字查询直接检索图片块） |
| 模型 | `qwen3-vl-embedding`，`dimension=1024` | 支持 2560/2048/1536/1024/768/512/256 维，中文效果好 |
| 输入 | 文本直接传；图片块（`IMAGE:` 前缀）先转 **base64 data URI**（`_image_to_data_uri()`，mime 映射 jpg→jpeg 等）再以 `{"image": ...}` 传入 | |
| API Key | `DASHSCOPE_API_KEY`（系统环境变量，实测可用） | 与既往练习一致 |
| 返回结构 | `resp.output["embeddings"][0]["embedding"]`（兼容单数/复数字段名） | 实测确认 |

> 原 `get_embeddings()`（text-embedding-v3 纯文本）保留未删，多模态版本通过 `get_multimodal_embeddings()` 获取，全库（文本+图片）统一使用。

### 2.3 PDF 解析：MinerU API + 自定义 Loader（含图片提取）

| 方案 | 优点 | 缺点 | 结论 |
|---|---|---|---|
| `PyPDFLoader`（LangChain 原生） | 轻量、无需额外 Key | 只抽纯文本，**年报表格信息全部丢失**，分块会切碎语义单元 | 不采用 |
| `DoclingLoader`（langchain-docling） | 结构化解析、保留表格，LangChain 原生 Loader | 本地模型重、解析慢、需要本机资源 | 备选 |
| **MinerU API（本方案）** | 云端解析精度高（vlm 模型），表格/公式/版面还原好；官方文档与旧项目均有使用经验 | 需自写 Loader（官方虽已有 `langchain-mineru`/`mineru-open-sdk`，但缺少「超 200 页分段 + 页码还原 + 图片提取」能力）；依赖 API Key 与额度 | **采用** |

> **官方生态补充**：MinerU-Ecosystem 已提供 `langchain-mineru`（`MinerULoader`，`mode="precision"`、支持 `pages`/`split_pages`）和 `mineru-open-sdk`（`MinerU(token)` 客户端，`extract()`/`extract_batch()`/`get_batch()`）。本项目因需对 222 页年报自动分段、还原全局页码并提取图片，仍采用自写 Loader，但**批量查询端点是参照官方 SDK 源码修正的**（见下）。

**MinerU 接入要点（依据官方文档 `https://mineru.net/apiManage/docs` + 官方 SDK 源码实测）：**

- 接口：精准解析 API，需 Token。本地文件用 `POST /api/v4/file-urls/batch`（申请预签名 PUT 链接 → 上传 → 自动提交任务），比旧项目「传 OSS URL」的方式更贴合本地文件场景。
- 鉴权：Header `Authorization: Bearer <token>`。
- 模型版本：`model_version="vlm"`（已确认选用）。
- 解析参数：`enable_table=true`（年报表格必开）；`enable_formula=false`（年报公式少，省额度）；`is_ocr=false` 起步（若实际 PDF 含扫描页再开）；`language="ch"`。
- 结果获取：轮询 **`GET /api/v4/extract-results/batch/{batch_id}`**（⚠️ 官方文档中的单任务轮询为 `GET /api/v4/extract/task/{task_id}`，但批量上传任务走的是 `extract-results/batch` 端点，按官方 SDK `client.py` 的 `get_batch()` 实测确认；原先误用 `/api/v4/extract/batch/` 会返回 404）。状态 `pending/running/done/failed/converting`；`done` 后返回 `full_zip_url`。
- 响应结构：任务列表在 **`data.extract_result`** 字段下（每项含 `task_id/state/file_name/full_zip_url/err_msg` 等），Loader 的 `_extract_tasks()` 已做多字段兼容。
- 结果内容：zip 内含 `full.md`（Markdown，含表格）、`*_content_list.json`（内容列表，含**页码信息**）、`images/`（解析出的**图片文件**，如表格截图 jpg）、`layout.json` 等。
- **噪音过滤**：`content_list` 中每页重复的版面块（`header` 页眉 / `footer` 页脚 / `page_number` 页码 / `footnote` 脚注）会污染检索（实测 222 页年报产生 444 块噪音，BM25 检索"营业收入"时被页眉大量命中），Loader 建库时直接过滤，只保留 `text/table/title` 等内容块。
- **图片提取（v0.3 新增，实测确认）**：MinerU vlm 输出中**没有独立的 image 类型块**，图片以 `img_path` 字段挂在 table/text 等块上（年报中主要是表格截图）。原实现只处理 `type=="image"` 导致图片（连带表格文本）从未入库。现改为：**任何带 `img_path` 的块都提取 zip 内对应图片文件**，保存到 `data/images/<源文件名>/p<页码>_<序号>.<扩展名>`，产出 `page_content="IMAGE:<绝对路径>"` 的图片 Document（`block_type="image"`），与文本块一起多模态向量化。
- **表格文本入库（v0.3 新增）**：表格块无 `text/content/html` 字段、只有 `table_body`（HTML），原 `_block_to_text` 返回空导致整个表格块被丢弃。现新增 `_html_table_to_text()` 把 HTML 表格转成纯文本行（单元格 `|` 分隔、行换行），表格文本作为独立 Document 入库可检索。
- 限额：单文件 ≤200MB、≤200 页；每账号每天 1000 页高优先级额度。
- **超页处理**：中芯国际年报 222 页 > 200 页上限 → Loader 内按 `page_ranges` 自动分段解析（如 `1-200`、`201-222` 两段），并把段内 `page_idx` 加上偏移还原为全局页码。

**LangChain 接入方式**：自定义 `MinerULoader`，继承 `langchain_core.document_loaders.BaseLoader`，把 MinerU 的 content_list 按内容块转换为 `Document(page_content=..., metadata={"source": 文件名, "page": 页码, "company": 公司名, "block_type": 块类型})`，从而完全融入 LangChain 的后续流程（分块/建库/检索）。

### 2.4 向量库：Chroma

- 使用 `langchain_chroma.Chroma`（`chromadb` 持久化，`persist_directory="data/db"`，collection 名 `zx_rag`）。
- 本地持久化为 `chroma.sqlite3`，无独立服务进程；`build_index()` 建库前先删除同名旧 collection（`_reset_collection`），避免重复建库累积脏数据。
- 同时把原始分块 `Document` 列表序列化为 `documents.pkl` 供 BM25 重建与元数据使用。
- 已从 FAISS（`langchain_community.vectorstores.FAISS`）迁移（faiss-cpu 依赖已移除，`requirements.txt` 增加 `chromadb`、`langchain-chroma`）。

### 2.5 混合检索：EnsembleRetriever

- 关键词路：`BM25Retriever`（`rank_bm25`），擅长命中公司名、股票代码、精确术语。
- 语义路：Chroma `as_retriever`，擅长语义相近的泛化表达（多模态向量同时覆盖文本块与图片块，**文字查询可直接召回图片**）。
- 融合：`EnsembleRetriever(retrievers=[bm25, chroma], weights=[0.3, 0.7])`（实测调优，见下）。
- ⚠️ **导入路径（实测确认）**：langchain 1.x 已移除 `langchain.retrievers`，`EnsembleRetriever`、`BM25Retriever` 改从 **`langchain_classic.retrievers`** 导入（`langchain-classic==1.0.8`）。
- ⚠️ **中文分词（实测确认）**：`rank_bm25` 默认按空白分词，中文文本无空格会把整句当成一个 token 导致 BM25 失效，必须给 `BM25Retriever` 传 `preprocess_func`（jieba 分词，`jieba.cut_for_search`）。
- ⚠️ **权重调优（实测确认）**：MinerU 内容块碎片化严重（222 页年报 3153 块中约 72% 长度 <30 字符，如"□适用 √不适用"），BM25 对短文本打分虚高会霸榜。权重由起步 0.5/0.5 调为 **0.3/0.7**（Chroma 语义路为主），长内容块（含财务数字的完整段落）才能进入重排候选。

### 2.6 重排：DashScopeQwenRerank（百炼 qwen3.7-text-rerank，已确认）

- 用 `ContextualCompressionRetriever` 包一层自定义 `DashScopeQwenRerank`，由百炼专用重排模型 `qwen3.7-text-rerank` 对候选块按相关性打分、降序取 top-N 送入生成。
- 流程：混合检索召回 top-30 → `qwen3.7-text-rerank` 重排取 top-5（数值为起步值，实施时调优）。
- ⚠️ **导入路径（实测确认）**：`ContextualCompressionRetriever` 需从 `langchain_classic.retrievers` 导入；`BaseDocumentCompressor` 自 `langchain_core.documents` 导入。
- ⚠️ **不用 `langchain_community.DashScopeRerank` 的原因**：其内部会把模型名覆盖为 `gte_rerank`，故在 `src/reranking.py` 自定义 `DashScopeQwenRerank`，直接调用 `dashscope.TextReRank.call(model="qwen3.7-text-rerank", ...)`，保留原 Document 元数据并附 `relevance_score`。
- ⚠️ **图片块补充（v0.3 新增，实测确认）**：图片块的 `page_content` 是 `IMAGE:<路径>`，文本重排时被当成低信息量片段挤到末尾，top-n 结果几乎不含图片。为保证「看图作答」，问答链从**原始检索结果**中找回重排未保留的图片块（去重、上限 `MAX_IMAGES=3`），一并送入多模态模型。

### 2.7 生成：多模态 LCEL 问答链（带引用）

- 用 LCEL 组装：`RunnableParallel(docs=reranker, retrieved=retriever, question=...) → _generate`。
- **多模态消息构造**（`_build_multimodal_content`）：图片块放前面（`{"image": 图片路径}`），文本块汇总为 `{"text": "资料：...\n\n问题：..."}`，一起组成 HumanMessage content；system 提示词取 `prompts.QA_SYSTEM_PROMPT`。
- 回答格式：正文 + 「引用来源（文件名、页码）」列表，引用取自检索结果的 `metadata`（含图片块的页码）。
- 提示词要求：仅基于给定资料回答，资料不足时明确说明，不编造。

---

## 3. 系统架构图

```mermaid
flowchart TD
    A[公司年报 PDF<br/>data/reports/] --> B[MinerULoader 自定义Loader<br/>批量上传 + 轮询 + 分段解析]
    B --> C[content_list.json + images/<br/>过滤噪音块 + 还原页码 + 提取 img_path 图片 + 表格转文本]
    C --> D[RecursiveCharacterTextSplitter<br/>分块, 表格块整体保留]
    D --> E[(Chroma 向量库<br/>qwen3-vl-embedding 多模态<br/>文本 + 图片同一向量空间)]
    D --> F[(BM25 索引<br/>rank_bm25)]
    E --> G[EnsembleRetriever 混合检索]
    F --> G
    G --> H[DashScopeQwenRerank 重排<br/>qwen3.7-text-rerank]
    G -.-> I[图片块补充<br/>检索结果中找回 IMAGE: 块, 最多3张]
    H --> I
    I --> J[多模态问答链<br/>qwen-vl-max 看图作答]
    J --> K[回答 + 文件名/页码引用]
```

---

## 4. 模块设计

| 模块 | 职责 | 关键接口 |
|---|---|---|
| `src/loaders/mineru_loader.py` | 调用 MinerU API（批量上传 → 轮询 `extract-results/batch` → 下载 zip → 解析 content_list/页码 → 过滤版面噪音块 → **提取 `img_path` 图片保存到 data/images → 表格 HTML 转文本**），输出 `Document` 列表（含 `block_type="image"` 的图片 Document） | `class MinerULoader(BaseLoader)`；`lazy_load() -> Iterator[Document]`；`_yield_image_doc()`；`_html_table_to_text()` |
| `src/chunking.py` | 分块：`RecursiveCharacterTextSplitter`；表格块（`block_type="table"`）整体保留、不跨切；写入 source/page/company 元数据 | `split_documents(docs) -> List[Document]` |
| `src/embeddings.py` | 多模态向量：`MultimodalEmbeddings` 封装 DashScope `MultiModalEmbedding`（qwen3-vl-embedding，1024 维），文本直传、图片转 base64 data URI；保留原 `get_embeddings()`（text-embedding-v3） | `get_multimodal_embeddings() -> MultimodalEmbeddings`；`get_embeddings() -> DashScopeEmbeddings` |
| `src/vectorstore.py` | **Chroma** 建库/加载/持久化；建库前清旧 collection；同时序列化 `documents.pkl` | `build_index(docs, embeddings, db_dir)`；`load_index(db_dir, embeddings) -> (Chroma, docs)` |
| `src/retrieval.py` | 构建 EnsembleRetriever（BM25 + Chroma，自 `langchain_classic.retrievers` 导入） | `build_hybrid_retriever(vectorstore, chunks, k)` |
| `src/reranking.py` | 构建 ContextualCompressionRetriever + `DashScopeQwenRerank`（调用百炼 qwen3.7-text-rerank API 打分重排） | `build_reranker(retriever, top_n)` |
| `src/llm.py` | 封装 `get_vlm()` 返回 `ChatTongyi(model_name="qwen-vl-max")`，用于多模态生成 | `get_vlm() -> ChatTongyi` |
| `src/prompts.py` | 问答提示词（要求引用来源、禁止编造） | 常量/模板 |
| `src/qa_chain.py` | 多模态 LCEL 问答链：并行取重排结果+原始检索结果，**补充图片块**，构造图文混排 HumanMessage，qwen-vl-max 生成；`_extract_answer_text()` 兼容 content 字符串/列表 | `build_qa_chain(reranker, llm, prompt, retriever=None)` |
| `scripts/ingest.py` | CLI：解析 data/reports/ 下全部 PDF（含图片提取）→ 分块 → 多模态建库并持久化 | `python scripts/ingest.py` |
| `scripts/ask.py` | CLI：命令行问答（重排用 qwen3.7-text-rerank、生成用 qwen-vl-max） | `python scripts/ask.py "问题"` |

---

## 5. 数据流程与数据格式

1. **解析**：`ingest.py` 遍历 `data/reports/*.pdf` → `MinerULoader` 批量上传（超 200 页自动按 `page_ranges` 分段）→ 轮询 `extract-results/batch` → 下载 zip。
2. **规整**：从 `*_content_list.json` 提取每个内容块对应的页码，**过滤版面噪音块（header/footer/page_number/footnote）**；**带 `img_path` 的块提取 zip 内图片到 `data/images/<源文件名>/`**，产出 `IMAGE:` 前缀图片 Document；表格块 `table_body`（HTML）经 `_html_table_to_text()` 转纯文本入库。元数据 `{"source": 文件名, "page": 页码, "company": 公司名, "block_type": 块类型}`。
3. **分块**：`RecursiveCharacterTextSplitter`（`chunk_size`/`chunk_overlap` 起步如 1000/200，实施时按 token 调优）；表格块（`block_type="table"`）整体作为一个块不拆分，图片块 `page_content` 为短路径串本身不会被切开。
4. **建库**：分块结果统一用 `MultimodalEmbeddings`（qwen3-vl-embedding）向量化，文本块与图片块进入**同一向量空间**，写入 Chroma；同一份 `Document` 列表建 BM25 索引。
5. **问答**：用户问题 → EnsembleRetriever 混合召回 top-30 → qwen3.7-text-rerank 重排取 top-5 → **从检索结果补充图片块（最多 3 张）** → 构造图文混排消息 → `qwen-vl-max` 生成 → 输出回答与引用（文件名+页码）。
6. **持久化**：Chroma（`data/db/chroma.sqlite3`）+ `documents.pkl` 保存到 `data/db/`，二次提问直接加载，无需重新解析。

---

## 6. 工程结构

```
ZX-RAG/
├── docs/
│   └── RAG技术方案.md          # 本文档
├── data/
│   ├── reports/                # 公司年报 PDF（用户放入）
│   ├── images/                 # MinerU 提取的图片（按 <源文件名>/ 分子目录），git 忽略
│   └── db/                     # 建库结果（chroma.sqlite3 + documents.pkl），git 忽略
├── src/
│   ├── __init__.py
│   ├── loaders/
│   │   ├── __init__.py
│   │   └── mineru_loader.py    # 自定义 MinerU Loader（含图片提取、表格转文本）
│   ├── chunking.py
│   ├── embeddings.py           # 多模态 MultimodalEmbeddings + 原 text-embedding-v3
│   ├── vectorstore.py          # Chroma 建库/加载
│   ├── retrieval.py
│   ├── reranking.py
│   ├── llm.py                  # ChatTongyi qwen-vl-max(生成)
│   ├── prompts.py
│   └── qa_chain.py             # 多模态问答链（图片补充 + 图文混排）
├── scripts/
│   ├── ingest.py               # CLI：解析（含图片）+ 建库
│   └── ask.py                  # CLI：命令行问答
├── requirements.txt
└── .env.example
```

---

## 7. 环境与依赖

### 7.1 运行环境

- Python 3.11.8（本机已验证可用）
- 建议新建独立虚拟环境 `venv/`

### 7.2 依赖清单（已锁定，实测通过）

```
langchain==1.3.14          # 最新版（2026-07-16）
langchain-community==0.4.2 # 含 DashScopeEmbeddings
langchain-classic==1.0.8   # EnsembleRetriever / ContextualCompressionRetriever
langchain-chroma==1.1.0    # Chroma 向量库（含 chromadb 依赖）
chromadb==1.5.9            # Chroma 持久化存储
dashscope==1.26.5          # DashScopeEmbeddings / MultiModalEmbedding / TextReRank / ChatTongyi 依赖
rank-bm25==0.2.2           # BM25 关键词检索
jieba==0.42.1              # BM25 中文分词（preprocess_func）
pypdf==5.1.0               # 统计 PDF 页数（超页分段）
python-dotenv==1.0.1
requests==2.32.5
tqdm==4.66.5
```

> 说明：`langchain-core`、`langchain-text-splitters` 等由上述包自动安装；`langchain.retrievers` 在 1.x 已移除，重排/混合检索组件自 `langchain-classic` 导入。**`faiss-cpu` 已移除**（v0.3 起向量库改为 Chroma）。安装如遇网络读超时可加 `--timeout 180 --retries 8`；国内网络建议 `-i https://pypi.tuna.tsinghua.edu.cn/simple`（实测 23.5MB 的 chromadb 包用默认源下载极慢）。

### 7.3 环境变量（`.env`）

| 变量 | 说明 | 当前状态 |
|---|---|---|
| `DASHSCOPE_API_KEY` | 阿里云百炼 Key（Embedding + 重排 + qwen-vl-max 共用） | 系统环境变量中已配置（实测可用） |
| `MINERU_API_KEY` | MinerU 精准解析 Token | 用户已填入 `.env`（实测可用） |

> 说明：`load_dotenv()` 不覆盖系统环境变量，故 DASHSCOPE 直接 `os.getenv` 读取系统环境变量，MINERU_TOKEN 放 `.env`。

`.env.example` 占位写法：

```bash
DASHSCOPE_API_KEY="your-dashscope-key"
MINERU_API_KEY="your-mineru-token"
```

---

## 8. 待确认事项与风险

### 8.1 已确认（并已实测通过）

- 重排 = 阿里云百炼 `qwen3.7-text-rerank`（`dashscope.TextReRank`）；生成 = **`qwen-vl-max`（`ChatTongyi`）多模态**。
- Embedding = **`qwen3-vl-embedding`（`MultimodalEmbeddings`，1024 维，文本+图片同一向量空间）**；原 text-embedding-v3 保留。
- 向量库 = **Chroma**（`langchain_chroma.Chroma`，`persist_directory="data/db"`，collection `zx_rag`），已从 FAISS 迁移。
- PDF 解析 = MinerU API（`model_version=vlm`）+ 自定义 Loader；222 页按 `page_ranges` 自动分段、还原全局页码、过滤版面噪音块、**提取 `img_path` 图片到 `data/images/`、表格 HTML 转文本入库**。
- 检索 = 混合检索（BM25 + Chroma，自 `langchain_classic` 导入）+ `qwen3.7-text-rerank` 重排；问答链**从检索结果补充图片块**（最多 3 张）供 qwen-vl-max 看图。
- 回答带「文件名+页码」引用；交互先命令行、后 Streamlit Web。
- **实测结果（v0.3 重建库）**：中芯国际年报解析出 **3679 块 = 3153 文本 + 263 表格 + 263 图片**，Chroma 收录 3679 条记录；图片文件提取至 `data/images/中芯国际2024年年度报告/`（263 张）；多类型问题验证通过——
  - 财务数据：营业收入 577.956 亿元（+27.7%）、归母净利润 36.987 亿元（-23.3%）、研发投入 54.5 亿元/研发人员 2,330 人、毛利率 19%、晶圆销量 802.1 万片
  - 表格+图片：前十大股东持股最高者 HKSCC NOMINEES LIMITED 53.18%（第 108 页，横版股东表格文本已入库）
  - 多模态链路：股东类查询在混合检索 top-30 命中 26 个图片块，问答链自动补充图片块送入 qwen-vl-max 作答
  - 边界测试：问「2025 年营收预测」（资料中无该数据）正确拒绝编造并说明资料实际内容
  - 已知限制：若个别复杂图表 MinerU 未能完整识别（图片/表格均缺失），此类问题无法作答，属解析数据缺失而非检索问题

### 8.2 仍待定（实施时确定）

| 事项 | 说明 |
|---|---|
| 练习用哪几家公司的年报 | 数量决定是否做「按公司隔离检索」（多公司时按 metadata `company` 过滤） |
| 检索调参 | 混合权重、召回 k（起步 30）、重排 top-N（起步 5）、分块大小、图片补充上限 MAX_IMAGES（起步 3） |
| `is_ocr` | 若实际 PDF 含扫描页则开启 |
| 多模态成本 | 全库图片向量化 + qwen-vl-max 生成按 token 计费，多公司建库时注意额度 |

### 8.3 风险

- MinerU 每天 1000 页高优先级额度：多份年报需注意配额；可通过 `page_ranges`/错峰控制。
- 网络限制：MinerU 对国外 URL 会超时，本地文件走批量上传接口，不受影响；PyPI 安装建议用清华镜像。
- LangChain 各集成包版本兼容性：实施时统一锁定版本。

---

## 9. 实施路线

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| 阶段一 | CLI 问答：MinerULoader（含图片提取）→ 分块 → Chroma+BM25 → 混合检索 → 重排 → 多模态问答 | ✅ **已完成并实测通过**：`ingest.py` 建库成功（3679 块，含 263 图片块）；`ask.py` 对中芯国际年报返回带页码引用的准确答案，图片块进入向量库并供 qwen-vl-max 看图 |
| 阶段二 | Streamlit Web：上传 PDF、建库、问答界面、引用展示 | 浏览器内完成「上传 → 提问 → 显示引用」全流程 |

---

## 10. 测试与质量策略

- 核心模块按 TDD 用 pytest 小步验证：分块（表格/图片块不跨切）、MinerU Loader 输出格式（含图片 Document 提取）、多模态向量化、混合检索召回、重排结果、引用元数据。
- 涉及外部 API（MinerU/DashScope）的测试用 mock，保证本地可测。
- 回答质量抽查：选取年报中的数字/表格/图表类问题（如「2024 年营业收入是多少」「前十大股东持股情况」）验证引用页码正确、图片链路可用。

---

## 参考资料

- MinerU 精准解析 API 官方文档：https://mineru.net/apiManage/docs
- MinerU 输出文件说明：https://opendatalab.github.io/MinerU/reference/output_files/
- MinerU-Ecosystem 官方生态（含 `langchain-mineru` Loader 与 `mineru-open-sdk`）：https://github.com/opendatalab/MinerU-Ecosystem
- LangChain Chroma 集成：https://docs.langchain.com/oss/python/integrations/vectorstores/chroma
- Qwen 多模态向量（qwen3-vl-embedding）与 VL 模型：https://help.aliyun.com/zh/model-studio/multimodal-embedding
- LangChain Docling Loader：https://docs.langchain.com/oss/python/integrations/document_loaders/docling
- LangChain PyPDFLoader：https://python.langchain.ac.cn/docs/integrations/document_loaders/pypdfloader/
