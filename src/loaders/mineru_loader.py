"""MinerU 精准解析 API 的自定义 LangChain Document Loader。

LangChain 本身没有 MinerU 的官方 Loader，这里自定义实现：
1. 通过批量上传接口 /api/v4/file-urls/batch 申请预签名上传链接（单文件接口需要公网 URL，不适合本地 PDF）；
2. 上传后轮询批量查询接口 /api/v4/extract/batch/{batch_id} 获取解析结果；
3. 下载结果 zip，读取 content_list.json / full.md，转换为 LangChain Document。

每个 Document 携带元数据：source（原文件名）、page（页码）、company（公司名）、block_type（内容类型）。
超过单任务页数上限（默认 200 页）的年报，会自动按 page_ranges 分段解析并合并。
"""
import io
import json
import re
import time
import zipfile
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import requests
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

# MinerU API 地址（官方文档：https://mineru.net/apiManage/docs）
# 批量查询端点以官方 mineru-open-sdk 源码为准：GET /api/v4/extract-results/batch/{batch_id}
MINERU_BASE_URL = "https://mineru.net"
FILE_URLS_BATCH_URL = f"{MINERU_BASE_URL}/api/v4/file-urls/batch"
EXTRACT_BATCH_URL = f"{MINERU_BASE_URL}/api/v4/extract-results/batch/"

# MinerU 单任务文件页数上限（官方文档）
MAX_PAGES_PER_TASK = 200
# 任务结束状态
_DONE_STATES = {"done", "failed"}
# 版面噪音块类型：页眉/页脚/页码/脚注等，每页重复出现，会污染检索，建库时直接过滤
_NOISE_BLOCK_TYPES = {"header", "footer", "page_number", "footnote"}
# 图片块类型：图片无法作为文本向量化，需要单独提取为图片 Document 供多模态向量化
_IMAGE_BLOCK_TYPE = "image"
# zip 内的图片文件扩展名
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
# 图片 Document 的 page_content 前缀标记，供多模态 Embedding 与问答链识别图片输入
IMAGE_PREFIX = "IMAGE:"


def extract_company_from_filename(filename: str) -> str:
    """从年报文件名中尽量提取公司名，提取不到则返回文件名（不含后缀）。

    示例：
    - "【财报】中芯国际：中芯国际2024年年度报告.pdf" -> "中芯国际"
    - "贵州茅台2024年年度报告.pdf" -> "贵州茅台"
    - "某公司2024年报.pdf" -> "某公司"
    """
    stem = Path(filename).stem
    # 去掉形如 【财报】 的前缀
    name = re.sub(r"^【[^】]*】", "", stem).strip()
    # 优先取冒号/破折号前的部分（如"中芯国际：中芯国际2024年年度报告"）
    for sep in ["：", ":", "—", "-", "_"]:
        if sep in name:
            name = name.split(sep)[0].strip()
            break
    # 去掉形如 "2024年年度报告 / 2024年半年度报告 / 2024年报" 等后缀
    name = re.sub(r"20\d{2}年?(度)?(年度|半年度)?报告$", "", name).strip()
    return name or stem


class MinerULoader(BaseLoader):
    """使用 MinerU 精准解析 API 解析本地 PDF，产出带页码元数据的 LangChain Document。"""

    def __init__(
        self,
        file_paths: Sequence[str | Path],
        api_key: str,
        model_version: str = "vlm",
        is_ocr: bool = False,
        enable_formula: bool = False,
        enable_table: bool = True,
        language: str = "ch",
        max_pages_per_task: int = MAX_PAGES_PER_TASK,
        poll_interval: int = 10,
        timeout: int = 1800,
        images_dir: str | Path = "data/images",
    ):
        """
        Args:
            file_paths: 待解析的本地 PDF 文件路径列表。
            api_key: MinerU 精准解析 API Token（Authorization: Bearer <token>）。
            model_version: 模型版本，可选 pipeline / vlm / MinerU-HTML，年报复杂版面推荐 vlm。
            is_ocr: 是否开启 OCR（扫描件需要开启）。
            enable_formula: 是否开启公式识别（年报公式少，默认关闭省额度）。
            enable_table: 是否开启表格识别（年报必开）。
            language: 文档语言，默认 ch。
            max_pages_per_task: 单任务页数上限，超过自动按 page_ranges 分段。
            poll_interval: 轮询任务状态的间隔秒数。
            timeout: 单个文件解析的总体超时秒数。
            images_dir: 从解析结果中提取的图片保存根目录（按源文件名分子目录）。
        """
        self.file_paths = [Path(p) for p in file_paths]
        self.api_key = api_key
        self.model_version = model_version
        self.is_ocr = is_ocr
        self.enable_formula = enable_formula
        self.enable_table = enable_table
        self.language = language
        self.max_pages_per_task = max_pages_per_task
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.images_dir = Path(images_dir)

    def lazy_load(self) -> Iterator[Document]:
        """逐个文件解析并产出 Document（按需惰性加载，供 LangChain 流程消费）。"""
        for pdf_path in self.file_paths:
            yield from self._load_one_pdf(pdf_path)

    # ---------- 内部实现 ----------

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _load_one_pdf(self, pdf_path: Path) -> Iterator[Document]:
        """解析单个 PDF：分段 -> 批量上传 -> 轮询 -> 下载解压 -> 转 Document。"""
        segments = self._build_segments(pdf_path)
        source_name = pdf_path.name
        company = extract_company_from_filename(source_name)

        # 将本文件的所有分段合并为一次批量上传（file_urls 顺序与 files 请求顺序一致）
        batch_id, file_urls = self._apply_batch_urls(pdf_path, segments)
        self._upload_files(pdf_path, file_urls)
        results = self._poll_batch(batch_id)

        # 按分段顺序把结果对应起来（顺序与提交一致）
        for segment, result in zip(segments, results):
            if result.get("state") != "done":
                err = result.get("err_msg") or result.get("state")
                print(f"[MinerULoader] 分段 {segment['page_ranges']} 解析失败: {err}")
                continue
            zip_bytes = self._download_zip(result.get("full_zip_url", ""))
            if not zip_bytes:
                continue
            # page_offset：page_ranges 分段后，返回的 page_idx 是段内编号，
            # 需要加上本段起始页-1 还原成全局页码（如段 201-222 的第1页 => 全局 201 页）
            page_offset = segment["start"] - 1
            yield from self._parse_zip(
                zip_bytes, source_name, company, page_offset, pdf_path.stem
            )

    def _build_segments(self, pdf_path: Path) -> List[dict]:
        """根据 PDF 页数生成分段列表；不足上限时不带 page_ranges。"""
        total_pages = self._count_pages(pdf_path)
        if total_pages is None:
            # 无法获取页数（如加密 PDF），不指定 page_ranges 直接整本提交
            return [{"start": 1, "end": None, "page_ranges": None}]
        segments = []
        for start in range(1, total_pages + 1, self.max_pages_per_task):
            end = min(start + self.max_pages_per_task - 1, total_pages)
            segments.append(
                {"start": start, "end": end, "page_ranges": f"{start}-{end}"}
            )
        return segments

    def _count_pages(self, pdf_path: Path) -> Optional[int]:
        """用 pypdf 统计 PDF 页数；失败返回 None。"""
        try:
            from pypdf import PdfReader

            return len(PdfReader(str(pdf_path)).pages)
        except Exception as exc:  # 解析失败不影响主流程，交给 MinerU 处理
            print(f"[MinerULoader] 读取页数失败（{exc}），将整本提交")
            return None

    def _apply_batch_urls(
        self, pdf_path: Path, segments: List[dict]
    ) -> Tuple[str, List[str]]:
        """申请批量上传链接。分段较多时给每个分段一个唯一文件名（用文件名关联结果）。"""
        stem = pdf_path.stem
        files = []
        for seg in segments:
            if seg["page_ranges"]:
                name = f"{stem}_p{seg['start']}-{seg['end']}.pdf"
            else:
                name = pdf_path.name
            files.append(
                {
                    "name": name,
                    "is_ocr": self.is_ocr,
                    "page_ranges": seg["page_ranges"],
                }
            )
        payload = {
            "files": files,
            "model_version": self.model_version,
            "enable_formula": self.enable_formula,
            "enable_table": self.enable_table,
            "language": self.language,
        }
        resp = requests.post(
            FILE_URLS_BATCH_URL, headers=self._headers(), json=payload, timeout=60
        )
        resp.raise_for_status()
        body = resp.json()
        if body.get("code") != 0:
            raise RuntimeError(f"MinerU 申请上传链接失败: {body.get('msg')}")
        return body["data"]["batch_id"], body["data"]["file_urls"]

    def _upload_files(self, pdf_path: Path, file_urls: List[str]) -> None:
        """将本地文件内容上传到预签名链接（上传时无需设置 Content-Type 头）。"""
        with open(pdf_path, "rb") as f:
            data = f.read()
        for url in file_urls:
            resp = requests.put(url, data=data, timeout=600)
            if resp.status_code != 200:
                raise RuntimeError(f"MinerU 文件上传失败: HTTP {resp.status_code}")

    def _poll_batch(self, batch_id: str) -> List[dict]:
        """轮询批量解析结果，直到全部完成或超时。"""
        url = f"{EXTRACT_BATCH_URL}{batch_id}"
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            resp = requests.get(url, headers=self._headers(), timeout=60)
            resp.raise_for_status()
            body = resp.json()
            if body.get("code") != 0:
                raise RuntimeError(f"MinerU 查询批量任务失败: {body.get('msg')}")
            tasks = self._extract_tasks(body["data"])
            if tasks and all(t.get("state") in _DONE_STATES for t in tasks):
                return tasks
            # 打印进度（提取页数 / 总页数）
            done = sum(1 for t in tasks if t.get("state") in _DONE_STATES)
            print(
                f"[MinerULoader] 批量任务 {batch_id} 进度: {done}/{len(tasks)} 已完成，等待中..."
            )
            time.sleep(self.poll_interval)
        raise TimeoutError(f"MinerU 批量任务 {batch_id} 轮询超时")

    def _extract_tasks(self, data: object) -> List[dict]:
        """兼容不同返回结构，提取任务列表。

        官方批量查询接口的响应结构为 {"code":0, "data": {"extract_result": [任务...]}}，
        任务列表在 data.extract_result 字段下；这里同时兼容其他常见字段名。
        """
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("extract_result", "tasks", "data", "items"):
                if isinstance(data.get(key), list):
                    return data[key]
            return [data]
        return []

    def _download_zip(self, zip_url: str) -> Optional[bytes]:
        """下载解析结果 zip，返回文件字节。"""
        if not zip_url:
            return None
        resp = requests.get(zip_url, timeout=600)
        if resp.status_code != 200:
            print(f"[MinerULoader] 下载解析结果失败: HTTP {resp.status_code}")
            return None
        return resp.content

    def _parse_zip(
        self,
        zip_bytes: bytes,
        source_name: str,
        company: str,
        page_offset: int,
        source_stem: str,
    ) -> Iterator[Document]:
        """解析 zip 内的 content_list.json（含页码），转换为逐块 Document。

        - 表格块（block_type="table"）作为独立 Document 返回，后续分块时不再拆分，保证表格完整；
        - 任何带 img_path 字段的块（MinerU 中常见于 table/text 块）会额外提取 zip 内图片保存到磁盘，
          以 page_content="IMAGE:<路径>" 的形式产出图片 Document，供多模态向量化与看图问答；
        - 若 zip 中缺少 content_list.json，则退化为整篇 Markdown 一个 Document（页码为空）。
        """
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = zf.namelist()
            content_list_name = next(
                (n for n in names if n.endswith("_content_list.json")), None
            )
            md_name = next((n for n in names if n.endswith("full.md")), None)

            blocks = []
            if content_list_name:
                blocks = json.loads(zf.read(content_list_name).decode("utf-8"))

            if not blocks and md_name:
                # 退路：没有内容列表时，整篇 Markdown 作为一个 Document
                content = zf.read(md_name).decode("utf-8")
                yield Document(
                    page_content=content,
                    metadata={
                        "source": source_name,
                        "page": None,
                        "company": company,
                        "block_type": "full_md",
                    },
                )
                return

            # 预读 zip 内所有图片文件（img_path 引用 zip 内相对路径，需在 zip 中查找）
            zip_images = {
                name: zf.read(name)
                for name in names
                if name.lower().endswith(_IMAGE_EXTS)
            }
            # 图片保存目录：data/images/<源文件名去掉后缀>/
            images_dir = self.images_dir / source_stem
            image_counter = 0

            for block in blocks:
                # 过滤页眉/页脚/页码等版面噪音块，避免污染检索
                if block.get("type") in _NOISE_BLOCK_TYPES:
                    continue
                # 提取图片：MinerU 输出中图片以 img_path 字段挂在块上（常见于 table/text 块），
                # 只要块带 img_path 就额外产出一份图片 Document，供多模态向量化与看图问答
                if block.get("img_path"):
                    image_counter += 1
                    yield from self._yield_image_doc(
                        block,
                        zip_images,
                        images_dir,
                        image_counter,
                        source_name,
                        company,
                        page_offset,
                    )
                # 文本/表格块照常产出（表格块文本也入库，保证可检索）
                content = self._block_to_text(block)
                if not content:
                    continue
                page = self._block_to_page(block, page_offset)
                yield Document(
                    page_content=content,
                    metadata={
                        "source": source_name,
                        "page": page,
                        "company": company,
                        "block_type": block.get("type", "text"),
                    },
                )

    def _yield_image_doc(
        self,
        block: dict,
        zip_images: dict,
        images_dir: Path,
        counter: int,
        source_name: str,
        company: str,
        page_offset: int,
    ) -> Iterator[Document]:
        """把带 img_path 的块转成图片 Document：提取图片文件保存到磁盘，page_content 记录路径。

        - 从块内 img_path 字段在 zip 图片中定位对应文件；
        - 保存到 images_dir，文件名形如 "<页码>_<序号>.<扩展名>"，便于按页追溯；
        - 保存失败（图片缺失等）时跳过该块，不影响其他块解析。
        """
        img_path = block.get("img_path") or block.get("image") or block.get("image_path")
        if not img_path:
            return
        # zip 内路径匹配：优先精确匹配，其次匹配以 img_path 结尾的条目（兼容目录前缀差异）
        zip_name = None
        if img_path in zip_images:
            zip_name = img_path
        else:
            normalized = img_path.lstrip("./")
            for name in zip_images:
                if name.lstrip("./").endswith(normalized) or name.endswith(img_path):
                    zip_name = name
                    break
        if zip_name is None:
            return
        # 保存目录按源文件名隔离，避免不同 PDF 的图片重名冲突
        images_dir.mkdir(parents=True, exist_ok=True)
        page = self._block_to_page(block, page_offset)
        page_txt = f"p{page}" if page is not None else "px"
        suffix = Path(zip_name).suffix or ".jpg"
        saved_path = images_dir / f"{page_txt}_{counter}{suffix}"
        saved_path.write_bytes(zip_images[zip_name])
        yield Document(
            page_content=f"{IMAGE_PREFIX}{saved_path}",
            metadata={
                "source": source_name,
                "page": page,
                "company": company,
                "block_type": _IMAGE_BLOCK_TYPE,
            },
        )

    def _block_to_text(self, block: dict) -> str:
        """把 content_list 中的单个内容块转成文本（兼容多种字段结构）。"""
        for key in ("text", "content"):
            if block.get(key):
                return block[key]
        if block.get("html"):
            return block["html"]
        if block.get("table_body"):
            # 表格块：把 HTML 表格转成纯文本（单元格用竖线分隔、行用换行分隔）
            return self._html_table_to_text(block["table_body"])
        lines = block.get("lines")
        if lines:
            # lines 可能是字符串列表，也可能是 {"text": ...} 字典列表
            parts = []
            for line in lines:
                if isinstance(line, dict):
                    parts.append(line.get("text") or line.get("content") or "")
                else:
                    parts.append(str(line))
            return "\n".join(p for p in parts if p)
        return ""

    @staticmethod
    def _html_table_to_text(html: str) -> str:
        """把表格 HTML 转成便于检索的纯文本行。

        单元格边界转成 " | "，行边界转成换行，再剥离其余标签。
        """
        text = re.sub(r"</t[dh]>", " | ", html, flags=re.IGNORECASE)
        text = re.sub(r"</t[rR]>", "\n", text)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n[ \t|]+", "\n", text)
        return text.strip().strip("|").strip()

    def _block_to_page(self, block: dict, page_offset: int) -> Optional[int]:
        """取内容块页码：page_idx 为 0 基，转成 1 基并加上分段偏移。"""
        page_idx = block.get("page_idx")
        if page_idx is None:
            page_idx = block.get("page")
        if page_idx is None:
            page_idx = block.get("page_number")
        if page_idx is None:
            return None
        try:
            return int(page_idx) + 1 + page_offset
        except (TypeError, ValueError):
            return None
