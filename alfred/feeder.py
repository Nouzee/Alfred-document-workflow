"""
文档投喂模块 (Feeder)
========================
支持多种输入源:
  1. 纯文本直接输入
  2. JSON / CSV 批量导入
  3. 飞书文档抓取 (Playwright 自动化, 后续阶段接入)
  4. 文件目录批量导入

当前阶段: 手动投喂 + 文件导入
"""

from __future__ import annotations

import json
import re
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class FeedDocument:
    """投喂给 Alfred 的文档"""

    id: str
    title: str = ""
    text: str = ""
    source: str = ""  # 来源: feishu / wechat / file / manual
    author: str = ""  # 研报作者
    institution: str = ""  # 券商/机构
    date: str = ""  # 发布日期
    industry: str = ""  # 行业标签
    metadata: dict = field(default_factory=dict)


class Feeder:
    """文档投喂器"""

    @staticmethod
    def from_text(
        text: str, doc_id: str = "", title: str = "", **kwargs
    ) -> FeedDocument:
        """直接投喂纯文本"""
        return FeedDocument(
            id=doc_id or Feeder._auto_id(),
            title=title or f"Manual_Feed_{Feeder._auto_id()[:8]}",
            text=text.strip(),
            source="manual",
            **kwargs,
        )

    @staticmethod
    def from_file(filepath: str | Path) -> FeedDocument:
        """从文件导入 (支持 .txt / .md / .json)"""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {filepath}")

        suffix = path.suffix.lower()

        if suffix == ".json":
            return Feeder._from_json(path)
        elif suffix == ".csv":
            return Feeder._from_csv(path)
        else:
            # .txt, .md, 或无后缀 → 视为纯文本
            text = path.read_text(encoding="utf-8")
            return FeedDocument(
                id=path.stem,
                title=path.stem,
                text=text.strip(),
                source="file",
            )

    @staticmethod
    def from_directory(dirpath: str | Path, pattern: str = "*.txt") -> list[FeedDocument]:
        """批量导入目录下的所有文本文件"""
        path = Path(dirpath)
        docs = []
        for filepath in sorted(path.glob(pattern)):
            try:
                doc = Feeder.from_file(filepath)
                docs.append(doc)
            except Exception as e:
                print(f"[Feeder] 跳过 {filepath}: {e}")
        return docs

    @staticmethod
    def from_json_records(json_str: str) -> list[FeedDocument]:
        """从 JSON 数组批量导入"""
        data = json.loads(json_str)
        docs = []
        for item in data:
            docs.append(FeedDocument(
                id=item.get("id", Feeder._auto_id()),
                title=item.get("title", ""),
                text=item.get("text", item.get("content", "")),
                source=item.get("source", "json"),
                author=item.get("author", ""),
                institution=item.get("institution", ""),
                date=item.get("date", ""),
                industry=item.get("industry", ""),
                metadata=item.get("metadata", {}),
            ))
        return docs

    # ---------- scraper placeholders ----------

    @staticmethod
    def from_feishu_url(url: str) -> FeedDocument:
        """
        从飞书文档链接抓取内容 (后续阶段接入 Playwright)
        当前为占位，需安装: pip install playwright
        """
        raise NotImplementedError(
            "飞书抓取模块尚未启用。请安装 playwright 后取消注释 feishu_scraper.py"
        )

    # ---------- internals ----------

    @staticmethod
    def _auto_id() -> str:
        import uuid
        return str(uuid.uuid4())[:12]

    @staticmethod
    def _from_json(path: Path) -> FeedDocument:
        data = json.loads(path.read_text(encoding="utf-8"))
        return FeedDocument(
            id=data.get("id", path.stem),
            title=data.get("title", path.stem),
            text=data.get("text", data.get("content", "")),
            source="file",
            author=data.get("author", ""),
            institution=data.get("institution", ""),
            date=data.get("date", ""),
            industry=data.get("industry", ""),
            metadata=data.get("metadata", {}),
        )

    @staticmethod
    def _from_csv(path: Path) -> FeedDocument:
        """CSV 需包含 text 列"""
        rows = list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))
        if not rows:
            raise ValueError(f"CSV 文件为空: {path}")
        # 返回第一条记录 (批量用 from_json_records)
        row = rows[0]
        return FeedDocument(
            id=row.get("id", path.stem),
            title=row.get("title", ""),
            text=row.get("text", row.get("content", "")),
            source="file",
            author=row.get("author", ""),
            institution=row.get("institution", ""),
            date=row.get("date", ""),
            industry=row.get("industry", ""),
        )


def clean_research_text(text: str) -> str:
    """清洗研报文本 — 去除页眉页脚、免责声明等噪声"""
    # 去除常见免责声明段落
    disclaimers = [
        r"免责声明[：:][\s\S]*",
        r"风险提示[：:][\s\S]*",
        r"本报告仅供[^\n]*参考[^\n]*",
        r"投资有风险[^\n]*",
        r"分析师声明[：:][\s\S]*",
    ]

    cleaned = text
    for pattern in disclaimers:
        cleaned = re.sub(pattern, "", cleaned)

    # 去除多余空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
