"""
DTM (Document-Term Matrix) 文档-词条矩阵引擎
================================================
将非结构化文本转换为结构化词频矩阵。
支持: jieba 分词 / HanLP 选项 / 停用词过滤 / 金融专用分词
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ============================================================
# 中文停用词表 (精简高频停用词)
# ============================================================
CHINESE_STOPWORDS: set[str] = {
    # 虛词
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
    "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
    "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
    "所", "为", "所以", "因为", "但是", "然而", "虽然", "如果", "可以",
    "这个", "那个", "这些", "那些", "什么", "怎么", "怎样", "哪", "哪个",
    "之", "其", "以", "及", "而", "且", "或", "但", "与", "于", "对",
    "从", "被", "把", "向", "让", "将", "更", "比", "最", "又", "再",
    "也", "还", "只", "才", "便", "则", "却", "勿", "另", "各", "每",
    # 金融报告常用虚词 (非情感承载词)
    "其中", "分别", "同比", "环比", "其中", "截至", "报告期", "本期",
    "上年", "同期", "年初", "年末", "期末", "年初至", "报告期末",
    "万元", "亿元", "亿元以上", "%", "％", "元", "股", "手",
    "公司", "有限", "股份", "集团", "及其", "以及",
}

ENGLISH_STOPWORDS: set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "can", "shall", "you", "your",
    "we", "our", "they", "their", "he", "she", "it", "its", "this", "that",
    "these", "those", "am", "not", "no", "nor", "so", "if", "then", "than",
    "too", "very", "just", "about", "above", "after", "again", "all", "any",
    "each", "every", "few", "more", "most", "other", "some", "such", "only",
    "own", "same", "into", "over", "under", "up", "out", "off", "down",
    "here", "there", "when", "where", "why", "how", "which", "who", "whom",
}

# 中文句子分割
CHINESE_SENTENCE_DELIMITERS = re.compile(r"[。！？；\n]+")

# 英文句子分割
ENGLISH_SENTENCE_DELIMITERS = re.compile(r"[.!?;]+\s+")


@dataclass
class TokenizedDocument:
    """分词后的文档"""

    raw_text: str
    language: str  # "zh" | "en"
    tokens: list[str] = field(default_factory=list)
    sentences: list[list[str]] = field(default_factory=list)
    term_frequency: Counter = field(default_factory=Counter)

    @property
    def total_terms(self) -> int:
        return len(self.tokens)

    @property
    def unique_terms(self) -> int:
        return len(self.term_frequency)


@dataclass
class DTMatrix:
    """文档-词条矩阵"""

    documents: list[TokenizedDocument]
    vocabulary: list[str] = field(default_factory=list)
    matrix: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape

    def get_term_vector(self, doc_idx: int) -> np.ndarray:
        return self.matrix[doc_idx]


class Tokenizer:
    """金融文本分词器"""

    def __init__(
        self,
        language: str = "zh",
        stopwords: Optional[set[str]] = None,
        use_jieba: bool = True,
        custom_terms: Optional[list[str]] = None,
    ):
        self.language = language
        self.stopwords = stopwords or (
            CHINESE_STOPWORDS if language == "zh" else ENGLISH_STOPWORDS
        )
        self.use_jieba = use_jieba
        self._jieba_loaded = False
        self._custom_terms = custom_terms or []

    def _ensure_jieba(self) -> None:
        if self._jieba_loaded:
            return
        try:
            import jieba

            # 金融术语优先
            for term in self._custom_terms:
                jieba.add_word(term)
            self._jieba = jieba
            self._jieba_loaded = True
        except ImportError:
            self.use_jieba = False

    def tokenize(self, text: str) -> TokenizedDocument:
        """对文本分词，返回 TokenizedDocument"""
        doc = TokenizedDocument(raw_text=text, language=self.language)

        if self.language == "zh" and self.use_jieba:
            self._ensure_jieba()
            if self._jieba_loaded:
                doc.tokens = [
                    w.strip()
                    for w in self._jieba.cut(text)
                    if w.strip() and w.strip() not in self.stopwords
                ]
            else:
                doc.tokens = self._fallback_tokenize_zh(text)
        elif self.language == "zh":
            doc.tokens = self._fallback_tokenize_zh(text)
        else:
            doc.tokens = self._tokenize_en(text)

        doc.term_frequency = Counter(doc.tokens)
        doc.sentences = self._split_sentences(text)
        return doc

    def _fallback_tokenize_zh(self, text: str) -> list[str]:
        """无 jieba 时的回退分词 — 基于字符 2-gram + 词典匹配"""
        # 清理非中文字符
        cleaned = re.sub(r"[^一-鿿\w]+", " ", text)
        # 简单按空格和标点切分
        words = re.findall(r"[一-鿿]{2,}|\w+", cleaned)
        return [w for w in words if w not in self.stopwords]

    def _tokenize_en(self, text: str) -> list[str]:
        words = re.findall(r"[a-zA-Z]+", text.lower())
        return [w for w in words if w not in self.stopwords]

    def _split_sentences(self, text: str) -> list[list[str]]:
        """将文本分割为句子，并对每个句子分词"""
        if self.language == "zh":
            raw = CHINESE_SENTENCE_DELIMITERS.split(text)
        else:
            raw = ENGLISH_SENTENCE_DELIMITERS.split(text)
        sentences = []
        for s in raw:
            s = s.strip()
            if not s:
                continue
            if self.language == "zh" and self.use_jieba and self._jieba_loaded:
                tokens = [
                    w.strip()
                    for w in self._jieba.cut(s)
                    if w.strip() and w.strip() not in self.stopwords
                ]
            elif self.language == "zh":
                tokens = self._fallback_tokenize_zh(s)
            else:
                tokens = self._tokenize_en(s)
            if tokens:
                sentences.append(tokens)
        return sentences


class DTMMaker:
    """构建文档-词条矩阵"""

    def __init__(self, tokenizer: Optional[Tokenizer] = None):
        self.tokenizer = tokenizer or Tokenizer()

    def build(self, documents: list[str]) -> DTMatrix:
        """将多篇文档构建为 DTM"""
        tokenized = [self.tokenizer.tokenize(doc) for doc in documents]

        # 构建全局词汇表 (出现次数 >= min_df 的词汇)
        all_terms: set[str] = set()
        for doc in tokenized:
            all_terms.update(doc.term_frequency.keys())
        vocabulary = sorted(all_terms)

        # 构建矩阵: rows=documents, cols=vocabulary
        D = len(tokenized)
        V = len(vocabulary)
        matrix = np.zeros((D, V), dtype=np.int32)
        term_to_idx = {term: i for i, term in enumerate(vocabulary)}

        for i, doc in enumerate(tokenized):
            for term, count in doc.term_frequency.items():
                if term in term_to_idx:
                    matrix[i, term_to_idx[term]] = count

        return DTMatrix(documents=tokenized, vocabulary=vocabulary, matrix=matrix)

    def build_single(self, text: str) -> DTMatrix:
        """单文档 DTM (供快速分析)"""
        return self.build([text])
