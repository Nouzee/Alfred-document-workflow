"""
TF-IDF Alpha 因子提取模块
==============================
利用 TF-IDF 权重识别文档中的 "独特关键词" (相较于背景语料库)。

TF-IDF = TF(t,d) × IDF(t)
  TF(t,d): 词 t 在文档 d 中的频率
  IDF(t) : log( (N - df + 0.5) / (df + 0.5) + 1 )  (BM25 平滑)

用途:
  1. 提取每篇研报的 "独有信号词" (区别于行业共识用语)
  2. 筛选高 TF-IDF 金融关键词 → 可能承载 Alpha 信息
  3. 与 Hephaestus 因子库碰撞 → 检测共线性
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .dtm import DTMMaker, DTMatrix, Tokenizer, CHINESE_STOPWORDS


@dataclass
class KeyTerm:
    """TF-IDF 提取的关键词条"""

    term: str
    tf: float
    idf: float
    tfidf: float
    rank: int = 0

    def __repr__(self):
        return f"KeyTerm({self.term!r}, tfidf={self.tfidf:.4f})"


@dataclass
class AlphaCandidate:
    """Alpha 候选因子"""

    term: str
    tfidf: float
    financial_relevance: float  # 金融相关性得分 (0-1)
    potential_collinearity: list[str] = field(default_factory=list)
    suggested_action: str = ""


class TFIDFAnalyzer:
    """TF-IDF 分析器"""

    def __init__(
        self,
        tokenizer: Optional[Tokenizer] = None,
        background_corpus: Optional[list[str]] = None,
    ):
        self.tokenizer = tokenizer or Tokenizer()
        self.maker = DTMMaker(self.tokenizer)
        self.background_docs = background_corpus or []
        self._background_idf: dict[str, float] = {}
        self._is_fitted = False

    def fit_background(self, documents: Optional[list[str]] = None) -> "TFIDFAnalyzer":
        """用背景语料库拟合 IDF 值"""
        docs = documents or self.background_docs
        if not docs:
            return self

        dtm = self.maker.build(docs)
        N = len(docs)

        for i, term in enumerate(dtm.vocabulary):
            df = np.count_nonzero(dtm.matrix[:, i])
            self._background_idf[term] = self._smooth_idf(N, df)

        self._is_fitted = True
        return self

    @staticmethod
    def _smooth_idf(N: int, df: int) -> float:
        """BM25 平滑 IDF"""
        return math.log((N - df + 0.5) / (df + 0.5) + 1.0)

    def compute_tfidf(self, text: str, top_n: int = 20) -> list[KeyTerm]:
        """计算单文档的 TF-IDF 并返回 Top-N 关键词"""
        doc = self.tokenizer.tokenize(text)
        total_terms = doc.total_terms or 1

        terms: list[KeyTerm] = []
        for term, count in doc.term_frequency.items():
            tf = count / total_terms
            idf = self._background_idf.get(term, self._smooth_idf(100, 1))
            tfidf = tf * idf
            terms.append(KeyTerm(term=term, tf=tf, idf=idf, tfidf=tfidf))

        terms.sort(key=lambda x: x.tfidf, reverse=True)
        for i, t in enumerate(terms[:top_n]):
            t.rank = i + 1

        return terms[:top_n]

    def extract_alpha_candidates(
        self,
        text: str,
        financial_vocabulary: Optional[set[str]] = None,
        hephaestus_factors: Optional[list[str]] = None,
    ) -> list[AlphaCandidate]:
        """
        从文本提取 Alpha 候选因子。

        financial_vocabulary: 已知的金融术语集 (用于过滤非金融高频词)
        hephaestus_factors: Hephaestus 因子库中的现有因子名 (用于检测共线性)
        """
        key_terms = self.compute_tfidf(text, top_n=30)
        fin_vocab = financial_vocabulary or set()
        heph_factors = hephaestus_factors or []

        candidates: list[AlphaCandidate] = []
        for kt in key_terms:
            # 过滤: 排除停用词
            if kt.term in CHINESE_STOPWORDS:
                continue

            # 金融相关性得分
            fin_rel = 0.3  # 基础分
            if kt.term in fin_vocab:
                fin_rel = 0.9
            elif any(
                keyword in kt.term
                for keyword in ["增长", "利润", "收入", "成本", "率", "资产", "负债", "订单", "产能"]
            ):
                fin_rel = 0.7

            # 共线性检测
            collinear = []
            for factor_name in heph_factors:
                if kt.term in factor_name or factor_name in kt.term:
                    collinear.append(factor_name)

            action = ""
            if collinear:
                action = f"与 H 因子库中的 {collinear} 高度共线，建议正交化处理"

            if fin_rel > 0.4 and kt.tfidf > 0.01:  # 最低阈值
                candidates.append(AlphaCandidate(
                    term=kt.term,
                    tfidf=kt.tfidf,
                    financial_relevance=fin_rel,
                    potential_collinearity=collinear,
                    suggested_action=action,
                ))

        return candidates

    def compare_documents(self, doc1: str, doc2: str, top_n: int = 10) -> dict:
        """比较两篇文档的 TF-IDF 差异 — 找出各自的独特关键词"""
        kt1 = {k.term: k for k in self.compute_tfidf(doc1, top_n=50)}
        kt2 = {k.term: k for k in self.compute_tfidf(doc2, top_n=50)}

        # 文档 1 独有高 TF-IDF 词 (不在文档 2 的 Top-50 中)
        unique_to_1 = sorted(
            [k for k in kt1.values() if k.term not in kt2],
            key=lambda x: x.tfidf,
            reverse=True,
        )[:top_n]

        # 文档 2 独有高 TF-IDF 词
        unique_to_2 = sorted(
            [k for k in kt2.values() if k.term not in kt1],
            key=lambda x: x.tfidf,
            reverse=True,
        )[:top_n]

        # 共享关键词
        shared = sorted(
            [k for k in kt1.values() if k.term in kt2],
            key=lambda x: x.tfidf,
            reverse=True,
        )[:top_n]

        return {
            "unique_to_doc1": unique_to_1,
            "unique_to_doc2": unique_to_2,
            "shared_keywords": shared,
        }
