"""
Alfred 核心情感分析引擎 (The Lingnan Engine)
==================================================
基于词典的金融文本情感分析。

核心公式 (课件第 6 章):
  Sentiment = (Pos - Neg) / (Pos + Neg)

支持:
  - 基础情感得分 (LM 词典匹配)
  - 否定词修正 (negation.py)
  - 转折结构权重调整
  - 多维度情感剖析 (积极/消极/不确定/诉讼/语气)
  - 聚合得分与逐句得分

输出: 结构化 AnalysisResult
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .dictionary import DictionaryLoader, SentimentDictionary
from .dtm import Tokenizer, TokenizedDocument, DTMMaker
from .negation import NegationHandler


@dataclass
class SentimentBreakdown:
    """情感明细"""

    positive_count: int = 0
    negative_count: int = 0
    uncertainty_count: int = 0
    litigious_count: int = 0
    strong_modal_count: int = 0
    weak_modal_count: int = 0

    # 否定词统计
    negation_count: int = 0
    double_negation_count: int = 0

    # 修正后的有效计数 (否定翻转后的)
    positive_effective: int = 0
    negative_effective: int = 0

    @property
    def total_sentiment_words(self) -> int:
        return (
            self.positive_count
            + self.negative_count
            + self.uncertainty_count
            + self.litigious_count
            + self.strong_modal_count
            + self.weak_modal_count
        )


@dataclass
class AlphaSignal:
    """从文本中提取的 Alpha 信号"""

    signal_type: str  # 预测营收增长率 / 目标价 / 风险点 / 订单增长 / ...
    raw_text: str  # 原文片段
    value: Optional[float] = None  # 数值 (如果可提取)
    unit: Optional[str] = None  # 单位: %, 元, 亿...
    confidence: float = 0.5  # 提取置信度
    source_sentence: str = ""


@dataclass
class AnalysisResult:
    """Alfred 情感分析完整结果"""

    # 元信息
    document_id: str = ""
    language: str = "zh"
    word_count: int = 0
    sentence_count: int = 0

    # 情感核心指标
    sentiment_score: float = 0.0  # (Pos - Neg) / (Pos + Neg)
    sentiment_breakdown: SentimentBreakdown = field(default_factory=SentimentBreakdown)

    # 分类情感得分
    positivity_ratio: float = 0.0  # Pos / Total
    negativity_ratio: float = 0.0  # Neg / Total
    uncertainty_ratio: float = 0.0
    litigious_ratio: float = 0.0
    strong_modal_ratio: float = 0.0
    weak_modal_ratio: float = 0.0

    # 否定修正
    negation_impact_flag: bool = False  # 是否存在否定修正

    # 可读性 (由 readability 模块填充)
    fog_index: Optional[float] = None
    readability_level: Optional[str] = None

    # Alpha 信号
    alpha_signals: list[AlphaSignal] = field(default_factory=list)

    # 高频情感词 (供人工核查)
    top_positive_words: list[tuple[str, int]] = field(default_factory=list)
    top_negative_words: list[tuple[str, int]] = field(default_factory=list)

    # 原始 token 列表 (调试/审计用)
    tokenized: Optional[TokenizedDocument] = None

    def summary(self) -> str:
        """生成单行摘要"""
        direction = (
            "积极" if self.sentiment_score > 0.05
            else "消极" if self.sentiment_score < -0.05
            else "中性"
        )
        return (
            f"[{direction}] Sentiment={self.sentiment_score:.3f} "
            f"(Pos={self.sentiment_breakdown.positive_effective}, "
            f"Neg={self.sentiment_breakdown.negative_effective}) "
            f"Uncertainty={self.sentiment_breakdown.uncertainty_count} "
            f"Readability={self.readability_level or 'N/A'}"
        )


class SentimentEngine:
    """Alfred 核心情感分析引擎"""

    def __init__(
        self,
        dictionary: Optional[SentimentDictionary] = None,
        language: str = "zh",
        negation_window: int = 4,
        custom_dict_path: Optional[str] = None,
        custom_terms: Optional[list[str]] = None,
    ):
        self.language = language
        self.dictionary = dictionary or DictionaryLoader.load_auto(
            "增长 盈利 风险 下滑",  # 试探文本
            custom_path=None,
        )
        # 如果明确语言，覆盖自动判断
        if dictionary is None:
            self.dictionary = (
                DictionaryLoader.load_chinese()
                if language == "zh"
                else DictionaryLoader.load_english()
            )
        self.tokenizer = Tokenizer(
            language=self.dictionary.language,
            custom_terms=custom_terms or [],
        )
        self.negation_handler = NegationHandler(
            self.dictionary,
            window_size=negation_window,
        )

    def analyze(self, text: str, document_id: str = "") -> AnalysisResult:
        """
        对单篇文本执行完整情感分析。

        流程:
          1. 分词 → TokenizedDocument
          2. 词典匹配 → 词级情感标注
          3. 否定修正 → 情感极性翻转
          4. 聚合计算 → Sentiment Score
          5. Alpha 提取 → 结构化信号
        """
        result = AnalysisResult(document_id=document_id, language=self.dictionary.language)

        # Step 1: 分词
        tokenized = self.tokenizer.tokenize(text)
        result.tokenized = tokenized
        result.word_count = tokenized.total_terms
        result.sentence_count = len(tokenized.sentences)

        # Step 2: 词典匹配 → 词级基础情感标注
        base_polarity = self._match_dictionary(tokenized)
        breakdown = self._build_breakdown(tokenized, base_polarity)

        # Step 3: 否定修正
        adjusted_polarity = self.negation_handler.apply_negation(
            tokenized.tokens, base_polarity
        )
        breakdown_effective = self._build_breakdown_effective(tokenized, adjusted_polarity)
        breakdown.positive_effective = breakdown_effective.positive_count
        breakdown.negative_effective = breakdown_effective.negative_count

        # 检查是否有否定修正
        result.negation_impact_flag = (
            base_polarity != adjusted_polarity
        )

        # Step 4: 聚合计算
        result.sentiment_breakdown = breakdown
        result.sentiment_score = self._compute_sentiment(breakdown)

        # 分类比率
        total = breakdown.total_sentiment_words or 1  # 避免除零
        result.positivity_ratio = breakdown.positive_count / total
        result.negativity_ratio = breakdown.negative_count / total
        result.uncertainty_ratio = breakdown.uncertainty_count / total
        result.litigious_ratio = breakdown.litigious_count / total
        result.strong_modal_ratio = breakdown.strong_modal_count / total
        result.weak_modal_ratio = breakdown.weak_modal_count / total

        # Step 5: Alpha 信号提取
        result.alpha_signals = self._extract_alpha_signals(text, tokenized)

        # 高频情感词
        result.top_positive_words = self._top_emotional_words(
            tokenized, adjusted_polarity, positive=True, top_n=10
        )
        result.top_negative_words = self._top_emotional_words(
            tokenized, adjusted_polarity, positive=False, top_n=10
        )

        return result

    def analyze_batch(
        self, documents: list[tuple[str, str]]
    ) -> list[AnalysisResult]:
        """批量分析 [(doc_id, text), ...]"""
        return [self.analyze(text, doc_id) for doc_id, text in documents]

    # ---- 内部方法 ----

    def _match_dictionary(self, doc: TokenizedDocument) -> dict[str, int]:
        """词典匹配 — 标注每个 token 的基础情感极性"""
        polarity: dict[str, int] = {}
        dic = self.dictionary

        for token in set(doc.tokens):
            if token in dic.positive:
                polarity[token] = 1
            elif token in dic.negative:
                polarity[token] = -1
            else:
                polarity[token] = 0

        return polarity

    def _build_breakdown(
        self, doc: TokenizedDocument, polarity: dict[str, int]
    ) -> SentimentBreakdown:
        """统计各情感类别的词频"""
        bd = SentimentBreakdown()
        dic = self.dictionary

        for token, count in doc.term_frequency.items():
            if token in dic.positive:
                bd.positive_count += count
            elif token in dic.negative:
                bd.negative_count += count

            if token in dic.uncertainty:
                bd.uncertainty_count += count
            if token in dic.litigious:
                bd.litigious_count += count
            if token in dic.strong_modal:
                bd.strong_modal_count += count
            if token in dic.weak_modal:
                bd.weak_modal_count += count

            if token in dic.negation_words:
                bd.negation_count += count

        return bd

    def _build_breakdown_effective(
        self, doc: TokenizedDocument, adjusted_polarity: dict[str, int]
    ) -> SentimentBreakdown:
        """基于否定修正后的极性，统计有效正/负面词频"""
        bd = SentimentBreakdown()
        for token, count in doc.term_frequency.items():
            pol = adjusted_polarity.get(token, 0)
            if pol == 1:
                bd.positive_count += count
            elif pol == -1:
                bd.negative_count += count
        return bd

    def _compute_sentiment(self, breakdown: SentimentBreakdown) -> float:
        """计算情感得分: Sentiment = (Pos - Neg) / (Pos + Neg)"""
        p = breakdown.positive_effective
        n = breakdown.negative_effective
        if p + n == 0:
            return 0.0
        return (p - n) / (p + n)

    def _extract_alpha_signals(
        self, text: str, doc: TokenizedDocument
    ) -> list[AlphaSignal]:
        """
        从文本中提取结构化 Alpha 信号。
        使用正则 + 关键词匹配识别:
          - 预测营收增长率
          - 目标价调整
          - 核心风险点
          - 产能/订单相关信息
        """
        signals: list[AlphaSignal] = []

        # 营收增长模式
        revenue_pattern = re.compile(
            r"(?:营收|收入|Revenue)[^。！？\n]{0,20}"
            r"(?:增长|下滑|下降|提升|提高|减少|降低)[^。！？\n]{0,10}"
            r"(\d+(?:\.\d+)?)\s*[%％]"
        )
        for m in revenue_pattern.finditer(text):
            signals.append(AlphaSignal(
                signal_type="revenue_growth",
                raw_text=m.group().strip(),
                value=float(m.group(1)),
                unit="%",
                confidence=0.7,
                source_sentence=m.group().strip(),
            ))

        # 目标价模式
        target_pattern = re.compile(
            r"(?:目标价|Target\s*Price)[^。！？\n]{0,30}"
            r"(\d+(?:\.\d+)?)\s*(?:元|港元|美元|USD|HKD|RMB)"
        )
        for m in target_pattern.finditer(text):
            signals.append(AlphaSignal(
                signal_type="target_price",
                raw_text=m.group().strip(),
                value=float(m.group(1)),
                unit="元",
                confidence=0.65,
                source_sentence=m.group().strip(),
            ))

        # 净利润模式
        profit_pattern = re.compile(
            r"(?:净利润|归母净利润|Net\s*Profit)[^。！？\n]{0,20}"
            r"(\d+(?:\.\d+)?)\s*(?:亿|万|亿人民币|亿港元)"
        )
        for m in profit_pattern.finditer(text):
            signals.append(AlphaSignal(
                signal_type="net_profit_forecast",
                raw_text=m.group().strip(),
                value=float(m.group(1)),
                unit="亿",
                confidence=0.6,
                source_sentence=m.group().strip(),
            ))

        # 风险提示模式
        risk_pattern = re.compile(
            r"(?:风险[：:]|风险提示[：:]|风险因素[：:])?"
            r"([^。！？\n]*(?:风险|不确定性|波动|下行|压力|挑战)[^。！？\n]*)"
        )
        for m in risk_pattern.finditer(text):
            signals.append(AlphaSignal(
                signal_type="risk_factor",
                raw_text=m.group(1).strip() if m.lastindex else m.group().strip(),
                confidence=0.5,
                source_sentence=m.group().strip(),
            ))

        # 订单/产能 模式
        order_pattern = re.compile(
            r"(?:订单|合同|中标|签约|产能利用率|开工率)"
            r"[^。！？\n]{0,30}"
            r"(\d+(?:\.\d+)?)\s*(?:亿|万|[%％])?"
        )
        for m in order_pattern.finditer(text):
            if len(signals) < 15:  # 限制信号数量
                signals.append(AlphaSignal(
                    signal_type="order_or_capacity",
                    raw_text=m.group().strip(),
                    confidence=0.55,
                    source_sentence=m.group().strip(),
                ))

        return signals

    def _top_emotional_words(
        self,
        doc: TokenizedDocument,
        polarity: dict[str, int],
        positive: bool = True,
        top_n: int = 10,
    ) -> list[tuple[str, int]]:
        """提取高频情感词 (Top-N)"""
        target_pol = 1 if positive else -1
        candidates = [
            (token, count)
            for token, count in doc.term_frequency.items()
            if polarity.get(token, 0) == target_pol
        ]
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_n]
