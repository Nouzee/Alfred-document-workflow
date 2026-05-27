"""
否定词处理引擎
================
处理金融文本中的否定与双重否定逻辑。

核心规则:
  1. 否定词窗口: 否定词后 N 个词内的情感词极性翻转
  2. 双重否定: "并非不看好" → 识别为积极信号
  3. 转折信号: "虽然...但是..." 结构中，权重向 "但是" 后倾斜

参考课件第 6 章 "规则优化" 部分。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from .dictionary import SentimentDictionary

# 默认否定窗口 (否定词后多少个词受其影响)
DEFAULT_NEGATION_WINDOW = 4

# 中文转折连词 — 转折后的内容权重更高
CHINESE_ADVERSATIVE = {"但是", "但", "然而", "可是", "不过", "却", "而", "反而"}
ENGLISH_ADVERSATIVE = {"but", "however", "although", "though", "yet", "nevertheless", "nonetheless"}

# 双重否定识别模式
DOUBLE_NEG_PATTERNS = {
    "并非不": 1.0,
    "并非没有": 1.0,
    "不是不": 1.0,
    "不是没有": 1.0,
    "不无": 0.9,
    "未免不": 0.8,
    "无不": 1.0,
    "无非": 0.7,
}


@dataclass
class NegationContext:
    """否定上下文"""

    index: int  # token 在序列中的位置
    neg_word: str  # 否定词
    affected_range: tuple[int, int]  # (start, end) 受影响 token 索引范围
    is_double_negation: bool = False
    double_neg_confidence: float = 0.0


@dataclass
class SentenceWeight:
    """句子级权重"""

    sentence_idx: int
    tokens: list[str]
    weight: float = 1.0  # 默认权重
    is_adversative_before: bool = False  # "但是" 之前的部分
    is_adversative_after: bool = False   # "但是" 之后的部分


class NegationHandler:
    """否定词处理引擎"""

    def __init__(
        self,
        dictionary: SentimentDictionary,
        window_size: int = DEFAULT_NEGATION_WINDOW,
    ):
        self.dictionary = dictionary
        self.window_size = window_size
        self.adversative = (
            CHINESE_ADVERSATIVE if dictionary.language == "zh" else ENGLISH_ADVERSATIVE
        )

    def find_negation_contexts(self, tokens: list[str]) -> list[NegationContext]:
        """定位所有否定词及其影响范围"""
        contexts: list[NegationContext] = []

        for i, token in enumerate(tokens):
            if token in self.dictionary.negation_words:
                # 检查是否为双重否定
                is_double, confidence = self._check_double_negation(tokens, i)

                ctx = NegationContext(
                    index=i,
                    neg_word=token,
                    affected_range=(i + 1, min(i + 1 + self.window_size, len(tokens))),
                    is_double_negation=is_double,
                    double_neg_confidence=confidence,
                )
                contexts.append(ctx)

        return contexts

    def _check_double_negation(self, tokens: list[str], neg_idx: int) -> tuple[bool, float]:
        """检查是否存在双重否定模式"""
        if neg_idx >= len(tokens) - 1:
            return False, 0.0

        # 检查 "否定词 + 否定词" 模式
        next_token = tokens[neg_idx + 1] if neg_idx + 1 < len(tokens) else ""
        if next_token in self.dictionary.negation_words:
            return True, 0.9

        # 检查固定双重否定模式
        # 拼接当前否定词 + 后续 token
        combined = tokens[neg_idx]
        if neg_idx + 1 < len(tokens):
            combined += tokens[neg_idx + 1]
        for pattern, confidence in DOUBLE_NEG_PATTERNS.items():
            if pattern in combined:
                return True, confidence

        return False, 0.0

    def apply_negation(
        self, tokens: list[str], base_scores: dict[str, int]
    ) -> dict[str, int]:
        """
        对基础情感得分应用否定修正。

        base_scores: {token: polarity}  其中 polarity: +1(正面), -1(负面), 0(中性)

        返回修正后的 {token: polarity}
        """
        contexts = self.find_negation_contexts(tokens)
        adjusted = dict(base_scores)

        for ctx in contexts:
            if ctx.is_double_negation:
                # 双重否定 → 不翻转(甚至加强正面信号)
                continue

            # 单重否定 → 窗口内情感词极性翻转
            for j in range(ctx.affected_range[0], ctx.affected_range[1]):
                token = tokens[j]
                if token in adjusted and adjusted[token] != 0:
                    adjusted[token] = -adjusted[token]

        return adjusted

    def get_sentence_weights(self, tokens: list[str]) -> list[SentenceWeight]:
        """计算句子级权重，处理转折结构"""
        # 简化: 将整个 token 列表视为单句子
        # 完整实现需要先分句再处理
        weights: list[SentenceWeight] = []
        found_adversative = False
        current_tokens: list[str] = []
        current_sentence_idx = 0

        for i, token in enumerate(tokens):
            if token in self.adversative:
                # 转折之前的部分
                if current_tokens:
                    weights.append(
                        SentenceWeight(
                            sentence_idx=len(weights),
                            tokens=list(current_tokens),
                            weight=0.4,  # 转折前权重降低
                            is_adversative_before=True,
                        )
                    )
                    current_tokens = []
                    current_sentence_idx = len(weights)
                found_adversative = True
                continue
            current_tokens.append(token)

        # 最后一段
        if current_tokens:
            weights.append(
                SentenceWeight(
                    sentence_idx=current_sentence_idx,
                    tokens=list(current_tokens),
                    weight=1.6 if found_adversative else 1.0,  # 转折后权重提高
                    is_adversative_after=found_adversative,
                )
            )

        return weights
