"""
文本可读性分析模块
======================
计算迷雾指数 (Fog Index) 及其他可读性指标。

Fog Index (Gunning Fog):
  0.4 × (Avg_Words_Per_Sentence + Pct_Complex_Words)

中文适配:
  - 以"句均字数"替代 "句均词数"
  - 以"长词比例" (字数>=4) 替代 "复杂词比例"
  - 参考: Fog_CN = 0.4 × (Chars_Per_Sentence + Pct_Long_Chars × 100)

可读性等级:
  < 8  → 非常简单 (小学水平)
  8-12 → 标准 (高中水平)
  12-16 → 较难 (大学水平)
  > 16 → 非常晦涩 (专业文献水平)

对金融研报的意义:
  过高的 Fog Index → 可能存在故意掩盖逻辑缺陷的嫌疑
  过低的 Fog Index → 可能缺乏深度分析
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


# 中文长词判定阈值 (字符数 >= 此值视为 "复杂词")
CN_COMPLEX_WORD_THRESHOLD = 4

# 英文复杂词阈值 (音节数 >= 3)
EN_COMPLEX_SYLLABLE_THRESHOLD = 3

READABILITY_LEVELS = {
    "zh": [
        (8, "非常简单 — 接近口语化表达，可能缺乏深度"),
        (12, "标准 — 适合大众阅读，信息传达效率高"),
        (16, "较难 — 专业研报水平，需要一定的金融背景"),
        (20, "非常晦涩 — 接近学术论文，可能存在逻辑掩盖"),
        (float("inf"), "极高难度 — 强烈建议人工复核"),
    ],
    "en": [
        (8, "Very easy — conversational level"),
        (12, "Standard — accessible to general audience"),
        (16, "Difficult — professional / academic level"),
        (20, "Very difficult — dense academic prose"),
        (float("inf"), "Extremely difficult — warrants manual review"),
    ],
}


@dataclass
class ReadabilityReport:
    """可读性分析报告"""

    # 基础统计
    total_chars: int = 0
    total_words: int = 0
    total_sentences: int = 0

    # 均值
    chars_per_sentence: float = 0.0
    words_per_sentence: float = 0.0

    # 复杂度
    complex_word_count: int = 0
    pct_complex_words: float = 0.0

    # Fog Index
    fog_index: float = 0.0
    level: str = ""
    level_description: str = ""

    # 金融特有: 专业术语密度
    financial_term_count: int = 0
    financial_term_density: float = 0.0

    # 警示
    warning: Optional[str] = None


class ReadabilityAnalyzer:
    """可读性分析器"""

    def __init__(
        self,
        language: str = "zh",
        financial_terms: Optional[set[str]] = None,
    ):
        self.language = language
        self.financial_terms = financial_terms or set()

    def analyze(self, text: str) -> ReadabilityReport:
        if self.language == "zh":
            return self._analyze_chinese(text)
        return self._analyze_english(text)

    def _analyze_chinese(self, text: str) -> ReadabilityReport:
        r = ReadabilityReport()

        # 去除空格和标点后统计字符
        cleaned = re.sub(r"\s+", "", text)
        # 只统计中文字符和字母数字
        chars = re.findall(r"[一-鿿a-zA-Z0-9]", cleaned)
        r.total_chars = len(chars)

        # 分句
        sentences = re.split(r"[。！？；\n]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        r.total_sentences = len(sentences)

        # 分词 (简化: 使用 2-gram 近似)
        words = re.findall(r"[一-鿿]{2,}|[a-zA-Z]+|[0-9]+\.?[0-9]*", text)
        r.total_words = len(words)

        if r.total_sentences > 0:
            r.chars_per_sentence = r.total_chars / r.total_sentences
            r.words_per_sentence = r.total_words / r.total_sentences

        # 复杂词统计 (中文字数 >= 4)
        r.complex_word_count = sum(
            1 for w in words if len(w) >= CN_COMPLEX_WORD_THRESHOLD
        )
        if r.total_words > 0:
            r.pct_complex_words = r.complex_word_count / r.total_words

        # Fog Index 中文版
        if r.total_sentences > 0:
            r.fog_index = 0.4 * (
                r.words_per_sentence + r.pct_complex_words * 100
            )
        else:
            r.fog_index = 0.0

        # 金融术语密度
        if self.financial_terms:
            r.financial_term_count = sum(
                1 for w in words if w in self.financial_terms
            )
            if r.total_words > 0:
                r.financial_term_density = r.financial_term_count / r.total_words

        # 可读性等级
        r.level, r.level_description = self._classify(r.fog_index)

        # 警示
        r.warning = self._generate_warning(r)

        return r

    def _analyze_english(self, text: str) -> ReadabilityReport:
        r = ReadabilityReport()

        r.total_chars = len(text)

        words = re.findall(r"[a-zA-Z]+", text)
        r.total_words = len(words)

        sentences = re.split(r"[.!?]+\s+", text)
        sentences = [s.strip() for s in sentences if s.strip()]
        r.total_sentences = len(sentences)

        if r.total_sentences > 0:
            r.words_per_sentence = r.total_words / r.total_sentences

        r.complex_word_count = sum(
            1 for w in words if self._count_syllables(w) >= EN_COMPLEX_SYLLABLE_THRESHOLD
        )
        if r.total_words > 0:
            r.pct_complex_words = r.complex_word_count / r.total_words

        if r.total_sentences > 0:
            r.fog_index = 0.4 * (
                r.words_per_sentence + r.pct_complex_words * 100
            )

        r.level, r.level_description = self._classify(r.fog_index)
        r.warning = self._generate_warning(r)

        return r

    @staticmethod
    def _count_syllables(word: str) -> int:
        """简单音节计数 (英文)"""
        word = word.lower()
        count = 0
        vowels = "aeiouy"
        if word and word[0] in vowels:
            count = 1
        for i in range(1, len(word)):
            if word[i] in vowels and word[i - 1] not in vowels:
                count += 1
        if word.endswith("e"):
            count -= 1
        if word.endswith("le") and len(word) > 2 and word[-3] not in vowels:
            count += 1
        return max(count, 1)

    def _classify(self, fog: float) -> tuple[str, str]:
        levels = READABILITY_LEVELS.get(self.language, READABILITY_LEVELS["zh"])
        for threshold, desc in levels:
            if fog < threshold:
                return f"Fog={fog:.1f}", desc
        return f"Fog={fog:.1f}", levels[-1][1]

    def _generate_warning(self, r: ReadabilityReport) -> Optional[str]:
        """根据可读性指标生成警示"""
        if r.fog_index > 20:
            return (
                "老爷，此报告可读性指标极高 (Fog={:.1f})，"
                "可能存在故意掩盖逻辑缺陷的嫌疑，建议逐段审计。"
            ).format(r.fog_index)
        if r.fog_index < 4 and r.total_sentences > 5:
            return "文本过于简短，可能缺乏足够的分析深度。"
        if r.financial_term_density > 0.3:
            return "金融术语密度过高，可能存在术语堆砌以掩盖实质内容的风险。"
        return None
