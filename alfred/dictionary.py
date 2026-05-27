"""
金融情感词典加载器
====================
支持 Loughran-McDonald (LM) 英文词典 与 中文金融情感词典。
词典按极性分类: Positive / Negative / Uncertainty / Litigious / Strong_Modal / Weak_Modal

参考:
  Loughran, T. and McDonald, B. (2011).
  "When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks"
  Journal of Finance, 66(1), 35-65.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ============================================================
# 中文金融情感词库 (精选)
# ============================================================
# 正面词 (Positive): 利好、增长、盈利、突破、超预期等
# 负面词 (Negative): 风险、下滑、亏损、承压、减持等
# 不确定词 (Uncertainty): 可能、大概、预计、或、约等
# 诉讼词 (Litigious): 诉讼、仲裁、索赔、违规、处罚等
# 强语气词 (Strong_Modal): 必然、一定、绝对、始终等
# 弱语气词 (Weak_Modal): 或许、似乎、可能、好像等
# 否定词 (Negation): 不、非、无、没、未、否、勿等

CHINESE_FINANCIAL_SENTIMENT: dict[str, list[str]] = {
    "Positive": [
        # 盈利与增长
        "增长", "盈利", "收益", "利好", "突破", "超预期", "创新高",
        "扩张", "回暖", "复苏", "景气", "龙头", "领先", "优势",
        "稳健", "强劲", "攀升", "反弹", "走高", "放量", "增持",
        "买入", "推荐", "看好", "溢价", "分红", "业绩", "净利润",
        "毛利率", "净利率", "ROE", "产能", "订单", "中标", "签约",
        # 政策与宏观
        "降准", "降息", "宽松", "刺激", "扶持", "补贴", "减税",
        "改革", "开放", "红利", "新基建", "碳中和", "新能源",
        # 技术与创新
        "研发", "专利", "国产替代", "自主可控", "技术壁垒",
        "护城河", "市占率", "渗透率", "放量", "量产", "商业化",
    ],
    "Negative": [
        # 业绩与风险
        "下滑", "亏损", "承压", "减持", "风险", "下行", "低迷",
        "萎缩", "衰退", "暴雷", "违约", "退市", "警示", "问询",
        "监管", "收紧", "加税", "制裁", "摩擦", "脱钩", "封锁",
        # 财务
        "商誉减值", "坏账", "债务", "杠杆", "质押", "爆仓",
        "现金流", "应收账款", "存货", "负债率", "利息支出",
        # 市场
        "破发", "破净", "跌停", "熔断", "崩盘", "恐慌", "抛售",
        "踩踏", "割肉", "套牢", "解禁", "减持", "清仓",
        # 经营
        "停工", "停产", "裁员", "关店", "诉讼", "违规", "处罚",
    ],
    "Uncertainty": [
        "可能", "大概", "预计", "或", "约", "左右", "上下",
        "也许", "似乎", "仿佛", "好像", "大约", "大致", "近似",
        "估计", "猜测", "推测", "预期", "展望", "前景", "未来",
        "潜在", "隐含", "取决于", "视...而定", "有待", "尚需",
    ],
    "Litigious": [
        "诉讼", "仲裁", "索赔", "赔偿", "违规", "处罚", "罚款",
        "立案", "调查", "问询函", "关注函", "警示函", "监管函",
        "起诉", "被告", "原告", "判决", "裁定", "强制执行",
        "知识产权", "专利侵权", "商业秘密", "反垄断", "反倾销",
    ],
    "Strong_Modal": [
        "必然", "一定", "绝对", "始终", "一贯", "向来", "根本",
        "彻底", "完全", "毫无疑问", "毋庸置疑", "显而易见",
        "强势", "坚定", "坚决", "必定", "必将", "注定",
    ],
    "Weak_Modal": [
        "或许", "似乎", "可能", "好像", "仿佛", "依稀",
        "姑且", "暂且", "勉强", "略微", "稍微", "些许",
        "程度有限", "在一定程度上", "某种意义上",
    ],
}

# 中文否定词列表 — 用于否定逻辑翻转
CHINESE_NEGATION_WORDS: list[str] = [
    "不", "非", "无", "没", "未", "否", "勿", "别", "莫", "休",
    "从不", "绝不", "决不", "毫不", "并不", "并非", "并非不",
    "没有", "无法", "无力", "无从", "难以",
]

# 双重否定 = 肯定 的模式
DOUBLE_NEGATION_PATTERNS: list[str] = [
    "并非不", "并非没有", "不是不", "不是没有",
    "不无", "未免不", "无非", "无不",
]


# ============================================================
# 英文 LM 词典精简版 (核心高频词)
# ============================================================
ENGLISH_LM_SENTIMENT: dict[str, list[str]] = {
    "Positive": [
        "profit", "profitable", "profitability", "growth", "growing",
        "revenue", "earnings", "gain", "gains", "positive", "strong",
        "strength", "strengthen", "success", "successful", "achieve",
        "achievement", "improve", "improvement", "improved", "increase",
        "increased", "opportunity", "opportunities", "optimistic",
        "outperform", "outperformance", "upgrade", "upside", "dividend",
        "efficient", "efficiency", "innovation", "innovative", "leading",
        "leader", "leadership", "advantage", "advantages", "competitive",
        "confidence", "confident", "exceed", "exceeded", "excellent",
        "favorable", "favorably", "robust", "solid", "stable", "stability",
    ],
    "Negative": [
        "loss", "losses", "decline", "declined", "declining", "decrease",
        "decreased", "decreasing", "negative", "weak", "weakness", "risk",
        "risks", "risky", "impairment", "impair", "impairments",
        "litigation", "default", "bankrupt", "bankruptcy", "downgrade",
        "downturn", "downside", "adverse", "adversely", "volatile",
        "volatility", "uncertain", "uncertainty", "doubtful", "doubt",
        "concern", "concerns", "challenge", "challenges", "challenging",
        "difficult", "difficulty", "deteriorate", "deterioration",
        "disappointing", "disappointment", "failure", "fail", "failed",
        "penalty", "penalties", "violation", "violations", "debt",
        "leverage", "leveraged", "overvalued", "overvalue", "overvaluation",
    ],
    "Uncertainty": [
        "may", "might", "could", "can", "possible", "possibly",
        "potential", "potentially", "probable", "probably", "likely",
        "unlikely", "approximate", "approximately", "about", "around",
        "nearly", "almost", "roughly", "estimate", "estimated",
        "expect", "expected", "expectation", "expectations",
        "anticipate", "anticipated", "anticipation", "project",
        "projected", "projection", "forecast", "forecasted",
        "pending", "subject to", "depending", "depends", "depend",
        "uncertain", "uncertainty", "unknown", "variable", "vary",
        "varies", "varied", "assume", "assumed", "assumption",
    ],
    "Litigious": [
        "litigation", "litigate", "lawsuit", "lawsuits", "suit", "suits",
        "plaintiff", "defendant", "testimony", "testify", "court",
        "judicial", "judgment", "ruling", "verdict", "settle",
        "settlement", "claim", "claims", "claimant", "allegation",
        "allegations", "allege", "alleged", "breach", "breaches",
        "violation", "violations", "infringement", "infringe",
        "statutory", "regulatory", "regulation", "compliance",
        "noncompliance", "enforcement", "sanction", "sanctions",
        "indictment", "indict", "indicted", "fraud", "fraudulent",
        "misrepresentation", "misrepresent", "misstated", "misstatement",
    ],
    "Strong_Modal": [
        "always", "never", "must", "will", "shall", "certainly",
        "definitely", "undoubtedly", "unequivocally", "categorically",
        "absolutely", "clearly", "obviously", "evidently",
    ],
    "Weak_Modal": [
        "may", "might", "could", "possible", "possibly", "perhaps",
        "sometimes", "occasionally", "rarely", "seldom", "slightly",
        "somewhat", "to some extent", "in some cases",
    ],
}

ENGLISH_NEGATION_WORDS: list[str] = [
    "not", "no", "never", "neither", "nor", "nothing", "none",
    "nobody", "nowhere", "hardly", "barely", "scarcely",
]


@dataclass
class SentimentDictionary:
    """金融情感词典容器"""

    language: str  # "zh" | "en"
    positive: set[str] = field(default_factory=set)
    negative: set[str] = field(default_factory=set)
    uncertainty: set[str] = field(default_factory=set)
    litigious: set[str] = field(default_factory=set)
    strong_modal: set[str] = field(default_factory=set)
    weak_modal: set[str] = field(default_factory=set)
    negation_words: set[str] = field(default_factory=set)
    double_negation_patterns: list[str] = field(default_factory=list)

    @property
    def all_sentiment_words(self) -> set[str]:
        return (
            self.positive
            | self.negative
            | self.uncertainty
            | self.litigious
            | self.strong_modal
            | self.weak_modal
        )


class DictionaryLoader:
    """词典加载器 — 支持内置词库 + 外部 JSON 扩展"""

    BUILTIN_DIR = Path(__file__).resolve().parent.parent / "data" / "dictionaries"

    @classmethod
    def load_chinese(cls, custom_path: Optional[Path] = None) -> SentimentDictionary:
        """加载中文金融情感词典"""
        dic = SentimentDictionary(
            language="zh",
            positive=set(CHINESE_FINANCIAL_SENTIMENT["Positive"]),
            negative=set(CHINESE_FINANCIAL_SENTIMENT["Negative"]),
            uncertainty=set(CHINESE_FINANCIAL_SENTIMENT["Uncertainty"]),
            litigious=set(CHINESE_FINANCIAL_SENTIMENT["Litigious"]),
            strong_modal=set(CHINESE_FINANCIAL_SENTIMENT["Strong_Modal"]),
            weak_modal=set(CHINESE_FINANCIAL_SENTIMENT["Weak_Modal"]),
            negation_words=set(CHINESE_NEGATION_WORDS),
            double_negation_patterns=list(DOUBLE_NEGATION_PATTERNS),
        )
        if custom_path:
            cls._merge_custom(dic, custom_path)
        return dic

    @classmethod
    def load_english(cls, custom_path: Optional[Path] = None) -> SentimentDictionary:
        """加载 Loughran-McDonald 风格英文词典"""
        dic = SentimentDictionary(
            language="en",
            positive=set(ENGLISH_LM_SENTIMENT["Positive"]),
            negative=set(ENGLISH_LM_SENTIMENT["Negative"]),
            uncertainty=set(ENGLISH_LM_SENTIMENT["Uncertainty"]),
            litigious=set(ENGLISH_LM_SENTIMENT["Litigious"]),
            strong_modal=set(ENGLISH_LM_SENTIMENT["Strong_Modal"]),
            weak_modal=set(ENGLISH_LM_SENTIMENT["Weak_Modal"]),
            negation_words=set(ENGLISH_NEGATION_WORDS),
        )
        if custom_path:
            cls._merge_custom(dic, custom_path)
        return dic

    @classmethod
    def load_auto(cls, text_sample: str, custom_path: Optional[Path] = None) -> SentimentDictionary:
        """根据文本自动判断语言并加载词典"""
        if cls._is_chinese(text_sample):
            return cls.load_chinese(custom_path)
        return cls.load_english(custom_path)

    @staticmethod
    def _is_chinese(text: str) -> bool:
        """启发式判断文本是否以中文为主"""
        chinese_chars = len(re.findall(r"[一-鿿]", text))
        return chinese_chars > len(text) * 0.15

    @staticmethod
    def _merge_custom(dic: SentimentDictionary, path: Path) -> None:
        """合并外部自定义词典 (JSON 格式, 结构同 CHINESE_FINANCIAL_SENTIMENT)"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for category, target in [
            ("Positive", dic.positive),
            ("Negative", dic.negative),
            ("Uncertainty", dic.uncertainty),
            ("Litigious", dic.litigious),
            ("Strong_Modal", dic.strong_modal),
            ("Weak_Modal", dic.weak_modal),
        ]:
            if category in data:
                target.update(data[category])
        if "NegationWords" in data:
            dic.negation_words.update(data["NegationWords"])
        if "DoubleNegationPatterns" in data:
            dic.double_negation_patterns.extend(data["DoubleNegationPatterns"])


def export_default_dictionaries(output_dir: Optional[Path] = None) -> Path:
    """导出默认词典为 JSON 文件，供用户自定义扩展"""
    out = output_dir or DictionaryLoader.BUILTIN_DIR
    out.mkdir(parents=True, exist_ok=True)

    zh_path = out / "chinese_financial_sentiment.json"
    zh_path.write_text(
        json.dumps(CHINESE_FINANCIAL_SENTIMENT, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    en_path = out / "english_lm_sentiment.json"
    en_path.write_text(
        json.dumps(ENGLISH_LM_SENTIMENT, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    neg_path = out / "negation_words.json"
    neg_path.write_text(
        json.dumps(
            {"ChineseNegation": CHINESE_NEGATION_WORDS, "EnglishNegation": ENGLISH_NEGATION_WORDS},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return out
