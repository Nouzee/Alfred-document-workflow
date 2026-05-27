"""
Alfred 管家式报告生成器
===========================
生成:
  1. 每日早报 (Daily Brief) — 投喂给用户
  2. 单篇研报深度分析报告
  3. 批量对比报告
  4. 教学提示 (关联课件知识点)

输出格式: Markdown / JSON / 终端 Rich 渲染
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from .engine import AnalysisResult, SentimentEngine
from .readability import ReadabilityAnalyzer, ReadabilityReport
from .tfidf import TFIDFAnalyzer, AlphaCandidate


@dataclass
class DailyBrief:
    """每日研报推送"""

    date: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    reports_analyzed: int = 0
    overall_sentiment: float = 0.0

    # 行业分组
    industry_sentiments: dict[str, float] = field(default_factory=dict)
    industry_counts: dict[str, int] = field(default_factory=dict)

    # 核心发现
    top_positive_reports: list[dict] = field(default_factory=list)
    key_alpha_signals: list[str] = field(default_factory=list)

    # 教学提示
    teaching_points: list[str] = field(default_factory=list)

    # 行动建议
    action_items: list[str] = field(default_factory=list)


class Reporter:
    """Alfred 报告生成器"""

    def __init__(
        self,
        engine: SentimentEngine,
        readability: ReadabilityAnalyzer,
        tfidf: Optional[TFIDFAnalyzer] = None,
    ):
        self.engine = engine
        self.readability = readability
        self.tfidf = tfidf

    def daily_brief(
        self,
        results: list[AnalysisResult],
        industry_tags: Optional[dict[str, str]] = None,
    ) -> DailyBrief:
        """从多篇分析结果生成每日早报"""
        brief = DailyBrief()
        brief.reports_analyzed = len(results)

        if not results:
            brief.action_items.append("今日无研报推送，建议手动投喂。")
            return brief

        # 整体情感
        brief.overall_sentiment = sum(r.sentiment_score for r in results) / len(results)

        # 行业分组
        tags = industry_tags or {}
        for r in results:
            industry = tags.get(r.document_id, "综合")
            if industry not in brief.industry_sentiments:
                brief.industry_sentiments[industry] = []
                brief.industry_counts[industry] = 0
            brief.industry_sentiments[industry].append(r.sentiment_score)
            brief.industry_counts[industry] += 1

        # 按行业聚合情感
        for ind in brief.industry_sentiments:
            scores = brief.industry_sentiments[ind]
            if isinstance(scores, list):
                brief.industry_sentiments[ind] = sum(scores) / len(scores)

        # Top 积极报告
        sorted_results = sorted(results, key=lambda r: r.sentiment_score, reverse=True)
        for r in sorted_results[:3]:
            brief.top_positive_reports.append({
                "id": r.document_id,
                "sentiment": r.sentiment_score,
                "pos": r.sentiment_breakdown.positive_effective,
                "neg": r.sentiment_breakdown.negative_effective,
                "alpha_count": len(r.alpha_signals),
            })

        # 汇集 Alpha 信号
        for r in results:
            for sig in r.alpha_signals:
                if sig.confidence > 0.6:
                    brief.key_alpha_signals.append(
                        f"[{sig.signal_type}] {sig.raw_text[:60]}..."
                    )

        # 教学提示
        high_fog = [r for r in results if r.fog_index and r.fog_index > 18]
        if high_fog:
            brief.teaching_points.append(
                f"识别到 {len(high_fog)} 篇高可读性指数报告，建议使用课件第 6 章 "
                f"「迷雾指数」分析法逐句审阅。"
            )

        high_uncertainty = [
            r for r in results
            if r.sentiment_breakdown.uncertainty_count > 10
        ]
        if high_uncertainty:
            brief.teaching_points.append(
                f"识别到 {len(high_uncertainty)} 篇高不确定性报告。"
                f"大量使用「可能」「预计」等词汇，暗示分析师信心不足。"
            )

        # 行动建议
        if brief.overall_sentiment > 0.2:
            brief.action_items.append(
                "整体市场情绪积极。阿尔弗雷德建议：关注高情感得分的行业，"
                "将提取的 Alpha 信号导入 Hephaestus 进行因子回测。"
            )
        elif brief.overall_sentiment < -0.2:
            brief.action_items.append(
                "整体市场情绪偏消极。阿尔弗雷德建议：审慎加仓，"
                "重点核查高消极得分的风险提示信号。"
            )

        if any(r.alpha_signals for r in results):
            brief.action_items.append(
                "已将提取的 Alpha 因子整理完毕，可导出为 CSV 供 Hephaestus 调用。"
            )

        return brief

    def single_report(self, text: str, doc_id: str = "") -> dict:
        """生成单篇研报的完整分析报告 (JSON)"""
        result = self.engine.analyze(text, doc_id)
        read_report = self.readability.analyze(text)

        # 注入可读性
        result.fog_index = read_report.fog_index
        result.readability_level = read_report.level_description

        return self._result_to_dict(result, read_report)

    def batch_report(
        self, documents: list[tuple[str, str]]
    ) -> list[dict]:
        """批量分析"""
        results = self.engine.analyze_batch(documents)
        return [
            self._result_to_dict(r, self.readability.analyze(r.tokenized.raw_text))
            for r in results
        ]

    def compare_report(self, doc1: tuple[str, str], doc2: tuple[str, str]) -> dict:
        """两篇文档对比分析"""
        r1 = self.engine.analyze(doc1[1], doc1[0])
        r2 = self.engine.analyze(doc2[1], doc2[0])

        rd1 = self.readability.analyze(doc1[1])
        rd2 = self.readability.analyze(doc2[1])

        return {
            "document_1": self._result_to_dict(r1, rd1),
            "document_2": self._result_to_dict(r2, rd2),
            "delta_sentiment": r1.sentiment_score - r2.sentiment_score,
            "sentiment_winner": (
                "doc1" if r1.sentiment_score > r2.sentiment_score else "doc2"
            ),
            "more_readable": (
                "doc1" if rd1.fog_index < rd2.fog_index else "doc2"
            ),
        }

    @staticmethod
    def _result_to_dict(result: AnalysisResult, read_report: ReadabilityReport) -> dict:
        return {
            "document_id": result.document_id,
            "language": result.language,
            "word_count": result.word_count,
            "sentence_count": result.sentence_count,
            # 核心指标
            "sentiment_score": round(result.sentiment_score, 4),
            "sentiment_direction": (
                "积极" if result.sentiment_score > 0.05
                else "消极" if result.sentiment_score < -0.05
                else "中性"
            ),
            # 情感明细
            "sentiment_breakdown": {
                "positive_count": result.sentiment_breakdown.positive_count,
                "negative_count": result.sentiment_breakdown.negative_count,
                "positive_effective": result.sentiment_breakdown.positive_effective,
                "negative_effective": result.sentiment_breakdown.negative_effective,
                "uncertainty_count": result.sentiment_breakdown.uncertainty_count,
                "litigious_count": result.sentiment_breakdown.litigious_count,
                "strong_modal_count": result.sentiment_breakdown.strong_modal_count,
                "weak_modal_count": result.sentiment_breakdown.weak_modal_count,
                "negation_count": result.sentiment_breakdown.negation_count,
            },
            # 比率
            "ratios": {
                "positivity": round(result.positivity_ratio, 4),
                "negativity": round(result.negativity_ratio, 4),
                "uncertainty": round(result.uncertainty_ratio, 4),
                "litigious": round(result.litigious_ratio, 4),
                "strong_modal": round(result.strong_modal_ratio, 4),
                "weak_modal": round(result.weak_modal_ratio, 4),
            },
            # 否定修正
            "negation_impact_flag": result.negation_impact_flag,
            # 可读性
            "readability": {
                "fog_index": round(read_report.fog_index, 2),
                "level": read_report.level,
                "level_description": read_report.level_description,
                "chars_per_sentence": round(read_report.chars_per_sentence, 2),
                "pct_complex_words": round(read_report.pct_complex_words, 4),
                "warning": read_report.warning,
            },
            # Alpha 信号
            "alpha_signals": [
                {
                    "type": s.signal_type,
                    "text": s.raw_text[:100],
                    "value": s.value,
                    "unit": s.unit,
                    "confidence": s.confidence,
                }
                for s in result.alpha_signals
            ],
            # 高频情感词
            "top_positive_words": result.top_positive_words[:5],
            "top_negative_words": result.top_negative_words[:5],
        }

    # ---------- 格式化输出 ----------

    @staticmethod
    def format_markdown_daily(brief: DailyBrief) -> str:
        """将 DailyBrief 格式化为 Markdown 早报"""
        md = f"""# 🤵 Alfred 早报 | {brief.date}

---

## 一、核心概览

- **今日研报数量：** {brief.reports_analyzed} 篇
- **市场整体情感得分：** {brief.overall_sentiment:+.3f}
- **情绪判定：** {"🔥 高度积极" if brief.overall_sentiment > 0.2 else "❄️ 偏消极" if brief.overall_sentiment < -0.2 else "➖ 中性"}

---

## 二、行业情感热度

| 行业 | 报告数 | 情感得分 |
|------|--------|----------|
"""
        for ind, score in brief.industry_sentiments.items():
            count = brief.industry_counts.get(ind, 0)
            emoji = "🟢" if score > 0.1 else "🔴" if score < -0.1 else "🟡"
            md += f"| {emoji} {ind} | {count} | {score:+.3f} |\n"

        md += f"""
---

## 三、Top 积极报告

"""
        for i, r in enumerate(brief.top_positive_reports, 1):
            md += (
                f"{i}. **{r['id']}** — 情感得分 {r['sentiment']:+.3f} "
                f"(Pos={r['pos']}, Neg={r['neg']}, "
                f"Alpha信号={r['alpha_count']}条)\n"
            )

        md += f"""
---

## 四、教学提示

"""
        if brief.teaching_points:
            for tp in brief.teaching_points:
                md += f"- 📖 {tp}\n"
        else:
            md += "- 今日无特别教学提示。\n"

        md += f"""
---

## 五、行动建议

"""
        for ai in brief.action_items:
            md += f"- ⚡ {ai}\n"

        md += f"""
---

> 🕵️ 阿尔弗雷德·量化管家 | 基于词典的文本情感分析引擎
> 核心框架: Loughran-McDonald + TF-IDF Alpha 提取
"""
        return md

    @staticmethod
    def format_json(result: dict) -> str:
        return json.dumps(result, ensure_ascii=False, indent=2)

    @staticmethod
    def format_rich_summary(result: dict) -> str:
        """生成终端 Rich 渲染用的摘要文本"""
        r = result
        return (
            f"[{r['sentiment_direction']}] "
            f"Sentiment={r['sentiment_score']:.3f} | "
            f"Pos={r['sentiment_breakdown']['positive_effective']} "
            f"Neg={r['sentiment_breakdown']['negative_effective']} | "
            f"Uncertainty={r['sentiment_breakdown']['uncertainty_count']} | "
            f"Fog={r['readability']['fog_index']:.1f} | "
            f"Alpha信号={len(r['alpha_signals'])}条"
        )
