"""Agent state schema and structured output models for the LangGraph pipeline."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


# ── LLM structured output models ──────────────────────────────────────────


class Thesis(BaseModel):
    """核心论点"""
    statement: str = Field(description="核心论点陈述")
    direction: Literal["bullish", "bearish", "neutral"] = Field(description="观点方向")
    confidence: float = Field(description="论点确信度 0-1", ge=0, le=1)


class Argument(BaseModel):
    """关键论据"""
    claim: str = Field(description="论据主张")
    evidence: str = Field(description="支撑证据")
    strength: Literal["strong", "moderate", "weak"] = Field(description="论据强度")


class Forecast(BaseModel):
    """盈利预测 / 关键指标预测"""
    metric: str = Field(description="预测指标名称, 如 '归母净利润', '营收增速'")
    value: str = Field(description="预测数值或范围, 如 '+35% YoY'")
    year: str = Field(description="预测区间, 如 '2026E'")
    rationale: str = Field(description="预测依据")


class ImpliedFactor(BaseModel):
    """隐含 Alpha 因子"""
    name: str = Field(description="因子名称")
    description: str = Field(description="因子描述")
    direction: Literal["long", "short"] = Field(description="因子方向")
    conviction: float = Field(description="因子确信度 0-1", ge=0, le=1)


class ExtractionResult(BaseModel):
    """提取员输出"""
    thesis: Thesis
    arguments: list[Argument]
    forecasts: list[Forecast]
    implied_factors: list[ImpliedFactor]


class LogicalGap(BaseModel):
    """逻辑漏洞"""
    premise: str = Field(description="涉及的前提或假设")
    issue: str = Field(description="漏洞说明")
    severity: Literal["critical", "major", "minor"] = Field(description="严重程度")


class BiasAssessment(BaseModel):
    """偏见检测"""
    optimism_bias_score: float = Field(description="乐观偏见得分 0-1, 越高越乐观", ge=0, le=1)
    emotional_language_ratio: float = Field(description="感性用语占比 0-1", ge=0, le=1)
    data_backed_claims_ratio: float = Field(description="有数据支撑的论点占比 0-1", ge=0, le=1)
    narrative_type: str = Field(description="叙事类型, 如 '周期反转', '技术突破', '政策红利', '困境反转'")
    historical_narrative_win_rate: float | None = Field(
        default=None, description="历史上该类叙事的平均胜率 0-1, 无法判断则为 None"
    )


class DataVerification(BaseModel):
    """数据验证结果"""
    verifiable_claims: int = Field(description="可验证的主张数量")
    verified: int = Field(description="通过验证的数量")
    failed: int = Field(description="未通过验证的数量")
    details: list[str] = Field(description="逐条验证说明")


class CriticResult(BaseModel):
    """质疑者输出"""
    logical_gaps: list[LogicalGap] = Field(default_factory=list)
    bias_assessment: BiasAssessment
    data_verification: DataVerification
    overall_quality: Literal["sound", "questionable", "unreliable"] = Field(description="整体质量评估")


class AlphaSignal(BaseModel):
    """量化 Alpha 信号"""
    signal_type: str = Field(description="信号类型, 如 'revenue_growth', 'margin_expansion', 'risk_factor'")
    description: str = Field(description="信号描述")
    quantitative_mapping: dict = Field(description="定性→定量映射, 如 {'percentile': 85, 'growth_rate': 0.35}")
    confidence: float = Field(description="映射置信度 0-1", ge=0, le=1)


class AlphaMapperResult(BaseModel):
    """量化对齐器输出"""
    alpha_signals: list[AlphaSignal]
    quantitative_params: dict = Field(description="定量参数汇总, 如 {'target_eps_growth': 0.30, 'revenue_guidance': 'above_consensus'}")


class InvestmentOpinion(BaseModel):
    """最终投资建议"""
    action: Literal["增持", "中性", "减持"] = Field(description="投资操作建议")
    thesis: str = Field(description="核心结论")
    evidence_strength: dict = Field(description="论据强度: {'strong_logic': [...], 'weak_logic': [...]}")
    variant_perception: str = Field(description="预期差 (Variant Perception)")
    counter_arguments: list[str] = Field(description="反向压力测试 (Counter-Arguments)")
    actionable_insights: list[str] = Field(description="行动指令 (Actionable Insights)")
    confidence: float = Field(description="最终置信度 0-1", ge=0, le=1)


class FinalReport(BaseModel):
    """完整审阅报告"""
    opinion: InvestmentOpinion
    one_line_verdict: str = Field(description="一句话判词")
    risk_warning: str = Field(default="", description="风险警示")


# ── LangGraph AgentState ──────────────────────────────────────────────────


class AgentState(TypedDict):
    """LangGraph 全局状态"""
    # Input
    report_text: str
    report_metadata: dict

    # Extractor outputs
    thesis: dict | None
    arguments: list[dict]
    forecasts: list[dict]
    implied_factors: list[dict]

    # Critic outputs
    logical_gaps: list[dict]
    bias_assessment: dict
    data_verification: dict
    overall_quality: str

    # Alpha Mapper outputs
    alpha_signals: list[dict]
    quantitative_params: dict

    # Final Advisor outputs
    investment_opinion: dict | None
    final_report: str
    one_line_verdict: str

    # Control
    iteration_count: int
    re_extract_count: int
    re_critic_count: int
    error: str

    # Baseline (from existing dictionary engine)
    dictionary_sentiment: float
