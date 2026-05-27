"""LangGraph node functions: Extractor, Critic, Alpha Mapper, Final Advisor.

Each node receives the shared AgentState, calls an LLM with a specialized
system prompt and JSON output instruction, then parses + validates the response.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from .state import (
    AgentState,
    AlphaMapperResult,
    CriticResult,
    ExtractionResult,
    FinalReport,
)

logger = logging.getLogger(__name__)

# ── JSON schema helpers ──────────────────────────────────────────────────


def _model_json_schema(model: type[BaseModel]) -> str:
    """Generate a compact JSON schema description for inclusion in prompts."""
    schema = model.model_json_schema()
    return json.dumps(schema, ensure_ascii=False, indent=2)


def _call_and_parse(llm: BaseChatModel, system_prompt: str, user_message: str,
                    output_model: type[BaseModel]) -> Any:
    """Call LLM with JSON output instruction and parse the response.

    Works with any provider — does NOT use with_structured_output(),
    so it's compatible with DeepSeek, OpenAI, Anthropic, etc.
    """
    full_system = (
        system_prompt
        + "\n\n## 输出格式要求\n\n"
        + "你必须严格按照以下 JSON Schema 输出，仅输出 JSON，不要包含任何其他文字、"
        + "解释或 markdown 代码块标记。\n\n"
        + _model_json_schema(output_model)
    )

    response = llm.invoke([
        SystemMessage(content=full_system),
        HumanMessage(content=user_message),
    ])

    raw = response.content.strip()
    # Handle when LLM wraps in ```json ... ``` despite instructions
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Failed to parse LLM JSON, attempting repair. Raw (first 500): %s", raw[:500])
        # Attempt repair: find the first { and last }
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            data = json.loads(raw[start:end + 1])
        else:
            raise RuntimeError(f"LLM returned unparseable output: {raw[:500]}")

    return output_model.model_validate(data)


# ── System prompts (Chinese — research reports are in Chinese) ───────────

EXTRACTOR_SYSTEM = """\
你是资深行业研究员, 擅长从券商研报中提取结构化信息。

你的任务: 通读研报全文, 提取以下内容:

1. **核心论点**: 作者的核心结论是什么? 立场方向是看多(bullish)、看空(bearish)还是中性(neutral)?
   给出确信度(0-1), 不要被作者的修辞迷惑——看他们实际拿出了多少数据。

2. **关键论据**: 作者用什么逻辑支撑论点? 每条论据请标注强度:
   - strong: 有高频数据/财报数据直接支撑
   - moderate: 逻辑推导合理但数据间接
   - weak: 主要靠定性描述, 缺乏量化证据

3. **盈利预测**: 报告中明确或暗示的财务预测, 包括指标名称、预测值/范围、预测年份和依据。

4. **隐含 Alpha 因子**: 这份报告暗示了哪些可量化的因子?
   例如: "产能利用率接近极限" → capacity_utilization 因子, direction=long
   每个因子给出确信度(0-1)。

重要: 只提取报告里实际存在的信息, 不要自己编造。"""

CRITIC_SYSTEM = """\
你是首席风险官(CRO), 专门识别投研中的认知偏差和逻辑缺陷。

你的任务: 审阅以下由研究员提取的研报结构化内容, 找出问题。

1. **逻辑漏洞**: 论证链条中的断裂点。
   - critical: 核心前提可能不成立, 推翻整个论证
   - major: 重要推论缺乏中间环节
   - minor: 细节瑕疵, 不影响整体结论

2. **偏见检测**:
   - optimism_bias_score (0-1): 作者是否过于乐观? 看是否选择性引用有利数据、忽视风险因素。
   - emotional_language_ratio (0-1): 感性/煽动性用语占比估计。例如"爆发式增长""史诗级机会"这类词越多, 比值越高。
   - data_backed_claims_ratio (0-1): 有具体数据支撑的主张占比估计。
   - narrative_type: 这份报告在讲什么"故事"? (周期反转 / 技术突破 / 政策红利 / 困境反转 / 其他)
   - historical_narrative_win_rate: 根据你的知识, 这类叙事在 A 股历史上平均胜率大约多少? 无法判断填 null。

3. **数据验证**: 逐条检查报告中可验证的量化主张。如果研报说"原材料降价 → 毛利扩张",
   你应指出这个因果链需要验证哪些中间数据(如大宗商品价格指数)。

4. **整体评估**: sound(逻辑扎实) / questionable(存疑) / unreliable(不可靠)

关键原则: 你是"魔鬼代言人"——宁可过于严苛, 也不能让有缺陷的论证通过。"""

ALPHA_MAPPER_SYSTEM = """\
你是量化分析师, 专门将定性研究转化为定量交易信号。

你的任务: 将经过质疑者审阅后的研报内容转化为量化参数。

1. **Alpha 信号映射**: 对每个隐含因子, 将其映射为具体的量化参数。
   例如:
   - "业绩爆发式增长" → signal_type: revenue_growth, quantitative_mapping: {"percentile": 85, "yoy_growth": 0.35}
   - "估值处于历史低位" → signal_type: valuation, quantitative_mapping: {"pb_percentile": 15, "pe_percentile": 20}
   - "行业集中度提升" → signal_type: industry_concentration, quantitative_mapping: {"hhi_change": "+50bps", "top3_share": 0.65}

2. **置信度**: 每个映射的置信度(0-1)。如果原文措辞模糊(如"有望""可能""大概率"), 适当降低置信度。

3. **定量参数汇总**: 汇总所有可用的定量参数, 形成参数字典, 便于后续接入 Hephaestus 因子回测管线。

注意: 你是在翻译, 不是在创造。映射必须忠实于原文表述的程度副词。"""

FINAL_ADVISOR_SYSTEM = """\
你是首席投资官(CIO), 为投资组合做出最终决策。

你已经收到以下材料:
- 研究员对研报的结构化提取
- 风险官对逻辑漏洞和偏见的审查
- 量化分析师对 Alpha 信号的参数映射

现在请你做出裁决。**不要复述研报内容**。直接回答:

1. **核心结论**: 增持 / 中性 / 减持 —— 给出一句话判词。

2. **论据强度**:
   - strong_logic: 哪些逻辑站得住脚?
   - weak_logic: 哪些逻辑缺乏支撑?

3. **预期差 (Variant Perception)**: 市场目前的共识是什么? 这份研报揭示的隐含信息暗示了什么不同的可能?
   其中的 Alpha 空间大约有多大?

4. **反向压力测试**: 列出 2-4 条可能推翻该结论的情景。例如: "如果美元汇率上涨超 3%, 以上盈利预测全部失效。"

5. **行动指令**: 给出 2-3 条具体的、可执行的下一步行动。

6. **置信度**: 你对这个判断有多大把握(0-1)?

关键原则: 你的判断必须独立。如果研究员和风险官的意见矛盾, 请给出你的裁决理由。
另外, 如果报告的 overall_quality 为 unreliable, 你应该倾向于给出"中性"或"减持", 并降低置信度。"""


# ── Helper ────────────────────────────────────────────────────────────────


def _coerce_list(value: Any) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, list):
        return [
            item.model_dump() if hasattr(item, "model_dump") else item
            for item in value
        ]
    return []


def _coerce_dict(value: Any) -> dict:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return {}


# ── Node functions ───────────────────────────────────────────────────────


def _get_llm(state: AgentState) -> BaseChatModel:
    llm: BaseChatModel | None = state.get("report_metadata", {}).get("_llm")
    if llm is None:
        raise RuntimeError("LLM not found in state — inject via report_metadata['_llm']")
    return llm


def extractor_node(state: AgentState) -> dict:
    """Extract thesis, arguments, forecasts, and implied factors from the report."""
    llm = _get_llm(state)

    iteration = state.get("re_extract_count", 0)
    prior_gaps = state.get("logical_gaps")

    if iteration > 0 and prior_gaps:
        gap_text = json.dumps(prior_gaps, ensure_ascii=False, indent=2)
        user_message = (
            f"## 研报原文\n\n{state['report_text']}\n\n"
            f"## 上一轮质疑者反馈\n\n上一轮分析被发现存在以下逻辑漏洞, 请针对这些问题重新提取:\n\n{gap_text}"
        )
    else:
        user_message = f"## 研报原文\n\n{state['report_text']}"

    response = _call_and_parse(llm, EXTRACTOR_SYSTEM, user_message, ExtractionResult)

    logger.info("Extractor: thesis=%s, arguments=%d, forecasts=%d, factors=%d",
                response.thesis.direction, len(response.arguments),
                len(response.forecasts), len(response.implied_factors))

    return {
        "thesis": _coerce_dict(response.thesis),
        "arguments": _coerce_list(response.arguments),
        "forecasts": _coerce_list(response.forecasts),
        "implied_factors": _coerce_list(response.implied_factors),
    }


def critic_node(state: AgentState) -> dict:
    """Challenge assumptions, detect bias, verify logic chains."""
    llm = _get_llm(state)

    extraction_summary = json.dumps({
        "thesis": state.get("thesis"),
        "arguments": state.get("arguments"),
        "forecasts": state.get("forecasts"),
        "implied_factors": state.get("implied_factors"),
    }, ensure_ascii=False, indent=2)

    prior_alphas = state.get("alpha_signals")
    if prior_alphas:
        extraction_summary += "\n\n## 上一轮量化映射结果 (请对照检查):\n"
        extraction_summary += json.dumps(prior_alphas, ensure_ascii=False, indent=2)

    user_message = (
        f"## 研报原文(供对照)\n\n{state['report_text']}\n\n"
        f"## 研究员提取的结构化内容\n\n{extraction_summary}"
    )

    response = _call_and_parse(llm, CRITIC_SYSTEM, user_message, CriticResult)

    logger.info("Critic: gaps=%d, quality=%s, optimism=%.2f",
                len(response.logical_gaps), response.overall_quality,
                response.bias_assessment.optimism_bias_score)

    return {
        "logical_gaps": _coerce_list(response.logical_gaps),
        "bias_assessment": _coerce_dict(response.bias_assessment),
        "data_verification": _coerce_dict(response.data_verification),
        "overall_quality": response.overall_quality,
    }


def alpha_mapper_node(state: AgentState) -> dict:
    """Convert qualitative descriptions into quantitative Alpha parameters."""
    llm = _get_llm(state)

    mapping_input = json.dumps({
        "implied_factors": state.get("implied_factors"),
        "forecasts": state.get("forecasts"),
        "thesis": state.get("thesis"),
        "bias_assessment": state.get("bias_assessment"),
        "logical_gaps": state.get("logical_gaps"),
    }, ensure_ascii=False, indent=2)

    user_message = (
        f"## 研报原文(供对照)\n\n{state['report_text']}\n\n"
        f"## 经质疑者审阅后的提取内容\n\n{mapping_input}"
    )

    response = _call_and_parse(llm, ALPHA_MAPPER_SYSTEM, user_message, AlphaMapperResult)

    logger.info("AlphaMapper: signals=%d", len(response.alpha_signals))

    return {
        "alpha_signals": _coerce_list(response.alpha_signals),
        "quantitative_params": _coerce_dict(response.quantitative_params),
    }


def final_advisor_node(state: AgentState) -> dict:
    """Synthesize all inputs into a final investment opinion."""
    llm = _get_llm(state)

    deliberation = json.dumps({
        "thesis": state.get("thesis"),
        "arguments": state.get("arguments"),
        "forecasts": state.get("forecasts"),
        "implied_factors": state.get("implied_factors"),
        "logical_gaps": state.get("logical_gaps"),
        "bias_assessment": state.get("bias_assessment"),
        "data_verification": state.get("data_verification"),
        "overall_quality": state.get("overall_quality"),
        "alpha_signals": state.get("alpha_signals"),
        "quantitative_params": state.get("quantitative_params"),
        "dictionary_sentiment": state.get("dictionary_sentiment"),
    }, ensure_ascii=False, indent=2)

    user_message = (
        f"## 研报原文\n\n{state['report_text']}\n\n"
        f"## 全流程分析记录\n\n{deliberation}\n\n"
        f"请给出最终裁决。"
    )

    response = _call_and_parse(llm, FINAL_ADVISOR_SYSTEM, user_message, FinalReport)

    logger.info("FinalAdvisor: action=%s, confidence=%.2f, verdict=%s",
                response.opinion.action, response.opinion.confidence,
                response.one_line_verdict)

    return {
        "investment_opinion": _coerce_dict(response.opinion),
        "final_report": json.dumps(_coerce_dict(response), ensure_ascii=False),
        "one_line_verdict": response.one_line_verdict,
    }
