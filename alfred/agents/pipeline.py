"""LangGraphAnalyzer — high-level API for multi-agent research report analysis.

Usage:
    from alfred.agents import LangGraphAnalyzer

    # Anthropic
    analyzer = LangGraphAnalyzer(provider="anthropic", model="claude-sonnet-4-6")
    # DeepSeek / OpenAI-compatible
    analyzer = LangGraphAnalyzer(provider="deepseek", model="deepseek-chat",
                                 api_key="sk-...")
    result = analyzer.analyze("券商研报文本...")
    print(result["final_report"])
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Literal

from .graph import build_graph
from .state import AgentState

logger = logging.getLogger(__name__)

# ── Default configuration ─────────────────────────────────────────────────

DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.1

# Provider presets
PROVIDER_PRESETS = {
    "anthropic": {
        "default_model": "claude-sonnet-4-6",
        "env_key": "ANTHROPIC_API_KEY",
        "base_url": None,
    },
    "deepseek": {
        "default_model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
    },
    "openai": {
        "default_model": "gpt-4o",
        "env_key": "OPENAI_API_KEY",
        "base_url": None,
    },
    "openrouter": {
        "default_model": "anthropic/claude-sonnet-4-6",
        "env_key": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
    },
}


class LangGraphAnalyzer:
    """Multi-agent report analyzer backed by a LangGraph state graph.

    Supports Anthropic, DeepSeek, OpenAI, and OpenAI-compatible providers.
    """

    def __init__(
        self,
        provider: Literal["anthropic", "deepseek", "openai", "openrouter"] = "anthropic",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        language: str = "zh",
    ):
        """Initialize the analyzer.

        Args:
            provider: LLM provider — "anthropic", "deepseek", "openai", "openrouter".
            model: Model ID. Defaults to the provider's recommended model.
            api_key: API key. Falls back to provider-specific env var
                     (ANTHROPIC_API_KEY, DEEPSEEK_API_KEY, OPENAI_API_KEY).
            base_url: Override the API base URL.
            temperature: LLM temperature (default 0.1 for analytical work).
            max_tokens: Max tokens per LLM call.
            language: Report language for baseline dictionary sentiment.
        """
        preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["anthropic"])
        self._provider = provider
        self._model_id = model or preset["default_model"]
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._language = language

        # Resolve API key: explicit arg > env var
        env_key = preset["env_key"]
        self._api_key = api_key or os.environ.get(env_key)
        if not self._api_key:
            logger.warning(
                "%s not set — agent will fail at runtime. "
                "Set the env var or pass api_key= to LangGraphAnalyzer().",
                env_key,
            )

        self._base_url = base_url or preset["base_url"]
        self._llm: Any = None

    # ── LLM lazy init ─────────────────────────────────────────────────

    def _get_llm(self):
        """Lazily initialize the LangChain chat model."""
        if self._llm is not None:
            return self._llm

        if self._provider == "anthropic":
            try:
                from langchain_anthropic import ChatAnthropic
            except ImportError:
                raise ImportError(
                    "langchain-anthropic is required. Install: pip install langchain-anthropic"
                )
            init_kwargs = {
                "model": self._model_id,
                "api_key": self._api_key,
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
            }
            if self._base_url:
                init_kwargs["base_url"] = self._base_url
            self._llm = ChatAnthropic(**init_kwargs)

        else:
            # OpenAI-compatible: deepseek, openai, openrouter, custom
            try:
                from langchain_openai import ChatOpenAI
            except ImportError:
                raise ImportError(
                    "langchain-openai is required. Install: pip install langchain-openai"
                )
            init_kwargs: dict[str, Any] = {
                "model": self._model_id,
                "api_key": self._api_key,
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
            }
            if self._base_url:
                init_kwargs["base_url"] = self._base_url
            self._llm = ChatOpenAI(**init_kwargs)

        logger.info("LLM initialized: provider=%s model=%s", self._provider, self._model_id)
        return self._llm

    # ── Public API ────────────────────────────────────────────────────

    def analyze(
        self,
        text: str,
        metadata: dict | None = None,
        thread_id: str | None = None,
    ) -> dict:
        """Run the full multi-agent analysis on a single research report.

        Args:
            text: The research report text (Chinese or English).
            metadata: Optional dict with keys like title, author, institution, date.
            thread_id: Optional thread ID for checkpoint persistence.
                       Reuse the same thread_id across related reports to accumulate context.

        Returns:
            A dict with keys: investment_opinion, final_report, one_line_verdict,
            alpha_signals, quantitative_params, thesis, bias_assessment,
            logical_gaps, dictionary_sentiment, and all intermediate state.
        """
        llm = self._get_llm()
        graph = build_graph()

        # Baseline sentiment from the dictionary engine
        dict_sentiment = self._baseline_sentiment(text)

        initial_state: AgentState = {
            "report_text": text,
            "report_metadata": {**(metadata or {}), "_llm": llm},
            "thesis": None,
            "arguments": [],
            "forecasts": [],
            "implied_factors": [],
            "logical_gaps": [],
            "bias_assessment": {},
            "data_verification": {},
            "overall_quality": "",
            "alpha_signals": [],
            "quantitative_params": {},
            "investment_opinion": None,
            "final_report": "",
            "one_line_verdict": "",
            "iteration_count": 0,
            "re_extract_count": 0,
            "re_critic_count": 0,
            "error": "",
            "dictionary_sentiment": dict_sentiment,
        }

        config = {"configurable": {"thread_id": thread_id or "default"}}
        final_state = graph.invoke(initial_state, config)

        logger.info(
            "Analysis complete: iterations=%d, action=%s, confidence=%.2f",
            final_state.get("iteration_count", 0),
            final_state.get("investment_opinion", {}).get("action", "N/A"),
            final_state.get("investment_opinion", {}).get("confidence", 0),
        )

        return dict(final_state)

    def analyze_batch(
        self,
        documents: list[tuple[str, dict | None]],
        thread_id: str | None = None,
    ) -> list[dict]:
        """Analyze multiple reports sequentially.

        Each report is processed independently, but they share a thread_id
        for checkpointing.

        Args:
            documents: List of (text, metadata) tuples.
            thread_id: Base thread ID (each doc gets thread_id + index suffix).

        Returns:
            List of result dicts, one per document.
        """
        results = []
        for i, (text, metadata) in enumerate(documents):
            tid = f"{thread_id or 'batch'}_{i}"
            result = self.analyze(text, metadata=metadata, thread_id=tid)
            results.append(result)
            logger.info("Batch progress: %d/%d", i + 1, len(documents))
        return results

    def stream(
        self,
        text: str,
        metadata: dict | None = None,
        thread_id: str | None = None,
    ):
        """Stream the analysis, yielding state after each node execution.

        Yields dicts with {node_name: state_update} at each step.
        """
        llm = self._get_llm()
        graph = build_graph()

        dict_sentiment = self._baseline_sentiment(text)

        initial_state: AgentState = {
            "report_text": text,
            "report_metadata": {**(metadata or {}), "_llm": llm},
            "thesis": None,
            "arguments": [],
            "forecasts": [],
            "implied_factors": [],
            "logical_gaps": [],
            "bias_assessment": {},
            "data_verification": {},
            "overall_quality": "",
            "alpha_signals": [],
            "quantitative_params": {},
            "investment_opinion": None,
            "final_report": "",
            "one_line_verdict": "",
            "iteration_count": 0,
            "re_extract_count": 0,
            "re_critic_count": 0,
            "error": "",
            "dictionary_sentiment": dict_sentiment,
        }

        config = {"configurable": {"thread_id": thread_id or "stream"}}

        for event in graph.stream(initial_state, config):
            yield event

    # ── Baseline ──────────────────────────────────────────────────────

    def _baseline_sentiment(self, text: str) -> float:
        """Run the existing dictionary engine for a fast baseline score."""
        try:
            from alfred.engine import SentimentEngine
            engine = SentimentEngine(language=self._language)
            result = engine.analyze(text)
            return round(result.sentiment_score, 4)
        except Exception:
            logger.debug("Baseline sentiment failed — using 0.0", exc_info=True)
            return 0.0


# ── Convenience ───────────────────────────────────────────────────────────


def format_investment_report(result: dict) -> str:
    """Render the analysis result as a Markdown investment report."""
    opinion = result.get("investment_opinion", {})
    bias = result.get("bias_assessment", {})
    gaps = result.get("logical_gaps", [])
    signals = result.get("alpha_signals", [])
    qt = result.get("quantitative_params", {})

    lines = [
        "# Alfred 研报审阅报告",
        "",
        "## 核心结论",
        f"- **操作建议**: {opinion.get('action', 'N/A')}",
        f"- **置信度**: {opinion.get('confidence', 0):.0%}",
        f"- **判词**: {result.get('one_line_verdict', '')}",
        f"- **词典基线得分**: {result.get('dictionary_sentiment', 0):+.4f}",
        "",
        f"**{opinion.get('thesis', '')}**",
        "",
        "## 论据强度",
    ]

    evidence = opinion.get("evidence_strength", {})
    if evidence.get("strong_logic"):
        lines.append("### 强逻辑")
        for item in evidence["strong_logic"]:
            lines.append(f"- {item}")

    if evidence.get("weak_logic"):
        lines.append("### 弱逻辑")
        for item in evidence["weak_logic"]:
            lines.append(f"- {item}")

    lines.extend([
        "",
        "## 预期差 (Variant Perception)",
        opinion.get("variant_perception", "N/A"),
        "",
        "## 反向压力测试",
    ])
    for ca in opinion.get("counter_arguments", []):
        lines.append(f"- {ca}")

    lines.extend([
        "",
        "## 行动指令",
    ])
    for ai in opinion.get("actionable_insights", []):
        lines.append(f"- {ai}")

    if gaps:
        lines.extend([
            "",
            "## 逻辑漏洞",
        ])
        for g in gaps:
            lines.append(f"- [{g.get('severity', '?')}] {g.get('issue', '')}")

    if bias:
        lines.extend([
            "",
            "## 偏见检测",
            f"- 乐观偏见: {bias.get('optimism_bias_score', 0):.0%}",
            f"- 感性用语占比: {bias.get('emotional_language_ratio', 0):.0%}",
            f"- 数据支撑占比: {bias.get('data_backed_claims_ratio', 0):.0%}",
            f"- 叙事类型: {bias.get('narrative_type', 'N/A')}",
        ])

    if signals:
        lines.extend([
            "",
            "## Alpha 信号",
        ])
        for s in signals:
            lines.append(f"- `{s.get('signal_type', '?')}` (置信度: {s.get('confidence', 0):.0%}): {s.get('description', '')}")

    if qt:
        lines.extend([
            "",
            "## 定量参数 (Hephaestus 接口)",
            "```json",
            json.dumps(qt, ensure_ascii=False, indent=2),
            "```",
        ])

    return "\n".join(lines)
