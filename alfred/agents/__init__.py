"""Alfred LangGraph multi-agent report analysis pipeline.

Provides:
    LangGraphAnalyzer  — high-level API for running multi-agent analysis
    AgentState         — TypedDict schema for the agent state graph
    build_graph        — construct a raw StateGraph for customization
    format_investment_report — render results as Markdown

Note: LangGraphAnalyzer and build_graph require langgraph + langchain-anthropic.
Install with: pip install langgraph langchain-core langchain-anthropic
"""

from .state import AgentState

__all__ = ["AgentState"]

try:
    from .pipeline import LangGraphAnalyzer, format_investment_report
    from .graph import build_graph
    __all__ += ["LangGraphAnalyzer", "build_graph", "format_investment_report"]
except ImportError:
    pass
