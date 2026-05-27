#!/usr/bin/env python3
"""
Alfred — 专业级量化文本情感分析引擎 (双管线)
==============================================
CLI 入口: 词典管线 (快速) + LangGraph Agent 管线 (深度)。

用法:
  python main.py analyze "研报文本内容..."
  python main.py analyze --file report.txt
  python main.py agent-analyze --file report.txt --model claude-sonnet-4-6
  python main.py agent-daily --dir ./reports/
  python main.py daily --dir ./reports/
  python main.py compare file1.txt file2.txt
  python main.py export-dict   # 导出默认词典供自定义
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

# 将 alfred 包加入路径
sys.path.insert(0, str(Path(__file__).resolve().parent))

from alfred.dictionary import DictionaryLoader, export_default_dictionaries
from alfred.engine import SentimentEngine, AnalysisResult
from alfred.readability import ReadabilityAnalyzer
from alfred.reporter import Reporter, DailyBrief
from alfred.feeder import Feeder, clean_research_text
from alfred.tfidf import TFIDFAnalyzer


# ── Agent pipeline imports ────────────────────────────────────────────────

try:
    from alfred.agents import LangGraphAnalyzer, format_investment_report
    _AGENT_AVAILABLE = True
except ImportError:
    _AGENT_AVAILABLE = False


def _create_pipeline(
    language: str = "zh",
    custom_dict: Optional[str] = None,
) -> tuple[SentimentEngine, ReadabilityAnalyzer, Reporter]:
    """构建完整分析管线"""
    engine = SentimentEngine(
        language=language,
        custom_dict_path=custom_dict,
    )
    # 从词典提取金融术语用于可读性分析
    fin_terms = engine.dictionary.all_sentiment_words
    readability = ReadabilityAnalyzer(language=language, financial_terms=fin_terms)
    reporter = Reporter(engine=engine, readability=readability)
    return engine, readability, reporter


def cmd_analyze(
    text: Optional[str] = None,
    file: Optional[str] = None,
    language: str = "zh",
    fmt: str = "rich",
    custom_dict: Optional[str] = None,
):
    """分析单篇文本"""
    if file:
        doc = Feeder.from_file(file)
        text = doc.text
    elif not text:
        print("错误: 请提供文本 (直接输入或用 --file 指定文件)")
        sys.exit(1)

    engine, readability, reporter = _create_pipeline(language, custom_dict)
    result = reporter.single_report(clean_research_text(text))

    if fmt == "json":
        print(Reporter.format_json(result))
    else:
        print(Reporter.format_rich_summary(result))
        print()
        print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_daily(
    directory: str,
    language: str = "zh",
    fmt: str = "markdown",
    custom_dict: Optional[str] = None,
):
    """批量分析目录下所有文本，生成每日早报"""
    docs = Feeder.from_directory(directory, pattern="*.txt")
    if not docs:
        print(f"目录 {directory} 下没有找到 .txt 文件")
        return

    print(f"正在分析 {len(docs)} 篇文档...")

    engine, readability, reporter = _create_pipeline(language, custom_dict)

    results = []
    for doc in docs:
        result = engine.analyze(clean_research_text(doc.text), doc.id)
        result.fog_index = readability.analyze(doc.text).fog_index
        results.append(result)

    # 行业标签: 从文件名推断
    industry_tags = {doc.id: getattr(doc, "industry", "综合") or "综合" for doc in docs}

    brief = reporter.daily_brief(results, industry_tags)

    if fmt == "json":
        print(json.dumps(brief.__dict__, ensure_ascii=False, indent=2, default=str))
    else:
        print(Reporter.format_markdown_daily(brief))


def cmd_compare(file1: str, file2: str, language: str = "zh"):
    """对比两篇文档"""
    doc1 = Feeder.from_file(file1)
    doc2 = Feeder.from_file(file2)

    engine, readability, reporter = _create_pipeline(language)
    result = reporter.compare_report(
        (doc1.id, clean_research_text(doc1.text)),
        (doc2.id, clean_research_text(doc2.text)),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_export_dict():
    """导出默认词典"""
    out = export_default_dictionaries()
    print(f"词典已导出至: {out}")
    for f in out.iterdir():
        print(f"  - {f.name}")


def cmd_shell():
    """交互模式"""
    print("=" * 60)
    print("  Alfred · 量化文本情感分析引擎 v0.2.0 (双管线)")
    print("  Type 'help' for commands, 'quit' to exit")
    print("=" * 60)

    engine, readability, reporter = _create_pipeline()

    while True:
        try:
            cmd = input("\n🔍 Alfred> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见，老爷。")
            break

        if not cmd:
            continue

        if cmd.lower() in ("quit", "exit", "q"):
            print("再见，老爷。")
            break

        if cmd.lower() == "help":
            print("""
可用命令:
  analyze <文本>             分析文本情感 (词典管线)
  analyze --file <路径>      分析文件 (词典管线)
  agent-analyze --file <路径> 深度分析 (Agent 多智能体)
  daily --dir <目录>         批量早报 (词典管线)
  agent-daily --dir <目录>   批量深度分析 (Agent)
  compare <文件1> <文件2>     对比两篇文档
  export-dict                导出默认词典
  quit                       退出
""")
            continue

        if cmd.startswith("analyze "):
            arg = cmd[len("analyze "):].strip()
            if arg.startswith("--file "):
                filepath = arg[len("--file "):].strip().strip('"')
                doc = Feeder.from_file(filepath)
                text = doc.text
            else:
                text = arg

            result = reporter.single_report(clean_research_text(text))
            print(Reporter.format_rich_summary(result))
            print()
            print(json.dumps(result, ensure_ascii=False, indent=2))

        elif cmd == "export-dict":
            cmd_export_dict()

        else:
            # 默认: 将整个输入当作文本分析
            result = reporter.single_report(clean_research_text(cmd))
            print(Reporter.format_rich_summary(result))


# ── Agent commands ────────────────────────────────────────────────────────


def cmd_agent_analyze(
    text: str | None = None,
    file: str | None = None,
    provider: str = "anthropic",
    model: str | None = None,
    fmt: str = "markdown",
    api_key: str | None = None,
):
    """使用 LangGraph 多智能体管线深度分析单篇研报"""
    if not _AGENT_AVAILABLE:
        print("错误: Agent 管线需要额外依赖。请安装: pip install langgraph langchain-core langchain-anthropic")
        sys.exit(1)

    if file:
        doc = Feeder.from_file(file)
        text = doc.text
        metadata = {
            "title": getattr(doc, "title", ""),
            "author": getattr(doc, "author", ""),
            "institution": getattr(doc, "institution", ""),
            "date": str(getattr(doc, "date", "")),
        }
    elif text:
        metadata = {"title": "CLI 直接输入"}
    else:
        print("错误: 请提供文本 (直接输入或用 --file 指定文件)")
        sys.exit(1)

    print(f"正在启动 Alfred 多智能体分析管线 (提供商: {provider}, 模型: {model or '默认'})...")
    print("节点: Extractor → Critic → AlphaMapper → FinalAdvisor")
    print("-" * 60)

    analyzer = LangGraphAnalyzer(provider=provider, model=model, api_key=api_key)
    result = analyzer.analyze(clean_research_text(text), metadata=metadata)

    if fmt == "json":
        import json as _json
        print(_json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(format_investment_report(result))

    return result


def cmd_agent_daily(
    directory: str,
    provider: str = "anthropic",
    model: str | None = None,
    fmt: str = "markdown",
    api_key: str | None = None,
):
    """使用 LangGraph 多智能体管线批量深度分析"""
    if not _AGENT_AVAILABLE:
        print("错误: Agent 管线需要额外依赖。请安装: pip install langgraph langchain-core langchain-anthropic")
        sys.exit(1)

    docs = Feeder.from_directory(directory, pattern="*.txt")
    if not docs:
        print(f"目录 {directory} 下没有找到 .txt 文件")
        return

    print(f"正在对 {len(docs)} 篇文档启动 Agent 深度分析 (提供商: {provider}, 模型: {model or '默认'})...")
    print("每篇将经过: Extractor → Critic → AlphaMapper → FinalAdvisor\n")

    analyzer = LangGraphAnalyzer(provider=provider, model=model, api_key=api_key)

    reports = []
    for i, doc in enumerate(docs):
        print(f"[{i + 1}/{len(docs)}] {getattr(doc, 'title', doc.id)}")
        metadata = {
            "title": getattr(doc, "title", ""),
            "author": getattr(doc, "author", ""),
            "institution": getattr(doc, "institution", ""),
            "date": str(getattr(doc, "date", "")),
            "industry": getattr(doc, "industry", "综合") or "综合",
        }
        result = analyzer.analyze(clean_research_text(doc.text), metadata=metadata)
        reports.append(result)
        opinion = result.get("investment_opinion", {})
        print(f"  → {opinion.get('action', '?')} (置信度: {opinion.get('confidence', 0):.0%})")
        print(f"  → {result.get('one_line_verdict', '')[:80]}")
        print()

    if fmt == "json":
        import json as _json
        print(_json.dumps(reports, ensure_ascii=False, indent=2, default=str))
    else:
        # Print a batch summary
        actions = [r.get("investment_opinion", {}).get("action", "?") for r in reports]
        n_bull = actions.count("增持")
        n_neutral = actions.count("中性")
        n_bear = actions.count("减持")
        print("=" * 60)
        print(f"  Agent 批量分析完成 | 共 {len(docs)} 篇")
        print(f"  增持: {n_bull} | 中性: {n_neutral} | 减持: {n_bear}")
        print("=" * 60)

    return reports


def main():
    """简易 CLI 路由"""
    if len(sys.argv) < 2:
        cmd_shell()
        return

    command = sys.argv[1]

    if command == "analyze":
        # 解析参数
        text = None
        file = None
        fmt = "rich"
        lang = "zh"
        args = sys.argv[2:]

        i = 0
        while i < len(args):
            if args[i] == "--file" and i + 1 < len(args):
                file = args[i + 1]
                i += 2
            elif args[i] == "--format" and i + 1 < len(args):
                fmt = args[i + 1]
                i += 2
            elif args[i] == "--lang" and i + 1 < len(args):
                lang = args[i + 1]
                i += 2
            else:
                if text is None:
                    text = args[i]
                i += 1

        cmd_analyze(text=text, file=file, language=lang, fmt=fmt)

    elif command == "daily":
        directory = None
        fmt = "markdown"
        i = 2
        args = sys.argv[2:]
        j = 0
        while j < len(args):
            if args[j] == "--dir" and j + 1 < len(args):
                directory = args[j + 1]
                j += 2
            elif args[j] == "--format" and j + 1 < len(args):
                fmt = args[j + 1]
                j += 2
            else:
                j += 1
        if directory:
            cmd_daily(directory, fmt=fmt)
        else:
            print("用法: python main.py daily --dir <目录>")

    elif command == "compare":
        if len(sys.argv) >= 4:
            cmd_compare(sys.argv[2], sys.argv[3])
        else:
            print("用法: python main.py compare <文件1> <文件2>")

    elif command == "export-dict":
        cmd_export_dict()

    elif command == "agent-analyze":
        text = None
        file = None
        fmt = "markdown"
        provider = "anthropic"
        model = None
        args = sys.argv[2:]
        i = 0
        while i < len(args):
            if args[i] == "--file" and i + 1 < len(args):
                file = args[i + 1]
                i += 2
            elif args[i] == "--text" and i + 1 < len(args):
                text = args[i + 1]
                i += 2
            elif args[i] == "--provider" and i + 1 < len(args):
                provider = args[i + 1]
                i += 2
            elif args[i] == "--model" and i + 1 < len(args):
                model = args[i + 1]
                i += 2
            elif args[i] == "--format" and i + 1 < len(args):
                fmt = args[i + 1]
                i += 2
            else:
                if text is None:
                    text = args[i]
                i += 1
        cmd_agent_analyze(text=text, file=file, provider=provider, model=model, fmt=fmt)

    elif command == "agent-daily":
        directory = None
        fmt = "markdown"
        provider = "anthropic"
        model = None
        i = 2
        args = sys.argv[2:]
        j = 0
        while j < len(args):
            if args[j] == "--dir" and j + 1 < len(args):
                directory = args[j + 1]
                j += 2
            elif args[j] == "--provider" and j + 1 < len(args):
                provider = args[j + 1]
                j += 2
            elif args[j] == "--model" and j + 1 < len(args):
                model = args[j + 1]
                j += 2
            elif args[j] == "--format" and j + 1 < len(args):
                fmt = args[j + 1]
                j += 2
            else:
                j += 1
        if directory:
            cmd_agent_daily(directory, provider=provider, model=model, fmt=fmt)
        else:
            print("用法: python main.py agent-daily --dir <目录>")

    elif command == "shell":
        cmd_shell()

    else:
        print(f"未知命令: {command}")
        print("可用命令: analyze | daily | compare | export-dict | agent-analyze | agent-daily | shell")


if __name__ == "__main__":
    main()
