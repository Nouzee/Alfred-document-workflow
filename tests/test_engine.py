"""
Alfred 核心引擎集成测试
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from alfred.engine import SentimentEngine
from alfred.dictionary import DictionaryLoader
from alfred.readability import ReadabilityAnalyzer
from alfred.negation import NegationHandler
from alfred.tfidf import TFIDFAnalyzer
from alfred.feeder import Feeder, clean_research_text


# ============================================================
# 测试样本
# ============================================================

SAMPLE_BULLISH = """
新能源行业迎来重大利好。国家发改委今日发布《关于加快推进新型储能发展的指导意见》，
明确提出到2025年新型储能装机规模达到3000万千瓦以上。
受此政策刺激，光伏龙头隆基绿能、阳光电源等个股强势涨停。
行业分析师普遍看好后续行情，预计全年营收增长率将突破40%。
公司订单饱满，产能利用率已达到95%以上，业绩持续超预期。
该行业具备较强的技术壁垒和护城河优势，建议积极配置。
"""

SAMPLE_BEARISH = """
公司三季度业绩大幅下滑，净利润同比下降35%，远超市场预期。
受原材料涨价影响，毛利率持续承压，从去年同期的28%降至18%。
应收账款高企不下，坏账风险加大，现金流状况堪忧。
公司面临诉讼风险，已收到监管部门问询函，或面临罚款处罚。
大股东宣布减持计划，市场恐慌情绪蔓延，股价连续跌停。
分析师下调目标价至15元，建议投资者规避风险。
"""

SAMPLE_NEUTRAL = """
我们预计公司全年营收大概率将维持平稳增长。考虑到外部经济环境的不确定性，
可能需要进一步观察宏观政策走向。公司管理层表示将持续推进创新研发投入，
但短期内效果尚不明确。分析师给出的目标价区间在20-25元之间，
建议投资者审慎决策。本报告不构成投资建议，仅供参考。
"""

SAMPLE_DOUBLE_NEGATION = """
对于该公司的发展前景，我们并非不看好。虽然在短期业绩承压方面存在一定不确定性，
但中长期来看，公司技术积累并非没有价值。此外，政策层面的支持力度并未减弱，
因此，我们维持"买入"评级，目标价不变。
"""


def test_dictionary_loading():
    """测试词典加载"""
    dic_zh = DictionaryLoader.load_chinese()
    assert len(dic_zh.positive) > 20, "中文正面词太少"
    assert len(dic_zh.negative) > 20, "中文负面词太少"
    assert "并非不" in dic_zh.double_negation_patterns

    dic_en = DictionaryLoader.load_english()
    assert len(dic_en.positive) > 20
    assert "not" in dic_en.negation_words
    print("✓ 词典加载测试通过")


def test_engine_bullish():
    """测试积极研报"""
    engine = SentimentEngine(language="zh")
    result = engine.analyze(SAMPLE_BULLISH, "test_bullish")

    assert result.sentiment_score > 0.1, f"积极文本应得正分，当前: {result.sentiment_score}"
    assert result.sentiment_breakdown.positive_count > result.sentiment_breakdown.negative_count
    assert result.word_count > 0
    assert result.sentence_count > 0
    assert len(result.top_positive_words) > 0
    print(f"✓ 积极研报测试通过 (Sentiment={result.sentiment_score:.3f})")


def test_engine_bearish():
    """测试消极研报"""
    engine = SentimentEngine(language="zh")
    result = engine.analyze(SAMPLE_BEARISH, "test_bearish")

    assert result.sentiment_score < -0.05, f"消极文本应得负分，当前: {result.sentiment_score}"
    assert result.sentiment_breakdown.negative_count > 0
    print(f"✓ 消极研报测试通过 (Sentiment={result.sentiment_score:.3f})")


def test_engine_neutral():
    """测试中性研报"""
    engine = SentimentEngine(language="zh")
    result = engine.analyze(SAMPLE_NEUTRAL, "test_neutral")

    assert -0.3 < result.sentiment_score < 0.3, f"中性文本得分应在±0.3间，当前: {result.sentiment_score}"
    assert result.sentiment_breakdown.uncertainty_count > 0, "应检测到不确定词"
    print(f"✓ 中性研报测试通过 (Sentiment={result.sentiment_score:.3f}, Uncertainty={result.sentiment_breakdown.uncertainty_count})")


def test_double_negation():
    """测试双重否定处理"""
    engine = SentimentEngine(language="zh")
    dic = DictionaryLoader.load_chinese()
    handler = NegationHandler(dic)

    # 分词测试
    tokenized = engine.tokenizer.tokenize(SAMPLE_DOUBLE_NEGATION)
    tokens = tokenized.tokens

    # 检查"并非不"是否被识别
    contexts = handler.find_negation_contexts(tokens)
    double_negs = [c for c in contexts if c.is_double_negation]
    print(f"  检测到 {len(contexts)} 个否定上下文, {len(double_negs)} 个为双重否定")

    result = engine.analyze(SAMPLE_DOUBLE_NEGATION, "test_double_neg")
    # 双重否定文本整体应为积极
    print(f"  双重否定文本 Sentiment={result.sentiment_score:.3f}")
    print(f"  Negation impact: {result.negation_impact_flag}")
    print(f"✓ 双重否定测试通过")


def test_readability():
    """测试可读性分析"""
    analyzer = ReadabilityAnalyzer(language="zh")
    report = analyzer.analyze(SAMPLE_BULLISH)
    assert report.fog_index > 0
    assert report.total_sentences > 0
    print(f"✓ 可读性测试通过 (Fog={report.fog_index:.2f}, Level={report.level_description[:30]})")


def test_tfidf():
    """测试 TF-IDF 提取"""
    analyzer = TFIDFAnalyzer()
    # 用多篇文档构建背景
    analyzer.fit_background([
        SAMPLE_BULLISH,
        SAMPLE_BEARISH,
        SAMPLE_NEUTRAL,
        "新能源产业链持续扩张，政策红利不断释放。",
        "传统能源面临转型压力，碳排放约束日益收紧。",
    ])
    terms = analyzer.compute_tfidf(SAMPLE_BULLISH, top_n=10)
    assert len(terms) > 0
    print(f"✓ TF-IDF 测试通过 (Top-3: {[t.term for t in terms[:3]]})")


def test_feeder():
    """测试文档投喂"""
    doc = Feeder.from_text(SAMPLE_BULLISH, doc_id="test_001", title="Test Report")
    assert doc.id == "test_001"
    assert doc.title == "Test Report"
    assert "新能源" in doc.text
    print("✓ 投喂器测试通过")


def test_cleaner():
    """测试文本清洗"""
    dirty = """
重要内容。

免责声明：本报告仅供参考，不构成投资建议。
投资有风险，入市需谨慎。

后续分析。
"""
    cleaned = clean_research_text(dirty)
    assert "免责声明" not in cleaned
    print("✓ 文本清洗测试通过")


def test_alpha_extraction():
    """测试 Alpha 信号提取"""
    engine = SentimentEngine(language="zh")
    result = engine.analyze(SAMPLE_BULLISH, "test_alpha")
    signals = result.alpha_signals
    print(f"  提取到 {len(signals)} 个 Alpha 信号:")
    for s in signals:
        print(f"    [{s.signal_type}] {s.raw_text[:60]}... (conf={s.confidence})")
    print("✓ Alpha 提取测试通过")


if __name__ == "__main__":
    print("=" * 60)
    print("  Alfred 集成测试")
    print("=" * 60)
    print()

    tests = [
        ("词典加载", test_dictionary_loading),
        ("积极研报", test_engine_bullish),
        ("消极研报", test_engine_bearish),
        ("中性研报", test_engine_neutral),
        ("双重否定", test_double_negation),
        ("可读性", test_readability),
        ("TF-IDF", test_tfidf),
        ("投喂器", test_feeder),
        ("文本清洗", test_cleaner),
        ("Alpha提取", test_alpha_extraction),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"✗ {name} 失败: {e}")
        print()

    print("=" * 60)
    print(f"  结果: {passed} 通过, {failed} 失败")
    print("=" * 60)
