# CLAUDE.md

## 项目概述

Alfred 是一个**双管线**金融文本分析引擎：
1. **词典管线** — 基于词典的快速情感分析，用于批量处理
2. **Agent 管线** — LangGraph 多智能体深度推理，用于高价值报告的深度分析

核心思路是将非结构化文本转化为结构化指标（情感得分 / Alpha 信号 / 可读性 / 投资建议），最终服务于量化因子回测管线（Hephaestus）。

## 技术栈

- Python 3.10+
- jieba 中文分词
- numpy / scipy 数值计算
- **LangGraph** + **LangChain** (Agent 管线，需要 Anthropic API Key)
- Pydantic 结构化输出

## 架构

```
                    ┌─ 词典管线 (快速) ───────────────┐
feeder (投喂) ───┤                                  ├─→ reporter (报告输出)
                    │ engine → negation → tfidf        │
                    │        → readability             │
                    └──────────────────────────────────┘

                    ┌─ Agent 管线 (深度) ──────────────┐
feeder (投喂) ───┤                                  ├─→ reporter (投资建议)
                    │ Extractor → Critic               │
                    │   → AlphaMapper → FinalAdvisor   │
                    └──────────────────────────────────┘
```

词典管线入口：`SentimentEngine.analyze(text)` → `AnalysisResult`
Agent 管线入口：`LangGraphAnalyzer.analyze(text)` → `AgentState`

## 关键模块

| 模块 | 职责 |
|------|------|
| `engine.py` | 编排词典分析管线，输出 `AnalysisResult` |
| `dictionary.py` | 加载 LM 风格中英文金融情感词典，支持自定义 JSON 扩展 |
| `dtm.py` | jieba 分词 → `TokenizedDocument` → DTM 矩阵 |
| `negation.py` | 否定词窗口翻转 + 双重否定识别 + 转折权重 |
| `tfidf.py` | BM25 平滑 TF-IDF + 金融相关性过滤 + H 因子库碰撞检测 |
| `readability.py` | 中文 Fog Index + 金融术语密度 + 晦涩警示 |
| `reporter.py` | DailyBrief / 单篇 JSON / 对比报告 / Markdown 早报 |
| `feeder.py` | 文本/文件/JSON/CSV 多源导入，飞书占位 |
| `agents/state.py` | AgentState TypedDict + Pydantic 结构化输出模型 |
| `agents/nodes.py` | 4 个 Agent 节点：Extractor / Critic / AlphaMapper / FinalAdvisor |
| `agents/graph.py` | LangGraph StateGraph 构建 + 条件路由 + 迭代控制 |
| `agents/pipeline.py` | `LangGraphAnalyzer` 高层 API + `format_investment_report()` |

## 情感得分公式（词典管线）

```
Sentiment = (Pos_effective - Neg_effective) / (Pos_effective + Neg_effective)
```

其中 `Pos_effective` / `Neg_effective` 是经过否定词修正后的有效计数。值为 -1 到 +1，正数表示积极，负数表示消极。

## Agent 管线节点

| 节点 | 角色 | 职责 |
|------|------|------|
| **Extractor** | 资深行业研究员 | 提取论点、论据、盈利预测、隐含 Alpha 因子 |
| **Critic** | 首席风险官 (CRO) | 质疑逻辑漏洞、检测乐观偏见、验证数据主张 |
| **Alpha Mapper** | 量化分析师 | 定性描述 → 定量参数映射（如"爆发式增长"→ EPS 85 分位） |
| **Final Advisor** | 首席投资官 (CIO) | 综合裁决 → 增持/中性/减持 + 预期差 + 压力测试 + 行动指令 |

### Agent 路由逻辑

- Critic 发现 **critical 级漏洞 > 2** → 强制重新提取（最多 3 轮）
- Alpha Mapper **平均置信度 < 0.4** → 返回 Critic 重新审视（最多 2 轮）
- 迭代计数器防止无限循环
- MemorySaver 提供会话内状态持久化

## 常见操作

### 词典管线

```python
from alfred.engine import SentimentEngine
engine = SentimentEngine(language="zh")
result = engine.analyze("研报文本...")
print(result.summary())
```

```bash
python main.py daily --dir ./reports/
python main.py export-dict  # 导出 JSON → 编辑 → 通过 custom_dict_path 加载
```

### Agent 管线

```bash
python main.py agent-analyze --file report.txt --model claude-sonnet-4-6
python main.py agent-daily --dir ./reports/ --model claude-sonnet-4-6
```

```python
from alfred.agents import LangGraphAnalyzer, format_investment_report

analyzer = LangGraphAnalyzer(model="claude-sonnet-4-6")
result = analyzer.analyze("研报文本...")
print(format_investment_report(result))  # Markdown 审阅报告

# 流式输出
for event in analyzer.stream("研报文本..."):
    print(event)
```

### 运行测试

```bash
python tests/test_engine.py
```

## 编码约定

- 所有中文文本使用 UTF-8 编码
- 词典匹配默认区分大小写
- 分词前自动过滤停用词
- Alpha 信号提取使用正则，置信度默认 0.5-0.7
- Agent 节点 Prompt 使用中文（研报为中文本）
- Agent 输出使用 Pydantic `with_structured_output()` 强类型约束

## 后续阶段（未实现）

1. Playwright 飞书文档自动抓取（`feeder.py` 中已预留 `from_feishu_url`）
2. Mem0 分析师画像长效记忆
3. 与 Hephaestus 因子库的实时共线性碰撞
4. 微信 Webhook 自动推送
5. RAG 工具集成 — Agent 实时搜索商品期货指数 / 历史因子库验证数据主张
