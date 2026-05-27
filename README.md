# Alfred — LLM-Assisted Financial Text Analysis

面向金融研报的结构化文本分析工具。  
双管线设计：规则词典快速批量处理 + LangGraph Agent 深度推理。

---

## 项目概述

Alfred 是一个金融文本分析工作流工具，用于从券商研报、财经新闻等非结构化文本中提取结构化信息。

两条管线互补：
- **词典管线** — 无需 LLM，基于金融情感词典的快速批量分析
- **Agent 管线** — 基于 LangGraph 的多步推理，需要 LLM API

核心价值在于将 LLM 推理流程化为可复现的 pipeline，而非单次 prompt 调用。

---

## 架构

```
Input Document
    │
    ├── 词典管线 (fast path)
    │     ├── 情感词典匹配 + 否定修正
    │     ├── TF-IDF 关键词提取
    │     └── 可读性指标 (Fog Index)
    │
    └── Agent 管线 (deep path, 需要 LLM)
          ├── Extractor → 论点提取
          ├── Critic → 逻辑校验
          ├── AlphaMapper → 定性→定量
          └── FinalAdvisor → 结构化输出
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 词典管线 — 快速批量
python main.py analyze "一段研报文本"
python main.py analyze --file report.txt --format json

# Agent 管线 — 深度推理 (需要 LLM API key)
pip install langgraph langchain-core langchain-anthropic
python main.py agent-analyze --file report.txt

# 验证
python tests/test_engine.py
```

---

## 项目结构

```
Alfred/
├── alfred/
│   ├── engine.py         # 情感分析引擎（词典管线）
│   ├── dictionary.py     # 金融情感词典
│   ├── dtm.py            # 文档-词条矩阵
│   ├── negation.py       # 否定词/双重否定处理
│   ├── tfidf.py          # TF-IDF 关键词提取
│   ├── readability.py    # 可读性分析
│   ├── reporter.py       # 报告生成
│   ├── feeder.py         # 文档投喂
│   └── agents/           # LangGraph Agent 管线
│       ├── state.py      # Agent 状态定义
│       ├── nodes.py      # 四节点推理 (Extractor/Critic/AlphaMapper/FinalAdvisor)
│       ├── graph.py      # 条件路由 + 迭代控制
│       └── pipeline.py   # 高层 API
├── tests/
│   └── test_engine.py    # 集成测试
├── main.py               # CLI 入口
├── requirements.txt
└── README.md
```

---

## 词典管线输出示例

```json
{
  "sentiment": {
    "positive": 12,
    "negative": 3,
    "score": 0.60,
    "label": "偏积极"
  },
  "keywords": [
    {"term": "营收增长", "tfidf": 0.85, "category": "财务指标"},
    {"term": "目标价上调", "tfidf": 0.72, "category": "投资信号"}
  ],
  "readability": {
    "fog_index": 14.2,
    "term_density": 0.23,
    "assessment": "中等难度"
  }
}
```

---

## 技术栈

Python · LangGraph · LangChain · jieba · Pydantic  
Rule-based NLP · LLM-assisted reasoning · Structured extraction

---

## 关于本项目

Alfred 是一个实用型金融文本分析工具。项目的核心价值在于将 LLM 推理流程化为结构化 pipeline——包括状态管理、条件路由、迭代校验——而非零散的 prompt 调用。适用于需要批量处理研报、提取结构化信号的研究场景。
