"""
Alfred — 专业级量化文本情感分析引擎
========================================
双管线架构:
  1. 词典管线 — 基于词典的金融文本情感分析 (快速)
     - DTM 文档-词条矩阵构建
     - Loughran-McDonald 风格情感打分
     - 否定词/双重否定修正
     - TF-IDF Alpha 因子提取
     - Fog Index 可读性分析
  2. Agent 管线 — LangGraph 多智能体深度推理 (深度)
     - Extractor / Critic / AlphaMapper / FinalAdvisor
     - 逻辑链校验 / 偏见检测 / 因果推断
     - 结构化投资建议 + 预期差分析
"""

__version__ = "0.2.0"
__author__ = "Alfred Project"
