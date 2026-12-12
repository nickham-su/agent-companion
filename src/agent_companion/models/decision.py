"""供应商无关的分类决策接口；调用方负责超时与动作策略。"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class DecisionResult:
    choice: str
    probabilities: Mapping[str, float]
    confidence: float
    server_ms: float | None = None  # 供应商报告的处理耗时，仅供诊断。


class DecisionModel(Protocol):
    async def classify(self, *, state: Mapping[str, str], instructions: str,
                       criteria: Mapping[str, str]) -> DecisionResult:
        """按给定标准选择一类，并返回各类别的概率与单独的置信度；须响应取消。"""
        ...
