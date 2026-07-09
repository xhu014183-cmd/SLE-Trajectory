"""
rule_engine.diagnostics
=======================

LLM 友好的结构化校验诊断报告。
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


ErrorLevel = Literal["FATAL", "ERROR", "WARNING"]

ErrorType = Literal[
    "UndefinedThresholdReference",
    "UndefinedFactReference",
    "CitedFactsTypeError",
    "UndeclaredOutputColumn",
    "UndefinedDecisionTableReference",
    "UndefinedDependsOnBlock",
    "UndefinedGoldAlignment",
    "DagCycle",
    # [K60 P1] 治理 diagnostics 最小子集
    "MissingFallbackRule",
    "TemplateSlotOrphan",
    "UnreachableBlockActivation",
    "Unknown",
]


class ValidationDiagnostic(BaseModel):
    """单条结构化校验诊断。"""
    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    block_id: str | None = None
    error_level: ErrorLevel = "ERROR"
    error_type: ErrorType = "Unknown"
    faulty_snippet: dict[str, Any] = Field(default_factory=dict)
    engine_diagnosis: str = ""
    actionable_suggestion: str = ""
    fix_attempt_count: int = 0
    related_blocks: list[str] = Field(default_factory=list)

    def to_legacy_string(self) -> str:
        head = f"[{self.error_type}]"
        if self.block_id:
            head += f" {self.block_id}:"
        return f"{head} {self.engine_diagnosis}".strip()


__all__ = ["ErrorLevel", "ErrorType", "ValidationDiagnostic"]
