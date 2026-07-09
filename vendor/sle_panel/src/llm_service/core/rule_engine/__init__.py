"""rule_engine — host report disease profile 引擎（最小原型 v0.1 + profile tooling phase 1 自愈地基）"""
from .diagnostics import ErrorLevel, ErrorType, ValidationDiagnostic
from .engine import RuleEngine, RuleEngineError
from .models import (
    CotBlock,
    DecisionResult,
    DecisionTable,
    DiseaseProfile,
    FactCard,
    ResolvedBlock,
    Threshold,
)

__all__ = [
    "RuleEngine",
    "RuleEngineError",
    "CotBlock",
    "DecisionResult",
    "DecisionTable",
    "DiseaseProfile",
    "FactCard",
    "ResolvedBlock",
    "Threshold",
    "ValidationDiagnostic",
    "ErrorLevel",
    "ErrorType",
]
