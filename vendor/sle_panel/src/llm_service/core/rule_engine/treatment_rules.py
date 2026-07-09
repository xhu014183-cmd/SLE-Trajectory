"""NSCLC 治疗决策手写规则引擎 (NL2SL Phase 1 PoC).

设计目标
--------
- 与现有 ``rule_engine.engine.RuleEngine`` 解耦: 后者面向 profile 决策表
  (driver_gene_mode / stage_treatment_mode 等), 输出 mode 字段供下游分支;
  本模块面向"治疗类别 (treatment_class)"硬规则查表, 用于在 anchor 中以
  确定性方式呈现下一步推荐, 替代 RAG 召回出的笼统综述.

- 规则未命中时, 调用方应回退到 RAG/LLM 推理路径, 本引擎绝不做 LLM 兜底
  以保证可审计性 (audit trail).

支持的操作符
~~~~~~~~~~~~
- ``eq``         字段相等
- ``in``         字段值属于给定集合
- ``intersects`` 字段 (list) 与给定集合存在交集

匹配语义: 所有 conditions 必须满足 (AND). 多条规则按 priority 升序遍历,
首条命中即返回.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

__all__ = ["TreatmentRule", "TreatmentDecision", "TreatmentRuleEngine"]


@dataclass(frozen=True)
class TreatmentRule:
    """规则的内存表示."""

    rule_id: str
    priority: int
    title: str
    conditions: tuple[Mapping[str, Any], ...]
    actions: Mapping[str, Any]
    evidence: Mapping[str, Any]


@dataclass
class TreatmentDecision:
    """命中规则后产出的决策对象."""

    matched: bool
    rule_id: str = ""
    title: str = ""
    treatment_class: str = ""
    treatment_class_cn: str = ""
    next_step_summary: str = ""
    stop_current_tki_recommended: Any = None
    evidence_level: str = ""
    evidence_source: str = ""
    actions: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": self.matched,
            "rule_id": self.rule_id,
            "title": self.title,
            "treatment_class": self.treatment_class,
            "treatment_class_cn": self.treatment_class_cn,
            "next_step_summary": self.next_step_summary,
            "stop_current_tki_recommended": self.stop_current_tki_recommended,
            "evidence_level": self.evidence_level,
            "evidence_source": self.evidence_source,
            "actions": dict(self.actions),
        }


def _check(op: str, lhs: Any, rhs: Any) -> bool:
    if op == "eq":
        return lhs == rhs
    if op == "in":
        try:
            return lhs in rhs  # type: ignore[operator]
        except TypeError:
            return False
    if op == "intersects":
        if not isinstance(lhs, (list, tuple, set)):
            return False
        rhs_set = set(rhs) if isinstance(rhs, (list, tuple, set)) else {rhs}
        return bool(set(lhs) & rhs_set)
    raise ValueError(f"unsupported op: {op!r}")


class TreatmentRuleEngine:
    """加载 YAML 规则库, 对给定 facts 求解 :class:`TreatmentDecision`."""

    SCHEMA = "nsclc_treatment_rules_v1"

    def __init__(self, rules: Sequence[TreatmentRule], version: str = "") -> None:
        self._rules: list[TreatmentRule] = sorted(rules, key=lambda r: r.priority)
        self.version = version

    # ------------------------------------------------------------------ #
    # 构造
    # ------------------------------------------------------------------ #
    @classmethod
    def from_yaml(cls, path: str | Path) -> "TreatmentRuleEngine":
        with open(path, "r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp) or {}
        schema = data.get("schema")
        if schema != cls.SCHEMA:
            raise ValueError(
                f"schema mismatch: expected {cls.SCHEMA!r}, got {schema!r}"
            )
        rules: list[TreatmentRule] = []
        for raw in data.get("rules", []) or []:
            rules.append(
                TreatmentRule(
                    rule_id=str(raw["rule_id"]),
                    priority=int(raw.get("priority", 100)),
                    title=str(raw.get("title", "")),
                    conditions=tuple(raw.get("conditions") or ()),
                    actions=dict(raw.get("actions") or {}),
                    evidence=dict(raw.get("evidence") or {}),
                )
            )
        return cls(rules=rules, version=str(data.get("version", "")))

    # ------------------------------------------------------------------ #
    # 求解
    # ------------------------------------------------------------------ #
    @property
    def rules(self) -> tuple[TreatmentRule, ...]:
        return tuple(self._rules)

    def evaluate(self, facts: Mapping[str, Any]) -> TreatmentDecision:
        for rule in self._rules:
            if self._matches(rule, facts):
                actions = rule.actions
                evidence = rule.evidence
                return TreatmentDecision(
                    matched=True,
                    rule_id=rule.rule_id,
                    title=rule.title,
                    treatment_class=str(actions.get("treatment_class", "")),
                    treatment_class_cn=str(actions.get("treatment_class_cn", "")),
                    next_step_summary=str(actions.get("next_step_summary", "")),
                    stop_current_tki_recommended=actions.get(
                        "stop_current_tki_recommended"
                    ),
                    evidence_level=str(evidence.get("level", "")),
                    evidence_source=str(evidence.get("source", "")),
                    actions=actions,
                )
        return TreatmentDecision(matched=False)

    @staticmethod
    def _matches(rule: TreatmentRule, facts: Mapping[str, Any]) -> bool:
        for cond in rule.conditions:
            field_name = cond.get("field")
            op = cond.get("op", "eq")
            expected = cond.get("value")
            if field_name not in facts:
                return False
            if not _check(op, facts[field_name], expected):
                return False
        return True
