"""
rule_engine.models
==================

疾病配置文件 (profile.yaml) 对应的 pydantic 数据模型。
仅做声明 + 基本字段校验；语义校验（DAG 环、引用完整性）放在 engine.validate 里。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict


# ---------------------------------------------------------------------------
# 1. 阈值
# ---------------------------------------------------------------------------
class Threshold(BaseModel):
    model_config = ConfigDict(extra="allow")

    key: str
    group: str
    value: Any
    unit: str
    source: str
    evidence_level: str
    effective_date: str
    superseded: str | None = None


# ---------------------------------------------------------------------------
# 2. 事实卡
# ---------------------------------------------------------------------------
class FactCard(BaseModel):
    # [K59] extra='allow' 让 profile.yaml 里非协议字段（如 citation）不报错；
    # `short` 缺失时通过 model_validator 从 summary 自动派生。
    model_config = ConfigDict(extra="allow")

    key: str
    summary: str
    short: str = ""
    source_thresholds: list[str] = Field(default_factory=list)
    evidence_level: str

    @classmethod
    def __get_validators__(cls):  # pragma: no cover - pydantic v2 不再用
        yield from super().__get_validators__()

    def model_post_init(self, __context: Any) -> None:  # noqa: D401
        if not self.short and self.summary:
            # 取 summary 前 120 字（按字符，中文友好），去末尾空白
            self.short = self.summary[:120].rstrip()


# ---------------------------------------------------------------------------
# 3. 决策表
# ---------------------------------------------------------------------------
HitPolicy = Literal["FIRST", "UNIQUE", "COLLECT"]


class DecisionRule(BaseModel):
    # [K60 Phase C] 可选稳定 rule_id；缺省时 engine 自动派生 "{table_id}#{idx}"。
    # 建议语义化命名（如 egfr_tki.common_brain.first_line）以便 coverage 审计。
    id: str | None = None
    when: dict[str, Any]
    then: dict[str, Any]


class DecisionTable(BaseModel):
    id: str
    description: str
    inputs: list[str]
    outputs: list[str]
    hit_policy: HitPolicy = "FIRST"
    rules: list[DecisionRule]


# ---------------------------------------------------------------------------
# 4. CoT Block
# ---------------------------------------------------------------------------
class BlockTrigger(BaseModel):
    decision_table: str
    activate_when: dict[str, list[Any]] = Field(default_factory=dict)


class CotBlock(BaseModel):
    id: str
    stage: str
    section: str
    trigger: BlockTrigger
    priority: int = 100
    depends_on: list[str] = Field(default_factory=list)
    render_template: str = ""
    # ---- [K58 / A 阶段] BlockState + Jinja 渲染支持 ----
    # produces: 本 block 渲染后向下游暴露的键 → 类型提示
    #   运行时语义：从 decision.outputs 抽取这些 key，写入 state.block_outputs[block.id]
    # consumes: 本 block 渲染时需要读取的上游键（仅作显式声明 + 文档作用）
    #   运行时可见性由 depends_on 拓扑顺序保证：context = facts ∪ ∀dep block_outputs[dep]
    # 向后兼容：两者默认空 + render_template 不含 "{{" 时，行为与旧版本字节级一致。
    produces: dict[str, str] = Field(default_factory=dict)
    consumes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 5. 评估金标点
# ---------------------------------------------------------------------------
class GoldJudgmentPoint(BaseModel):
    id: str
    aligns_with: list[str]
    judge_prompt_ref: str
    grey_zone_handling: Literal["separate_metric", "merge_into_no", "merge_into_yes"] = "separate_metric"


# ---------------------------------------------------------------------------
# 顶层 Profile
# ---------------------------------------------------------------------------
class ProfileMeta(BaseModel):
    disease: str
    version: str
    maintainer: str
    effective_date: str


class DiseaseProfile(BaseModel):
    profile: ProfileMeta
    thresholds: list[Threshold]
    facts: list[FactCard]
    decision_tables: list[DecisionTable]
    cot_blocks: list[CotBlock]
    gold_judgment_points: list[GoldJudgmentPoint] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 运行时返回值
# ---------------------------------------------------------------------------
class DecisionResult(BaseModel):
    table_id: str
    matched_rules: list[int]
    outputs: dict[str, Any]
    cited_facts: list[FactCard] = Field(default_factory=list)
    # [K60 Phase C] decision trace 字段：
    # - matched_rule_ids: 与 matched_rules 一一对应的稳定 rule_id（rule.id 优先，否则 "{table_id}#{idx}"）
    # - inputs_snapshot: 调用 eval_decision_table 时实际使用的 inputs（用于审计 / coverage）
    matched_rule_ids: list[str] = Field(default_factory=list)
    inputs_snapshot: dict[str, Any] = Field(default_factory=dict)


class ResolvedBlock(BaseModel):
    block: CotBlock
    decision: DecisionResult
    # [K58 / A 阶段] Jinja 渲染后的文本；opt-in 未启用时保持 None，
    # 调用方仍可用 block.render_template 原文（字节级向后兼容）。
    rendered_text: str | None = None
