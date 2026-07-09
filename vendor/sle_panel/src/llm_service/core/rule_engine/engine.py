"""
rule_engine.engine
==================

最小可跑通的医学规则引擎（不依赖 LLM）。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .diagnostics import ValidationDiagnostic
from .models import (
    CotBlock,
    DecisionResult,
    DecisionTable,
    DiseaseProfile,
    FactCard,
    ResolvedBlock,
    Threshold,
)


class RuleEngineError(Exception):
    """RuleEngine 运行时错误。"""


# ---------------------------------------------------------------------------
# [K58 / A 阶段] BlockState：blocks 之间的状态传递容器
# ---------------------------------------------------------------------------
class BlockState:
    """
    承载 cot_blocks 之间的状态流动。

    - ``facts``         : 调用方注入的全局事实（如 panel.extract_facts() 的产物）。
    - ``block_outputs`` : 每个已渲染 block 的 produces 投影，按 block.id 索引。

    ``context_for(block)`` 返回 Jinja 渲染所需的命名空间：
        facts  ∪  ∀dep ∈ block.depends_on  block_outputs[dep]
    （后者覆盖前者；同 depends_on 内按 block.depends_on 顺序覆盖。）
    """

    def __init__(self, facts: dict[str, Any] | None = None):
        self.facts: dict[str, Any] = dict(facts or {})
        self.block_outputs: dict[str, dict[str, Any]] = {}

    def context_for(self, block: CotBlock) -> dict[str, Any]:
        ctx: dict[str, Any] = dict(self.facts)
        for dep in block.depends_on:
            out = self.block_outputs.get(dep)
            if out:
                ctx.update(out)
        return ctx

    def record(self, block: CotBlock, decision_outputs: dict[str, Any]) -> None:
        """按 block.produces 的 key 集合从 decision_outputs 抽取投影。"""
        if not block.produces:
            return
        projected = {k: decision_outputs.get(k) for k in block.produces.keys()}
        self.block_outputs[block.id] = projected


def _needs_jinja(block: CotBlock) -> bool:
    """opt-in 判定：仅在显式声明 consumes/produces 或模板含 "{{" 时启用 Jinja 渲染。"""
    if block.consumes or block.produces:
        return True
    return "{{" in (block.render_template or "")


def _render_jinja(template: str, ctx: dict[str, Any]) -> str:
    """懒加载 jinja2，失败抛出可读错误。使用 ChainableUndefined 容忍缺失变量。"""
    try:
        import jinja2  # noqa: WPS433  (lazy import 受控的副作用)
    except ImportError as exc:  # pragma: no cover - jinja2 通常作为 langchain 传递依赖存在
        raise RuleEngineError(
            "启用 Jinja 渲染（block.consumes/produces 非空或模板含 '{{'），"
            "但环境中未安装 jinja2，请 pip install jinja2"
        ) from exc
    env = jinja2.Environment(
        undefined=jinja2.ChainableUndefined,
        autoescape=False,
        keep_trailing_newline=True,
    )
    return env.from_string(template).render(**ctx)



_RANGE_PATTERN = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*~\s*(-?\d+(?:\.\d+)?)\s*$")
_CMP_PATTERN = re.compile(r"^\s*(>=|<=|>|<|==|!=)\s*(-?\d+(?:\.\d+)?)\s*$")


def _match_condition(condition: Any, value: Any) -> bool:
    """支持 "*" / 字面量 / 列表 / "20~400" / ">=400" 等。"""
    if condition == "*":
        return True
    if isinstance(condition, list):
        return value in condition
    if isinstance(condition, bool):
        return value == condition
    if isinstance(condition, (int, float)) and not isinstance(condition, bool):
        return value == condition
    if isinstance(condition, str):
        m = _RANGE_PATTERN.match(condition)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            try:
                v = float(value)
            except (TypeError, ValueError):
                return False
            return lo <= v < hi
        m = _CMP_PATTERN.match(condition)
        if m:
            op, rhs = m.group(1), float(m.group(2))
            try:
                v = float(value)
            except (TypeError, ValueError):
                return False
            return {
                ">=": v >= rhs, "<=": v <= rhs, ">": v > rhs,
                "<": v < rhs, "==": v == rhs, "!=": v != rhs,
            }[op]
        return condition == value
    return condition == value


class RuleEngine:
    def __init__(self, profile: DiseaseProfile):
        self.profile = profile
        self._facts_index: dict[str, FactCard] = {f.key: f for f in profile.facts}
        self._tables_index: dict[str, DecisionTable] = {t.id: t for t in profile.decision_tables}
        self._blocks_index: dict[str, CotBlock] = {b.id: b for b in profile.cot_blocks}
        self._thresholds_index: dict[str, Threshold] = {t.key: t for t in profile.thresholds}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RuleEngine":
        text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        profile = DiseaseProfile.model_validate(data)
        return cls(profile)

    def resolve_thresholds(self, group: str | None = None) -> dict[str, Threshold]:
        items = self._thresholds_index.values()
        if group is not None:
            items = (t for t in items if t.group == group)
        return {t.key: t for t in items if t.superseded is None}

    def eval_decision_table(self, table_id: str, inputs: dict[str, Any]) -> DecisionResult:
        if table_id not in self._tables_index:
            raise RuleEngineError(f"decision_table 不存在: {table_id}")

        table = self._tables_index[table_id]
        missing = [c for c in table.inputs if c not in inputs]
        if missing:
            raise RuleEngineError(f"决策表 {table_id} 缺少输入: {missing}")

        matched_idx: list[int] = []
        matched_rules = []
        for idx, rule in enumerate(table.rules):
            ok = all(_match_condition(rule.when.get(col, "*"), inputs.get(col)) for col in table.inputs)
            if ok:
                matched_idx.append(idx)
                matched_rules.append(rule)
                if table.hit_policy == "FIRST":
                    break

        if not matched_rules:
            raise RuleEngineError(
                f"决策表 {table_id} 未命中任何规则，inputs={inputs}（建议补一条 *-* 兜底）"
            )

        if table.hit_policy == "UNIQUE" and len(matched_rules) > 1:
            raise RuleEngineError(
                f"决策表 {table_id} hit_policy=UNIQUE，但命中 {len(matched_rules)} 条: {matched_idx}"
            )

        if table.hit_policy == "COLLECT":
            merged: dict[str, list[Any]] = {col: [] for col in table.outputs}
            for r in matched_rules:
                for col in table.outputs:
                    merged[col].append(r.then.get(col))
            outputs = merged
        else:
            outputs = dict(matched_rules[0].then)

        cited: list[FactCard] = []
        fact_keys = outputs.get("cited_facts") if isinstance(outputs.get("cited_facts"), list) else []
        if table.hit_policy == "COLLECT":
            flat: list[str] = []
            for sub in fact_keys or []:
                if isinstance(sub, list):
                    flat.extend(sub)
            fact_keys = list(dict.fromkeys(flat))

        for k in fact_keys or []:
            if k in self._facts_index:
                cited.append(self._facts_index[k])
            else:
                raise RuleEngineError(f"决策表 {table_id} 引用未定义的 fact: {k}")

        # [K60 Phase C] 派生稳定 matched_rule_ids，便于审计与 coverage 统计
        matched_rule_ids = [
            (table.rules[i].id or f"{table_id}#{i}") for i in matched_idx
        ]

        return DecisionResult(
            table_id=table_id,
            matched_rules=matched_idx,
            outputs=outputs,
            cited_facts=cited,
            matched_rule_ids=matched_rule_ids,
            inputs_snapshot=dict(inputs),
        )

    # ---------------------------------------------------------------- #
    # [K60 / Phase 0] eval_all_for_stage：一次性把某 stage 用到的所有       #
    # decision_table 都跑出来，返回 dict[table_id] -> DecisionResult。       #
    # 用于 panel 在 resolve_dag 之前预先获得所有决策结果，从而注入到 Jinja  #
    # 上下文，使任意 block 模板可引用任意决策表 outputs（含 cross-table）。 #
    # ---------------------------------------------------------------- #
    def eval_all_for_stage(
        self,
        stage: str,
        decision_inputs: dict[str, dict[str, Any]],
    ) -> dict[str, DecisionResult]:
        """评估指定 stage 内所有 cot_blocks 引用的决策表。

        - 遍历 `profile.cot_blocks`，收集 `stage` 匹配的 block 引用的所有 `trigger.decision_table`。
        - 对每个 table_id：若 `decision_inputs` 中提供了输入，则调用 `eval_decision_table`；
          否则跳过（保持向后兼容；上游可只传入想要 evaluate 的表）。
        - 返回 `{table_id: DecisionResult}`；调用方可把所有 outputs 合并后作为 Jinja facts 传给 `resolve_dag`。
        """
        wanted: dict[str, None] = {}
        for b in self.profile.cot_blocks:
            if b.stage != stage:
                continue
            wanted.setdefault(b.trigger.decision_table, None)
        results: dict[str, DecisionResult] = {}
        for table_id in wanted:
            if table_id not in decision_inputs:
                continue
            results[table_id] = self.eval_decision_table(table_id, decision_inputs[table_id])
        return results

    def resolve_dag(
        self,
        stage: str,
        decision_inputs: dict[str, dict[str, Any]],
        *,
        facts: dict[str, Any] | None = None,
        precomputed_results: dict[str, DecisionResult] | None = None,
    ) -> list[ResolvedBlock]:
        """
        解析指定 stage 的 cot_blocks 并按拓扑顺序返回。

        [K58 / A 阶段] 新增 ``facts`` 关键字参数 + opt-in Jinja 渲染：
            - 若 block.consumes/produces 任一非空或 render_template 含 "{{"，
              则用 Jinja 渲染 ``block.render_template``，结果写入 ``ResolvedBlock.rendered_text``，
              并按 block.produces 把 decision.outputs 投影到下游可见的 block_outputs。
            - 否则保持旧行为字节级一致（``rendered_text`` 为 None，调用方用 block.render_template 原文）。

        [K60 / Phase 0] 新增 ``precomputed_results`` 关键字参数：
            - 若调用方已通过 ``eval_all_for_stage`` 预计算所有决策表结果，可在此传入复用，
              避免对同一表重复 eval；同时把所有 decision.outputs 合并后注入到 Jinja facts，
              使任意 block 模板可直接引用 cross-table outputs（如 PD-L1 决策表的 ``{{ regimen }}``
              在 followup 模板中也可见）。
            - 命名约定：跨表 outputs 直接以 key 注入；如多个表产生同名 key，后注入的覆盖前面的，
              顺序为 self.profile.cot_blocks 中 trigger.decision_table 的出现顺序。
              （CI/治理层应通过 validate() 检测命名冲突。）
        """
        stage_blocks = [b for b in self.profile.cot_blocks if b.stage == stage]
        # 预计算或惰性 eval；保留 results 以便注入 cross-table outputs
        results: dict[str, DecisionResult] = dict(precomputed_results or {})

        activated: dict[str, ResolvedBlock] = {}
        for blk in stage_blocks:
            t_id = blk.trigger.decision_table
            if t_id not in decision_inputs and t_id not in results:
                continue
            decision = results.get(t_id)
            if decision is None:
                decision = self.eval_decision_table(t_id, decision_inputs[t_id])
                results[t_id] = decision
            if self._activation_match(blk, decision):
                activated[blk.id] = ResolvedBlock(block=blk, decision=decision)
        ordered = self._topo_sort(activated)

        # [K60 / Phase 0] 合并所有已 eval 的决策表 outputs 作为 facts 基底；
        # 任意 block 模板（含未 depends_on 的）都能引用任意决策表的输出字段。
        merged_facts: dict[str, Any] = {}
        for tid, dr in results.items():
            for k, v in dr.outputs.items():
                if k == "cited_facts":
                    continue
                merged_facts[k] = v
        if facts:
            merged_facts.update(facts)  # 调用方显式 facts 优先级最高

        # opt-in Jinja 渲染阶段：只对显式声明使用 BlockState 的 block 生效
        state = BlockState(facts=merged_facts)
        for rb in ordered:
            if not _needs_jinja(rb.block):
                continue
            ctx = state.context_for(rb.block)
            # 把当前 block 的 decision.outputs 也并入上下文（便于模板里直接引用本 block 决策结果）
            ctx.update(rb.decision.outputs)
            rb.rendered_text = _render_jinja(rb.block.render_template, ctx)
            state.record(rb.block, rb.decision.outputs)

        return ordered

    @staticmethod
    def _activation_match(blk: CotBlock, decision: DecisionResult) -> bool:
        if not blk.trigger.activate_when:
            return True
        for col, allowed in blk.trigger.activate_when.items():
            if decision.outputs.get(col) not in allowed:
                return False
        return True

    # ---------------------------------------------------------------- #
    # [K60 / Phase C] build_trace_from_blocks                          #
    # 把 resolve_dag 返回的 blocks 序列化为可写入 JSON 的 trace 列表。  #
    # 每条 trace 记录 = 一个被激活的 block + 触发它的决策表与命中规则。 #
    # 用于 ATDD coverage 断言、审计、可视化。                          #
    # ---------------------------------------------------------------- #
    @staticmethod
    def build_trace_from_blocks(blocks: list[ResolvedBlock]) -> list[dict[str, Any]]:
        trace: list[dict[str, Any]] = []
        for rb in blocks:
            d = rb.decision
            trace.append({
                "block_id": rb.block.id,
                "stage": rb.block.stage,
                "section": rb.block.section,
                "priority": rb.block.priority,
                "table_id": d.table_id,
                "matched_rule_ids": list(d.matched_rule_ids),
                "matched_rule_indices": list(d.matched_rules),
                "inputs": dict(d.inputs_snapshot),
                "outputs": {k: v for k, v in d.outputs.items() if k != "cited_facts"},
                "cited_fact_keys": [f.key for f in d.cited_facts],
            })
        return trace

    def _topo_sort(self, activated: dict[str, ResolvedBlock]) -> list[ResolvedBlock]:
        in_deg = {bid: 0 for bid in activated}
        edges: dict[str, list[str]] = {bid: [] for bid in activated}
        for bid, rb in activated.items():
            for dep in rb.block.depends_on:
                if dep in activated:
                    edges[dep].append(bid)
                    in_deg[bid] += 1

        result: list[ResolvedBlock] = []
        frontier = sorted([bid for bid, d in in_deg.items() if d == 0],
                          key=lambda b: activated[b].block.priority)
        while frontier:
            bid = frontier.pop(0)
            result.append(activated[bid])
            for nxt in edges[bid]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    insert_pri = activated[nxt].block.priority
                    pos = 0
                    while pos < len(frontier) and activated[frontier[pos]].block.priority <= insert_pri:
                        pos += 1
                    frontier.insert(pos, nxt)

        if len(result) != len(activated):
            cycle = set(activated) - {r.block.id for r in result}
            raise RuleEngineError(f"DAG 存在环或 depends_on 不可达: {cycle}")
        return result

    # ---- 结构化静态校验（profile tooling phase 1） ----
    def validate(self) -> list[ValidationDiagnostic]:
        diags: list[ValidationDiagnostic] = []

        fact_consumers: dict[str, list[str]] = {}
        for t in self.profile.decision_tables:
            for ridx, rule in enumerate(t.rules):
                cf = rule.then.get("cited_facts")
                if isinstance(cf, list):
                    for k in cf:
                        fact_consumers.setdefault(k, []).append(f"{t.id}#rule[{ridx}]")

        table_consumers: dict[str, list[str]] = {}
        for b in self.profile.cot_blocks:
            table_consumers.setdefault(b.trigger.decision_table, []).append(b.id)

        valid_threshold_keys = sorted(self._thresholds_index.keys())
        for f in self.profile.facts:
            for k in f.source_thresholds:
                if k not in self._thresholds_index:
                    diags.append(ValidationDiagnostic(
                        block_id=f.key,
                        error_level="ERROR",
                        error_type="UndefinedThresholdReference",
                        faulty_snippet={
                            "fact_key": f.key,
                            "missing_threshold_key": k,
                            "source_thresholds": list(f.source_thresholds),
                        },
                        engine_diagnosis=(
                            f"fact '{f.key}' 引用了未定义的 threshold '{k}'。"
                            f"已注册 threshold 共 {len(valid_threshold_keys)} 个。"
                        ),
                        actionable_suggestion=(
                            f"请检查拼写或将 '{k}' 添加到 profile.thresholds。"
                            f"已注册 key 列表（前 20 个）: {valid_threshold_keys[:20]}"
                        ),
                        related_blocks=fact_consumers.get(f.key, []),
                    ))

        valid_fact_keys = sorted(self._facts_index.keys())
        for t in self.profile.decision_tables:
            declared = set(t.outputs)
            for ridx, rule in enumerate(t.rules):
                cf = rule.then.get("cited_facts", [])
                if "cited_facts" in rule.then and not isinstance(cf, list):
                    diags.append(ValidationDiagnostic(
                        block_id=t.id,
                        error_level="ERROR",
                        error_type="CitedFactsTypeError",
                        faulty_snippet={
                            "table_id": t.id,
                            "rule_index": ridx,
                            "cited_facts_value": cf,
                            "cited_facts_type": type(cf).__name__,
                        },
                        engine_diagnosis=(
                            f"决策表 '{t.id}' rule[{ridx}] 的 cited_facts 应为 list[str]，"
                            f"实际为 {type(cf).__name__}: {cf!r}"
                        ),
                        actionable_suggestion=(
                            "将 cited_facts 改为列表形式，如 cited_facts: [FACT_KEY_1, FACT_KEY_2]。"
                            "即使只引用一个 fact 也必须用列表。"
                        ),
                        related_blocks=table_consumers.get(t.id, []),
                    ))
                    cf = []

                if isinstance(cf, list):
                    for k in cf:
                        if k not in self._facts_index:
                            diags.append(ValidationDiagnostic(
                                block_id=t.id,
                                error_level="ERROR",
                                error_type="UndefinedFactReference",
                                faulty_snippet={
                                    "table_id": t.id,
                                    "rule_index": ridx,
                                    "missing_fact_key": k,
                                    "all_cited": list(cf),
                                },
                                engine_diagnosis=(
                                    f"决策表 '{t.id}' rule[{ridx}] 引用未定义的 fact '{k}'。"
                                    f"已注册 fact 共 {len(valid_fact_keys)} 个。"
                                ),
                                actionable_suggestion=(
                                    f"请检查拼写或将 '{k}' 添加到 profile.facts。"
                                    f"已注册 fact key 列表（前 20 个）: {valid_fact_keys[:20]}"
                                ),
                                related_blocks=table_consumers.get(t.id, []),
                            ))

                undeclared = set(rule.then) - declared
                if undeclared:
                    diags.append(ValidationDiagnostic(
                        block_id=t.id,
                        error_level="ERROR",
                        error_type="UndeclaredOutputColumn",
                        faulty_snippet={
                            "table_id": t.id,
                            "rule_index": ridx,
                            "undeclared_columns": sorted(undeclared),
                            "declared_outputs": list(t.outputs),
                            "rule_then_keys": list(rule.then),
                        },
                        engine_diagnosis=(
                            f"决策表 '{t.id}' rule[{ridx}] 的 then 输出了未在 outputs 声明的列: "
                            f"{sorted(undeclared)}。声明的输出列: {list(t.outputs)}"
                        ),
                        actionable_suggestion=(
                            f"二选一：(a) 把这些列加到 decision_tables[id={t.id}].outputs；"
                            f"或 (b) 从 rule.then 中删除这些列。优先选 (a)。"
                        ),
                        related_blocks=table_consumers.get(t.id, []),
                    ))

        valid_table_ids = sorted(self._tables_index.keys())
        valid_block_ids = sorted(self._blocks_index.keys())
        for b in self.profile.cot_blocks:
            if b.trigger.decision_table not in self._tables_index:
                related = [
                    other.id for other in self.profile.cot_blocks
                    if other.id != b.id and other.stage == b.stage
                ]
                diags.append(ValidationDiagnostic(
                    block_id=b.id,
                    error_level="ERROR",
                    error_type="UndefinedDecisionTableReference",
                    faulty_snippet={
                        "block_id": b.id,
                        "stage": b.stage,
                        "missing_table": b.trigger.decision_table,
                    },
                    engine_diagnosis=(
                        f"cot_block '{b.id}' (stage={b.stage}) 的 trigger.decision_table "
                        f"指向未定义的决策表 '{b.trigger.decision_table}'。"
                    ),
                    actionable_suggestion=(
                        f"请检查拼写或新增决策表。已注册 decision_table id: {valid_table_ids}"
                    ),
                    related_blocks=related,
                ))
            for dep in b.depends_on:
                if dep not in self._blocks_index:
                    diags.append(ValidationDiagnostic(
                        block_id=b.id,
                        error_level="ERROR",
                        error_type="UndefinedDependsOnBlock",
                        faulty_snippet={
                            "block_id": b.id,
                            "missing_dependency": dep,
                            "all_depends_on": list(b.depends_on),
                        },
                        engine_diagnosis=(
                            f"cot_block '{b.id}' depends_on 引用未定义的 block '{dep}'。"
                        ),
                        actionable_suggestion=(
                            f"请检查拼写或新增该 block。已注册 cot_block id（前 20 个）: "
                            f"{valid_block_ids[:20]}"
                        ),
                        related_blocks=[],
                    ))

        for g in self.profile.gold_judgment_points:
            for bid in g.aligns_with:
                if bid not in self._blocks_index:
                    diags.append(ValidationDiagnostic(
                        block_id=g.id,
                        error_level="ERROR",
                        error_type="UndefinedGoldAlignment",
                        faulty_snippet={
                            "gold_id": g.id,
                            "missing_block": bid,
                            "aligns_with": list(g.aligns_with),
                        },
                        engine_diagnosis=(
                            f"gold_judgment_point '{g.id}' aligns_with 引用未定义 cot_block '{bid}'。"
                        ),
                        actionable_suggestion=(
                            f"请检查拼写或新增该 block。已注册 cot_block id（前 20 个）: "
                            f"{valid_block_ids[:20]}"
                        ),
                        related_blocks=[bid] if bid else [],
                    ))

        for stage in {b.stage for b in self.profile.cot_blocks}:
            try:
                self._topo_sort({
                    b.id: ResolvedBlock(
                        block=b,
                        decision=DecisionResult(table_id=b.trigger.decision_table, matched_rules=[], outputs={}),
                    )
                    for b in self.profile.cot_blocks if b.stage == stage
                })
            except RuleEngineError as e:
                stage_block_ids = [b.id for b in self.profile.cot_blocks if b.stage == stage]
                diags.append(ValidationDiagnostic(
                    block_id=None,
                    error_level="FATAL",
                    error_type="DagCycle",
                    faulty_snippet={
                        "stage": stage,
                        "stage_block_ids": stage_block_ids,
                        "raw_error": str(e),
                    },
                    engine_diagnosis=(
                        f"stage='{stage}' 的 cot_blocks 形成依赖环。原始报错: {e}"
                    ),
                    actionable_suggestion=(
                        "请审查该 stage 下所有 block 的 depends_on 链路，"
                        "找出循环依赖并打破其中一条边。"
                    ),
                    related_blocks=stage_block_ids,
                ))

        # ---------------------------------------------------------------- #
        # [K60 P1] 治理 diagnostics 最小子集（3 条高 ROI 检查）             #
        # 1) MissingFallbackRule       每张 DT 最后一条规则 when 必须为 {} #
        # 2) TemplateSlotOrphan        Jinja 模板引用了未声明的槽位        #
        # 3) UnreachableBlockActivation 激活条件引用的值无任何规则可产生   #
        # ---------------------------------------------------------------- #

        # 1) MissingFallbackRule —— 强制最后一条 rule.when 为 catch-all
        # 视作 catch-all：when=={}（显式空）或 when 中所有条件都是 "*" 通配符。
        for t in self.profile.decision_tables:
            if not t.rules:
                continue
            last = t.rules[-1]
            is_catch_all = (not last.when) or all(v == "*" for v in last.when.values())
            if not is_catch_all:
                diags.append(ValidationDiagnostic(
                    block_id=t.id,
                    error_level="ERROR",
                    error_type="MissingFallbackRule",
                    faulty_snippet={
                        "table_id": t.id,
                        "last_rule_when": last.when,
                        "last_rule_id": last.id,
                        "rule_count": len(t.rules),
                    },
                    engine_diagnosis=(
                        f"决策表 '{t.id}' 的最后一条规则 when={last.when!r} 非 catch-all，"
                        f"未提供兜底（既不是 {{}} 也不是全 '*'），可能导致输入未命中任何规则时静默失败。"
                    ),
                    actionable_suggestion=(
                        "在 rules 末尾追加一条 catch-all 兜底规则："
                        "when: {} 或所有条件值置为 '*'，"
                        "并给出 id（如 '<table>.fallback'）与安全默认 outputs。"
                    ),
                    related_blocks=table_consumers.get(t.id, []),
                ))

        # 2) TemplateSlotOrphan —— Jinja 模板槽位必须在 consumes 或本表 outputs 中声明
        try:
            import jinja2  # type: ignore
            from jinja2 import meta as jinja_meta  # type: ignore
        except ImportError:
            jinja2 = None  # type: ignore
            jinja_meta = None  # type: ignore

        if jinja2 is not None and jinja_meta is not None:
            jenv = jinja2.Environment(undefined=jinja2.ChainableUndefined)
            for b in self.profile.cot_blocks:
                tpl = b.render_template or ""
                if "{{" not in tpl and "{%" not in tpl:
                    continue
                try:
                    parsed = jenv.parse(tpl)
                    referenced = jinja_meta.find_undeclared_variables(parsed)
                except Exception:
                    continue
                own_table = self._tables_index.get(b.trigger.decision_table)
                own_outputs = set(own_table.outputs) if own_table else set()
                declared = set(b.consumes) | own_outputs
                orphans = sorted(referenced - declared)
                if orphans:
                    diags.append(ValidationDiagnostic(
                        block_id=b.id,
                        error_level="ERROR",
                        error_type="TemplateSlotOrphan",
                        faulty_snippet={
                            "block_id": b.id,
                            "orphan_slots": orphans,
                            "consumes": list(b.consumes),
                            "own_table": b.trigger.decision_table,
                            "own_outputs": sorted(own_outputs),
                        },
                        engine_diagnosis=(
                            f"cot_block '{b.id}' 的 render_template 引用了未声明槽位: {orphans}。"
                            f"既不在 block.consumes，也不在所引决策表 '{b.trigger.decision_table}' 的 outputs 中。"
                        ),
                        actionable_suggestion=(
                            "二选一：(a) 把这些槽位加入 block.consumes（来自上游 depends_on block 的 produces）；"
                            "或 (b) 加到本决策表 outputs 并由 rule.then 产生。"
                        ),
                        related_blocks=list(b.depends_on),
                    ))

        # 3) UnreachableBlockActivation —— activate_when 引用值无任何 rule.then 可产生
        for b in self.profile.cot_blocks:
            if not b.trigger.activate_when:
                continue
            own_table = self._tables_index.get(b.trigger.decision_table)
            if own_table is None:
                continue  # 已被 UndefinedDecisionTableReference 覆盖
            for col, allowed in b.trigger.activate_when.items():
                allowed_set = set(allowed) if isinstance(allowed, list) else {allowed}
                producible = {r.then.get(col) for r in own_table.rules if col in r.then}
                if not (allowed_set & producible):
                    diags.append(ValidationDiagnostic(
                        block_id=b.id,
                        error_level="ERROR",
                        error_type="UnreachableBlockActivation",
                        faulty_snippet={
                            "block_id": b.id,
                            "table_id": own_table.id,
                            "activate_column": col,
                            "allowed_values": sorted(map(str, allowed_set)),
                            "producible_values": sorted(map(str, [v for v in producible if v is not None])),
                        },
                        engine_diagnosis=(
                            f"cot_block '{b.id}' activate_when[{col}]={sorted(map(str, allowed_set))} "
                            f"永不可被决策表 '{own_table.id}' 满足；该表能产生的 {col} 取值集合为 "
                            f"{sorted(map(str, [v for v in producible if v is not None]))}。"
                        ),
                        actionable_suggestion=(
                            "请检查拼写或调整 activate_when 的取值；"
                            "若期望未来扩展，添加对应的 rule.then 输出。"
                        ),
                        related_blocks=table_consumers.get(own_table.id, []),
                    ))

        return diags

    def validate_legacy(self) -> list[str]:
        """旧接口：返回 list[str]。"""
        return [d.to_legacy_string() for d in self.validate()]
