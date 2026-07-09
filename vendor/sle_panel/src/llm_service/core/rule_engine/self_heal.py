"""profile tooling phase 3: LLM-C 自愈循环。

闭环：
  1. RuleEngine.validate() → list[ValidationDiagnostic]
  2. 若非空 → 构造 prompt 喂 LLM-C(GPT-5) → 期望返回 YAML patch
  3. 应用 patch（在内存 dict 上）→ 重新 validate
  4. 收敛或达到 fix_attempt_count 上限 escalate

patch 协议（强约束 LLM 输出 JSON）::

    {
      "summary": "...",
      "operations": [
        {"op": "add",     "path": "facts",          "value": {...}},     # 列表末尾追加
        {"op": "replace", "path": "facts[3].key",   "value": "NEW_KEY"}, # 单字段
        {"op": "remove",  "path": "facts[3]"}                            # 删整项
      ]
    }
"""
from __future__ import annotations

import json
import re
import copy
from dataclasses import dataclass, field
from typing import Any

from .aigw_client import get_client
from .diagnostics import ValidationDiagnostic
from .engine import RuleEngine
from .models import DiseaseProfile


SELF_HEAL_INSTRUCTIONS = """你是 profile tooling 临床决策配置引擎的自愈助手。

引擎刚才校验了一份 profile.yaml（疾病决策配置），返回了一批结构化错误诊断。
你的任务：分析这些诊断，输出严格 JSON 格式的 patch 操作，让下一轮 validate 通过。

【输出契约】
你必须只输出一个 JSON 对象，不带任何 markdown 围栏、不带任何解释文字。结构：
{
  "summary": "简述本轮修复策略",
  "operations": [
    {"op": "add",     "path": "<list_path>",       "value": <object>},
    {"op": "replace", "path": "<scalar_path>",     "value": <new_value>},
    {"op": "remove",  "path": "<item_path>"}
  ]
}

【path 语法】
- 顶层字段：facts / thresholds / decision_tables / cot_blocks / gold_judgment_points
- 列表索引：facts[3]
- 嵌套字段：decision_tables[0].rules[1].then.cited_facts

【修复原则】
1. 优先增补缺失对象（add），避免删除既有规则
2. 阈值/事实卡的 key 必须与诊断中给出的 missing_*_key 严格一致（包括大小写）
3. 不要修改与诊断无关的字段
4. 一次只解决根因，不做大重构

【字段最小契约】
- threshold: {key, group, value, unit, source, evidence_level, effective_date}
- fact: {key, summary, short, source_thresholds:[<keys>], evidence_level}
- decision_rule: {when:{...}, then:{...}}

【现有 profile 摘要】
%%PROFILE_SUMMARY%%

【本轮诊断（%%N_DIAG%% 条）】
%%DIAGNOSTICS%%
"""


@dataclass
class SelfHealResult:
    success: bool
    attempts: int
    final_diagnostics: list[ValidationDiagnostic]
    patches_applied: list[dict[str, Any]] = field(default_factory=list)
    history: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# JSON 提取（防 LLM 包 markdown 围栏）
# --------------------------------------------------------------------------
def _extract_json(text: str) -> dict[str, Any]:
    s = text.strip()
    # 去 markdown fence
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    # 找第一个 { 到最后一个 }
    a, b = s.find("{"), s.rfind("}")
    if a == -1 or b == -1 or b <= a:
        raise ValueError(f"无法定位 JSON 对象，原始输出前 300 字: {text[:300]}")
    return json.loads(s[a : b + 1])


# --------------------------------------------------------------------------
# Patch 应用器（在 dict 上）
# --------------------------------------------------------------------------
_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def _walk_path(root: Any, path: str) -> tuple[Any, str | int]:
    """返回 (parent_container, last_key_or_index)，便于 add/replace/remove。"""
    tokens: list[str | int] = []
    for m in _PATH_TOKEN.finditer(path):
        name, idx = m.group(1), m.group(2)
        tokens.append(name if name is not None else int(idx))
    if not tokens:
        raise ValueError(f"空 path: {path!r}")

    cur = root
    for tok in tokens[:-1]:
        cur = cur[tok]
    return cur, tokens[-1]


def apply_patch(profile_dict: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """返回新 dict，不修改原 dict。"""
    new_dict = copy.deepcopy(profile_dict)
    for op in patch.get("operations", []):
        action = op["op"]
        path = op["path"]
        parent, key = _walk_path(new_dict, path)

        if action == "add":
            # add 语义（兼容两种约定）：
            #   (a) path 指向列表本身（如 "facts"）→ append
            #   (b) path 指向列表元素位置（如 "facts[6]"）→ 在该位置 insert；
            #       若索引 ≥ 列表长度，则 append（容错 LLM 笔误）
            if isinstance(parent, list) and isinstance(key, int):
                if key >= len(parent):
                    parent.append(op["value"])
                else:
                    parent.insert(key, op["value"])
                continue
            if isinstance(parent, dict):
                target = parent.get(key)
                if isinstance(target, list):
                    target.append(op["value"])
                elif target is None:
                    parent[key] = op["value"]
                else:
                    raise ValueError(
                        f"add 操作期望 path 指向列表或空字段，实际 {type(target).__name__}: {path}"
                    )
                continue
            raise ValueError(f"add 操作无法处理的路径: {path}")
        elif action == "replace":
            parent[key] = op["value"]
        elif action == "remove":
            del parent[key]
        else:
            raise ValueError(f"未知 op: {action}")
    return new_dict


# --------------------------------------------------------------------------
# Profile 摘要（喂给 LLM 上下文）
# --------------------------------------------------------------------------
def _summarize_profile(profile_dict: dict[str, Any]) -> str:
    th_keys = [t["key"] for t in profile_dict.get("thresholds", [])]
    fact_keys = [f["key"] for f in profile_dict.get("facts", [])]
    table_ids = [t["id"] for t in profile_dict.get("decision_tables", [])]
    block_ids = [b["id"] for b in profile_dict.get("cot_blocks", [])]
    return (
        f"thresholds ({len(th_keys)}): {th_keys}\n"
        f"facts ({len(fact_keys)}): {fact_keys}\n"
        f"decision_tables ({len(table_ids)}): {table_ids}\n"
        f"cot_blocks ({len(block_ids)}): {block_ids}\n"
    )


def _format_diagnostics(diags: list[ValidationDiagnostic]) -> str:
    out = []
    for i, d in enumerate(diags, 1):
        out.append(
            f"[{i}] error_type={d.error_type}  level={d.error_level}  block_id={d.block_id}\n"
            f"    diagnosis: {d.engine_diagnosis}\n"
            f"    faulty_snippet: {json.dumps(d.faulty_snippet, ensure_ascii=False)}\n"
            f"    suggestion: {d.actionable_suggestion}\n"
            f"    related_blocks: {d.related_blocks}\n"
        )
    return "\n".join(out)


# --------------------------------------------------------------------------
# 主循环
# --------------------------------------------------------------------------
def run_self_heal(
    broken_profile_dict: dict[str, Any],
    *,
    max_attempts: int = 3,
    role: str = "self_healer",
    verbose: bool = True,
) -> tuple[dict[str, Any], SelfHealResult]:
    """运行自愈循环。返回 (修复后 profile dict, 结果)。"""
    cur_dict = copy.deepcopy(broken_profile_dict)
    history: list[str] = []
    patches: list[dict[str, Any]] = []

    client, model_name = get_client(role)  # type: ignore[arg-type]

    for attempt in range(1, max_attempts + 1):
        # 1. validate
        profile = DiseaseProfile.model_validate(cur_dict)
        eng = RuleEngine(profile=profile)
        diags = eng.validate()
        for d in diags:
            d.fix_attempt_count = attempt - 1

        if verbose:
            print(f"\n--- attempt {attempt}: {len(diags)} diagnostics ---")
            for d in diags:
                print(f"  [{d.error_type}] {d.block_id}: {d.engine_diagnosis[:80]}")

        if not diags:
            return cur_dict, SelfHealResult(
                success=True, attempts=attempt - 1,
                final_diagnostics=[], patches_applied=patches, history=history,
            )

        # 2. 构造 prompt
        prompt = (
            SELF_HEAL_INSTRUCTIONS
            .replace("%%PROFILE_SUMMARY%%", _summarize_profile(cur_dict))
            .replace("%%N_DIAG%%", str(len(diags)))
            .replace("%%DIAGNOSTICS%%", _format_diagnostics(diags))
        )

        # 3. 调 LLM
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=4000,
        )
        raw = (resp.choices[0].message.content or "").strip()
        history.append(f"[attempt {attempt}] LLM raw output:\n{raw}")

        # 4. 解析 + 应用
        try:
            patch = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as e:
            history.append(f"[attempt {attempt}] JSON 解析失败: {e}")
            if verbose:
                print(f"  ! JSON 解析失败: {e}")
            continue

        patches.append(patch)
        if verbose:
            print(f"  → patch.summary: {patch.get('summary', '')}")
            for op in patch.get("operations", []):
                print(f"    {op.get('op'):8s} {op.get('path')}")

        try:
            cur_dict = apply_patch(cur_dict, patch)
        except Exception as e:
            history.append(f"[attempt {attempt}] 应用 patch 失败: {e}")
            if verbose:
                print(f"  ! 应用失败: {e}")
            continue

    # 用尽次数仍未通过
    profile = DiseaseProfile.model_validate(cur_dict)
    final_diags = RuleEngine(profile=profile).validate()
    return cur_dict, SelfHealResult(
        success=not final_diags,
        attempts=max_attempts,
        final_diagnostics=final_diags,
        patches_applied=patches,
        history=history,
    )


__all__ = ["run_self_heal", "SelfHealResult", "apply_patch"]
