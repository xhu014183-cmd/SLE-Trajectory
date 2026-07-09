"""profile tooling phase 2: DSL ↔ YAML 双向编译器。

DSL 语法（受 Python 表达式启发，但严格白名单）
================================================

只允许以下 AST 节点：
  - BoolOp(And/Or)        多条件组合
  - UnaryOp(Not)          否定
  - Compare(==/!=/>=/<=/>/</in/not in)  比较
  - Name                  字段名引用
  - Attribute             点路径（marker.afp_level）
  - Constant              字面值（数字/字符串/布尔/None）
  - List/Tuple            集合（用于 in 操作）

显式拒绝：Call、Subscript、Lambda、Starred、Comprehension、IfExp、
NamedExpr、Slice、JoinedStr、FormattedValue。

示例
====
DSL 表达式::

    stage == "postop" and afp_level == "normal"

编译为决策表 rule 的 when 字典::

    {"stage": "postop", "afp_level": "normal"}

更复杂的::

    stage == "postop" and afp_level in ["normal", "mild_elevated"]

编译为::

    {"stage": "postop", "afp_level": ["normal", "mild_elevated"]}

边界与限制
==========
v1 只支持"扁平 AND 链 + 列表 in"——这覆盖当前 HCC 和 ICC profile 100%
的决策表表达式。OR 通过多行 rule 表达（更易读且与 hit_policy=FIRST 一致）。
若 DSL 含 OR，编译器拒绝并提示"请拆成多行规则"。
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Iterable


# --------------------------------------------------------------------------
# 白名单
# --------------------------------------------------------------------------
ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module, ast.Expression, ast.Expr,
    ast.BoolOp, ast.UnaryOp, ast.Compare,
    ast.Name, ast.Attribute, ast.Constant,
    ast.List, ast.Tuple,
    # operators
    ast.And, ast.Or, ast.Not,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Load,
)

ALLOWED_COMPARE_OPS: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.In: "in",
    ast.NotIn: "not in",
}


class DSLCompileError(Exception):
    """DSL 编译错误。"""


# --------------------------------------------------------------------------
# 工具：AST 白名单检查
# --------------------------------------------------------------------------
def _check_node_whitelist(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            raise DSLCompileError(
                f"DSL 包含禁用节点: {type(node).__name__}。"
                f"允许的节点: {[c.__name__ for c in ALLOWED_AST_NODES]}"
            )


def _attribute_path(node: ast.Attribute) -> str:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        raise DSLCompileError(f"Attribute 链根必须是 Name，实际为 {type(cur).__name__}")
    parts.append(cur.id)
    return ".".join(reversed(parts))


def _name_or_attr(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _attribute_path(node)
    raise DSLCompileError(
        f"期望字段名或属性路径，实际为 {type(node).__name__}: {ast.dump(node)}"
    )


def _constant_value(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        out: list[Any] = []
        for elt in node.elts:
            if not isinstance(elt, ast.Constant):
                raise DSLCompileError(
                    f"集合元素必须是常量，实际为 {type(elt).__name__}"
                )
            out.append(elt.value)
        return out
    raise DSLCompileError(
        f"期望字面常量或列表，实际为 {type(node).__name__}: {ast.dump(node)}"
    )


# --------------------------------------------------------------------------
# 主编译入口：DSL 表达式 → when 字典
# --------------------------------------------------------------------------
def compile_when(dsl: str) -> dict[str, Any]:
    """把 DSL 表达式编译为决策表 rule 的 when 字典。"""
    src = dsl.strip()
    if not src:
        raise DSLCompileError("DSL 表达式为空")

    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise DSLCompileError(f"DSL 语法错误: {e.msg}（line {e.lineno}, col {e.offset}）") from e

    _check_node_whitelist(tree)
    body = tree.body

    conditions = _flatten_and(body)
    when: dict[str, Any] = {}
    for cond in conditions:
        field, value = _compile_atom(cond)
        if field in when:
            raise DSLCompileError(
                f"字段 '{field}' 在同一规则的 AND 链中出现多次；"
                f"如需多值匹配请用 in [a,b]"
            )
        when[field] = value
    return when


def _flatten_and(node: ast.AST) -> list[ast.AST]:
    """把扁平 AND 表达式拆成原子比较节点列表。"""
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.Or):
            raise DSLCompileError(
                "v1 DSL 不支持 'or'，请把每个分支拆成独立 rule（hit_policy=FIRST 会按顺序匹配）"
            )
        if isinstance(node.op, ast.And):
            out: list[ast.AST] = []
            for v in node.values:
                out.extend(_flatten_and(v))
            return out
    return [node]


def _compile_atom(node: ast.AST) -> tuple[str, Any]:
    """编译单个原子条件 → (field_name, when_value)。"""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        raise DSLCompileError("v1 DSL 不支持顶层 not；请改用 != 或 not in")

    if not isinstance(node, ast.Compare):
        raise DSLCompileError(
            f"期望比较表达式，实际为 {type(node).__name__}: {ast.dump(node)}"
        )

    if len(node.ops) != 1 or len(node.comparators) != 1:
        raise DSLCompileError(
            "不支持链式比较（如 a < b < c），请拆成两条 and 子句"
        )

    op = node.ops[0]
    if type(op) not in ALLOWED_COMPARE_OPS:
        raise DSLCompileError(f"比较运算符 {type(op).__name__} 不在白名单")

    field = _name_or_attr(node.left)
    rhs = _constant_value(node.comparators[0])

    op_str = ALLOWED_COMPARE_OPS[type(op)]

    if op_str == "==":
        return field, rhs
    if op_str == "in":
        if not isinstance(rhs, list):
            raise DSLCompileError(f"'in' 右侧必须是列表，实际为 {type(rhs).__name__}")
        return field, rhs
    if op_str in (">=", "<=", ">", "<", "!=", "not in"):
        # 用与号表达式（字符串）；与 engine.eval_decision_table 当前 "*"/"<7"/"7~400" 兼容
        # 这里只支持单边数值
        if op_str == ">=":
            return field, f">={rhs}"
        if op_str == "<=":
            return field, f"<={rhs}"
        if op_str == ">":
            return field, f">{rhs}"
        if op_str == "<":
            return field, f"<{rhs}"
        if op_str == "!=":
            return field, {"$ne": rhs}
        if op_str == "not in":
            if not isinstance(rhs, list):
                raise DSLCompileError("'not in' 右侧必须是列表")
            return field, {"$nin": rhs}

    raise DSLCompileError(f"未处理的运算符: {op_str}")  # pragma: no cover


# --------------------------------------------------------------------------
# 反向：when 字典 → DSL 字符串
# --------------------------------------------------------------------------
def decompile_when(when: dict[str, Any]) -> str:
    """把 when 字典反编译为 DSL 字符串供医生 review。"""
    if not when:
        return "True"
    parts: list[str] = []
    for field, val in when.items():
        parts.append(_render_atom(field, val))
    return " and ".join(parts)


def _render_atom(field: str, val: Any) -> str:
    if val == "*":
        return f'{field} == "*"'
    if isinstance(val, list):
        return f"{field} in {val!r}"
    if isinstance(val, dict):
        if "$ne" in val:
            return f"{field} != {val['$ne']!r}"
        if "$nin" in val:
            return f"{field} not in {val['$nin']!r}"
        raise DSLCompileError(f"未知 when 字典操作: {val}")
    if isinstance(val, str):
        # 检测形如 ">=400" / "<7" / "7~400" 的字符串模式
        for op in (">=", "<=", ">", "<"):
            if val.startswith(op):
                return f"{field} {op} {val[len(op):]}"
        if "~" in val:
            # 区间表示，反编译为 "value 在区间内" 注释（不破坏，保留原值）
            return f'{field} == {val!r}  # 区间，需手工拆分'
        return f"{field} == {val!r}"
    return f"{field} == {val!r}"


__all__ = ["compile_when", "decompile_when", "DSLCompileError"]
