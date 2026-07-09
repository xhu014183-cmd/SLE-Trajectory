"""Panel 协议层基础类型。

设计目标（K57 / C 阶段）：
- 把 agent.py 里 per-panel 全家桶函数（_build_nsclc_hypothesis_from_profile 等）
  拆成可替换的 PanelProtocol 实现，dispatch 集中到 registry。
- PanelFacts 是 panel 内部状态的轻量容器；A 阶段会被 rule_engine.BlockState 取代或包装。
- 协议本身不约束实现细节（regex / firewall_ctx / LLM 抽取均可），只约束接口。

K59 多 panel 扩展：
- 增加 `PanelMatch` 数据类，支持 confidence-based routing 与多 panel 共存
  （转化场景：NSCLC ↔ SCLC；复合型：SCLC + NSCLC components）。
- `PanelProtocol.score()` 默认实现包装 `matches()` → 1.0/0.0，
  各 panel 可重写返回 0..1 置信度。
- 旧 `get_panel()` API 保持不变（取 primary）；新 `get_panels()` 返回排序后列表。

K68 HCC Panel 化：
- 新增可选 `PanelHooks`（仅类型提示）+ `invoke_panel_hook()` 安全调用助手，
  允许 panel 暴露 retrieval/post-process/coverage 钩子，缺失时走默认行为。
- 不动 `PanelProtocol`（runtime_checkable，加方法会破坏 SCLC/NSCLC 实例检查）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, TypeVar, runtime_checkable


PanelRole = Literal["primary", "secondary", "historical"]


@dataclass
class PanelMatch:
    """单个 panel 与当前 case 的匹配结果。

    panel    匹配上的 panel 实例
    score    置信度，0..1；1.0 表示强匹配（hint 明确）；0.0 表示完全不匹配
    role     在最终渲染中的角色：
             - primary    → 主线骨架来源
             - secondary  → 并存组分（如复合型 SCLC+NSCLC）
             - historical → 既往组织学（如 NSCLC 已转化为 SCLC，原 NSCLC 身份）
    reason   人类可读的匹配依据（debug/audit 用）
    """

    panel: "PanelProtocol"
    score: float
    role: PanelRole = "primary"
    reason: str = ""


@dataclass
class PanelFacts:
    """Panel 内部工作状态。

    raw            原始 firewall_ctx（panel 不必修改）
    extracted      panel.extract_facts 产出的结构化事实（数值/分类/分期等）
    skeleton       panel.emit_skeleton 产出的主线骨架文本段列表（按主线 1-N 顺序）
    cited_facts    rule_engine 渲染辅助章节时收集的事实卡列表（panel.render_anchor 拼接用）
    """

    raw: dict[str, Any] = field(default_factory=dict)
    extracted: dict[str, Any] = field(default_factory=dict)
    skeleton: list[str] = field(default_factory=list)
    cited_facts: list[Any] = field(default_factory=list)


@runtime_checkable
class PanelProtocol(Protocol):
    """每个癌种 panel 必须实现的协议。

    生命周期：matches → extract_facts → emit_skeleton → render_anchor
    agent.py 调用方只看协议，不关心具体 panel 内部如何抽取/分支。
    """

    panel_id: str

    def matches(
        self,
        primary_domain: str,
        all_domains: set[str],
        hints: dict | None = None,
    ) -> bool:
        """判断当前 case 是否归属本 panel。

        hints: 由 agent.py 在调用前预抽取的轻量信号（如 histology_main），用于
        让 panel 在不跑完整 extract_facts 的情况下决定路由归属。
        """
        ...

    def score(
        self,
        primary_domain: str,
        all_domains: set[str],
        hints: dict | None = None,
    ) -> float:
        """[K59] 返回 0..1 的匹配置信度。默认实现：matches() → 1.0 / 0.0。

        各 panel 可重写以表达"弱匹配"（例如 NSCLC 看到 NSE 升高但无 SCLC 病理证据
        时，给 SCLC 一个 0.3 secondary 分），用于 registry.get_panels 做多 panel 排序。
        """
        return 1.0 if self.matches(primary_domain, all_domains, hints) else 0.0

    def extract_facts(
        self, firewall_ctx: dict | None, report_part1: str
    ) -> PanelFacts:
        """从 firewall_ctx + report_part1 抽取结构化事实卡。"""
        ...

    def emit_skeleton(self, facts: PanelFacts) -> list[str]:
        """基于事实卡发射主线骨架文本段（按主线 1-N 顺序）。

        返回值会写回 facts.skeleton，并由 render_anchor 与辅助章节拼接。
        """
        ...

    def render_anchor(self, facts: PanelFacts) -> str:
        """拼成最终交给 LLM 的 hypothesis anchor 字符串。

        典型实现：头部状态摘要 + facts.skeleton + 4 条铁律 + 辅助章节 + cited_facts。
        """
        ...

# ============================================================================ #
# [K68] Panel 可选钩子 — HCC Panel 化新增
# ============================================================================ #

T = TypeVar("T")


class PanelHooks(Protocol):
    """可选钩子集合（HccPanel 实现，NsclcPanel/SclcPanel 不必）。

    类型提示用途，**非 runtime_checkable**——agent.py 通过 invoke_panel_hook()
    safe-call，缺失方法时走默认行为。

    钩子语义详见 docs/architecture/panel-hooks.md（如需查阅）。
    - retrieval_strategy:        返回自定义 RetrievalStrategy 实例（None=用默认）
    - customize_queries:         在 multi-query 生成后追加/修改 query
    - shape_documents:           对 retrieved docs 做 panel-specific 限长/过滤
    - run_postprocess_pipeline:  接管 step3 之后的多 Call 后处理（HCC 4-Call）
    - post_fact_check:           对草稿做 regex 级事实校验
    - enforce_handoff_contract:  step2b 输出契约校验（K54）
    - verify_coverage:           K53 覆盖率验证
    - should_skip_steps:         返回 True 时 agent.py 跳过对应 step（4.5/4.6）
    - should_run_mdt:            是否启用 MDT 装饰（替代 agent.py 顶层 if）
    """

    def retrieval_strategy(self) -> Any | None: ...
    def customize_queries(self, queries: list[str], firewall_ctx: dict | None) -> list[str]: ...
    def shape_documents(self, docs: list[Any]) -> list[Any]: ...
    def run_postprocess_pipeline(self, draft: str, ctx: dict) -> str: ...
    def post_fact_check(self, facts: PanelFacts, draft: str) -> list[str]: ...
    def enforce_handoff_contract(self, text: str) -> str: ...
    def verify_coverage(self, facts: PanelFacts, text: str) -> dict: ...
    def should_skip_steps(self, step_id: str) -> bool: ...
    def should_run_mdt(self, firewall_ctx: dict | None) -> bool: ...


def invoke_panel_hook(
    panel: Any,
    hook_name: str,
    default: T,
    *args: Any,
    **kwargs: Any,
) -> T:
    """安全调用 panel 上的可选钩子。

    若 panel 未实现该方法，或方法抛异常，返回 default。
    """
    fn: Callable[..., T] | None = getattr(panel, hook_name, None)
    if fn is None or not callable(fn):
        return default
    try:
        return fn(*args, **kwargs)
    except Exception:
        # 钩子失败不阻断主流程；交由日志层在调用点记录
        return default
