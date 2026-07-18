from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sle_e2e_demo import (  # noqa: E402
    build_decision_payload,
    build_framework_payload,
    build_llm_messages,
    build_model_payload,
    call_llm,
    check_final_report_safety,
    render_fallback_report,
    render_messages_markdown,
    sanitize_anchor_for_llm,
    sanitize_final_report,
)
from src.sle_host_adapter import build_case_from_host_facts  # noqa: E402
from vendor.sle_panel.src.llm_service.core.panels.sle import SlePanel  # noqa: E402


EXAMPLE_DIR = REPO_ROOT / "examples" / "e2e_cases"


def load_example_cases() -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for path in sorted(EXAMPLE_DIR.glob("*.json")):
        try:
            cases[path.stem] = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            continue
    return cases


def normalize_firewall_ctx(payload: dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload.get("firewall_ctx"), dict):
        return payload["firewall_ctx"]
    if "_raw_input" in payload:
        return payload
    return {
        "patient_id": payload.get("patient_id") or payload.get("patientId") or "streamlit_demo_case",
        "_raw_input": payload,
    }


def run_case(
    firewall_ctx: dict[str, Any],
    *,
    call_live_llm: bool,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
) -> dict[str, Any]:
    os.environ.setdefault("SLE_TRAJECTORY_MODEL_ENABLED", "true")
    os.environ.setdefault("SLE_RAG_ENABLED", "false")

    panel = SlePanel()
    facts = panel.extract_facts(firewall_ctx, "")
    extracted = facts.extracted
    trajectory = extracted.get("T_trajectory") or {}
    anchor = panel.render_anchor(facts)
    case = build_case_from_host_facts(extracted, firewall_ctx)
    model_payload = build_model_payload(case, firewall_ctx, trajectory)
    decision_payload = build_decision_payload(panel, extracted)
    framework_payload = build_framework_payload()
    anchor_for_llm = sanitize_anchor_for_llm(anchor, allow_guideline_drug_background=False)
    messages = build_llm_messages(anchor_for_llm, allow_guideline_drug_background=False)
    llm_payload = call_llm(
        messages,
        disabled=not call_live_llm,
        base_url=llm_base_url,
        model=llm_model,
        api_key=llm_api_key,
    )
    raw_report = llm_payload.get("content") or render_fallback_report(
        extracted,
        trajectory,
        decision_payload,
    )
    final_report = sanitize_final_report(raw_report)
    infection_status = (trajectory.get("infection_overlap") or {}).get("status")
    safety = check_final_report_safety(
        final_report,
        require_infection_unlikely_statement=infection_status == "unlikely",
    )
    return {
        "input_host_raw": firewall_ctx,
        "extracted_facts": extracted,
        "trajectory": trajectory,
        "adapter_case": case,
        "small_model_output": model_payload,
        "decision_table_output": decision_payload,
        "framework": framework_payload,
        "anchor": anchor,
        "anchor_for_llm": anchor_for_llm,
        "llm_prompt_markdown": render_messages_markdown(messages),
        "llm_call_status": {k: v for k, v in llm_payload.items() if k != "content"},
        "final_report": final_report,
        "safety_check": safety,
    }


def build_audit_bundle(result: dict[str, Any]) -> bytes:
    json_files = {
        "01_input_host_raw.json": result["input_host_raw"],
        "02_extracted_facts.json": result["extracted_facts"],
        "03_adapter_case.json": result["adapter_case"],
        "04_small_model_output.json": result["small_model_output"],
        "05_decision_table_output.json": result["decision_table_output"],
        "06_framework.json": result["framework"],
        "09_llm_call_status.json": result["llm_call_status"],
        "11_final_report_safety_check.json": result["safety_check"],
    }
    text_files = {
        "07_anchor.md": result["anchor"],
        "07_anchor_for_llm.md": result["anchor_for_llm"],
        "08_llm_prompt.md": result["llm_prompt_markdown"],
        "10_final_report.md": result["final_report"],
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in json_files.items():
            archive.writestr(name, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        for name, content in text_files.items():
            archive.writestr(name, str(content).rstrip() + "\n")
    return buffer.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="SLE Trajectory Reasoning Demo",
        layout="wide",
    )
    st.title("SLE Trajectory Reasoning Demo")
    st.caption(
        "Research prototype only. The app shows the auditable pipeline; it is not a clinical prediction product."
    )

    examples = load_example_cases()
    example_names = list(examples)
    with st.sidebar:
        st.header("Case Input")
        selected = st.selectbox("Example case", example_names, index=0 if example_names else None)
        call_live_llm = st.checkbox(
            "Call configured LLM",
            value=False,
            help="Uses the session-only fields below, then falls back to LLM environment variables.",
        )
        llm_base_url = None
        llm_model = None
        llm_api_key = None
        if call_live_llm:
            llm_base_url = st.text_input(
                "LLM base URL",
                value=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"),
            ).strip()
            llm_model = st.text_input(
                "LLM model",
                value=os.environ.get("LLM_MODEL_NAME", "local-model"),
            ).strip()
            llm_api_key = st.text_input(
                "LLM API key",
                value="",
                type="password",
                help="Kept in this Streamlit session and excluded from audit outputs.",
            ).strip() or None
        st.markdown("Run locally with:")
        st.code("streamlit run apps/streamlit_demo.py", language="powershell")

    default_payload = examples[selected] if selected else {"_raw_input": {}}
    raw_text = st.text_area(
        "Host-style JSON input",
        value=json.dumps(default_payload, ensure_ascii=False, indent=2),
        height=320,
    )

    run_clicked = st.button("Run Trajectory Pipeline", type="primary")
    if not run_clicked:
        st.info("Select an example or paste JSON, then run the pipeline.")
        return

    try:
        payload = json.loads(raw_text)
        firewall_ctx = normalize_firewall_ctx(payload)
    except Exception as exc:
        st.error(f"Invalid JSON input: {exc}")
        return

    try:
        result = run_case(
            firewall_ctx,
            call_live_llm=call_live_llm,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_api_key=llm_api_key,
        )
    except Exception as exc:
        st.exception(exc)
        return

    trajectory = result["trajectory"]
    model_payload = result["small_model_output"]
    risk = trajectory.get("risk_probabilities") or {}

    st.markdown(f"**Trajectory state:** `{trajectory.get('trajectory_state')}`")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Confidence", str(trajectory.get("confidence")))
    c2.metric("Renal Flare Risk", format_probability(risk.get("renal_flare")))
    c3.metric("Safety Check", "passed" if result["safety_check"].get("passed") else "review")
    c4.metric("LLM Status", str(result["llm_call_status"].get("status")))

    st.download_button(
        "Download audit bundle",
        data=build_audit_bundle(result),
        file_name="sle_trajectory_audit.zip",
        mime="application/zip",
    )

    tabs = st.tabs(
        [
            "Extracted Facts",
            "Trajectory",
            "ML Overlay",
            "Decision Table",
            "Prompt",
            "Final Report",
            "Safety Check",
            "Framework",
        ]
    )
    with tabs[0]:
        st.json(result["extracted_facts"])
    with tabs[1]:
        st.json(result["trajectory"])
    with tabs[2]:
        st.json(model_payload)
    with tabs[3]:
        st.json(result["decision_table_output"])
    with tabs[4]:
        st.markdown(result["llm_prompt_markdown"])
    with tabs[5]:
        st.markdown(result["final_report"])
    with tabs[6]:
        st.json(result["safety_check"])
    with tabs[7]:
        st.json(result["framework"])


def format_probability(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "n/a"


if __name__ == "__main__":
    main()
