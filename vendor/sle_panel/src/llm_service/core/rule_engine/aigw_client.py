"""OpenAI-compatible LLM client factory for offline rule-engine tooling.

This module is deliberately configuration-only: no endpoint, model, or API key
is hardcoded. Set the environment variables documented below before using the
offline helper roles.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from openai import OpenAI


LLM_GATEWAY_BASE_URL_ENV = "SLE_LLM_GATEWAY_BASE_URL"
LLM_GATEWAY_API_KEY_ENV = "SLE_LLM_GATEWAY_API_KEY"

ROLE = Literal["fact_miner", "schema_proposer", "self_healer", "judge"]


@dataclass(frozen=True)
class _ModelSpec:
    model_env: str
    default_model: str
    role_desc: str


_MODELS: dict[ROLE, _ModelSpec] = {
    "fact_miner": _ModelSpec(
        "SLE_LLM_FACT_MINER_MODEL",
        "local-fact-miner",
        "LLM-A: long-context guideline fact extraction",
    ),
    "schema_proposer": _ModelSpec(
        "SLE_LLM_SCHEMA_PROPOSER_MODEL",
        "local-schema-proposer",
        "LLM-B: label and schema proposal",
    ),
    "self_healer": _ModelSpec(
        "SLE_LLM_SELF_HEALER_MODEL",
        "local-self-healer",
        "LLM-C: YAML/profile repair assistant",
    ),
    "judge": _ModelSpec(
        "SLE_LLM_JUDGE_MODEL",
        "local-judge",
        "LLM-D: offline evaluation judge",
    ),
}


def get_client(role: ROLE, timeout: float = 120.0) -> tuple[OpenAI, str]:
    """Return an OpenAI-compatible client and model name for one helper role."""
    if role not in _MODELS:
        raise ValueError(f"Unknown role: {role}. Available roles: {list(_MODELS.keys())}")

    base_url = os.environ.get(LLM_GATEWAY_BASE_URL_ENV)
    api_key = os.environ.get(LLM_GATEWAY_API_KEY_ENV)
    if not base_url or not api_key:
        raise RuntimeError(
            "LLM gateway credentials are not configured. Set "
            f"{LLM_GATEWAY_BASE_URL_ENV} and {LLM_GATEWAY_API_KEY_ENV}."
        )

    spec = _MODELS[role]
    model = os.environ.get(spec.model_env) or spec.default_model
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
    return client, model


def describe(role: ROLE) -> str:
    if role not in _MODELS:
        raise ValueError(f"Unknown role: {role}. Available roles: {list(_MODELS.keys())}")
    return _MODELS[role].role_desc


__all__ = [
    "get_client",
    "describe",
    "ROLE",
    "LLM_GATEWAY_BASE_URL_ENV",
    "LLM_GATEWAY_API_KEY_ENV",
]
