from __future__ import annotations

import re
from collections.abc import Iterable


_HARD_BOUNDARIES = "。；;！？!?\n\r"
_CONTRAST_BOUNDARIES = (
    "但",
    "但是",
    "然而",
    "不过",
    "but",
    "however",
)
_CN_NEGATION_MARKERS = (
    "无",
    "未见",
    "未提示",
    "未提供",
    "未发现",
    "未检出",
    "否认",
    "暂无",
    "不伴",
    "没有",
    "缺少",
    "缺乏",
    "不支持",
    "排除",
)
_CN_DIRECT_AFFIRM_RE = re.compile(r"(有|伴|出现|存在|可见|提示|发现|表现为)\s*$")
_EN_NEGATION_RE = re.compile(
    r"(?:\bno\b|\bwithout\b|\bdenies?\b|\bdenied\b|\bnegative\s+for\b|\babsence\s+of\b)",
    re.IGNORECASE,
)
_RIGHT_NONASSERTIVE_RE = re.compile(
    r"^\s*(?:阴性|正常|未见|未提示|低水平|维持低水平|未升高|未增加|不高|不明显|"
    r"稳定|改善|较前改善|negative\b|absent\b|normal\b|stable\b|improved\b|low(?:\s+level)?\b)",
    re.IGNORECASE,
)


def contains_affirmed_any(text: str | None, needles: Iterable[str], *, window: int = 18) -> bool:
    """Return true only when a keyword appears outside nearby negation/non-assertive context."""
    haystack = str(text or "")
    if not haystack:
        return False
    lowered = haystack.lower()
    for needle in needles:
        token = str(needle or "")
        if not token:
            continue
        token_lower = token.lower()
        start = 0
        while True:
            idx = lowered.find(token_lower, start)
            if idx < 0:
                break
            end = idx + len(token)
            if is_affirmed_match(haystack, idx, end, window=window):
                return True
            start = idx + max(len(token), 1)
    return False


def is_affirmed_match(text: str, start: int, end: int, *, window: int = 18) -> bool:
    prefix_start = _nearest_left_boundary(text, start)
    suffix_end = _nearest_right_boundary(text, end)
    prefix = text[prefix_start:start]
    left_near = prefix[-window:]
    right_near = text[end : min(suffix_end, end + window)]

    if _CN_DIRECT_AFFIRM_RE.search(left_near):
        return True
    if any(marker in prefix for marker in _CN_NEGATION_MARKERS):
        return False
    if _EN_NEGATION_RE.search(left_near):
        return False
    if _RIGHT_NONASSERTIVE_RE.search(right_near):
        return False
    return True


def _nearest_left_boundary(text: str, start: int) -> int:
    lowered = text.lower()
    boundary = 0
    for marker in _HARD_BOUNDARIES:
        pos = text.rfind(marker, 0, start)
        if pos >= 0:
            boundary = max(boundary, pos + len(marker))
    for marker in _CONTRAST_BOUNDARIES:
        pos = lowered.rfind(marker.lower(), 0, start)
        if pos >= 0:
            boundary = max(boundary, pos + len(marker))
    return boundary


def _nearest_right_boundary(text: str, end: int) -> int:
    lowered = text.lower()
    boundary = len(text)
    for marker in _HARD_BOUNDARIES:
        pos = text.find(marker, end)
        if pos >= 0:
            boundary = min(boundary, pos)
    for marker in _CONTRAST_BOUNDARIES:
        pos = lowered.find(marker.lower(), end)
        if pos >= 0:
            boundary = min(boundary, pos)
    return boundary
