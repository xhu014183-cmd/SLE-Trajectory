from __future__ import annotations

import argparse
import sys
from pathlib import Path


TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".env",
    ".ini",
    ".json",
    ".md",
    ".prompt",
    ".ps1",
    ".py",
    ".txt",
    ".yaml",
    ".yml",
}

SKIP_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "data",
}

# ASCII source code on purpose. The runtime strings below are common artifacts
# of Chinese UTF-8 text decoded or piped through the wrong Windows encoding.
MOJIBAKE_PATTERNS = {
    "\ufffd": "replacement character",
    "\u951b?": "GBK/UTF-8 mojibake punctuation",
    "\u9205?": "GBK/UTF-8 mojibake arrow/marker",
    "\u20ac?": "GBK/UTF-8 mojibake quote/marker",
    "\u9425\u5445": "likely mojibake for Chinese medical text",
    "\u8927\u64b3": "likely mojibake for Chinese current-state text",
    "\u6d93\u5d84": "likely mojibake for Chinese negation text",
}


def iter_text_files(root: Path, include_build: bool) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if path.is_dir():
            continue
        parts = set(path.relative_to(root).parts)
        if not include_build and parts & SKIP_DIRS:
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            files.append(path)
    return sorted(files)


def line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def snippet(text: str, offset: int, width: int = 90) -> str:
    start = max(0, offset - width // 2)
    end = min(len(text), offset + width // 2)
    return text[start:end].replace("\n", "\\n").encode("unicode_escape").decode("ascii")


def check_file(path: Path) -> list[str]:
    issues: list[str] = []
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return [f"{path}: not valid UTF-8 ({exc})"]

    for pattern, label in MOJIBAKE_PATTERNS.items():
        offset = text.find(pattern)
        if offset >= 0:
            issues.append(
                f"{path}:{line_number(text, offset)}: {label}: {snippet(text, offset)}"
            )
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Check text files for UTF-8 and obvious mojibake.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--include-build", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    issues: list[str] = []
    for path in iter_text_files(root, args.include_build):
        issues.extend(check_file(path))

    if issues:
        print("Encoding check failed:")
        for issue in issues:
            print("  " + issue)
        return 1

    print("Encoding check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
