"""Repair-free JSON extraction from LLM output and atomic UTF-8 file writes."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from cco.errors import LLMOutputError

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed.")


def _loads_strict(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_non_finite)


def _find_top_level_candidates(text: str) -> list[tuple[int, int]]:
    """Locate balanced top-level `{...}` or `[...]` spans without descending into truncated spans."""
    candidates: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch not in "{[":
            i += 1
            continue

        start = i
        stack: list[str] = [ch]
        in_string = False
        escape = False
        i += 1

        while i < n and stack:
            c = text[i]
            if in_string:
                if escape:
                    escape = False
                elif c == "\\":
                    escape = True
                elif c == '"':
                    in_string = False
            else:
                if c == '"':
                    in_string = True
                elif c in "{[":
                    stack.append(c)
                elif c == "}" and stack[-1] == "{":
                    stack.pop()
                elif c == "]" and stack[-1] == "[":
                    stack.pop()
                elif c in "}]":
                    # Mismatched closing delimiter aborts this candidate cleanly.
                    break
            i += 1

        if not stack:
            candidates.append((start, i))
        else:
            # Top-level structure was truncated or malformed before closing; do not descend inside it.
            break

    return candidates


def extract_json(raw_text: str, *, expected_type: type | None = None) -> Any:
    """Parse strict JSON from raw LLM output without heuristic repair.

    Strips surrounding markdown fences or stray prose and parses only complete,
    valid JSON values. Truncated or malformed JSON raises `LLMOutputError`.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMOutputError("LLM returned an empty response instead of JSON.")

    text = raw_text.strip()

    try:
        parsed = _loads_strict(text)
        if expected_type is None or isinstance(parsed, expected_type):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # Prefer explicit markdown fenced JSON blocks if present.
    for match in _FENCE_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        try:
            parsed = _loads_strict(inner)
            if expected_type is None or isinstance(parsed, expected_type):
                return parsed
        except (json.JSONDecodeError, ValueError):
            continue

    # Fall back to complete balanced top-level spans outside prose.
    parsed_candidates: list[Any] = []
    for start, end in _find_top_level_candidates(text):
        snippet = text[start:end]
        try:
            parsed_candidates.append(_loads_strict(snippet))
        except (json.JSONDecodeError, ValueError):
            continue

    if expected_type is not None:
        for item in parsed_candidates:
            if isinstance(item, expected_type):
                return item

    if parsed_candidates:
        return parsed_candidates[0]

    raise LLMOutputError("Could not parse valid JSON from LLM response.")


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a same-directory temp file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, data: Any) -> None:
    """Serialize JSON with UTF-8 encoding and write atomically."""
    serialized = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    atomic_write_text(path, serialized)
