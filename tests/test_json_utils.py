"""Tests for repair-free JSON extraction and atomic UTF-8 file persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from cco.errors import LLMOutputError
from cco.json_utils import atomic_write_json, atomic_write_text, extract_json


def test_extract_json_clean_object() -> None:
    result = extract_json('{"name": "Demo", "budget": 1000}', expected_type=dict)
    assert result == {"name": "Demo", "budget": 1000}


def test_extract_json_wrapped_in_markdown_and_prose(load_fixture) -> None:
    raw = load_fixture("invalid_wrapped_prose.txt")
    parsed = extract_json(raw, expected_type=dict)
    assert parsed["name"] == "Wrapped Prose Project"
    assert parsed["budget_inr_per_month"] == 40000


def test_extract_json_skips_prose_bracket_note_for_dict() -> None:
    raw = 'Note [1]: Here is the output:\n{"a": 1, "b": [2, 3]}\nDone.'
    parsed = extract_json(raw, expected_type=dict)
    assert parsed == {"a": 1, "b": [2, 3]}


def test_extract_json_rejects_truncated(load_fixture) -> None:
    raw = load_fixture("invalid_truncated.txt")
    with pytest.raises(LLMOutputError):
        extract_json(raw, expected_type=dict)


def test_extract_json_rejects_nested_truncated_without_descending() -> None:
    raw = 'Prefix {"items": [{"ok": 1}'
    with pytest.raises(LLMOutputError):
        extract_json(raw, expected_type=dict)


@pytest.mark.parametrize("bad_input", ["", "   \n  ", "No JSON here", '{"x": NaN}', '{"x": Infinity}'])
def test_extract_json_rejects_empty_prose_or_non_finite(bad_input: str) -> None:
    with pytest.raises(LLMOutputError):
        extract_json(bad_input)


def test_atomic_write_text_preserves_existing_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "profile.json"
    atomic_write_text(target, '{"original": true}\n')

    def _fail_replace(src: Path, dst: Path) -> None:
        raise OSError("Simulated disk failure")

    monkeypatch.setattr("cco.json_utils.os.replace", _fail_replace)

    with pytest.raises(OSError, match="Simulated disk failure"):
        atomic_write_json(target, {"updated": True})

    # Original file remains intact and no orphan temp files remain.
    assert target.read_text(encoding="utf-8") == '{"original": true}\n'
    assert list(tmp_path.glob("*.tmp")) == []
