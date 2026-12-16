"""Fail-closed validation tests for precision and BAOAB accumulator mode (#4072)."""

from __future__ import annotations

import pytest

from prolix.physics.settle import (
    _resolve_baoab_accumulator_mode,
    validate_precision_accumulator_mode,
)


@pytest.mark.parametrize(
    ("precision", "accumulator_mode"),
    [
        ("single", "fltflt"),
        ("single", "float_float"),
        ("single", "ds"),
        ("single", "double_single"),
        ("single", "f64"),
        ("single", "float64"),
        ("single", "double"),
        ("double", "f32"),
        ("double", "float32"),
        ("double", "single"),
        ("double", "fltflt"),
        ("double", "double_single"),
    ],
)
def test_validate_precision_accumulator_mode_rejects_incompatible_pairs(
    precision: str,
    accumulator_mode: str,
) -> None:
    """Contradictory (precision, accumulator_mode) pairs must fail closed with ValueError."""
    with pytest.raises(ValueError, match="accumulator_mode"):
        validate_precision_accumulator_mode(precision, accumulator_mode)


@pytest.mark.parametrize(
    ("precision", "accumulator_mode"),
    [
        ("single", "auto"),
        ("single", "f32"),
        ("mixed", "auto"),
        ("mixed", "f64"),
        ("mixed", "fltflt"),
        ("double", "auto"),
        ("double", "f64"),
        (None, "fltflt"),
    ],
)
def test_validate_precision_accumulator_mode_accepts_valid_pairs(
    precision: str | None,
    accumulator_mode: str,
) -> None:
    """Valid (precision, accumulator_mode) pairs pass without raising."""
    validate_precision_accumulator_mode(precision, accumulator_mode)


def test_resolve_baoab_accumulator_mode_reads_env_on_auto_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``PROLIX_BAOAB_ACCUMULATOR`` must apply when mode is None/'auto', overridden by explicit args."""
    monkeypatch.setenv("PROLIX_BAOAB_ACCUMULATOR", "fltflt")
    assert _resolve_baoab_accumulator_mode(accumulator_mode="auto") == (False, True)
    assert _resolve_baoab_accumulator_mode(accumulator_mode=None) == (False, True)
    assert _resolve_baoab_accumulator_mode(accumulator_mode="") == (False, True)

    # Explicit mode overrides env var
    assert _resolve_baoab_accumulator_mode(accumulator_mode="f32") == (False, False)
    assert _resolve_baoab_accumulator_mode(accumulator_mode="f64") == (True, False)

    # Precision check enforces fail-closed env combination
    with pytest.raises(ValueError, match="precision='single'"):
        _resolve_baoab_accumulator_mode(accumulator_mode="auto", precision="single")
    assert _resolve_baoab_accumulator_mode(
        accumulator_mode="auto", precision="mixed"
    ) == (False, True)

    monkeypatch.delenv("PROLIX_BAOAB_ACCUMULATOR", raising=False)
    assert _resolve_baoab_accumulator_mode(
        f64_accumulators=True, accumulator_mode="auto"
    ) == (True, False)
    assert _resolve_baoab_accumulator_mode(
        f64_accumulators=False, accumulator_mode="auto"
    ) == (False, False)
