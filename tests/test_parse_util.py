"""Tests for parse_util.parse_ascii_int."""

from custom_components.oppo_udp.parse_util import parse_ascii_int
from hypothesis import given, strategies as st
import pytest


@pytest.mark.parametrize(
    ("text", "max_value", "expected"),
    [
        ("0", 100, 0),
        ("007", 100, 7),
        ("095", 100, 95),
        ("100", 100, 100),
        ("101", 100, None),
        ("999", 100, None),
        ("0100", 100, None),
        ("59", 59, 59),
        ("60", 59, None),
        ("", 100, None),
        ("-1", 100, None),
        ("+1", 100, None),
        (" 1", 100, None),
        ("1 ", 100, None),
        ("²", 100, None),
        ("١٢", 100, None),
        ("1" * 5000, 65535, None),
    ],
)
def test_parse_ascii_int(text: str, max_value: int, expected: int | None) -> None:
    """Short ASCII digit runs in range parse; all other text gives None."""
    assert parse_ascii_int(text, max_value) == expected


@given(st.text(max_size=20), st.integers(min_value=0, max_value=10**6))
def test_never_raises_and_stays_in_range(text: str, max_value: int) -> None:
    """Any text gives None or a value in 0..max_value."""
    value = parse_ascii_int(text, max_value)
    assert value is None or 0 <= value <= max_value


@given(st.integers(min_value=0, max_value=65535))
def test_round_trip(value: int) -> None:
    """Every value in range parses back from its decimal text."""
    assert parse_ascii_int(str(value), 65535) == value
