"""Tests for parse_util: parse_ascii_int and parse_hhmmss."""

from custom_components.oppo_udp.parse_util import parse_ascii_int, parse_hhmmss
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


@pytest.mark.parametrize(
    ("value", "max_hours", "expected"),
    [
        ("01:02:03", 999, 3723),
        ("00:00:00", 999, 0),
        ("100:00:00", 999, 360000),
        ("999:59:59", 999, 3599999),
        ("00:60:00", 999, None),
        ("00:00:60", 999, None),
        ("1:2:3", 999, 3723),
        ("1000:00:00", 999, None),
        ("00:100:00", 999, None),
        ("00:00:100", 999, None),
        ("1" * 5000 + ":00:00", 999, None),
        ("\u00b2:00:00", 999, None),
        ("00:\u0661\u0661:00", 999, None),
        ("-5:00:00", 999, None),
        ("+1:00:00", 999, None),
        (" 5:00:00", 999, None),
        ("00:00:00:00", 999, None),
        ("00:00:00:", 999, None),
        ("00:-1:00", 999, None),
        ("00:+1:00", 999, None),
        ("00: 1:00", 999, None),
        ("1_0:00:00", 999, None),
        ("\u0661:00:00", 999, None),
        ("1:2", 999, None),
        ("", 999, None),
        ("a:b:c", 999, None),
        ("99:59:59", 99, 359999),
        ("100:00:00", 99, None),
        ("001:02:03", 99, None),
    ],
)
def test_parse_hhmmss(value: str, max_hours: int, expected: int | None) -> None:
    """Only ASCII digits in three parts, with the hours up to ``max_hours``, give seconds."""
    assert parse_hhmmss(value, max_hours) == expected


PLAYER_TEXT = (
    st.text(alphabet=st.sampled_from("0123456789:+- _\u0661\u00b2a"), max_size=12)
    | st.text(max_size=12)
    # Long text. A fixed case of test_parse_hhmmss has a run above 4300 digits, where int() raises.
    | st.text(alphabet=st.sampled_from("0123456789:"), min_size=4000, max_size=5000)
)


@given(PLAYER_TEXT, st.sampled_from([99, 999]))
def test_parse_hhmmss_never_negative(value: str, max_hours: int) -> None:
    """The parser never raises and never gives a negative time."""
    result = parse_hhmmss(value, max_hours)
    assert result is None or result >= 0


@given(
    st.integers(min_value=0, max_value=999),
    st.integers(min_value=0, max_value=59),
    st.integers(min_value=0, max_value=59),
    st.integers(min_value=0, max_value=999),
)
def test_parse_hhmmss_round_trip(hours: int, minutes: int, seconds: int, max_hours: int) -> None:
    """A formatted time parses back to its seconds; hours above ``max_hours`` give None."""
    text = f"{hours:02}:{minutes:02}:{seconds:02}"
    assert parse_hhmmss(text, 999) == hours * 3600 + minutes * 60 + seconds
    if hours > max_hours:
        assert parse_hhmmss(text, max_hours) is None
    else:
        # Without padding, the hours never have more digits than ``max_hours``.
        short_text = f"{hours}:{minutes:02}:{seconds:02}"
        assert parse_hhmmss(short_text, max_hours) == hours * 3600 + minutes * 60 + seconds
