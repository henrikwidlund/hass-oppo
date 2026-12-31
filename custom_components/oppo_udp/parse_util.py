"""Helpers to parse values from text that comes from the network."""

from __future__ import annotations

# Digit count of each max_value seen, so a call does not build a string.
_digits: dict[int, int] = {}


def parse_ascii_int(text: str, max_value: int) -> int | None:
    """Return the value of a short run of ASCII digits in 0..max_value, else None.

    Use it for every number in text from a player. It never raises. Text
    that is empty, has more digits than ``max_value``, has any other
    character (also a sign, a space or a non-ASCII digit such as "²"), or
    gives a value above ``max_value`` gives None. Leading zeros are allowed
    within that digit count, so "095" is 95 for ``max_value`` 100.
    """
    if (digits := _digits.get(max_value)) is None:
        digits = _digits[max_value] = len(str(max_value))
    if 0 < len(text) <= digits and text.isascii() and text.isdigit():
        value = int(text)
        if value <= max_value:
            return value
    return None
