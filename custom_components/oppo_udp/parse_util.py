"""Helpers to parse numbers and times from text that comes from the network."""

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


def parse_hhmmss(text: str, max_hours: int) -> int | None:
    """Parse HH:MM:SS to seconds.

    Return None unless the hours are 0 to ``max_hours`` and the minutes and
    seconds are 0 to 59, each in ASCII digits (see ``parse_ascii_int``).
    """
    # At most four parts are made: text with more colons fails the count below.
    parts = text.split(":", 3)
    if len(parts) != 3:
        return None
    hours = parse_ascii_int(parts[0], max_hours)
    minutes = parse_ascii_int(parts[1], 59)
    seconds = parse_ascii_int(parts[2], 59)
    if hours is None or minutes is None or seconds is None:
        return None
    return hours * 3600 + minutes * 60 + seconds
