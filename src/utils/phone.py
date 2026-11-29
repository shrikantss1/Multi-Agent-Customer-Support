"""Phone number helpers."""

import re

# Digits, spaces and the usual punctuation, with an optional leading "+".
_PHONE_PATTERN = re.compile(r"\+?[0-9 ().-]+")


def normalize_phone(phone: str | None) -> str:
    """Normalize a phone number, e.g. "+1 (555) 123-4567" to "+15551234567".

    A number without a leading "+" is taken to be North American: either 10
    digits, or 11 starting with 1. A number with a "+" keeps its own country code.

    Returns "" if there is no number: None, "" or only whitespace.

    Raises ValueError if the number cannot be normalized, such as when it
    contains letters or lacks a country code and is not North American.
    """
    cleaned = (phone or "").strip()
    if not cleaned:
        return ""
    if not _PHONE_PATTERN.fullmatch(cleaned):
        raise ValueError(f"Not a phone number: {phone!r}")

    digits = re.sub(r"[^0-9]", "", cleaned)
    if not cleaned.startswith("+"):
        if len(digits) == 10:
            digits = "1" + digits
        elif not (len(digits) == 11 and digits.startswith("1")):
            raise ValueError(f"Cannot tell the country code: {phone!r}")

    # E.164, the international standard, allows at most 15 digits.
    if not 8 <= len(digits) <= 15:
        raise ValueError(f"Wrong number of digits: {phone!r}")

    return "+" + digits
