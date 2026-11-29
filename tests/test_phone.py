import pytest

from src.utils.phone import normalize_phone


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # International format
        ("+1 (555) 123-4567", "+15551234567"),
        ("+1 (780) 428-9482", "+17804289482"),
        ("+55 (12) 3923-5555", "+551239235555"),
        # Domestic digits, with and without the leading 1
        ("5551234567", "+15551234567"),
        ("15551234567", "+15551234567"),
        ("1 (780) 836-9987", "+17808369987"),
        # Dashes
        ("555-123-4567", "+15551234567"),
        ("+1-555-123-4567", "+15551234567"),
        # An existing plus is kept once and its country code is not replaced
        ("+15551234567", "+15551234567"),
        ("+442079460958", "+442079460958"),
        ("  +15551234567  ", "+15551234567"),
    ],
)
def test_normalizes_number(raw, expected):
    assert normalize_phone(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "   "], ids=["none", "empty", "blank"])
def test_missing_number_returns_empty_string(raw):
    assert normalize_phone(raw) == ""


@pytest.mark.parametrize(
    "raw",
    [
        "555-CALL-NOW",
        "555-1234",  # too short to tell the country code
        "25551234567",  # 11 digits, not North American, no plus
        "+1234567",  # fewer than 8 digits
        "+1234567890123456",  # more than 15 digits
    ],
)
def test_invalid_number_is_rejected(raw):
    with pytest.raises(ValueError):
        normalize_phone(raw)
