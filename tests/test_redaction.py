"""Tests for redacting emails and phone numbers from stored history."""

import pytest

from src.redaction import redact


@pytest.mark.parametrize(
    "text, expected",
    [
        ("my email is jane.doe+music@example.co.uk ok", "my email is [email] ok"),
        ("call +1 (555) 123-4567 now", "call [phone] now"),
        ("555-123-4567", "[phone]"),
        ("+44 20 7946 0958", "[phone]"),
        ("5551234567.", "[phone]."),
        ("a@b.com and c@d.org", "[email] and [email]"),
        ("both 555 123 4567 and x@y.io", "both [phone] and [email]"),
    ],
)
def test_contact_details_are_removed(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    ["I love rock", "customer ID 42", "invoice 123", "track 1234567890123456789", "AC/DC 1973"],
)
def test_other_text_is_left_alone(text):
    assert redact(text) == text
