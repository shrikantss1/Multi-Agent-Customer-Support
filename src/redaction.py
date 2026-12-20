"""Remove emails and phone numbers from text before it is stored as history.

Only the stored copy is redacted. The agent still sees what the customer typed,
because it needs the email or phone number to verify them.

The phone pattern errs towards redacting: any run of 7 to 15 digits, with the
usual spaces, dots, dashes and brackets, goes, so a year range such as
"1999-2005" is redacted too. Missing a number costs more than hiding a year.
"""

import re

EMAIL_PLACEHOLDER = "[email]"
PHONE_PLACEHOLDER = "[phone]"

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_PHONE = re.compile(r"(?<![\w.])\+?\(?\d[\d\s().-]{5,}\d(?!\w)")


def _redact_phone(match: re.Match[str]) -> str:
    digits = sum(c.isdigit() for c in match.group())
    return PHONE_PLACEHOLDER if 7 <= digits <= 15 else match.group()


def redact(text: str) -> str:
    """`text` with emails and phone numbers replaced by placeholders."""
    return _PHONE.sub(_redact_phone, _EMAIL.sub(EMAIL_PLACEHOLDER, text))
