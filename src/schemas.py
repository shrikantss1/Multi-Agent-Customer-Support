"""Schemas for what the LLM extracts from a user's message."""

import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.tools.responses import parse_id
from src.utils.phone import normalize_phone

IdentifierType = Literal["customer_id", "email", "phone"]

# Deliberately loose: one "@", a dot in the domain, no spaces. The database
# lookup is the real check. 254 is the longest address email allows.
_EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_MAX_EMAIL_LENGTH = 254


def _clean_customer_id(value: str) -> str:
    number = parse_id(value)
    if number is None:
        raise ValueError(f"Not a customer ID (a positive whole number): {value!r}")
    return str(number)


def _clean_email(value: str) -> str:
    email = value.strip().lower()
    if len(email) > _MAX_EMAIL_LENGTH or not _EMAIL_PATTERN.fullmatch(email):
        raise ValueError(f"Not an email address: {value!r}")
    return email


def _clean_phone(value: str) -> str:
    phone = normalize_phone(value)
    if not phone:
        raise ValueError("Phone number is blank")
    return phone


_CLEANERS = {
    "customer_id": _clean_customer_id,
    "email": _clean_email,
    "phone": _clean_phone,
}


class UserInput(BaseModel):
    """The one identifier a user gave to say who they are.

    Both fields are always present, and both are null when the message has no
    identifier. After validation `identifier` is in a standard form: a customer
    ID without leading zeros, a lowercase email, or a phone number in E.164
    ("+15551234567").
    """

    # Strict tool calling needs "additionalProperties": false.
    model_config = ConfigDict(extra="forbid")

    identifier: str | None = Field(
        description=(
            "The identifier exactly as the user wrote it: a customer ID (a "
            "whole number), an email address or a phone number. Copy it, "
            "never invent, complete or fix it. Null if the message has no "
            "identifier, or has more than one."
        )
    )
    identifier_type: IdentifierType | None = Field(
        description=(
            "What `identifier` is: 'customer_id', 'email' or 'phone'. Null "
            "exactly when `identifier` is null."
        )
    )

    @model_validator(mode="after")
    def _check_and_normalize(self) -> Self:
        if (self.identifier is None) != (self.identifier_type is None):
            raise ValueError("identifier and identifier_type must both be set or both null")
        if self.identifier is not None:
            self.identifier = _CLEANERS[self.identifier_type](self.identifier)
        return self
