"""Tests for the identifier extraction schema."""

import pytest
from langchain_core.utils.function_calling import convert_to_openai_function
from pydantic import ValidationError

from src.schemas import UserInput


@pytest.mark.parametrize(
    "identifier, kind, expected",
    [
        ("5", "customer_id", "5"),
        (" 007 ", "customer_id", "7"),
        ("Luisg@Embraer.com.br ", "email", "luisg@embraer.com.br"),
        ("+55 (12) 3923-5555", "phone", "+551239235555"),
        ("(555) 123-4567", "phone", "+15551234567"),
    ],
)
def test_identifier_is_normalized(identifier, kind, expected):
    result = UserInput(identifier=identifier, identifier_type=kind)
    assert result.identifier == expected
    assert result.identifier_type == kind


def test_no_identifier():
    result = UserInput(identifier=None, identifier_type=None)
    assert result.identifier is None and result.identifier_type is None


@pytest.mark.parametrize(
    "identifier, kind",
    [
        ("abc", "customer_id"),
        ("0", "customer_id"),
        ("-3", "customer_id"),
        ("1.5", "customer_id"),
        ("not an email", "email"),
        ("a@b", "email"),
        ("a b@c.com", "email"),
        ("a@@c.com", "email"),
        ("@c.com", "email"),
        ("a" * 250 + "@c.com", "email"),
        ("555-CALL-NOW", "phone"),
        ("555-1234", "phone"),
        ("", "phone"),
        ("luisg@embraer.com.br", "phone"),  # type does not match the value
        ("5551234567", "email"),
        ("+15551234567", "customer_id"),
    ],
)
def test_value_must_match_its_type(identifier, kind):
    with pytest.raises(ValidationError):
        UserInput(identifier=identifier, identifier_type=kind)


@pytest.mark.parametrize(
    "identifier, kind", [("5", None), (None, "customer_id")], ids=["no type", "no value"]
)
def test_both_fields_are_set_or_both_null(identifier, kind):
    with pytest.raises(ValidationError):
        UserInput(identifier=identifier, identifier_type=kind)


def test_unknown_type_and_extra_fields_are_refused():
    with pytest.raises(ValidationError):
        UserInput(identifier="5", identifier_type="username")
    with pytest.raises(ValidationError):
        UserInput(identifier="5", identifier_type="customer_id", name="Ann")


def test_schema_is_valid_for_strict_structured_output():
    schema = convert_to_openai_function(UserInput, strict=True)["parameters"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"identifier", "identifier_type"}
    allowed = {
        v["enum"][i]
        for v in schema["properties"]["identifier_type"]["anyOf"]
        if "enum" in v
        for i in range(len(v["enum"]))
    }
    assert allowed == {"customer_id", "email", "phone"}
