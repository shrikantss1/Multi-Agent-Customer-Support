"""Tests that tool names are valid, unique and bound with strict decoding."""

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
import pytest

from src.tools.registry import (
    ALL_TOOLS,
    CATALOG_TOOLS,
    INVOICE_TOOLS,
    bind_tools,
    check_tool_names,
    tool_names,
)


def test_every_tool_is_registered_once_with_a_valid_name():
    assert len(tool_names(ALL_TOOLS)) == len(ALL_TOOLS) == 9


def test_a_repeated_name_is_refused():
    with pytest.raises(ValueError, match="Duplicate"):
        tool_names([*ALL_TOOLS, ALL_TOOLS[0]])


def test_binding_sends_strict_schemas_with_only_the_given_names():
    model = ChatOpenAI(api_key="test", model="gpt-4o")
    bound = bind_tools(model, INVOICE_TOOLS)
    sent = bound.kwargs["tools"]
    assert {t["function"]["name"] for t in sent} == tool_names(INVOICE_TOOLS)
    assert all(t["function"]["strict"] is True for t in sent)
    assert all(t["function"]["parameters"]["additionalProperties"] is False for t in sent)
    assert bound.kwargs["parallel_tool_calls"] is False


def test_the_customer_id_is_not_in_the_bound_schemas():
    bound = bind_tools(ChatOpenAI(api_key="test", model="gpt-4o"), INVOICE_TOOLS)
    for t in bound.kwargs["tools"]:
        assert "customer_id" not in t["function"]["parameters"]["properties"]


def test_check_tool_names_finds_invented_names():
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "get_track_details", "args": {"track_id": "1"}, "id": "1"},
            {"name": "get_customer_balance", "args": {}, "id": "2"},
        ],
    )
    assert check_tool_names(message, CATALOG_TOOLS) == ["get_customer_balance"]
    assert check_tool_names(message, ALL_TOOLS) == ["get_customer_balance"]
