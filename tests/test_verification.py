"""Tests for customer verification, run against the real Chinook data."""

import json

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph

from src.db.database import execute_query
from src.schemas import UserInput
from src.agents.state import VerificationState
from src.verification import (
    find_customer_ids,
    make_verify_node,
)


def run(extracted, text="hello", **state):
    """Run the node with a fake LLM that returns `extracted` (or raises it)."""

    def fake_llm(_messages):
        if isinstance(extracted, Exception):
            raise extracted
        return extracted

    node = make_verify_node(RunnableLambda(fake_llm))
    return node({"messages": [HumanMessage(text)], **state})


def ident(value, kind):
    return UserInput(identifier=value, identifier_type=kind)


# Customer 1: luisg@embraer.com.br, +55 (12) 3923-5555.
# Customer 3: ftremblay@gmail.com,  +1 (514) 721-4711.


@pytest.mark.parametrize(
    "value, kind, expected",
    [
        ("1", "customer_id", [1]),
        ("999999", "customer_id", []),
        ("luisg@embraer.com.br", "email", [1]),
        ("LUISG@Embraer.com.BR", "email", [1]),
        ("nobody@example.com", "email", []),
        ("+55 (12) 3923-5555", "phone", [1]),
        ("+551239235555", "phone", [1]),
        ("(514) 721-4711", "phone", [3]),
        ("514-721-4711", "phone", [3]),
        ("+15551230000", "phone", []),
    ],
)
def test_lookup(value, kind, expected):
    found = ident(value, kind)
    assert find_customer_ids(found.identifier, found.identifier_type) == expected


def test_every_customer_can_be_found_by_each_identifier():
    for row in json.loads(execute_query("SELECT CustomerId, Email, Phone FROM Customer")):
        cid = row["CustomerId"]
        for value, kind in [
            (str(cid), "customer_id"),
            (row["Email"], "email"),
            (row["Phone"], "phone"),
        ]:
            if not (value or "").strip():
                continue  # customer 45 has no phone
            found = ident(value, kind)
            assert find_customer_ids(found.identifier, found.identifier_type) == [cid]


@pytest.mark.parametrize(
    "extracted",
    [
        ident("1", "customer_id"),
        ident("LuisG@embraer.com.br", "email"),
        ident("+55 12 3923 5555", "phone"),
    ],
)
def test_verified(extracted):
    assert run(extracted) == {"customer_id": 1, "verification_status": "verified"}


def test_not_found():
    assert run(ident("999999", "customer_id")) == {
        "customer_id": None,
        "verification_status": "not_found",
    }


def test_no_identifier():
    assert run(ident(None, None))["verification_status"] == "no_identifier"


def test_blank_message_skips_the_llm():
    node = make_verify_node(RunnableLambda(lambda _: pytest.fail("LLM was called")))
    for text in ["", "   "]:
        assert node({"messages": [HumanMessage(text)]})["verification_status"] == (
            "no_identifier"
        )
    assert node({"messages": [AIMessage("hi")]})["verification_status"] == "no_identifier"


@pytest.mark.parametrize("error", [OutputParserException("bad"), ValueError])
def test_a_malformed_model_answer_is_invalid(error):
    if error is ValueError:
        # A Pydantic ValidationError, as raised for an email labelled "phone".
        with pytest.raises(ValueError) as caught:
            UserInput(identifier="a@b.com", identifier_type="phone")
        error = caught.value
    assert run(error)["verification_status"] == "invalid"


def test_ambiguous_when_several_customers_match(monkeypatch):
    monkeypatch.setattr("src.verification.find_customer_ids", lambda *_: [1, 2])
    assert run(ident("5", "customer_id")) == {
        "customer_id": None,
        "verification_status": "ambiguous",
    }


def test_an_already_verified_customer_is_not_changed():
    result = run(ident("2", "customer_id"), customer_id=1, verification_status="verified")
    assert result == {}


def test_uses_the_latest_user_message():
    seen = []

    def fake_llm(messages):
        seen.append(messages[-1].content)
        return ident(None, None)

    node = make_verify_node(RunnableLambda(fake_llm))
    node({"messages": [HumanMessage("old"), AIMessage("ok"), HumanMessage("new")]})
    assert seen == ["new"]


def test_node_works_in_a_graph():
    graph = StateGraph(VerificationState)
    graph.add_node("verify", make_verify_node(RunnableLambda(lambda _: ident("3", "customer_id"))))
    graph.add_edge(START, "verify")
    graph.add_edge("verify", END)
    out = graph.compile().invoke({"messages": [HumanMessage("my id is 3")]})
    assert out["customer_id"] == 3 and out["verification_status"] == "verified"
