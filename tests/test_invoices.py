"""Tests for the invoice tools, run against the real Chinook data."""

import json

import pytest

from src.db.database import execute_query
from src.tools.invoices import (
    get_customer_invoices,
    get_invoice_line_items,
    get_invoice_support_rep,
    get_purchased_tracks,
)


def call(tool, **args):
    return json.loads(tool.invoke({k: str(v) for k, v in args.items()}))


def all_rows(sql):
    return json.loads(execute_query(sql))


CUSTOMER_IDS = [row["id"] for row in all_rows("SELECT CustomerId AS id FROM Customer")]
# Invoice 98 belongs to customer 1.
OWNER, OTHER, INVOICE = 1, 2, 98


@pytest.mark.parametrize("customer_id", CUSTOMER_IDS)
def test_invoices_are_most_recent_first(customer_id):
    invoices = call(get_customer_invoices, customer_id=customer_id)["invoices"]
    dates = [invoice["invoice_date"] for invoice in invoices]
    assert dates
    assert dates == sorted(dates, reverse=True)


def test_every_invoice_is_returned_to_its_customer():
    found = sum(
        len(call(get_customer_invoices, customer_id=c)["invoices"])
        for c in CUSTOMER_IDS
    )
    assert found == 412


@pytest.mark.parametrize("customer_id", CUSTOMER_IDS)
def test_purchased_tracks_are_highest_price_first(customer_id):
    tracks = call(get_purchased_tracks, customer_id=customer_id)["tracks"]
    prices = [track["unit_price"] for track in tracks]
    assert prices == sorted(prices, reverse=True)


def test_purchased_tracks_has_one_row_per_purchased_track():
    found = sum(
        len(call(get_purchased_tracks, customer_id=c)["tracks"]) for c in CUSTOMER_IDS
    )
    assert found == 2240


def test_support_rep():
    result = call(get_invoice_support_rep, customer_id=OWNER, invoice_id=INVOICE)
    assert result["support_rep"] == {
        "name": "Jane Peacock",
        "title": "Sales Support Agent",
        "email": "jane@chinookcorp.com",
        "phone": "+14032623443",
    }


def test_line_items_add_up_to_the_invoice_total():
    result = call(get_invoice_line_items, customer_id=OWNER, invoice_id=INVOICE)
    assert result["invoice"]["invoice_id"] == INVOICE
    total = sum(item["line_total"] for item in result["line_items"])
    assert total == pytest.approx(result["invoice"]["total"])


@pytest.mark.parametrize("tool", [get_invoice_support_rep, get_invoice_line_items])
@pytest.mark.parametrize(
    "customer_id, invoice_id",
    [(OTHER, INVOICE), (OWNER, 999999), (999999, INVOICE)],
)
def test_invoice_is_only_visible_to_its_customer(tool, customer_id, invoice_id):
    assert call(tool, customer_id=customer_id, invoice_id=invoice_id) == {
        "status": "not_found",
        "message": f"No invoice {invoice_id} found for customer {customer_id}",
        "invoice_id": invoice_id,
    }


@pytest.mark.parametrize("tool", [get_customer_invoices, get_purchased_tracks])
@pytest.mark.parametrize("customer_id", [999999, 2**63 - 1])
def test_unknown_customer(tool, customer_id):
    result = call(tool, customer_id=customer_id)
    assert result["status"] == "not_found"
    assert result["message"] == f"No customer found with ID: {customer_id}"


BAD_IDS = ["abc", "", "  ", "0", "-1", "1.5", "1e3", "1 OR 1=1", "²", "9" * 19, "9" * 5000]


@pytest.mark.parametrize("tool", [get_customer_invoices, get_purchased_tracks])
@pytest.mark.parametrize("value", BAD_IDS)
def test_invalid_customer_id(tool, value):
    result = call(tool, customer_id=value)
    assert result["status"] == "invalid_input"
    assert "customer_id" in result["message"]


@pytest.mark.parametrize("tool", [get_invoice_support_rep, get_invoice_line_items])
@pytest.mark.parametrize("field", ["customer_id", "invoice_id"])
@pytest.mark.parametrize("value", BAD_IDS)
def test_invalid_id_on_invoice_lookup(tool, field, value):
    args = {"customer_id": OWNER, "invoice_id": INVOICE, field: value}
    result = call(tool, **args)
    assert result["status"] == "invalid_input"
    assert field in result["message"]
