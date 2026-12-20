"""Invoice tools.

Every tool only returns the signed-in customer's data. The customer ID is not
a tool argument, so the model cannot choose or change it: it comes from the
CustomerContext the agent is run with. The caller must build that context from
the authenticated session, because these tools do not verify identity.
"""

import json
from typing import Any

from langchain.tools import ToolRuntime, tool

from src.db.database import execute_query
from src.resilience import handle_unavailable
from src.tools.context import CustomerContext, current_customer_id
from src.tools.responses import invalid_input, not_found, parse_id


def _query(sql: str, params: dict[str, Any]) -> list[dict]:
    return json.loads(execute_query(sql, params))


def _customer_exists(customer_id: int) -> bool:
    return bool(
        _query(
            "SELECT 1 AS found FROM Customer WHERE CustomerId = :customer_id",
            {"customer_id": customer_id},
        )
    )


def _find_invoice(customer_id: int, invoice_id: int) -> dict | None:
    """Return the invoice only if it belongs to this customer."""
    rows = _query(
        "SELECT InvoiceId AS invoice_id, InvoiceDate AS invoice_date, "
        "Total AS total FROM Invoice "
        "WHERE InvoiceId = :invoice_id AND CustomerId = :customer_id",
        {"invoice_id": invoice_id, "customer_id": customer_id},
    )
    return rows[0] if rows else None


def _customer_not_found(customer_id: int) -> str:
    return not_found(
        f"No customer found with ID: {customer_id}", customer_id=customer_id
    )


def _invoice_not_found(customer_id: int, invoice_id: int) -> str:
    # The same answer for a missing invoice and someone else's, so that it does
    # not reveal which invoice IDs exist.
    return not_found(
        f"No invoice {invoice_id} found for customer {customer_id}",
        invoice_id=invoice_id,
    )


@tool
@handle_unavailable
def get_customer_invoices(runtime: ToolRuntime[CustomerContext]) -> str:
    """Get all of the signed-in customer's invoices, most recent first.

    Returns JSON with a `status`:
    - "ok": `invoices` lists each invoice's ID, date and total. If there are
      none, `message` says so.
    - "not_found": the signed-in customer no longer exists.
    """
    customer = current_customer_id(runtime)
    if not _customer_exists(customer):
        return _customer_not_found(customer)

    invoices = _query(
        "SELECT InvoiceId AS invoice_id, InvoiceDate AS invoice_date, "
        "Total AS total FROM Invoice WHERE CustomerId = :customer_id "
        "ORDER BY InvoiceDate DESC, InvoiceId DESC",
        {"customer_id": customer},
    )
    result = {"status": "ok", "invoices": invoices}
    if not invoices:
        result["message"] = f"No invoices found for customer: {customer}"
    return json.dumps(result)


@tool
@handle_unavailable
def get_purchased_tracks(runtime: ToolRuntime[CustomerContext]) -> str:
    """Get every track the signed-in customer has bought, highest unit price first.

    Each entry is one purchased track, not a whole invoice. Tracks with the
    same price are listed most recent purchase first.

    Returns JSON with a `status`:
    - "ok": `tracks` lists each track with the price paid and its invoice. If
      there are none, `message` says so.
    - "not_found": the signed-in customer no longer exists.
    """
    customer = current_customer_id(runtime)
    if not _customer_exists(customer):
        return _customer_not_found(customer)

    # The price comes from InvoiceLine: it is what the customer paid.
    tracks = _query(
        "SELECT t.TrackId AS track_id, t.Name AS title, ar.Name AS artist, "
        "il.UnitPrice AS unit_price, il.Quantity AS quantity, "
        "i.InvoiceId AS invoice_id, i.InvoiceDate AS invoice_date "
        "FROM Invoice i "
        "JOIN InvoiceLine il ON il.InvoiceId = i.InvoiceId "
        "JOIN Track t ON t.TrackId = il.TrackId "
        "LEFT JOIN Album al ON al.AlbumId = t.AlbumId "
        "LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId "
        "WHERE i.CustomerId = :customer_id "
        "ORDER BY il.UnitPrice DESC, i.InvoiceDate DESC, il.InvoiceLineId",
        {"customer_id": customer},
    )
    result = {"status": "ok", "tracks": tracks}
    if not tracks:
        result["message"] = f"No purchased tracks found for customer: {customer}"
    return json.dumps(result, ensure_ascii=False)


@tool
@handle_unavailable
def get_invoice_support_rep(
    invoice_id: str, runtime: ToolRuntime[CustomerContext]
) -> str:
    """Find the support rep for one of the signed-in customer's invoices.

    The store assigns reps to customers, so this is the customer's current rep.

    Returns JSON with a `status`:
    - "ok": `support_rep` has the rep's name, title, email and phone.
    - "no_support_rep": the customer has no rep assigned.
    - "not_found": the customer has no invoice with that ID.
    - "invalid_input": the invoice ID is not a positive whole number.
    """
    customer = current_customer_id(runtime)
    invoice_number = parse_id(invoice_id)
    if invoice_number is None:
        return invalid_input("invoice_id", invoice_id)
    if _find_invoice(customer, invoice_number) is None:
        return _invoice_not_found(customer, invoice_number)

    reps = _query(
        "SELECT e.FirstName || ' ' || e.LastName AS name, e.Title AS title, "
        "e.Email AS email, e.Phone AS phone "
        "FROM Customer c JOIN Employee e ON e.EmployeeId = c.SupportRepId "
        "WHERE c.CustomerId = :customer_id",
        {"customer_id": customer},
    )
    if not reps:
        return json.dumps(
            {
                "status": "no_support_rep",
                "message": f"No support rep found for invoice: {invoice_number}",
                "invoice_id": invoice_number,
            }
        )

    return json.dumps(
        {"status": "ok", "invoice_id": invoice_number, "support_rep": reps[0]},
        ensure_ascii=False,
    )


@tool
@handle_unavailable
def get_invoice_line_items(
    invoice_id: str, runtime: ToolRuntime[CustomerContext]
) -> str:
    """Get the detailed line items of one of the signed-in customer's invoices.

    Returns JSON with a `status`:
    - "ok": `invoice` has the date and total, and `line_items` lists each track
      with its artist, album, unit price, quantity and line total.
    - "not_found": the customer has no invoice with that ID.
    - "invalid_input": the invoice ID is not a positive whole number.
    """
    customer = current_customer_id(runtime)
    invoice_number = parse_id(invoice_id)
    if invoice_number is None:
        return invalid_input("invoice_id", invoice_id)
    invoice = _find_invoice(customer, invoice_number)
    if invoice is None:
        return _invoice_not_found(customer, invoice_number)

    line_items = _query(
        "SELECT t.TrackId AS track_id, t.Name AS title, ar.Name AS artist, "
        "al.Title AS album, il.UnitPrice AS unit_price, il.Quantity AS quantity, "
        "ROUND(il.UnitPrice * il.Quantity, 2) AS line_total "
        "FROM InvoiceLine il "
        "JOIN Track t ON t.TrackId = il.TrackId "
        "LEFT JOIN Album al ON al.AlbumId = t.AlbumId "
        "LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId "
        "WHERE il.InvoiceId = :invoice_id ORDER BY il.InvoiceLineId",
        {"invoice_id": invoice_number},
    )
    return json.dumps(
        {"status": "ok", "invoice": invoice, "line_items": line_items},
        ensure_ascii=False,
    )
