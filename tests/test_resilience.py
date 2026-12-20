import json
import sqlite3
import time

import pytest
from langchain.tools import ToolRuntime
from sqlalchemy.exc import OperationalError

from src import resilience
from src.resilience import (
    CallTimeoutError,
    CircuitBreaker,
    CircuitOpenError,
    RetriesExhaustedError,
    RetryPolicy,
    call_resilient,
    handle_unavailable,
)
from src.tools.registry import ALL_TOOLS


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make_breaker(threshold=3, recovery=10.0):
    clock = Clock()
    return CircuitBreaker("db", threshold, recovery, clock=clock), clock


FAST = RetryPolicy(timeout=1, max_attempts=3, base_delay=0.1, max_delay=1)


def flaky(failures, error=lambda: sqlite3.OperationalError("database is locked")):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] <= failures:
            raise error()
        return "ok"

    return fn, calls


def run(fn, breaker=None, policy=FAST):
    sleeps = []
    breaker = breaker or make_breaker()[0]
    result = call_resilient(
        fn, breaker=breaker, policy=policy, sleep=sleeps.append, rng=lambda: 1.0
    )
    return result, sleeps


def test_success_needs_no_retry():
    fn, calls = flaky(0)
    assert run(fn) == ("ok", [])
    assert calls["n"] == 1


def test_retries_transient_error_with_exponential_backoff():
    fn, calls = flaky(2)
    result, sleeps = run(fn)
    assert result == "ok"
    assert calls["n"] == 3
    assert sleeps == [0.1, 0.2]  # rng=1.0 gives the full delay


def test_backoff_is_capped_and_jittered():
    policy = RetryPolicy(base_delay=0.5, max_delay=1.0)
    assert policy.delay(1, lambda: 1.0) == 0.5
    assert policy.delay(5, lambda: 1.0) == 1.0  # capped
    assert policy.delay(5, lambda: 0.0) == 0.5  # half is fixed
    assert 0.5 <= policy.delay(5) <= 1.0


def test_gives_up_after_max_attempts():
    fn, calls = flaky(99)
    with pytest.raises(RetriesExhaustedError):
        run(fn, make_breaker(threshold=10)[0])
    assert calls["n"] == 3


def test_does_not_retry_other_errors():
    fn, calls = flaky(99, error=lambda: ValueError("bug"))
    with pytest.raises(ValueError):
        run(fn)
    assert calls["n"] == 1


def test_sqlalchemy_operational_error_is_retried():
    err = lambda: OperationalError("SELECT 1", {}, sqlite3.OperationalError("locked"))
    fn, calls = flaky(1, error=err)
    assert run(fn)[0] == "ok"
    assert calls["n"] == 2


def test_timeout():
    def slow():
        time.sleep(0.3)

    policy = RetryPolicy(timeout=0.05, max_attempts=2, base_delay=0, max_delay=0)
    with pytest.raises(CallTimeoutError):
        run(slow, make_breaker(threshold=10)[0], policy)


def test_breaker_opens_and_fails_fast():
    breaker, _ = make_breaker(threshold=3)
    fn, calls = flaky(99)
    with pytest.raises(RetriesExhaustedError):
        run(fn, breaker)
    assert breaker.state == "open"
    with pytest.raises(CircuitOpenError):
        run(fn, breaker)
    assert calls["n"] == 3  # the second call never ran


def test_breaker_opening_stops_the_retries():
    breaker, _ = make_breaker(threshold=2)
    fn, calls = flaky(99)
    with pytest.raises(CircuitOpenError):
        run(fn, breaker)
    assert calls["n"] == 2


def test_breaker_half_open_probe_closes_on_success():
    breaker, clock = make_breaker(threshold=1, recovery=10)
    breaker.before_call()
    breaker.record_failure()
    assert breaker.state == "open"
    clock.now = 10
    assert breaker.state == "half-open"
    fn, _ = flaky(0)
    assert run(fn, breaker)[0] == "ok"
    assert breaker.state == "closed"


def test_breaker_half_open_allows_one_probe_and_reopens_on_failure():
    breaker, clock = make_breaker(threshold=1, recovery=10)
    breaker.record_failure()
    clock.now = 10
    breaker.before_call()  # the probe
    with pytest.raises(CircuitOpenError):
        breaker.before_call()  # a second caller is turned away
    breaker.record_failure()
    assert breaker.state == "open"
    clock.now = 19
    assert breaker.state == "open"  # the timer restarted


def test_success_resets_the_failure_count():
    breaker, _ = make_breaker(threshold=3)
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    assert breaker.state == "closed"


def test_non_transient_error_frees_the_probe():
    breaker, clock = make_breaker(threshold=1, recovery=10)
    breaker.record_failure()
    clock.now = 10
    fn, _ = flaky(99, error=lambda: ValueError("bug"))
    with pytest.raises(ValueError):
        run(fn, breaker)
    assert breaker.state == "closed"


def test_handle_unavailable_returns_json():
    @handle_unavailable
    def tool():
        raise CircuitOpenError("database is unavailable (circuit open)")

    reply = json.loads(tool())
    assert reply["status"] == "unavailable"
    assert "try again" in reply["message"]


def test_handle_unavailable_lets_other_errors_through():
    @handle_unavailable
    def tool():
        raise ValueError("bug")

    with pytest.raises(ValueError):
        tool()


@pytest.fixture
def fresh_breaker():
    breaker = resilience.get_breaker("database")
    breaker.reset()
    yield breaker
    breaker.reset()


def test_every_tool_reports_a_database_outage(monkeypatch, fresh_breaker):
    """A dead database gives each tool an "unavailable" reply, not an exception."""
    from src.tools.context import CustomerContext

    monkeypatch.setattr(
        "src.db.database.get_engine",
        lambda: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
    )
    monkeypatch.setattr(resilience.time, "sleep", lambda s: None)
    args = {
        "search_albums_by_artist": {"artist_name": "Queen"},
        "search_songs_by_title": {"title": "Yesterday"},
        "search_tracks_by_artist": {"artist_name": "Queen"},
        "browse_songs_by_genre": {"genre": "Rock"},
        "get_track_details": {"track_id": "1"},
        "get_customer_invoices": {},
        "get_purchased_tracks": {},
        "get_invoice_support_rep": {"invoice_id": "1"},
        "get_invoice_line_items": {"invoice_id": "1"},
    }
    assert set(args) == {t.name for t in ALL_TOOLS}
    runtime = ToolRuntime(
        state={},
        context=CustomerContext(5),
        config={},
        stream_writer=lambda _: None,
        tool_call_id="test",
        store=None,
    )
    for tool in ALL_TOOLS:
        fresh_breaker.reset()
        call_args = dict(args[tool.name])
        if "runtime" in tool.get_input_schema().model_fields:
            call_args["runtime"] = runtime
        reply = json.loads(tool.func(**call_args))
        assert reply["status"] == "unavailable", tool.name
